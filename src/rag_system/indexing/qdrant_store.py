"""
Qdrant 向量数据库存储层（入库流程第 6 步：Vector Store）。

核心架构与配置说明：
1. 双路混合向量结构（Named Vectors）：
   - `dense`：稠密语义向量（Cosine 距离，配合 L2 归一化的 Embedding 向量）；
   - `sparse`：稀疏 BM25 向量（配合 `Modifier.IDF`，由 Qdrant 自动维护全库逆文档频率 IDF）。
   这样只需一份 Qdrant Collection 即可同时提供语义向量检索与 BM25 关键词检索。
2. 业务元数据挂载与过滤：
   - 完整持久化 FinanceBench 文档元数据（`company`、`gics_sector`、`doc_type`、`doc_period`）
     与章节定位元数据（`title`、`heading_path`、`page`、`page_start`、`page_end`、`chunk_type`、`token_count`）；
   - `build_qdrant_filter` 支持按公司、行业板块、报告类型、报告年份（精确/范围）组合过滤；
   - 远程 Qdrant 服务模式下自动创建 Payload 索引（`create_payload_index`），保障大规模过滤检索速度。
3. 幂等写入与脏数据防护：
   - 点 ID 使用 `uuid5(NAMESPACE_URL, chunk_id)` 确定性生成，重复写入同一 chunk 幂等覆盖；
   - 单文档重索引前支持先按 `doc_id` 清理该文档历史点，杜绝文档变短后残留尾部“幽灵旧块”；
   - 内置轻量 SQLite 断点续传表（`QdrantCheckpoint`），同时校验文件 mtime/size 与切分配置指纹，
     一旦切分参数或模型发生变化自动触发重算。
"""

from __future__ import annotations

import datetime
import os
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Iterable

from ..config import CONFIG
from ..models import Chunk

# Qdrant Collection 内双向量通道名称（稠密向量 + 稀疏 BM25 向量）
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# 默认配置均源自 RagConfig（同时保留模块级常量便于测试按需 patch）
DEFAULT_QDRANT_URL = CONFIG.qdrant_url
DEFAULT_QDRANT_API_KEY = CONFIG.qdrant_api_key
DEFAULT_QDRANT_PATH = CONFIG.qdrant_path
DEFAULT_QDRANT_COLLECTION = CONFIG.qdrant_collection
DEFAULT_QDRANT_BATCH_SIZE = CONFIG.qdrant_batch_size
DEFAULT_QDRANT_PREFER_GRPC = CONFIG.qdrant_prefer_grpc
DEFAULT_QDRANT_TIMEOUT = CONFIG.qdrant_timeout
DEFAULT_QDRANT_HNSW_M = CONFIG.qdrant_hnsw_m
DEFAULT_QDRANT_HNSW_EF_CONSTRUCT = CONFIG.qdrant_hnsw_ef_construct
DEFAULT_QDRANT_HNSW_EF_SEARCH = CONFIG.qdrant_hnsw_ef_search
DEFAULT_QDRANT_CHECKPOINT_PATH = DEFAULT_QDRANT_PATH / "index_checkpoint.sqlite3"


def truncate_utf8(value: str, max_bytes: int) -> str:
    """按 UTF-8 字节长度安全截断字符串，避免超长单字段撑爆 Payload 或截出半个多字节字符。"""
    raw = (value or "").encode("utf-8")
    if len(raw) <= max_bytes:
        return value or ""
    return raw[:max_bytes].decode("utf-8", errors="ignore")


_ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2})[-_/](\d{2})[-_/](\d{2})(?!\d)")


def _extract_doc_date(meta: dict[str, Any], doc_period: int) -> int:
    """优先使用显式 doc_date，其次从路径提取 YYYYMMDD，最后回退为 doc_period*10000 兼容日期区间过滤。"""
    if meta.get("doc_date"):
        return int(meta["doc_date"])
    for field_val in (str(meta.get("source_relative_path", "")), str(meta.get("title", ""))):
        m = _ISO_DATE_RE.search(field_val)
        if m:
            return int(m.group(1)) * 10000 + int(m.group(2)) * 100 + int(m.group(3))
    return doc_period * 10000 if doc_period else 0


def chunk_point_id(chunk_id: str) -> str:
    """将业务 `chunk_id` 映射为确定性 UUID5，确保同一 chunk 重复入库时覆盖而非重复插入。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _folder_prefixes(folder_path: str) -> list[str]:
    """将 `a/b/c` 展开为 `['a', 'a/b', 'a/b/c']`，便于 Qdrant 做目录前缀匹配。"""
    parts = [part for part in (folder_path or "").strip("/").split("/") if part]
    return ["/".join(parts[:idx]) for idx in range(1, len(parts) + 1)]


def _normalize_str_values(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    return sorted({str(item).strip() for item in value if item is not None and str(item).strip()})


def _normalize_int_values(value: int | Iterable[int] | None) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    return sorted({int(item) for item in value if item is not None})


def _append_keyword_condition(must: list[Any], qmodels: Any, key: str, values: list[str]) -> None:
    if len(values) == 1:
        must.append(qmodels.FieldCondition(key=key, match=qmodels.MatchValue(value=values[0])))
    elif values:
        must.append(qmodels.FieldCondition(key=key, match=qmodels.MatchAny(any=values)))


def build_qdrant_filter(
    *,
    company: str | Iterable[str] | None = None,
    gics_sector: str | Iterable[str] | None = None,
    doc_type: str | Iterable[str] | None = None,
    doc_period: int | Iterable[int] | None = None,
    doc_period_after: int | None = None,
    doc_period_before: int | None = None,
    doc_names: str | Iterable[str] | None = None,
    doc_ids: Iterable[str] | None = None,
    chunk_index_after: int | None = None,
    chunk_index_before: int | None = None,
    source_types: Iterable[str] | None = None,
    folder_prefix: str | None = None,
    date_after: int | None = None,
    date_before: int | None = None,
):
    """
    构造 Qdrant Payload 复合过滤条件（全部条件以 AND 关系组合）。

    支持的核心业务过滤维度：
    - `company`：按公司名过滤（单值如 `"3M"` 或多值列表 `["3M", "Apple"]`）；
    - `gics_sector`：按 GICS 行业板块过滤（如 `"Industrials"`）；
    - `doc_type`：按财报类型过滤（如 `"10k"`、`"10q"`、`"8k"`、`"Earnings"`）；
    - `doc_period` / `doc_period_after` / `doc_period_before`：按报告年份精确过滤、多选或年份区间过滤；
    - 保留 `doc_ids` / `source_types` / `folder_prefix` / `chunk_index_*` / `date_*` 以兼容既有检索与测试代码。
    """
    from qdrant_client import models as qmodels

    must: list[Any] = []

    _append_keyword_condition(must, qmodels, "company", _normalize_str_values(company))
    _append_keyword_condition(must, qmodels, "gics_sector", _normalize_str_values(gics_sector))
    _append_keyword_condition(must, qmodels, "doc_type", _normalize_str_values(doc_type))
    _append_keyword_condition(must, qmodels, "doc_name", _normalize_str_values(doc_names))

    periods = _normalize_int_values(doc_period)
    if len(periods) == 1:
        must.append(qmodels.FieldCondition(key="doc_period", match=qmodels.MatchValue(value=periods[0])))
    elif periods:
        must.append(qmodels.FieldCondition(key="doc_period", match=qmodels.MatchAny(any=periods)))

    if doc_period_after is not None or doc_period_before is not None:
        must.append(
            qmodels.FieldCondition(
                key="doc_period",
                range=qmodels.Range(
                    gte=int(doc_period_after) if doc_period_after is not None else None,
                    lte=int(doc_period_before) if doc_period_before is not None else None,
                ),
            )
        )

    _append_keyword_condition(must, qmodels, "source_type", _normalize_str_values(source_types))

    if folder_prefix and folder_prefix.strip():
        prefix = folder_prefix.strip().strip("/")
        must.append(qmodels.FieldCondition(key="folder_prefixes", match=qmodels.MatchValue(value=prefix)))

    if date_after is not None or date_before is not None:
        must.append(
            qmodels.FieldCondition(
                key="doc_date",
                range=qmodels.Range(
                    gte=int(date_after) if date_after is not None else None,
                    lte=int(date_before) if date_before is not None else None,
                ),
            )
        )

    _append_keyword_condition(must, qmodels, "doc_id", _normalize_str_values(doc_ids))

    if chunk_index_after is not None or chunk_index_before is not None:
        must.append(
            qmodels.FieldCondition(
                key="chunk_index",
                range=qmodels.Range(
                    gte=int(chunk_index_after) if chunk_index_after is not None else None,
                    lte=int(chunk_index_before) if chunk_index_before is not None else None,
                ),
            )
        )

    return qmodels.Filter(must=must) if must else None


def point_to_chunk(point: Any) -> tuple[Chunk, float]:
    """将 Qdrant 返回的 Point 还原为内部 `Chunk` 对象与相似度分数，保留全部元数据字段。"""
    payload = getattr(point, "payload", None) or {}
    score = float(getattr(point, "score", 0.0) or 0.0)
    doc_id = str(payload.get("doc_id", ""))
    metadata = {
        "chunk_id": payload.get("chunk_id", ""),
        "doc_id": doc_id,
        "dataset_doc_id": doc_id,
        "doc_name": payload.get("doc_name", doc_id),
        "company": payload.get("company", ""),
        "gics_sector": payload.get("gics_sector", ""),
        "doc_type": payload.get("doc_type", ""),
        "doc_period": int(payload.get("doc_period", 0) or 0),
        "title": payload.get("title", ""),
        "heading_path": payload.get("heading_path", ""),
        "page": payload.get("page", ""),
        "page_start": int(payload.get("page_start", 0) or 0),
        "page_end": int(payload.get("page_end", 0) or 0),
        "chunk_type": payload.get("chunk_type", "text"),
        "token_count": int(payload.get("token_count", 0) or 0),
        "body_token_count": int(payload.get("body_token_count", 0) or 0),
        "chunk_index": int(payload.get("chunk_index", 0) or 0),
        "source_type": payload.get("source_type", ""),
        "folder_path": payload.get("folder_path", ""),
        "source_relative_path": payload.get("source_relative_path", ""),
        "source_path": payload.get("source_relative_path", ""),
        "doc_date": int(payload.get("doc_date", 0) or 0),
    }
    return Chunk(text=str(payload.get("text", "")), metadata=metadata), score


class QdrantCheckpoint:
    """
    基于 SQLite 的轻量断点续传记录表（专服务于 Qdrant 入库主链路）。
    记录每个已入库文档的 `(mtime_ns, size, fingerprint)`：
    - 当文档未修改且切分/模型配置指纹未变化时，再次运行 indexer 可秒级跳过；
    - 当文档内容变化或修改了 chunk_size / embedding_model 等参数时，自动判定需要重索引。
    """

    def __init__(self, path: Path | None = None, collection_name: str | None = None) -> None:
        self.path = path or DEFAULT_QDRANT_CHECKPOINT_PATH
        self.collection_name = collection_name or DEFAULT_QDRANT_COLLECTION
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS indexed_files (
                collection_name TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                size INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                fingerprint TEXT NOT NULL DEFAULT '',
                indexed_at TEXT NOT NULL,
                PRIMARY KEY (collection_name, relative_path)
            )
            """
        )
        # 兼容历史 checkpoint 数据库：若旧表缺少 fingerprint 列则在线平滑补列
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(indexed_files)").fetchall()}
        if "fingerprint" not in cols:
            self.conn.execute("ALTER TABLE indexed_files ADD COLUMN fingerprint TEXT NOT NULL DEFAULT ''")
        self.conn.commit()

    def is_indexed(
        self,
        relative_path: str,
        mtime_ns: int,
        size: int,
        fingerprint: str = "",
    ) -> bool:
        row = self.conn.execute(
            """
            SELECT mtime_ns, size, fingerprint FROM indexed_files
            WHERE collection_name = ? AND relative_path = ?
            """,
            (self.collection_name, relative_path),
        ).fetchone()
        if row is None:
            return False
        return (
            int(row[0]) == int(mtime_ns)
            and int(row[1]) == int(size)
            and str(row[2] or "") == fingerprint
        )

    def mark_batch(
        self,
        records: list[tuple[str, int, int, int]],
        fingerprint: str = "",
    ) -> None:
        if not records:
            return
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO indexed_files
            (collection_name, relative_path, mtime_ns, size, chunk_count, fingerprint, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (self.collection_name, rel, mtime, size, count, fingerprint, now)
                for rel, mtime, size, count in records
            ],
        )
        self.conn.commit()

    def clear_collection(self) -> None:
        self.conn.execute(
            "DELETE FROM indexed_files WHERE collection_name = ?",
            (self.collection_name,),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class QdrantStore:
    """
    Qdrant 混合向量数据库封装（支持本地磁盘嵌入式存储与远程 HTTP/gRPC 服务模式）。
    同时承载稠密语义向量（Cosine）与稀疏 BM25 向量（IDF），并支持按财务元数据高效过滤。
    """

    backend_name = "qdrant"

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        path: Path | str | None = None,
        collection_name: str | None = None,
        checkpoint_path: Path | None = None,
        prefer_grpc: bool | None = None,
        timeout: float | None = None,
        hnsw_m: int | None = None,
        hnsw_ef_construct: int | None = None,
        hnsw_ef_search: int | None = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError("QdrantStore requires qdrant-client>=1.12.0. Run: pip install qdrant-client") from exc

        # 优先使用显式入参 -> 其次环境变量/模块默认 -> 本地磁盘模式兜底
        self.url = (os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL) if url is None else url).strip()
        self.api_key = os.getenv("QDRANT_API_KEY", DEFAULT_QDRANT_API_KEY) if api_key is None else api_key
        self.path = DEFAULT_QDRANT_PATH if path is None else path
        self.collection_name = collection_name or DEFAULT_QDRANT_COLLECTION
        self.prefer_grpc = DEFAULT_QDRANT_PREFER_GRPC if prefer_grpc is None else bool(prefer_grpc)
        self.timeout = DEFAULT_QDRANT_TIMEOUT if timeout is None else float(timeout)
        self.hnsw_m = DEFAULT_QDRANT_HNSW_M if hnsw_m is None else int(hnsw_m)
        self.hnsw_ef_construct = (
            DEFAULT_QDRANT_HNSW_EF_CONSTRUCT if hnsw_ef_construct is None else int(hnsw_ef_construct)
        )
        self.hnsw_ef_search = DEFAULT_QDRANT_HNSW_EF_SEARCH if hnsw_ef_search is None else int(hnsw_ef_search)
        if checkpoint_path is not None:
            self.checkpoint_path = checkpoint_path
        elif path is not None and str(path) != ":memory:":
            self.checkpoint_path = Path(path) / "index_checkpoint.sqlite3"
        else:
            self.checkpoint_path = DEFAULT_QDRANT_CHECKPOINT_PATH

        if self.url:
            # 远程 Qdrant 服务模式：默认开启 gRPC（6334 端口）以获得更高批量写入与并发检索吞吐
            client_kwargs: dict[str, Any] = {
                "url": self.url,
                "api_key": self.api_key or None,
                "prefer_grpc": self.prefer_grpc,
                "timeout": self.timeout,
            }
            if self.prefer_grpc and any(h in self.url.lower() for h in ("127.0.0.1", "localhost")):
                # 防止本地系统代理（如 Clash/v2ray 设置的 HTTP_PROXY）劫持本机 127.0.0.1 gRPC 连接
                client_kwargs["grpc_options"] = {"grpc.enable_http_proxy": 0}
            self.client = QdrantClient(**client_kwargs)
            self.location = self.url
        else:
            # 本地嵌入式磁盘（或 :memory: 测试）模式：零部署开箱即用，但注意不支持多进程同时打开同一目录
            path_str = str(self.path)
            if path_str != ":memory:":
                Path(path_str).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=path_str)
            self.location = path_str

    def close(self) -> None:
        self.client.close()

    def load(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def has_collection(self) -> bool:
        return bool(self.client.collection_exists(self.collection_name))

    def _ensure_payload_indexes(self) -> None:
        """
        在远程 Qdrant 服务端为常用过滤元数据字段建立 Payload 索引：
        - KEYWORD 索引：company、gics_sector、doc_type、doc_id、doc_name、source_type；
        - INTEGER 索引：doc_period（支持精确与区间年份筛选）、chunk_index（支持邻近块拉取）。
        注：本地嵌入式 Qdrant 会直接过滤内存/磁盘载荷，不需要也不支持额外建索引，故仅远程模式执行。
        """
        if not self.url:
            return
        from qdrant_client import models as qmodels

        index_specs = [
            ("company", qmodels.PayloadSchemaType.KEYWORD),
            ("gics_sector", qmodels.PayloadSchemaType.KEYWORD),
            ("doc_type", qmodels.PayloadSchemaType.KEYWORD),
            ("doc_period", qmodels.PayloadSchemaType.INTEGER),
            ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
            ("doc_name", qmodels.PayloadSchemaType.KEYWORD),
            ("source_type", qmodels.PayloadSchemaType.KEYWORD),
            ("chunk_index", qmodels.PayloadSchemaType.INTEGER),
        ]
        for field_name, field_schema in index_specs:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    def ensure_collection(self, dense_dim: int, drop_existing: bool = False) -> None:
        """
        确保目标 Collection 已就绪；配置双向量通道：
        - `dense`: Cosine 距离（对应 L2 归一化后的 Qwen3-Embedding 稠密向量）；
        - `sparse`: Modifier.IDF（对应 Qdrant/bm25 词频稀疏向量，由 Qdrant 实时计算全库 BM25 IDF）。
        """
        from qdrant_client import models as qmodels

        if drop_existing and self.has_collection():
            self.client.delete_collection(self.collection_name)

        if not self.has_collection():
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: qmodels.VectorParams(
                        size=int(dense_dim),
                        distance=qmodels.Distance.COSINE,
                        hnsw_config=qmodels.HnswConfigDiff(
                            m=self.hnsw_m,
                            ef_construct=self.hnsw_ef_construct,
                        ),
                    ),
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: qmodels.SparseVectorParams(
                        modifier=qmodels.Modifier.IDF,
                    ),
                },
            )

        self._ensure_payload_indexes()

    def delete_document_chunks(self, doc_ids: str | Iterable[str]) -> None:
        """
        删除指定文档在 Collection 中的全部旧 chunk。
        为什么必须先删后写？
        - 当一份文档更新后切出的 chunk 数少于历史数量（例如从 100 块变为 80 块），
          仅靠 upsert 只能覆盖 0~79 号块，80~99 号旧块会永久残留在库里污染检索。
        """
        cleaned_ids = _normalize_str_values(doc_ids)
        if not cleaned_ids or not self.has_collection():
            return
        from qdrant_client import models as qmodels

        delete_filter = build_qdrant_filter(doc_ids=cleaned_ids)
        if delete_filter is not None:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.FilterSelector(filter=delete_filter),
            )

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        dense_embeddings: list[list[float]],
        sparse_embeddings: list[tuple[list[int], list[float]]],
        batch_size: int | None = None,
    ) -> int:
        """
        按批次将 Chunk 文本、稠密向量、稀疏 BM25 向量与全量元数据写入 Qdrant。
        注：payload["text"] 存储的是已拼接 `[Doc | Company | Period | Type | Section]` 前缀的完整文本，
        使后续 Reranker 与 LLM 生成阶段也能直接看到文档和章节归属。
        """
        from qdrant_client import models as qmodels

        if not chunks:
            return 0
        if not (len(chunks) == len(dense_embeddings) == len(sparse_embeddings)):
            raise ValueError("chunks, dense_embeddings, and sparse_embeddings must have equal length.")

        step = batch_size or DEFAULT_QDRANT_BATCH_SIZE
        total_upserted = 0
        for start in range(0, len(chunks), step):
            points: list[Any] = []
            for chunk, dense_vec, (sparse_idx, sparse_val) in zip(
                chunks[start:start + step],
                dense_embeddings[start:start + step],
                sparse_embeddings[start:start + step],
            ):
                meta = chunk.metadata
                chunk_id = truncate_utf8(str(meta["chunk_id"]), 128)
                doc_id = truncate_utf8(str(meta.get("doc_id") or meta.get("doc_name") or ""), 128)
                doc_name = truncate_utf8(str(meta.get("doc_name") or doc_id), 128)
                folder_path = truncate_utf8(str(meta.get("folder_path", "")), 512)
                doc_period = int(meta.get("doc_period", 0) or 0)
                doc_date = _extract_doc_date(meta, doc_period)

                points.append(
                    qmodels.PointStruct(
                        id=chunk_point_id(chunk_id),
                        vector={
                            DENSE_VECTOR_NAME: dense_vec,
                            SPARSE_VECTOR_NAME: qmodels.SparseVector(
                                indices=sparse_idx,
                                values=sparse_val,
                            ),
                        },
                        payload={
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "doc_name": doc_name,
                            # FinanceBench 核心业务过滤元数据
                            "company": truncate_utf8(str(meta.get("company", "")), 128),
                            "gics_sector": truncate_utf8(str(meta.get("gics_sector", "")), 128),
                            "doc_type": truncate_utf8(str(meta.get("doc_type", "")), 64),
                            "doc_period": doc_period,
                            # 章节结构与页码定位元数据
                            "title": truncate_utf8(str(meta.get("title", chunk.title)), 512),
                            "heading_path": truncate_utf8(str(meta.get("heading_path", "")), 1024),
                            "page": truncate_utf8(str(meta.get("page", "")), 32),
                            "page_start": int(meta.get("page_start", 0) or 0),
                            "page_end": int(meta.get("page_end", 0) or 0),
                            "chunk_type": truncate_utf8(str(meta.get("chunk_type", "text")), 32),
                            "token_count": int(meta.get("token_count", 0) or 0),
                            "body_token_count": int(meta.get("body_token_count", 0) or 0),
                            "chunk_index": int(meta.get("chunk_index", chunk.index)),
                            # 路径兼容字段
                            "source_type": truncate_utf8(str(meta.get("source_type", "")), 64),
                            "folder_path": folder_path,
                            "folder_prefixes": _folder_prefixes(folder_path),
                            "source_relative_path": truncate_utf8(str(meta.get("source_relative_path", "")), 1024),
                            "doc_date": doc_date,
                            # 含前缀的最终文本（供展示、重排与生成共用）
                            "text": truncate_utf8(chunk.text, 65000),
                        },
                    )
                )
            self.client.upsert(collection_name=self.collection_name, points=points)
            total_upserted += len(points)
        return total_upserted

    def _resolve_filter(
        self,
        query_filter: Any = None,
        *,
        company: str | Iterable[str] | None = None,
        gics_sector: str | Iterable[str] | None = None,
        doc_type: str | Iterable[str] | None = None,
        doc_period: int | Iterable[int] | None = None,
        doc_period_after: int | None = None,
        doc_period_before: int | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
    ) -> Any:
        if query_filter is not None:
            return query_filter
        return build_qdrant_filter(
            company=company,
            gics_sector=gics_sector,
            doc_type=doc_type,
            doc_period=doc_period,
            doc_period_after=doc_period_after,
            doc_period_before=doc_period_before,
            source_types=source_types,
            folder_prefix=folder_prefix,
            date_after=date_after,
            date_before=date_before,
        )

    def search_sparse(
        self,
        sparse_vector: tuple[list[int], list[float]],
        top_k: int,
        *,
        company: str | Iterable[str] | None = None,
        gics_sector: str | Iterable[str] | None = None,
        doc_type: str | Iterable[str] | None = None,
        doc_period: int | Iterable[int] | None = None,
        doc_period_after: int | None = None,
        doc_period_before: int | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
        query_filter: Any = None,
    ) -> list[tuple[Chunk, float]]:
        from qdrant_client import models as qmodels

        indices, values = sparse_vector
        if not indices:
            return []
        resolved_filter = self._resolve_filter(
            query_filter,
            company=company,
            gics_sector=gics_sector,
            doc_type=doc_type,
            doc_period=doc_period,
            doc_period_after=doc_period_after,
            doc_period_before=doc_period_before,
            source_types=source_types,
            folder_prefix=folder_prefix,
            date_after=date_after,
            date_before=date_before,
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=qmodels.SparseVector(indices=indices, values=values),
            using=SPARSE_VECTOR_NAME,
            query_filter=resolved_filter,
            limit=top_k,
            with_payload=True,
        )
        return [point_to_chunk(point) for point in response.points]

    def search_vector(
        self,
        query_vector: list[float],
        top_k: int,
        *,
        company: str | Iterable[str] | None = None,
        gics_sector: str | Iterable[str] | None = None,
        doc_type: str | Iterable[str] | None = None,
        doc_period: int | Iterable[int] | None = None,
        doc_period_after: int | None = None,
        doc_period_before: int | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
        query_filter: Any = None,
    ) -> list[tuple[Chunk, float]]:
        from qdrant_client import models as qmodels

        resolved_filter = self._resolve_filter(
            query_filter,
            company=company,
            gics_sector=gics_sector,
            doc_type=doc_type,
            doc_period=doc_period,
            doc_period_after=doc_period_after,
            doc_period_before=doc_period_before,
            source_types=source_types,
            folder_prefix=folder_prefix,
            date_after=date_after,
            date_before=date_before,
        )
        dense_search_params = (
            qmodels.SearchParams(hnsw_ef=max(self.hnsw_ef_search, top_k * 2)) if self.url else None
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=resolved_filter,
            search_params=dense_search_params,
            limit=top_k,
            with_payload=True,
        )
        return [point_to_chunk(point) for point in response.points]

    def hybrid_search(
        self,
        sparse_vector: tuple[list[int], list[float]],
        query_vector: list[float],
        sparse_top_k: int,
        vector_top_k: int,
        rrf_top_k: int,
        *,
        company: str | Iterable[str] | None = None,
        gics_sector: str | Iterable[str] | None = None,
        doc_type: str | Iterable[str] | None = None,
        doc_period: int | Iterable[int] | None = None,
        doc_period_after: int | None = None,
        doc_period_before: int | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
        query_filter: Any = None,
    ) -> list[tuple[Chunk, float]]:
        from qdrant_client import models as qmodels

        resolved_filter = self._resolve_filter(
            query_filter,
            company=company,
            gics_sector=gics_sector,
            doc_type=doc_type,
            doc_period=doc_period,
            doc_period_after=doc_period_after,
            doc_period_before=doc_period_before,
            source_types=source_types,
            folder_prefix=folder_prefix,
            date_after=date_after,
            date_before=date_before,
        )
        dense_search_params = (
            qmodels.SearchParams(hnsw_ef=max(self.hnsw_ef_search, vector_top_k * 2)) if self.url else None
        )
        prefetch = [
            qmodels.Prefetch(
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                filter=resolved_filter,
                params=dense_search_params,
                limit=vector_top_k,
            )
        ]
        if sparse_vector[0]:
            prefetch.append(
                qmodels.Prefetch(
                    query=qmodels.SparseVector(indices=sparse_vector[0], values=sparse_vector[1]),
                    using=SPARSE_VECTOR_NAME,
                    filter=resolved_filter,
                    limit=sparse_top_k,
                )
            )
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
            limit=rrf_top_k,
            with_payload=True,
        )
        return [point_to_chunk(point) for point in response.points]

    def get_document_chunks(
        self,
        doc_id: str,
        start_index: int | None = None,
        end_index: int | None = None,
    ) -> list[Chunk]:
        scroll_filter = build_qdrant_filter(
            doc_ids=[doc_id],
            chunk_index_after=start_index,
            chunk_index_before=end_index,
        )
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            chunks.extend(point_to_chunk(point)[0] for point in points)
            if next_offset is None:
                break
            offset = next_offset
        chunks.sort(key=lambda c: c.index)
        return chunks

    def stats(self) -> dict[str, Any]:
        if not self.has_collection():
            return {"collection": self.collection_name, "exists": False, "row_count": 0}
        info = self.client.get_collection(self.collection_name)
        return {
            "collection": self.collection_name,
            "exists": True,
            "row_count": int(info.points_count or 0),
        }
