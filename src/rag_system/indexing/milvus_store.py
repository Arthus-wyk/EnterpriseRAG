from __future__ import annotations

import datetime
import math
import os
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ..config import PROJECT_ROOT
from ..models import Chunk

DEFAULT_MILVUS_URI = "http://127.0.0.1:19530"
DEFAULT_MILVUS_TOKEN = ""
DEFAULT_MILVUS_COLLECTION = "enterprise_rag_chunks"
DEFAULT_MILVUS_BATCH_SIZE = 256
DEFAULT_MILVUS_ENABLE_MMAP = True
DEFAULT_MILVUS_CHECKPOINT_PATH = PROJECT_ROOT / ".milvus_data" / "index_checkpoint.sqlite3"

DATASET_DOC_ID_RE = re.compile(r"(dsid_[A-Za-z0-9]+)")
ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2})[-_/](\d{2})[-_/](\d{2})(?!\d)")
COMPACT_DATE_RE = re.compile(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)")
EMAIL_DATE_LINE_RE = re.compile(
    r"^Date:\s*(?:[A-Za-z]{3},\s*)?(?:(\d{1,2})\s+([A-Za-z]{3,9})\s+(20\d{2})|([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(20\d{2}))",
    re.I | re.M,
)
MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

OUTPUT_FIELDS = [
    "chunk_id",
    "doc_id",
    "source_type",
    "folder_path",
    "source_relative_path",
    "title",
    "doc_date",
    "chunk_index",
    "text",
]


def truncate_utf8(value: str, max_bytes: int) -> str:
    raw = (value or "").encode("utf-8")
    if len(raw) <= max_bytes:
        return value or ""
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def extract_dataset_doc_id(metadata: dict[str, Any]) -> str:
    for key in ("dataset_doc_id", "doc_id", "source_relative_path", "source_path"):
        candidate = str(metadata.get(key, "") or "")
        match = DATASET_DOC_ID_RE.search(candidate)
        if match:
            return match.group(1)
    return str(metadata.get("doc_id", "") or "")


def _valid_yyyymmdd(year: int, month: int, day: int) -> int:
    try:
        dt = datetime.date(year, month, day)
        if 2000 <= dt.year <= 2035:
            return dt.year * 10000 + dt.month * 100 + dt.day
    except ValueError:
        pass
    return 0


def extract_doc_date(metadata: dict[str, Any], text: str = "") -> int:
    """Extract YYYYMMDD integer from filename/path/title or email/meeting Date header."""
    for candidate in (
        str(metadata.get("source_relative_path", "") or ""),
        str(metadata.get("title", "") or ""),
        (text or "")[:600],
    ):
        if not candidate:
            continue
        match = ISO_DATE_RE.search(candidate)
        if match:
            ymd = _valid_yyyymmdd(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            if ymd:
                return ymd

        match = COMPACT_DATE_RE.search(candidate)
        if match:
            ymd = _valid_yyyymmdd(int(match.group(1)), int(match.group(2)), int(match.group(3)))
            if ymd:
                return ymd

        email_match = EMAIL_DATE_LINE_RE.search(candidate)
        if email_match:
            if email_match.group(1):
                day, mon_s, year = int(email_match.group(1)), email_match.group(2).lower(), int(email_match.group(3))
            else:
                mon_s, day, year = email_match.group(4).lower(), int(email_match.group(5)), int(email_match.group(6))
            month = MONTH_MAP.get(mon_s, 0)
            if month:
                ymd = _valid_yyyymmdd(year, month, day)
                if ymd:
                    return ymd
    return 0


def _escape_milvus_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_filter_expr(
    source_types: Iterable[str] | None = None,
    folder_prefix: str | None = None,
    date_after: int | None = None,
    date_before: int | None = None,
    doc_ids: Iterable[str] | None = None,
) -> str:
    clauses: list[str] = []

    if source_types:
        cleaned = sorted({s.strip() for s in source_types if s and s.strip()})
        if len(cleaned) == 1:
            clauses.append(f'source_type == "{_escape_milvus_str(cleaned[0])}"')
        elif cleaned:
            quoted = ", ".join(f'"{_escape_milvus_str(s)}"' for s in cleaned)
            clauses.append(f"source_type in [{quoted}]")

    if folder_prefix and folder_prefix.strip():
        prefix = _escape_milvus_str(folder_prefix.strip().strip("/"))
        clauses.append(f'folder_path like "{prefix}%"')

    if date_after is not None:
        clauses.append(f"doc_date >= {int(date_after)}")

    if date_before is not None:
        clauses.append(f"doc_date <= {int(date_before)}")

    if doc_ids:
        cleaned_ids = sorted({d.strip() for d in doc_ids if d and d.strip()})
        if len(cleaned_ids) == 1:
            clauses.append(f'doc_id == "{_escape_milvus_str(cleaned_ids[0])}"')
        elif cleaned_ids:
            quoted = ", ".join(f'"{_escape_milvus_str(d)}"' for d in cleaned_ids)
            clauses.append(f"doc_id in [{quoted}]")

    return " and ".join(clauses)


def hit_to_chunk(hit: dict[str, Any]) -> tuple[Chunk, float]:
    entity = hit.get("entity", hit)
    score = float(hit.get("distance", hit.get("score", 0.0)))
    metadata = {
        "chunk_id": entity.get("chunk_id", ""),
        "doc_id": entity.get("doc_id", ""),
        "dataset_doc_id": entity.get("doc_id", ""),
        "source_type": entity.get("source_type", ""),
        "folder_path": entity.get("folder_path", ""),
        "source_relative_path": entity.get("source_relative_path", ""),
        "source_path": entity.get("source_relative_path", ""),
        "title": entity.get("title", ""),
        "doc_date": int(entity.get("doc_date", 0) or 0),
        "chunk_index": int(entity.get("chunk_index", 0) or 0),
    }
    return Chunk(text=str(entity.get("text", "")), metadata=metadata), score


def compute_bm25_idf(doc_count: int, df: int) -> float:
    """Qdrant/Lucene BM25 IDF: log((N - df + 0.5) / (df + 0.5) + 1)."""
    if doc_count <= 0:
        return 1.0
    return max(0.0, math.log((doc_count - df + 0.5) / (df + 0.5) + 1.0))


def sparse_pair_to_dict(sparse_vector: tuple[list[int], list[float]]) -> dict[int, float]:
    indices, values = sparse_vector
    return {int(idx): float(val) for idx, val in zip(indices, values) if float(val) != 0.0}


class IndexCheckpoint:
    """SQLite-backed checkpoint and optional sparse IDF stats for resumable vector indexing."""

    def __init__(self, path: Path | None = None, collection_name: str | None = None) -> None:
        self.path = path or DEFAULT_MILVUS_CHECKPOINT_PATH
        self.collection_name = collection_name or DEFAULT_MILVUS_COLLECTION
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
                indexed_at TEXT NOT NULL,
                PRIMARY KEY (collection_name, relative_path)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sparse_corpus_stats (
                collection_name TEXT PRIMARY KEY,
                doc_count INTEGER NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sparse_token_df (
                collection_name TEXT NOT NULL,
                token_id INTEGER NOT NULL,
                df INTEGER NOT NULL,
                PRIMARY KEY (collection_name, token_id)
            )
            """
        )
        self.conn.commit()

    def is_indexed(self, relative_path: str, mtime_ns: int, size: int) -> bool:
        row = self.conn.execute(
            """
            SELECT mtime_ns, size FROM indexed_files
            WHERE collection_name = ? AND relative_path = ?
            """,
            (self.collection_name, relative_path),
        ).fetchone()
        return row is not None and int(row[0]) == int(mtime_ns) and int(row[1]) == int(size)

    def mark_batch(self, records: list[tuple[str, int, int, int]]) -> None:
        if not records:
            return
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO indexed_files
            (collection_name, relative_path, mtime_ns, size, chunk_count, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(self.collection_name, rel, mtime, size, count, now) for rel, mtime, size, count in records],
        )
        self.conn.commit()

    def record_sparse_docs(self, sparse_embeddings: list[tuple[list[int], list[float]]]) -> None:
        if not sparse_embeddings:
            return
        df_counter: Counter[int] = Counter()
        for indices, _values in sparse_embeddings:
            df_counter.update(set(int(i) for i in indices))
        self.conn.execute(
            """
            INSERT INTO sparse_corpus_stats (collection_name, doc_count)
            VALUES (?, ?)
            ON CONFLICT(collection_name) DO UPDATE SET doc_count = doc_count + excluded.doc_count
            """,
            (self.collection_name, len(sparse_embeddings)),
        )
        if df_counter:
            self.conn.executemany(
                """
                INSERT INTO sparse_token_df (collection_name, token_id, df)
                VALUES (?, ?, ?)
                ON CONFLICT(collection_name, token_id) DO UPDATE SET df = df + excluded.df
                """,
                [(self.collection_name, token_id, count) for token_id, count in df_counter.items()],
            )
        self.conn.commit()

    def weight_sparse_query(
        self,
        sparse_vector: tuple[list[int], list[float]],
    ) -> tuple[list[int], list[float]]:
        indices, values = sparse_vector
        if not indices:
            return ([], [])
        row = self.conn.execute(
            "SELECT doc_count FROM sparse_corpus_stats WHERE collection_name = ?",
            (self.collection_name,),
        ).fetchone()
        if row is None or int(row[0]) <= 0:
            return (list(indices), list(values))
        doc_count = int(row[0])
        unique_ids = list({int(i) for i in indices})
        placeholders = ",".join("?" for _ in unique_ids)
        df_rows = self.conn.execute(
            f"SELECT token_id, df FROM sparse_token_df WHERE collection_name = ? AND token_id IN ({placeholders})",
            [self.collection_name, *unique_ids],
        ).fetchall()
        df_map = {int(tid): int(df) for tid, df in df_rows}
        weighted = [
            float(val) * compute_bm25_idf(doc_count, df_map.get(int(tid), 0))
            for tid, val in zip(indices, values)
        ]
        return ([int(i) for i in indices], weighted)

    def clear_collection(self) -> None:
        self.conn.execute(
            "DELETE FROM indexed_files WHERE collection_name = ?",
            (self.collection_name,),
        )
        self.conn.execute(
            "DELETE FROM sparse_corpus_stats WHERE collection_name = ?",
            (self.collection_name,),
        )
        self.conn.execute(
            "DELETE FROM sparse_token_df WHERE collection_name = ?",
            (self.collection_name,),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class MilvusStore:
    """Milvus 2.5+ hybrid dense (COSINE) + sparse (IP, client-side BM25) vector store."""

    backend_name = "milvus"

    def __init__(
        self,
        uri: str | None = None,
        token: str | None = None,
        collection_name: str | None = None,
        enable_mmap: bool | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise RuntimeError("MilvusStore requires pymilvus>=2.5.0.") from exc

        self.uri = uri or os.getenv("MILVUS_URI", DEFAULT_MILVUS_URI)
        self.location = self.uri
        self.token = os.getenv("MILVUS_TOKEN", DEFAULT_MILVUS_TOKEN) if token is None else token
        self.collection_name = collection_name or DEFAULT_MILVUS_COLLECTION
        self.enable_mmap = DEFAULT_MILVUS_ENABLE_MMAP if enable_mmap is None else enable_mmap
        self.checkpoint_path = checkpoint_path or DEFAULT_MILVUS_CHECKPOINT_PATH
        self.client = MilvusClient(uri=self.uri, token=self.token)

    def close(self) -> None:
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            close_fn()

    def has_collection(self) -> bool:
        return bool(self.client.has_collection(self.collection_name))

    def load(self) -> None:
        self.client.load_collection(self.collection_name)

    def ensure_collection(self, dense_dim: int, drop_existing: bool = False) -> None:
        from pymilvus import DataType

        if drop_existing and self.has_collection():
            self.client.drop_collection(self.collection_name)

        if self.has_collection():
            self.client.load_collection(self.collection_name)
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=128)
        schema.add_field("source_type", DataType.VARCHAR, max_length=32)
        schema.add_field("folder_path", DataType.VARCHAR, max_length=512)
        schema.add_field("source_relative_path", DataType.VARCHAR, max_length=1024)
        schema.add_field("title", DataType.VARCHAR, max_length=512)
        schema.add_field("doc_date", DataType.INT64)
        schema.add_field("chunk_index", DataType.INT32)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=int(dense_dim))
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
        )
        for scalar_field in ("source_type", "doc_id", "doc_date"):
            index_params.add_index(field_name=scalar_field, index_type="INVERTED")

        properties = {"mmap.enabled": True} if self.enable_mmap else None
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            properties=properties,
        )
        self.client.load_collection(self.collection_name)

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        dense_embeddings: list[list[float]],
        sparse_embeddings: list[tuple[list[int], list[float]]],
        batch_size: int | None = None,
    ) -> int:
        if not chunks:
            return 0
        if not (len(chunks) == len(dense_embeddings) == len(sparse_embeddings)):
            raise ValueError("chunks, dense_embeddings, and sparse_embeddings must have equal length.")

        step = batch_size or DEFAULT_MILVUS_BATCH_SIZE
        total_upserted = 0
        for start in range(0, len(chunks), step):
            rows = []
            for chunk, vector, sparse_pair in zip(
                chunks[start:start + step],
                dense_embeddings[start:start + step],
                sparse_embeddings[start:start + step],
            ):
                meta = chunk.metadata
                sparse_dict = sparse_pair_to_dict(sparse_pair) or {0: 0.0}
                rows.append(
                    {
                        "chunk_id": truncate_utf8(str(meta["chunk_id"]), 128),
                        "doc_id": truncate_utf8(extract_dataset_doc_id(meta), 128),
                        "source_type": truncate_utf8(str(meta.get("source_type", "")), 32),
                        "folder_path": truncate_utf8(str(meta.get("folder_path", "")), 512),
                        "source_relative_path": truncate_utf8(str(meta.get("source_relative_path", "")), 1024),
                        "title": truncate_utf8(str(meta.get("title", chunk.title)), 512),
                        "doc_date": extract_doc_date(meta, chunk.text),
                        "chunk_index": int(meta.get("chunk_index", chunk.index)),
                        "text": truncate_utf8(chunk.text, 65000),
                        "dense_vector": vector,
                        "sparse_vector": sparse_dict,
                    }
                )
            self.client.upsert(collection_name=self.collection_name, data=rows)
            total_upserted += len(rows)
        return total_upserted

    def flush(self) -> None:
        self.client.flush(self.collection_name)

    def _resolve_filter_expr(
        self,
        filter_expr: str | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
    ) -> str:
        if filter_expr is not None:
            return filter_expr
        return build_filter_expr(
            source_types=source_types,
            folder_prefix=folder_prefix,
            date_after=date_after,
            date_before=date_before,
        )

    def _apply_local_idf(
        self,
        sparse_vector: tuple[list[int], list[float]],
    ) -> tuple[list[int], list[float]]:
        if not self.checkpoint_path.exists():
            return sparse_vector
        ckpt = IndexCheckpoint(path=self.checkpoint_path, collection_name=self.collection_name)
        try:
            return ckpt.weight_sparse_query(sparse_vector)
        finally:
            ckpt.close()

    def search_sparse(
        self,
        sparse_vector: tuple[list[int], list[float]],
        top_k: int,
        *,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
        filter_expr: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        weighted = self._apply_local_idf(sparse_vector)
        sparse_dict = sparse_pair_to_dict(weighted)
        if not sparse_dict:
            return []
        expr = self._resolve_filter_expr(filter_expr, source_types, folder_prefix, date_after, date_before)
        results = self.client.search(
            collection_name=self.collection_name,
            data=[sparse_dict],
            anns_field="sparse_vector",
            filter=expr,
            limit=top_k,
            output_fields=OUTPUT_FIELDS,
            search_params={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
        )
        return [hit_to_chunk(hit) for hit in (results[0] if results else [])]

    def search_vector(
        self,
        query_vector: list[float],
        top_k: int,
        *,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
        filter_expr: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        expr = self._resolve_filter_expr(filter_expr, source_types, folder_prefix, date_after, date_before)
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            anns_field="dense_vector",
            filter=expr,
            limit=top_k,
            output_fields=OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {"ef": max(100, top_k * 2)}},
        )
        return [hit_to_chunk(hit) for hit in (results[0] if results else [])]

    def hybrid_search(
        self,
        sparse_vector: tuple[list[int], list[float]],
        query_vector: list[float],
        sparse_top_k: int,
        vector_top_k: int,
        rrf_top_k: int,
        *,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
        filter_expr: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        from pymilvus import AnnSearchRequest, RRFRanker

        expr = self._resolve_filter_expr(filter_expr, source_types, folder_prefix, date_after, date_before)
        dense_req = AnnSearchRequest(
            data=[query_vector],
            anns_field="dense_vector",
            param={"metric_type": "COSINE", "params": {"ef": max(100, vector_top_k * 2)}},
            limit=vector_top_k,
            expr=expr or None,
        )
        reqs = [dense_req]
        sparse_dict = sparse_pair_to_dict(self._apply_local_idf(sparse_vector))
        if sparse_dict:
            reqs.append(
                AnnSearchRequest(
                    data=[sparse_dict],
                    anns_field="sparse_vector",
                    param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
                    limit=sparse_top_k,
                    expr=expr or None,
                )
            )
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=reqs,
            ranker=RRFRanker(k=60),
            limit=rrf_top_k,
            output_fields=OUTPUT_FIELDS,
        )
        return [hit_to_chunk(hit) for hit in (results[0] if results else [])]

    def get_document_chunks(
        self,
        doc_id: str,
        start_index: int | None = None,
        end_index: int | None = None,
    ) -> list[Chunk]:
        clauses = [f'doc_id == "{_escape_milvus_str(doc_id)}"']
        if start_index is not None:
            clauses.append(f"chunk_index >= {int(start_index)}")
        if end_index is not None:
            clauses.append(f"chunk_index <= {int(end_index)}")
        rows = self.client.query(
            collection_name=self.collection_name,
            filter=" and ".join(clauses),
            output_fields=OUTPUT_FIELDS,
        )
        chunks = [hit_to_chunk({"entity": row, "distance": 0.0})[0] for row in rows]
        chunks.sort(key=lambda c: c.index)
        return chunks

    def stats(self) -> dict[str, Any]:
        if not self.has_collection():
            return {"collection": self.collection_name, "exists": False, "row_count": 0}
        info = self.client.get_collection_stats(self.collection_name)
        return {
            "collection": self.collection_name,
            "exists": True,
            "row_count": int(info.get("row_count", 0)),
        }
