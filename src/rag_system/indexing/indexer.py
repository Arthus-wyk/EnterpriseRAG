"""
文档入库主链路（Qdrant 混合向量索引构建器）。

完整串联从 Load 到 Qdrant 向量库的 6 个步骤：
  Step 0 - Load：扫描 `pdf_markdown_dir` 下的 Markdown 文档，并加载 `financebench_document_information.jsonl` 元数据；
           未在 JSONL 中匹配到 `doc_name` 的文档直接跳过，避免脏数据或无归属文档入库。
  Step 1 - 二次清洗与原子块识别：提取分页注释、清洗表格 `<br>` 与标题噪声，识别代码块/公式块/表格/图文 VLM 原子块。
  Step 2 - 一级标题切分 + TOC 剔除 + 动态合并：按 `#`~`######` 切分、剔除目录、按层级动态合并短节（>= min_chunk_size 且 <= chunk_size，绝不越级）。
  Step 3 - 官方 Tokenizer 二级递归切分：扣除前缀预算后，按段落/换行/句界递归切分并保留 `chunk_overlap`；超大表按行切分并复写表头。
  Step 4 - 注入标题路径与挂载元数据：在每个 chunk 开头拼接 `[Doc | Company | Period | Type | Section]`，同时写入 Qdrant `text` 与独立过滤字段。
  Step 5 - 过滤无效短块、校验 `max_seq_length` 并批量生成双路向量：
           按纯正文剔除 < 20 Tokens 的无效块，校验总 Token 不超过 `max_seq_length`，
           以 Batch 方式同步生成稠密语义向量（Dense）与稀疏 BM25 向量（Sparse）。
  Step 6 - 写入 Qdrant 向量库并维护断点续传：
           自动创建双向量 Collection（Cosine + Modifier.IDF）及元数据过滤索引，重索引前先删旧块再 Upsert，更新 SQLite Checkpoint。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ..chunking.markdown_chunker import (
    ChunkingStats,
    TokenCounter,
    TokenizerLike,
    chunk_markdown_document,
    load_financebench_metadata,
    lookup_document_metadata,
)
from ..config import CONFIG, normalize_model_provider
from ..embedding.client import (
    create_embedding_client,
    create_sparse_embedding_client,
    load_embedding_tokenizer,
)
from ..ingestion.loader import MARKDOWN_SUFFIXES, iter_document_file_paths, read_document_text
from ..models import Chunk, extract_source_relative_path
from ..retrieval.utils import split_filter_values
from .qdrant_store import QdrantCheckpoint, QdrantStore


def format_embedding_text(chunk: Chunk) -> str:
    """
    返回送入稠密向量模型的文本。
    重构后 Step 4 已将 `[Doc | Company | Period | Type | Section]` 直接拼接进 `chunk.text`，
    这里不再重复叠加旧的 `Title/Folder` 前缀，避免双重前缀占用 Token 预算。
    """
    return chunk.text


def build_bm25_text(chunk: Chunk) -> str:
    """
    返回送入稀疏 BM25 模型（Qdrant/bm25）的文本。
    `chunk.text` 开头已包含文档名、公司名、报告年份、报告类型和完整标题路径，
    可直接命中类似 `"3M 2022 10k net sales"` 的精确关键词查询。
    """
    return chunk.text


def _compute_pipeline_fingerprint(
    *,
    embedding_model: str,
    sparse_model: str,
    chunk_size: int,
    min_chunk_size: int,
    chunk_overlap: int,
    min_chunk_tokens: int,
    max_seq_length: int,
) -> str:
    """
    计算当前切分与向量化配置指纹，写入 SQLite Checkpoint。
    目的：一旦修改了模型、chunk_size 或切分逻辑，即使原 `.md` 文件时间戳没变，也能自动识别并重索引。
    """
    payload = json.dumps(
        {
            "version": "markdown_qdrant_v2",
            "embedding_model": embedding_model,
            "sparse_model": sparse_model,
            "chunk_size": chunk_size,
            "min_chunk_size": min_chunk_size,
            "chunk_overlap": chunk_overlap,
            "min_chunk_tokens": min_chunk_tokens,
            "max_seq_length": max_seq_length,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _resolve_token_counter(
    embedder: Any,
    embedding_model: str,
    tokenizer: TokenizerLike | None = None,
) -> TokenCounter:
    """
    获取目标 Embedding 模型的官方 Tokenizer：
    1. 若调用方显式传入 tokenizer（如单元测试或自定义模型），直接使用；
    2. 若当前本地 PyTorch Embedder 已经加载了官方 `embedder.tokenizer`，直接复用，避免重复加载占内存；
    3. 若使用远程 API（openai/ollama），则通过 `load_embedding_tokenizer` 离线优先加载官方 HF Tokenizer。
    """
    if tokenizer is not None:
        return TokenCounter(tokenizer)
    existing = getattr(embedder, "tokenizer", None)
    if existing is not None:
        return TokenCounter(existing)
    return TokenCounter(load_embedding_tokenizer(embedding_model))


def _summarize_percentiles(values: list[int]) -> str:
    if not values:
        return "n/a"
    ordered = sorted(values)
    n = len(ordered)
    p50 = ordered[int((n - 1) * 0.50)]
    p95 = ordered[int((n - 1) * 0.95)]
    return f"min={ordered[0]}, p50={p50}, p95={p95}, max={ordered[-1]}"


def build_qdrant_index(
    *,
    markdown_dir: Path | str | None = None,
    metadata_file: Path | str | None = None,
    source_types: set[str] | None = None,
    limit_docs: int | None = None,
    drop_existing: bool = False,
    resume: bool = True,
    batch_docs: int = 16,
    collection_name: str | None = None,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
    sparse_model: str | None = None,
    embedding_batch_size: int | None = None,
    chunk_size: int | None = None,
    min_chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_tokens: int | None = None,
    max_seq_length: int | None = None,
    tokenizer: TokenizerLike | None = None,
    store: QdrantStore | None = None,
) -> dict[str, Any]:
    """
    Qdrant 主链路流式入库函数：读取 `pdf_markdown_dir` 文档，经 6 步流水线批量写入 Qdrant。

    为什么采用“按文档分批流式（batch_docs）+ 向量 Batch 编码”而非全量一次加载？
    - 单份 SEC 10-K 财报可达 60~100 万字符、切出数百个 chunk；
    - 流式分批处理可以保持内存平稳，并且每落盘一批就持久化 Checkpoint，中断后可无缝断点续传。
    """
    if limit_docs is not None and limit_docs <= 0:
        raise ValueError("--limit-docs must be positive.")
    if batch_docs <= 0:
        raise ValueError("--batch-docs must be positive.")

    # 解析目录、元数据文件与 Token 级切分参数（默认 800 / 120 / 100 / 20 / 1024）
    target_md_dir = Path(markdown_dir) if markdown_dir is not None else CONFIG.pdf_markdown_dir
    target_meta_file = Path(metadata_file) if metadata_file is not None else CONFIG.doc_metadata_file
    eff_chunk_size = chunk_size if chunk_size is not None else CONFIG.chunk_size
    eff_min_chunk_size = min_chunk_size if min_chunk_size is not None else CONFIG.min_chunk_size
    eff_chunk_overlap = chunk_overlap if chunk_overlap is not None else CONFIG.chunk_overlap
    eff_min_chunk_tokens = min_chunk_tokens if min_chunk_tokens is not None else CONFIG.min_chunk_tokens
    eff_max_seq_length = max_seq_length if max_seq_length is not None else CONFIG.embedding_max_length

    # ------------------------------------------------------------------
    # Step 0：加载 FinanceBench 文档元数据映射表，并初始化双路向量模型与 Qdrant
    # ------------------------------------------------------------------
    print(f"[qdrant-index] Step 0: loading metadata from {target_meta_file}", flush=True)
    metadata_map = load_financebench_metadata(target_meta_file)
    print(f"[qdrant-index] loaded {len(metadata_map)} FinanceBench metadata records", flush=True)

    provider = normalize_model_provider(embedding_provider or CONFIG.embedding_provider)
    resolved_embed_model = embedding_model or CONFIG.embedding_model
    resolved_sparse_model = sparse_model or CONFIG.embedding_sparse_model

    # 初始化稠密向量模型（默认 local_torch + Qwen3-Embedding-0.6B，max_length 默认 4096）
    embedder = create_embedding_client(
        provider=provider,
        model=resolved_embed_model,
        batch_size=embedding_batch_size or CONFIG.embedding_batch_size,
    )
    # 初始化稀疏 BM25 模型（默认 fastembed Qdrant/bm25，与 Qdrant Modifier.IDF 配合完成 BM25 检索）
    sparse_embedder = create_sparse_embedding_client(model=resolved_sparse_model)

    # 校验并对齐最终 Token 上限：取配置上限（默认 1024）与编码器硬上限（默认 4096）的较小值
    embedder_max_len = getattr(embedder, "max_length", None)
    if isinstance(embedder_max_len, int) and embedder_max_len > 0:
        eff_max_seq_length = min(eff_max_seq_length, embedder_max_len)

    # 加载与目标 Embedding 模型严格一致的官方 Tokenizer（用于 Step 2/3/5 全部 Token 统计）
    token_counter = _resolve_token_counter(
        embedder,
        getattr(embedder, "model", resolved_embed_model),
        tokenizer=tokenizer,
    )

    # 计算配置指纹：模型或切分超参变化时自动失效旧断点
    fingerprint = _compute_pipeline_fingerprint(
        embedding_model=str(getattr(embedder, "model", resolved_embed_model)),
        sparse_model=str(getattr(sparse_embedder, "model", resolved_sparse_model)),
        chunk_size=eff_chunk_size,
        min_chunk_size=eff_min_chunk_size,
        chunk_overlap=eff_chunk_overlap,
        min_chunk_tokens=eff_min_chunk_tokens,
        max_seq_length=eff_max_seq_length,
    )

    # 初始化 Qdrant 存储与 SQLite 断点记录器
    owns_store = store is None
    qdrant = store or QdrantStore(collection_name=collection_name or CONFIG.qdrant_collection)
    checkpoint = QdrantCheckpoint(path=qdrant.checkpoint_path, collection_name=qdrant.collection_name)

    if drop_existing:
        checkpoint.clear_collection()

    dense_dim = getattr(embedder, "embedding_dim", None)
    if dense_dim is not None:
        qdrant.ensure_collection(dense_dim=dense_dim, drop_existing=drop_existing)
        collection_ready = True
    else:
        collection_ready = False

    started = time.perf_counter()
    scanned_docs = 0
    skipped_docs = 0
    skipped_unmatched_docs = 0
    unmatched_doc_names: list[str] = []
    failed_docs = 0
    indexed_docs = 0
    indexed_chunks = 0
    all_token_counts: list[int] = []
    agg_stats = ChunkingStats()

    # 当前批次暂存结构：等攒够 batch_docs 份文档后统一批量向量化并写入 Qdrant
    pending_chunks: list[Chunk] = []
    pending_doc_ids: list[str] = []
    pending_records: list[tuple[str, int, int, int]] = []

    def flush_batch() -> None:
        """
        Step 5（批量向量化）+ Step 6（Qdrant 落库与断点提交）：
        1. 对本批全部 chunk 同步计算稠密向量与稀疏 BM25 向量；
        2. 若为增量重索引，先按 `doc_id` 删除该批文档的历史旧 chunk，防止残留脏尾块；
        3. 批量 Upsert 到 Qdrant，并提交 SQLite Checkpoint。
        """
        nonlocal collection_ready, indexed_docs, indexed_chunks
        if not pending_records:
            return

        if not drop_existing and pending_doc_ids and collection_ready:
            # Step 6b：增量重索引时先清理本批文档的历史旧块（即使新版本切出 0 块也一并清理，避免残留幽灵 chunk）
            qdrant.delete_document_chunks(pending_doc_ids)

        if pending_chunks:
            dense_texts = [format_embedding_text(chunk) for chunk in pending_chunks]
            sparse_texts = [build_bm25_text(chunk) for chunk in pending_chunks]

            # Step 5b：Batch 方式批量生成稠密向量 + 稀疏 BM25 向量
            print(
                f"[qdrant-index] embedding batch: {len(pending_records)} docs, {len(pending_chunks)} chunks",
                flush=True,
            )
            dense_vectors = embedder.embed_texts(
                dense_texts,
                progress_label="dense",
                total=len(dense_texts),
            )
            sparse_started = time.perf_counter()
            sparse_vectors = sparse_embedder.embed_texts(sparse_texts)
            sparse_elapsed = max(time.perf_counter() - sparse_started, 1e-6)
            print(
                f"[sparse] embedded {len(sparse_texts)}/{len(sparse_texts)} texts "
                f"({len(sparse_texts) / sparse_elapsed:.1f} texts/s)",
                flush=True,
            )

            # Step 6a：若此前未知维度（如远程 API），用首批返回向量维度初始化 Collection
            if not collection_ready:
                qdrant.ensure_collection(dense_dim=len(dense_vectors[0]), drop_existing=drop_existing)
                collection_ready = True
                if not drop_existing and pending_doc_ids:
                    qdrant.delete_document_chunks(pending_doc_ids)

            # Step 6c：将文本、双路向量与全量元数据批量写入 Qdrant
            qdrant.upsert_chunks(pending_chunks, dense_vectors, sparse_vectors)

        # Step 6d：持久化本批文档的断点状态（含配置指纹）
        checkpoint.mark_batch(pending_records, fingerprint=fingerprint)
        indexed_docs += len(pending_records)
        indexed_chunks += len(pending_chunks)
        elapsed = max(time.perf_counter() - started, 1e-6)
        print(
            f"[qdrant-index] docs={indexed_docs} (skipped_ckpt={skipped_docs}, "
            f"skipped_unmatched={skipped_unmatched_docs}), "
            f"chunks={indexed_chunks}, rate={indexed_chunks / elapsed:.1f} chunks/s",
            flush=True,
        )
        pending_chunks.clear()
        pending_doc_ids.clear()
        pending_records.clear()

    print(
        f"[qdrant-index] scanning {target_md_dir} -> collection={qdrant.collection_name} "
        f"(chunk_size={eff_chunk_size}, min_chunk_size={eff_min_chunk_size}, "
        f"overlap={eff_chunk_overlap}, min_tokens={eff_min_chunk_tokens}, "
        f"max_seq_length={eff_max_seq_length})",
        flush=True,
    )

    try:
        for path in iter_document_file_paths(
            target_md_dir,
            suffixes=MARKDOWN_SUFFIXES,
            source_types=source_types,
        ):
            if limit_docs is not None and scanned_docs >= limit_docs:
                break
            scanned_docs += 1

            # Step 4 前置匹配：按文件名 stem（doc_name）查找 FinanceBench 元数据；未命中直接跳过
            doc_name = path.stem
            doc_meta = lookup_document_metadata(doc_name, metadata_map)
            if doc_meta is None:
                skipped_unmatched_docs += 1
                unmatched_doc_names.append(doc_name)
                print(
                    f"[qdrant-index][skip] doc_name={doc_name!r} not found in {target_meta_file.name}, skipped.",
                    flush=True,
                )
                continue

            # Checkpoint 增量跳过检查：同时核验 mtime_ns、文件大小和当前流水线配置指纹
            stat = path.stat()
            rel = extract_source_relative_path(str(path))
            if (
                resume
                and not drop_existing
                and checkpoint.is_indexed(rel, stat.st_mtime_ns, stat.st_size, fingerprint=fingerprint)
            ):
                skipped_docs += 1
                continue

            # 读取 Markdown 原文，并执行 Step 1 ~ Step 5a（清洗 -> 原子块 -> 标题/TOC/合并 -> Tokenizer 切分 -> 前缀与过滤校验）
            doc_started = time.perf_counter()
            try:
                raw_text = read_document_text(path)
                if not raw_text:
                    pending_records.append((rel, stat.st_mtime_ns, stat.st_size, 0))
                    continue

                doc_chunks, doc_stats = chunk_markdown_document(
                    raw_text,
                    source_path=str(path),
                    doc_meta=doc_meta,
                    token_counter=token_counter,
                    chunk_size=eff_chunk_size,
                    min_chunk_size=eff_min_chunk_size,
                    chunk_overlap=eff_chunk_overlap,
                    min_chunk_tokens=eff_min_chunk_tokens,
                    max_seq_length=eff_max_seq_length,
                )
            except Exception as exc:
                # 单份异常文档记录告警并跳过，不中断整批入库任务
                failed_docs += 1
                print(f"[qdrant-index][warn] failed processing {path.name}: {exc}", flush=True)
                continue

            agg_stats.merge(doc_stats)
            all_token_counts.extend(int(c.metadata.get("token_count", 0)) for c in doc_chunks)
            pending_chunks.extend(doc_chunks)
            pending_doc_ids.append(doc_meta.doc_name)
            pending_records.append((rel, stat.st_mtime_ns, stat.st_size, len(doc_chunks)))
            print(
                f"[chunk] doc #{scanned_docs}: {path.name} -> {len(doc_chunks)} chunks "
                f"({time.perf_counter() - doc_started:.2f}s, buffered={len(pending_records)}/{batch_docs} docs, "
                f"{len(pending_chunks)} chunks)",
                flush=True,
            )

            if len(pending_records) >= batch_docs:
                flush_batch()

        # 刷出最后一批不足 batch_docs 的剩余文档
        flush_batch()
        if collection_ready:
            qdrant.flush()
        stats = qdrant.stats()
    finally:
        checkpoint.close()
        if owns_store:
            qdrant.close()

    print(
        f"[qdrant-index] done: collection={qdrant.collection_name}, "
        f"scanned={scanned_docs}, indexed_docs={indexed_docs}, "
        f"skipped_ckpt={skipped_docs}, skipped_unmatched={skipped_unmatched_docs}, "
        f"failed={failed_docs}, indexed_chunks={indexed_chunks}, "
        f"toc_removed={agg_stats.toc_removed}, giant_tables_split={agg_stats.giant_tables_split}, "
        f"filtered_short={agg_stats.filtered_short_chunks}, truncated={agg_stats.truncated_chunks}, "
        f"tokens=({_summarize_percentiles(all_token_counts)}), total_rows={stats['row_count']}",
        flush=True,
    )
    return {
        "scanned_docs": scanned_docs,
        "skipped_docs": skipped_docs,
        "skipped_unmatched_docs": skipped_unmatched_docs,
        "unmatched_doc_names": unmatched_doc_names,
        "failed_docs": failed_docs,
        "indexed_docs": indexed_docs,
        "indexed_chunks": indexed_chunks,
        "toc_removed": agg_stats.toc_removed,
        "giant_tables_split": agg_stats.giant_tables_split,
        "filtered_short_chunks": agg_stats.filtered_short_chunks,
        "truncated_chunks": agg_stats.truncated_chunks,
        "total_rows": stats["row_count"],
    }


# 保留统一别名，方便外部脚本直接调用默认 Qdrant 入库入口
build_index = build_qdrant_index


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build hybrid dense + sparse (BM25) Qdrant index from pdf_markdown_dir."
    )
    parser.add_argument(
        "--markdown-dir",
        type=Path,
        default=None,
        help=f"Directory containing Markdown documents. Default: {CONFIG.pdf_markdown_dir}.",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help=f"FinanceBench document metadata JSONL file. Default: {CONFIG.doc_metadata_file}.",
    )
    parser.add_argument(
        "--source-types",
        nargs="*",
        help="Optional subdirectory filter (accepts spaces or commas).",
    )
    parser.add_argument(
        "--collection",
        help=f"Qdrant collection name override. Default: {CONFIG.qdrant_collection}.",
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        help="Maximum number of Markdown documents to scan.",
    )
    parser.add_argument(
        "--batch-docs",
        type=int,
        default=16,
        help="Number of documents buffered per embedding + Qdrant upsert batch (default: 16).",
    )
    parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop and recreate the target Qdrant collection and clear its checkpoint.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore SQLite checkpoint and re-index scanned documents.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=f"Target max tokens per chunk (default: {CONFIG.chunk_size}).",
    )
    parser.add_argument(
        "--min-chunk-size",
        type=int,
        default=None,
        help=f"Dynamic section merge target minimum tokens (default: {CONFIG.min_chunk_size}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help=f"Token overlap between consecutive text sub-chunks (default: {CONFIG.chunk_overlap}).",
    )
    parser.add_argument(
        "--min-chunk-tokens",
        type=int,
        default=None,
        help=f"Minimum pure-body tokens to keep a chunk (default: {CONFIG.min_chunk_tokens}).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help=f"Hard token upper bound verified before embedding (default: {CONFIG.embedding_max_length}).",
    )
    parser.add_argument(
        "--embedding-provider",
        help=f"Dense embedding provider override. Default: {CONFIG.embedding_provider}.",
    )
    parser.add_argument(
        "--embedding-model",
        help=f"Dense embedding model override. Default: {CONFIG.embedding_model}.",
    )
    parser.add_argument(
        "--sparse-model",
        help=f"Sparse BM25 model override. Default: {CONFIG.embedding_sparse_model}.",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=None,
        help=f"Dense embedding batch size override. Default: {CONFIG.embedding_batch_size}.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    source_types = split_filter_values(args.source_types)
    build_qdrant_index(
        markdown_dir=args.markdown_dir,
        metadata_file=args.metadata_file,
        source_types=source_types,
        limit_docs=args.limit_docs,
        drop_existing=args.drop_existing,
        resume=not args.no_resume,
        batch_docs=args.batch_docs,
        collection_name=args.collection,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        sparse_model=args.sparse_model,
        embedding_batch_size=args.embedding_batch_size,
        chunk_size=args.chunk_size,
        min_chunk_size=args.min_chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_chunk_tokens=args.min_chunk_tokens,
        max_seq_length=args.max_seq_length,
    )


if __name__ == "__main__":
    main()
