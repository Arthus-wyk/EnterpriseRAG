from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..chunking.splitter import split_documents
from ..config import CONFIG, PROJECT_ROOT, normalize_model_provider
from ..embedding.client import create_embedding_client, create_sparse_embedding_client
from ..indexing import VECTOR_STORE_BACKENDS, create_vector_store
from ..indexing.indexer import build_bm25_text, format_embedding_text
from ..indexing.milvus_store import IndexCheckpoint
from ..models import Document, extract_source_relative_path

DATASET_DOC_ID_RE = re.compile(r"(dsid_[A-Za-z0-9]+)")
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / ".milvus_data" / "dev_corpus_manifest.jsonl"


def collect_expected_doc_ids(questions_path: Path) -> set[str]:
    expected: set[str] = set()
    with questions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for doc_id in row.get("expected_doc_ids", []):
                if doc_id:
                    expected.add(str(doc_id))
    return expected


def build_stratified_manifest(
    *,
    raw_data_dir: Path,
    questions_path: Path,
    target_docs: int = 50000,
    seed: int = 42,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """
    Build a reproducible stratified 9-source manifest that guarantees 100% inclusion
    of all gold expected_doc_ids from questions.jsonl plus proportional enterprise distractors.
    """
    if target_docs < 1:
        raise ValueError("target_docs must be positive.")

    expected_ids = collect_expected_doc_ids(questions_path)
    gold_entries: dict[str, tuple[str, str]] = {}  # doc_id -> (source_type, relative_path)
    distractors_by_source: dict[str, list[str]] = defaultdict(list)
    total_by_source: Counter[str] = Counter()

    source_dirs = sorted(p for p in raw_data_dir.iterdir() if p.is_dir())
    for src_dir in source_dirs:
        src = src_dir.name
        for root, _dirs, files in os.walk(src_dir):
            root_path = Path(root)
            for filename in files:
                if not filename.endswith((".txt", ".md")):
                    continue
                total_by_source[src] += 1
                rel = (root_path / filename).relative_to(raw_data_dir).as_posix()
                match = DATASET_DOC_ID_RE.search(filename)
                doc_id = match.group(1) if match else ""
                if doc_id and doc_id in expected_ids and doc_id not in gold_entries:
                    gold_entries[doc_id] = (src, rel)
                else:
                    distractors_by_source[src].append(rel)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    selected_by_source: Counter[str] = Counter()

    for doc_id, (src, rel) in sorted(gold_entries.items()):
        selected.append({"relative_path": rel, "source_type": src, "doc_id": doc_id, "is_gold": True})
        selected_by_source[src] += 1

    remaining_budget = max(0, target_docs - len(selected))
    total_distractors = sum(len(v) for v in distractors_by_source.values())

    if remaining_budget > 0 and total_distractors > 0:
        quotas: dict[str, int] = {}
        for src, pool in sorted(distractors_by_source.items()):
            # Proportional stratified allocation with a small floor so smaller sources stay represented
            prop = int(round(remaining_budget * (len(pool) / total_distractors)))
            quotas[src] = min(len(pool), max(min(len(pool), 200), prop))

        # Normalize down/up to match remaining_budget closely
        allocated = sum(quotas.values())
        if allocated > remaining_budget:
            # Trim from largest pools proportionally
            for src in sorted(quotas, key=lambda s: quotas[s], reverse=True):
                if allocated <= remaining_budget:
                    break
                reducible = max(0, quotas[src] - min(len(distractors_by_source[src]), 200))
                cut = min(reducible, allocated - remaining_budget)
                quotas[src] -= cut
                allocated -= cut

        for src, quota in sorted(quotas.items()):
            pool = distractors_by_source[src]
            chosen = rng.sample(pool, k=quota) if quota < len(pool) else list(pool)
            chosen.sort()
            for rel in chosen:
                m = DATASET_DOC_ID_RE.search(rel)
                selected.append({
                    "relative_path": rel,
                    "source_type": src,
                    "doc_id": m.group(1) if m else "",
                    "is_gold": False,
                })
                selected_by_source[src] += 1

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for entry in selected:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    missing_gold = sorted(expected_ids - set(gold_entries.keys()))
    summary = {
        "manifest_path": str(manifest_path),
        "target_docs": target_docs,
        "selected_docs": len(selected),
        "expected_gold_docs": len(expected_ids),
        "found_gold_docs": len(gold_entries),
        "missing_gold_docs": missing_gold,
        "seed": seed,
        "corpus_total_by_source": dict(sorted(total_by_source.items())),
        "selected_by_source": dict(sorted(selected_by_source.items())),
    }
    manifest_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def index_manifest_to_store(
    *,
    manifest_path: Path,
    raw_data_dir: Path,
    collection_name: str,
    backend: str | None = None,
    embedding_provider: str = "local_torch",
    embedding_model: str | None = None,
    sparse_model: str | None = None,
    batch_docs: int = 64,
    drop_existing: bool = False,
    resume: bool = True,
) -> dict[str, int]:
    """Stream-index a stratified manifest into any vector store (qdrant/milvus) with unified dense + sparse embeddings."""
    entries = [
        json.loads(line)
        for line in manifest_path.open("r", encoding="utf-8")
        if line.strip()
    ]
    selected_backend = normalize_model_provider(backend or CONFIG.vector_store)
    provider = normalize_model_provider(embedding_provider)
    embedder = create_embedding_client(provider=provider, model=embedding_model)
    sparse_embedder = create_sparse_embedding_client(model=sparse_model)
    store = create_vector_store(backend=selected_backend, collection_name=collection_name)
    checkpoint = IndexCheckpoint(path=store.checkpoint_path, collection_name=collection_name)

    if drop_existing:
        checkpoint.clear_collection()

    dense_dim = getattr(embedder, "embedding_dim", None)
    if dense_dim is not None:
        store.ensure_collection(dense_dim=dense_dim, drop_existing=drop_existing)
        collection_ready = True
    else:
        collection_ready = False

    started = time.perf_counter()
    skipped_docs = 0
    indexed_docs = 0
    indexed_chunks = 0
    pending_docs: list[Document] = []
    pending_records: list[tuple[str, int, int]] = []

    def flush_batch() -> None:
        nonlocal collection_ready, indexed_docs, indexed_chunks
        if not pending_docs:
            return
        chunks = split_documents(
            pending_docs,
            chunk_size=CONFIG.chunk_size,
            chunk_overlap=CONFIG.chunk_overlap,
        )
        if chunks:
            embed_texts = [format_embedding_text(chunk) for chunk in chunks]
            bm25_texts = [build_bm25_text(chunk) for chunk in chunks]
            vectors = embedder.embed_texts(embed_texts)
            sparse_vectors = sparse_embedder.embed_texts(bm25_texts)
            if not collection_ready:
                store.ensure_collection(dense_dim=len(vectors[0]), drop_existing=drop_existing)
                collection_ready = True
            store.upsert_chunks(chunks, vectors, sparse_vectors)
            if selected_backend == "milvus":
                checkpoint.record_sparse_docs(sparse_vectors)

        chunk_counts: dict[str, int] = {}
        for chunk in chunks:
            rel = str(chunk.metadata.get("source_relative_path", ""))
            chunk_counts[rel] = chunk_counts.get(rel, 0) + 1

        checkpoint.mark_batch([
            (rel, mtime_ns, size, chunk_counts.get(rel, 0))
            for rel, mtime_ns, size in pending_records
        ])
        indexed_docs += len(pending_docs)
        indexed_chunks += len(chunks)
        elapsed = max(time.perf_counter() - started, 1e-6)
        print(
            f"[dev-index:{selected_backend}] docs={indexed_docs + skipped_docs}/{len(entries)} "
            f"(indexed={indexed_docs}, skipped={skipped_docs}), "
            f"chunks={indexed_chunks}, rate={indexed_chunks / elapsed:.1f} chunks/s",
            flush=True,
        )
        pending_docs.clear()
        pending_records.clear()

    try:
        for entry in entries:
            rel = str(entry["relative_path"])
            path = raw_data_dir / rel
            if not path.is_file():
                continue
            stat = path.stat()
            if resume and not drop_existing and checkpoint.is_indexed(rel, stat.st_mtime_ns, stat.st_size):
                skipped_docs += 1
                continue
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                checkpoint.mark_batch([(rel, stat.st_mtime_ns, stat.st_size, 0)])
                continue
            pending_docs.append(Document(source=str(path), text=text))
            pending_records.append((extract_source_relative_path(str(path)), stat.st_mtime_ns, stat.st_size))
            if len(pending_docs) >= batch_docs:
                flush_batch()
        flush_batch()
        if collection_ready:
            store.flush()
        stats = store.stats()
    finally:
        checkpoint.close()
        store.close()

    return {
        "manifest_docs": len(entries),
        "indexed_docs": indexed_docs,
        "skipped_docs": skipped_docs,
        "indexed_chunks": indexed_chunks,
        "total_rows": stats["row_count"],
    }


def index_manifest_to_milvus(**kwargs) -> dict[str, int]:
    return index_manifest_to_store(backend="milvus", **kwargs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build stratified multi-source Dev corpus manifest and optionally index to a vector store.")
    parser.add_argument("--raw-data-dir", type=Path, default=CONFIG.raw_data_dir)
    parser.add_argument("--questions", type=Path, default=CONFIG.raw_data_dir / "questions.jsonl")
    parser.add_argument("--target-docs", type=int, default=50000, help="Target number of documents (default: 50000).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--index", "--index-to-milvus", dest="index_to_store", action="store_true", help="Stream-index generated manifest into the selected vector store.")
    parser.add_argument("--backend", choices=list(VECTOR_STORE_BACKENDS), default=CONFIG.vector_store if CONFIG.vector_store in VECTOR_STORE_BACKENDS else "qdrant")
    parser.add_argument("--collection", default="enterprise_dev_50k")
    parser.add_argument("--embedding-provider", default="local_torch")
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--sparse-model", default=None)
    parser.add_argument("--batch-docs", type=int, default=64)
    parser.add_argument("--drop-existing", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    summary = build_stratified_manifest(
        raw_data_dir=args.raw_data_dir,
        questions_path=args.questions,
        target_docs=args.target_docs,
        seed=args.seed,
        manifest_path=args.manifest,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.index_to_store:
        idx_res = index_manifest_to_store(
            manifest_path=args.manifest,
            raw_data_dir=args.raw_data_dir,
            collection_name=args.collection,
            backend=args.backend,
            embedding_provider=args.embedding_provider,
            embedding_model=args.embedding_model,
            sparse_model=args.sparse_model,
            batch_docs=args.batch_docs,
            drop_existing=args.drop_existing,
            resume=not args.no_resume,
        )
        print(json.dumps(idx_res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
