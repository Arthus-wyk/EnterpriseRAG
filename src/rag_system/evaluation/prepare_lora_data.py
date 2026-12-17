from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..chunking.splitter import split_documents
from ..config import CONFIG, PROJECT_ROOT
from ..indexing.milvus_store import extract_dataset_doc_id, extract_doc_date
from ..models import Chunk, Document
from ..retrieval.utils import tokenize

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "lora"
DATASET_DOC_ID_RE = re.compile(r"(dsid_[A-Za-z0-9]+)")
TECH_TOKEN_RE = re.compile(
    r"\b(?:[A-Z]{2,6}-\d+|ADR-\d+|PR-\d+|[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[a-z][a-z0-9]*(?:\.[a-z0-9_]+)+)\b"
)
PROPER_PHRASE_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,2}\b")

SOURCE_SAMPLING_WEIGHTS = {
    "confluence": 1.0,
    "jira": 1.0,
    "github": 0.9,
    "linear": 0.6,
    "fireflies": 0.7,
    "google_drive": 0.6,
    "gmail": 0.4,
    "hubspot": 0.3,
    "slack": 0.5,
}


def load_test_gold_doc_ids(questions_path: Path) -> set[str]:
    gold_ids: set[str] = set()
    with questions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for doc_id in row.get("expected_doc_ids", []):
                if doc_id:
                    gold_ids.add(str(doc_id))
    return gold_ids


def format_chunk_for_reranker(chunk: Chunk) -> str:
    """Match BGEReranker._format_chunk() exactly to prevent train-inference skew."""
    meta = chunk.metadata or {}
    title = meta.get("title", "") or chunk.title
    source_type = meta.get("source_type", "")
    folder_path = meta.get("folder_path", "")
    relative_path = meta.get("source_relative_path", "")
    parts = [
        f"Title: {title}" if title else "",
        f"Source_type: {source_type}" if source_type else "",
        f"Folder: {folder_path}" if folder_path else "",
        f"Path: {relative_path}" if relative_path else "",
        f"Text: {chunk.text}" if chunk.text else "",
    ]
    return "\n".join(part for part in parts if part.strip())


def extract_query_signals(chunk: Chunk) -> tuple[list[str], list[str]]:
    text = chunk.text or ""
    tech_tokens: list[str] = []
    seen_tech: set[str] = set()
    for match in TECH_TOKEN_RE.findall(text):
        key = match.lower()
        if key not in seen_tech and len(match) >= 4:
            seen_tech.add(key)
            tech_tokens.append(match)
        if len(tech_tokens) >= 6:
            break

    phrases: list[str] = []
    seen_ph: set[str] = set()
    ignored_phrases = {"title", "source", "issue", "context", "summary", "from", "date", "subject", "reply", "thread"}
    for match in PROPER_PHRASE_RE.findall(text):
        key = match.lower()
        if key not in seen_ph and len(match) >= 4 and key not in ignored_phrases:
            seen_ph.add(key)
            phrases.append(match)
        if len(phrases) >= 4:
            break

    return tech_tokens, phrases


def synthesize_enterprise_query(chunk: Chunk, rng: random.Random) -> str | None:
    """Create a realistic enterprise query for a chunk without using test questions."""
    text = (chunk.text or "").strip()
    if len(text) < 80:
        return None

    meta = chunk.metadata or {}
    source_type = str(meta.get("source_type", "") or "document")
    title = str(meta.get("title", "") or chunk.title or "").strip()
    doc_date = extract_doc_date(meta, text)
    tech_tokens, phrases = extract_query_signals(chunk)

    # Pick informative non-header body sentences for semantic-style queries
    header_prefixes = ("[from:", "from:", "to:", "cc:", "bcc:", "date:", "subject:", "attachments:", "channel:", "folder:")
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip()
        and not ln.strip().startswith("#")
        and not ln.strip().lower().startswith(header_prefixes)
    ]
    body_line = next((ln for ln in lines if len(ln) >= 45 and ln.lower() != title.lower()), "")
    snippet = body_line[:140].rstrip(".,;:") if body_line else text[:120].strip()

    candidates: list[str] = []
    if tech_tokens and phrases:
        candidates.append(
            f"For {phrases[0]}, what is specified regarding {' and '.join(tech_tokens[:2])}?"
        )
    if tech_tokens and title:
        candidates.append(
            f"In {title}, how are {', '.join(tech_tokens[:2])} configured or handled?"
        )
    if title and snippet:
        candidates.append(
            f"What does the {source_type} record '{title}' say about {snippet}?"
        )
    if phrases and snippet:
        candidates.append(
            f"Details on {phrases[0]}: {snippet}"
        )
    if doc_date and title:
        year = doc_date // 10000
        month = (doc_date // 100) % 100
        candidates.append(
            f"What happened in {year}-{month:02d} regarding {title}?"
        )

    if not candidates:
        candidates.append(f"Find enterprise details about {snippet}")

    return rng.choice(candidates)


def sample_non_test_documents(
    *,
    raw_data_dir: Path,
    excluded_doc_ids: set[str],
    max_docs: int = 8000,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> tuple[list[Document], dict[str, int]]:
    """Sample non-test documents across all available sources."""
    rng = random.Random(seed)
    paths_by_source: dict[str, list[Path]] = defaultdict(list)

    default_manifest = PROJECT_ROOT / ".milvus_data" / "dev_corpus_manifest.jsonl"
    active_manifest = manifest_path if manifest_path is not None else (
        default_manifest if (raw_data_dir == CONFIG.raw_data_dir and default_manifest.is_file()) else None
    )

    if active_manifest is not None and active_manifest.is_file():
        print(f"[lora-prep] loading non-test candidate pool from {active_manifest}", flush=True)
        with active_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("is_gold"):
                    continue
                doc_id = str(entry.get("doc_id") or "")
                if doc_id and doc_id in excluded_doc_ids:
                    continue
                src = str(entry.get("source_type") or "unknown")
                paths_by_source[src].append(raw_data_dir / str(entry["relative_path"]))
    else:
        for src_dir in sorted(p for p in raw_data_dir.iterdir() if p.is_dir()):
            src = src_dir.name
            for root, _dirs, files in os.walk(src_dir):
                root_path = Path(root)
                for filename in files:
                    if not filename.endswith((".txt", ".md")):
                        continue
                    m = DATASET_DOC_ID_RE.search(filename)
                    doc_id = m.group(1) if m else ""
                    if doc_id and doc_id in excluded_doc_ids:
                        continue
                    paths_by_source[src].append(root_path / filename)

    total_weighted = sum(
        len(paths) * SOURCE_SAMPLING_WEIGHTS.get(src, 0.5)
        for src, paths in paths_by_source.items()
    )
    selected_paths: list[Path] = []
    selected_counts: Counter[str] = Counter()

    if total_weighted > 0:
        for src, paths in sorted(paths_by_source.items()):
            weight = SOURCE_SAMPLING_WEIGHTS.get(src, 0.5)
            quota = int(round(max_docs * (len(paths) * weight) / total_weighted))
            quota = min(len(paths), max(min(len(paths), 150), quota))
            chosen = rng.sample(paths, k=quota) if quota < len(paths) else list(paths)
            selected_paths.extend(chosen)
            selected_counts[src] = len(chosen)

    rng.shuffle(selected_paths)
    selected_paths = selected_paths[:max_docs]

    documents: list[Document] = []
    for path in selected_paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if len(text) >= 100:
            documents.append(Document(source=str(path), text=text))

    return documents, dict(sorted(selected_counts.items()))


class FastBM25Miner:
    """Inverted-index BM25 scorer for fast hard-negative mining over tens of thousands of chunks."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.n_docs = len(tokenized_docs)
        self.k1 = k1
        self.b = b
        self.doc_len = [len(doc) for doc in tokenized_docs]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_idx, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            for tok, freq in tf.items():
                self.postings[tok].append((doc_idx, freq))
        self.idf = {
            tok: math.log((self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5) + 1.0)
            for tok, plist in self.postings.items()
            if self.n_docs <= 50 or len(plist) <= int(self.n_docs * 0.35)
        }

    def top_k_indices(self, query_tokens: list[str], k: int = 40) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for tok in set(query_tokens):
            idf = self.idf.get(tok)
            if idf is None or idf <= 0.0:
                continue
            plist = self.postings[tok]
            for doc_idx, freq in plist:
                dl = self.doc_len[doc_idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += idf * (freq * (self.k1 + 1.0)) / denom
        if not scores:
            return []
        return [idx for idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]]


def build_reranker_lora_dataset(
    *,
    raw_data_dir: Path,
    questions_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    sample_docs: int = 8000,
    target_pairs: int = 4000,
    negatives_per_query: int = 3,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Build leak-free Reranker LoRA train/val JSONL files with BM25 hard-negative mining.
    Train/val split is grouped by doc_id to prevent chunk-level leakage.
    """
    rng = random.Random(seed)
    excluded_doc_ids = load_test_gold_doc_ids(questions_path)
    documents, sampled_by_source = sample_non_test_documents(
        raw_data_dir=raw_data_dir,
        excluded_doc_ids=excluded_doc_ids,
        max_docs=sample_docs,
        seed=seed,
    )
    if not documents:
        raise RuntimeError("No non-test documents available to build LoRA dataset.")

    print(f"[lora-prep] splitting {len(documents)} non-test documents...", flush=True)
    chunks = split_documents(
        documents,
        chunk_size=CONFIG.chunk_size,
        chunk_overlap=CONFIG.chunk_overlap,
    )
    if len(chunks) < 2:
        raise RuntimeError("Need at least 2 chunks to mine hard negatives.")

    chunk_doc_ids = [extract_dataset_doc_id(c.metadata) for c in chunks]
    # Double-check zero leakage
    assert not (set(chunk_doc_ids) & excluded_doc_ids), "Test gold doc leaked into training chunks!"

    print(f"[lora-prep] building BM25 miner over {len(chunks)} chunks...", flush=True)
    tokenized_corpus = [
        tokenize(f"{c.title} {c.metadata.get('source_type', '')} {c.metadata.get('folder_path', '')} {c.text}")
        for c in chunks
    ]
    bm25 = FastBM25Miner(tokenized_corpus)

    candidate_indices = list(range(len(chunks)))
    rng.shuffle(candidate_indices)

    records: list[dict[str, Any]] = []
    source_dist: Counter[str] = Counter()

    for idx in candidate_indices:
        if len(records) >= target_pairs:
            break
        pos_chunk = chunks[idx]
        pos_doc_id = chunk_doc_ids[idx]
        query = synthesize_enterprise_query(pos_chunk, rng)
        if not query:
            continue

        q_tokens = tokenize(query)
        top_indices = bm25.top_k_indices(q_tokens, k=40)

        hard_negs: list[str] = []
        seen_neg_docs: set[str] = {pos_doc_id}
        for neg_idx in top_indices:
            neg_doc_id = chunk_doc_ids[neg_idx]
            if neg_doc_id in seen_neg_docs:
                continue
            seen_neg_docs.add(neg_doc_id)
            hard_negs.append(format_chunk_for_reranker(chunks[neg_idx]))
            if len(hard_negs) >= negatives_per_query:
                break

        if not hard_negs:
            continue

        src = str(pos_chunk.metadata.get("source_type", "unknown"))
        source_dist[src] += 1
        records.append({
            "query": query,
            "pos": format_chunk_for_reranker(pos_chunk),
            "neg": hard_negs,
            "pos_doc_id": pos_doc_id,
            "source_type": src,
        })
        if len(records) % 1000 == 0:
            print(f"[lora-prep] mined {len(records)}/{target_pairs} pairs", flush=True)

    # Group split by doc_id so train and val never share chunks from the same document
    unique_docs = sorted({r["pos_doc_id"] for r in records})
    rng.shuffle(unique_docs)
    val_doc_count = max(1, int(round(len(unique_docs) * val_ratio))) if len(unique_docs) > 1 else 0
    val_docs = set(unique_docs[:val_doc_count])

    train_rows = [r for r in records if r["pos_doc_id"] not in val_docs]
    val_rows = [r for r in records if r["pos_doc_id"] in val_docs]

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "reranker_train.jsonl"
    val_path = output_dir / "reranker_val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_doc_ids = {r["pos_doc_id"] for r in train_rows}
    val_doc_ids = {r["pos_doc_id"] for r in val_rows}
    summary = {
        "task": "reranker_lora",
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "total_pairs": len(records),
        "negatives_per_query": negatives_per_query,
        "sampled_docs": len(documents),
        "total_chunks_mined": len(chunks),
        "sampled_by_source": sampled_by_source,
        "pairs_by_source": dict(sorted(source_dist.items())),
        "excluded_test_gold_docs": len(excluded_doc_ids),
        "test_gold_overlap": len((train_doc_ids | val_doc_ids) & excluded_doc_ids),
        "train_val_doc_overlap": len(train_doc_ids & val_doc_ids),
        "seed": seed,
    }
    (output_dir / "reranker_dataset.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free LoRA training datasets for Google Colab.")
    parser.add_argument("--raw-data-dir", type=Path, default=CONFIG.raw_data_dir)
    parser.add_argument("--questions", type=Path, default=CONFIG.raw_data_dir / "questions.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-docs", type=int, default=8000, help="Number of non-test docs to sample (default: 8000).")
    parser.add_argument("--target-pairs", type=int, default=4000, help="Target number of query-pos-neg training pairs.")
    parser.add_argument("--negatives-per-query", type=int, default=3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = build_reranker_lora_dataset(
        raw_data_dir=args.raw_data_dir,
        questions_path=args.questions,
        output_dir=args.output_dir,
        sample_docs=args.sample_docs,
        target_pairs=args.target_pairs,
        negatives_per_query=args.negatives_per_query,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
