import argparse
import csv
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_DIR = PROJECT_ROOT / "eval_results"
DEFAULT_DOCS_DIR = PROJECT_ROOT / "all_documents"


def resolve_log_paths(log_path: Path | None, summary_path: Path | None) -> tuple[Path, Path | None]:
    if log_path is None:
        candidates = sorted(DEFAULT_EVAL_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError(f"No .jsonl evaluation logs found in {DEFAULT_EVAL_DIR}")
        log_path = candidates[0]
    elif log_path.name.endswith(".summary.json"):
        summary_path = summary_path or log_path
        log_path = log_path.with_name(log_path.name[: -len(".summary.json")] + ".jsonl")

    if not log_path.is_file():
        raise FileNotFoundError(f"Evaluation log not found: {log_path}")

    if summary_path is None:
        candidate = log_path.with_suffix(".summary.json")
        if candidate.is_file():
            summary_path = candidate
    elif not summary_path.is_file():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    return log_path, summary_path


def load_indexed_doc_map(summary: dict[str, Any] | None) -> dict[str, list[str]]:
    doc_map: dict[str, list[str]] = {}
    if not summary:
        return doc_map
    for item in summary.get("indexed_documents", []):
        doc_id = str(item.get("doc_id", ""))
        rel_path = str(item.get("path", ""))
        if doc_id and rel_path and rel_path not in doc_map.setdefault(doc_id, []):
            doc_map[doc_id].append(rel_path)
    return doc_map


def stage_rank(record: dict[str, Any], stage: str) -> int | None:
    if stage == "final":
        return record.get("retrieval_rank")
    if f"{stage}_rank" in record:
        return record.get(f"{stage}_rank")
    return record.get(f"{stage}_retrieval_rank")


def has_final_stage(record: dict[str, Any]) -> bool:
    return "retrieval_rank" in record or "retrieval_hit" in record


def hit_within(rank: int | None, cutoff: int | None) -> bool:
    if rank is None:
        return False
    return True if cutoff is None else rank <= cutoff


def classify_miss(
    indexed: bool | None,
    bm25_hit: bool,
    vector_hit: bool,
    rrf_hit: bool,
    top_k_hit: bool,
) -> str:
    if indexed is False:
        return "unindexed"
    if top_k_hit:
        return "hit_top_k"
    if rrf_hit:
        return "rrf_hit_but_outside_top_k"
    if bm25_hit or vector_hit:
        if bm25_hit and vector_hit:
            return "both_recalled_rrf_dropped"
        return "bm25_only_rrf_dropped" if bm25_hit else "vector_only_rrf_dropped"
    return "both_missed"


def resolve_doc_paths(
    doc_ids: list[str],
    indexed_map: dict[str, list[str]],
    docs_dir: Path,
) -> tuple[list[str], list[str]]:
    paths: list[str] = []
    unindexed: list[str] = []
    for doc_id in doc_ids:
        rel_paths = indexed_map.get(doc_id)
        if rel_paths:
            for rel in rel_paths:
                paths.append(str(docs_dir / rel))
            continue
        unindexed.append(doc_id)
        matches = sorted(docs_dir.rglob(f"*{doc_id}*")) if docs_dir.is_dir() else []
        if matches:
            paths.extend(str(m) for m in matches if m.is_file())
    return paths, unindexed


def first_doc_rank(chunks: list[tuple[Any, float]], expected_ids: set[str], extract_id) -> int | None:
    for rank, (chunk, _score) in enumerate(chunks, start=1):
        if extract_id(chunk) in expected_ids:
            return rank
    return None


def global_bm25_rank(retriever: Any, query: str, target_indices: list[int]) -> int | None:
    if not target_indices:
        return None
    if getattr(retriever, "sparse_postings", None) is not None and hasattr(retriever, "sparse_scores"):
        scores = retriever.sparse_scores(query)
    elif hasattr(retriever, "bm25") and retriever.bm25 is not None:
        from src.rag_system.retrieval.utils import tokenize

        scores = retriever.bm25.get_scores(tokenize(query))
    else:
        return None
    best = max(float(scores[i]) for i in target_indices)
    return 1 + sum(1 for s in scores if float(s) > best)


def global_vector_rank(retriever: Any, query: str, target_indices: list[int]) -> int | None:
    if not target_indices or not hasattr(retriever, "matrix") or not hasattr(retriever, "embedder"):
        return None
    import numpy as np

    matrix = np.asarray(retriever.matrix, dtype=np.float32)
    q_vec = np.asarray(retriever.embedder.embed_query(query), dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0:
        return None
    norms = np.linalg.norm(matrix, axis=1)
    sims = (matrix @ q_vec) / np.maximum(norms * q_norm, 1e-12)
    best = float(np.max(sims[target_indices]))
    return int(np.sum(sims > best)) + 1


def probe_candidate_ranks(
    missed: list[dict[str, Any]],
    bm25_top_k: int,
    vector_top_k: int,
    rrf_top_k: int,
    top_k: int,
    retriever: Any = None,
) -> None:
    from src.rag_system.evaluation.evaluator import extract_dataset_doc_id
    from src.rag_system.retrieval.retriever import Retriever

    retriever = retriever or Retriever()
    doc_to_indices: dict[str, list[int]] = {}
    for idx, chunk in enumerate(getattr(retriever, "chunks", [])):
        doc_to_indices.setdefault(extract_dataset_doc_id(chunk), []).append(idx)

    for row in missed:
        query = row["question"]
        stages = retriever.search_with_stages(
            query=query,
            bm25_top_k=bm25_top_k,
            vector_top_k=vector_top_k,
            rrf_top_k=rrf_top_k,
        )
        expected = set(row["expected_doc_ids"])
        target_indices = [i for d in expected for i in doc_to_indices.get(d, [])]

        bm25_r = first_doc_rank(stages.bm25_results, expected, extract_dataset_doc_id)
        vector_r = first_doc_rank(stages.vector_results, expected, extract_dataset_doc_id)
        rrf_r = first_doc_rank(stages.candidates, expected, extract_dataset_doc_id)

        bm25_hit = bm25_r is not None
        vector_hit = vector_r is not None
        rrf_hit = rrf_r is not None
        top_r = rrf_r if (rrf_r is not None and rrf_r <= top_k) else None
        top_hit = top_r is not None

        # When missed within candidate top-K, still compute exact global rank for attribution.
        if bm25_r is None:
            bm25_r = global_bm25_rank(retriever, query, target_indices)
        if vector_r is None:
            vector_r = global_vector_rank(retriever, query, target_indices)

        row["bm25_top_k_hit"] = bm25_hit
        row["bm25_rank"] = bm25_r
        row["vector_top_k_hit"] = vector_hit
        row["vector_rank"] = vector_r
        row["rrf_top_k_hit"] = rrf_hit
        row["rrf_rank"] = rrf_r
        row["top_k_hit"] = top_hit
        row["top_k_rank"] = top_r
        row["miss_bucket"] = classify_miss(row["indexed"], bm25_hit, vector_hit, rrf_hit, top_hit)


def is_log_truncated(summary: dict[str, Any] | None) -> bool:
    if not summary:
        return False
    cand = summary.get("candidate_top_k") or {}
    ev = summary.get("evaluated_top_k") or {}
    return any(
        ev.get(k) is not None and cand.get(k) is not None and ev[k] < cand[k]
        for k in ("bm25", "vector", "rrf")
    )


def filter_missed_samples(
    log_path: Path,
    summary_path: Path | None = None,
    stage: str = "top_k",
    top_k: int = 5,
    docs_dir: Path | None = None,
    probe: bool | None = None,
    bm25_top_k: int | None = None,
    vector_top_k: int | None = None,
    rrf_top_k: int | None = None,
    retriever: Any = None,
) -> tuple[list[dict[str, Any]], int, dict[str, int | None]]:
    if top_k <= 0:
        raise ValueError("--top-k must be positive")

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path else None
    indexed_map = load_indexed_doc_map(summary)

    if docs_dir is None:
        questions_file = summary.get("questions_file") if summary else None
        docs_dir = Path(questions_file).parent if questions_file else DEFAULT_DOCS_DIR

    # Auto-probe when a retrieval_only log truncated candidate ranks, unless caller opted out.
    should_probe = is_log_truncated(summary) if probe is None else probe

    cand_cfg = (summary or {}).get("candidate_top_k") or {}
    eval_cfg = (summary or {}).get("evaluated_top_k") or {}

    if should_probe:
        from src.rag_system.config import CONFIG

        eff_bm25_k = bm25_top_k or cand_cfg.get("bm25") or CONFIG.bm25_top_k
        eff_vector_k = vector_top_k or cand_cfg.get("vector") or CONFIG.vector_top_k
        eff_rrf_k = rrf_top_k or CONFIG.rrf_top_k
    else:
        eff_bm25_k = eval_cfg.get("bm25") or cand_cfg.get("bm25")
        eff_vector_k = eval_cfg.get("vector") or cand_cfg.get("vector")
        eff_rrf_k = eval_cfg.get("rrf") or cand_cfg.get("rrf")

    cutoffs = {
        "bm25_top_k": eff_bm25_k,
        "vector_top_k": eff_vector_k,
        "rrf_top_k": eff_rrf_k,
        "top_k": top_k,
    }

    missed: list[dict[str, Any]] = []
    total = 0
    with log_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total += 1

            bm25_r = stage_rank(record, "bm25")
            vector_r = stage_rank(record, "vector")
            rrf_r = stage_rank(record, "rrf")
            final_r = stage_rank(record, "final") if has_final_stage(record) else rrf_r

            bm25_hit = hit_within(bm25_r, eff_bm25_k)
            vector_hit = hit_within(vector_r, eff_vector_k)
            rrf_hit = hit_within(rrf_r, eff_rrf_k)
            top_k_hit = hit_within(final_r, top_k)

            stage_hits = {
                "bm25": bm25_hit,
                "vector": vector_hit,
                "rrf": rrf_hit,
                "top_k": top_k_hit,
            }
            is_missed = any(not h for h in stage_hits.values()) if stage == "any" else (not stage_hits[stage])
            if not is_missed:
                continue

            expected_ids = [str(d) for d in record.get("expected_doc_ids", [])]
            doc_paths, unindexed = resolve_doc_paths(expected_ids, indexed_map, docs_dir)
            indexed = (len(unindexed) == 0) if summary is not None else None

            missed.append({
                "question_id": record.get("question_id"),
                "question_type": record.get("question_type"),
                "source_types": record.get("source_types", []),
                "question": record.get("question"),
                "expected_doc_ids": expected_ids,
                "expected_doc_paths": doc_paths,
                "indexed": indexed,
                "bm25_top_k_hit": bm25_hit,
                "bm25_rank": bm25_r,
                "vector_top_k_hit": vector_hit,
                "vector_rank": vector_r,
                "rrf_top_k_hit": rrf_hit,
                "rrf_rank": rrf_r,
                "top_k_hit": top_k_hit,
                "top_k_rank": final_r if top_k_hit else None,
                "miss_bucket": classify_miss(indexed, bm25_hit, vector_hit, rrf_hit, top_k_hit),
            })

    if should_probe and missed:
        probe_candidate_ranks(
            missed,
            bm25_top_k=int(eff_bm25_k),
            vector_top_k=int(eff_vector_k),
            rrf_top_k=int(eff_rrf_k),
            top_k=top_k,
            retriever=retriever,
        )

    return missed, total, cutoffs


def write_output(output_path: Path, missed: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".json":
        output_path.write_text(json.dumps(missed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif suffix == ".csv":
        fieldnames = list(missed[0].keys()) if missed else [
            "question_id", "question_type", "source_types", "question",
            "expected_doc_ids", "expected_doc_paths", "indexed",
            "bm25_top_k_hit", "bm25_rank",
            "vector_top_k_hit", "vector_rank",
            "rrf_top_k_hit", "rrf_rank",
            "top_k_hit", "top_k_rank",
            "miss_bucket",
        ]
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in missed:
                writer.writerow({
                    k: "; ".join(v) if isinstance(v, list) else v
                    for k, v in row.items()
                })
    else:
        with output_path.open("w", encoding="utf-8") as file:
            for row in missed:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


def default_output_path(log_path: Path, stage: str, top_k: int) -> Path:
    return log_path.with_name(f"{log_path.stem}.missed_{stage}_top{top_k}.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter evaluation questions missed in top-K and export bm25/vector/rrf/top-k hits & ranks to CSV."
    )
    parser.add_argument(
        "log",
        nargs="?",
        type=Path,
        help="Path to eval .jsonl (or .summary.json). Defaults to latest .jsonl in eval_results/.",
    )
    parser.add_argument("--summary", type=Path, help="Optional explicit .summary.json path.")
    parser.add_argument("--docs-dir", type=Path, help="Optional root directory of source documents.")
    parser.add_argument(
        "--stage",
        choices=["top_k", "rrf", "bm25", "vector", "any"],
        default="top_k",
        help="Stage used to filter missed samples. Default: top_k.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Final top-k cutoff. Default: 5.")
    probe_group = parser.add_mutually_exclusive_group()
    probe_group.add_argument(
        "--probe",
        dest="probe",
        action="store_true",
        default=None,
        help="Force re-running Retriever on missed samples for exact bm25/vector/rrf ranks.",
    )
    probe_group.add_argument(
        "--no-probe",
        dest="probe",
        action="store_false",
        help="Read ranks from the log file only without loading Retriever.",
    )
    parser.add_argument("--bm25-top-k", type=int, help="Override bm25_top_k when probing.")
    parser.add_argument("--vector-top-k", type=int, help="Override vector_top_k when probing.")
    parser.add_argument("--rrf-top-k", type=int, help="Override rrf_top_k when probing.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path (.csv, .jsonl, or .json). Defaults to <log>.missed_<stage>_top<k>.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_path, summary_path = resolve_log_paths(args.log, args.summary)
    missed, total, cutoffs = filter_missed_samples(
        log_path=log_path,
        summary_path=summary_path,
        stage=args.stage,
        top_k=args.top_k,
        docs_dir=args.docs_dir,
        probe=args.probe,
        bm25_top_k=args.bm25_top_k,
        vector_top_k=args.vector_top_k,
        rrf_top_k=args.rrf_top_k,
    )
    output_path = args.output or default_output_path(log_path, args.stage, args.top_k)
    write_output(output_path, missed)
    print(
        f"Saved {len(missed)}/{total} missed samples to {output_path} "
        f"(bm25_top_k={cutoffs['bm25_top_k']}, vector_top_k={cutoffs['vector_top_k']}, "
        f"rrf_top_k={cutoffs['rrf_top_k']}, top_k={cutoffs['top_k']})"
    )


if __name__ == "__main__":
    main()
