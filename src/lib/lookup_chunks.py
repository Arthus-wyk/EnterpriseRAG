import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.rag_system.evaluation.evaluator import extract_dataset_doc_id
from src.rag_system.retrieval.utils import INDEX_FILE, load_pickle_compat, split_filter_values


def load_doc_ids_from_csv(csv_path: Path, column: str = "expected_doc_ids") -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            raw = row.get(column, "")
            for part in raw.replace(";", ",").split(","):
                doc_id = part.strip()
                if doc_id and doc_id not in seen:
                    seen.add(doc_id)
                    ids.append(doc_id)
    return ids


def lookup_chunks_by_doc_ids(
    doc_ids: list[str],
    index_path: Path = INDEX_FILE,
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    if not index_path.is_file():
        raise FileNotFoundError(f"Index file not found: {index_path}")

    with index_path.open("rb") as file:
        payload = load_pickle_compat(file)

    wanted = set(doc_ids)
    grouped: dict[str, list[dict[str, Any]]] = {doc_id: [] for doc_id in doc_ids}

    for chunk in payload["chunks"]:
        dataset_id = extract_dataset_doc_id(chunk)
        raw_id = str(chunk.metadata.get("doc_id", ""))
        matched_id = dataset_id if dataset_id in wanted else (raw_id if raw_id in wanted else None)
        if matched_id is None:
            continue
        grouped[matched_id].append({
            "doc_id": matched_id,
            "chunk_index": chunk.index,
            "chunk_id": chunk.metadata.get("chunk_id"),
            "char_len": len(chunk.text),
            "title": chunk.title,
            "source_relative_path": chunk.metadata.get("source_relative_path") or chunk.source,
            "text": chunk.text,
        })

    for items in grouped.values():
        items.sort(key=lambda item: item["chunk_index"])

    missing = [doc_id for doc_id in doc_ids if not grouped[doc_id]]
    return grouped, missing


def write_output(output_path: Path, rows: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".json":
        output_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif suffix == ".csv":
        fieldnames = ["doc_id", "chunk_index", "chunk_id", "char_len", "title", "source_relative_path", "text"]
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        with output_path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Look up indexed chunks by doc_id(s) in chunk_index order."
    )
    parser.add_argument(
        "doc_ids",
        nargs="*",
        help="One or more doc_ids (space- or comma-separated).",
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        help="Read doc_ids from a CSV file (default column: expected_doc_ids).",
    )
    parser.add_argument("--csv-column", default="expected_doc_ids", help="Column name for --from-csv.")
    parser.add_argument(
        "--index",
        type=Path,
        default=INDEX_FILE,
        help=f"Embeddings index pickle path. Default: {INDEX_FILE}",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Optional output path (.csv, .jsonl, or .json). Prints to stdout if omitted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    doc_ids: list[str] = []
    if args.doc_ids:
        parsed = split_filter_values(args.doc_ids) or set()
        # Preserve CLI order while supporting comma-separated values.
        for raw in args.doc_ids:
            for token in raw.split(","):
                token = token.strip()
                if token and token in parsed and token not in doc_ids:
                    doc_ids.append(token)
    if args.from_csv:
        for doc_id in load_doc_ids_from_csv(args.from_csv, args.csv_column):
            if doc_id not in doc_ids:
                doc_ids.append(doc_id)

    if not doc_ids:
        raise ValueError("Provide at least one doc_id or --from-csv.")

    grouped, missing = lookup_chunks_by_doc_ids(doc_ids, index_path=args.index)
    rows = [item for doc_id in doc_ids for item in grouped[doc_id]]

    if args.output:
        write_output(args.output, rows)
        print(f"Saved {len(rows)} chunks across {len(doc_ids) - len(missing)}/{len(doc_ids)} docs to {args.output}")
    else:
        for doc_id in doc_ids:
            items = grouped[doc_id]
            print(f"=== {doc_id} ({len(items)} chunks) ===")
            for item in items:
                print(f"--- chunk {item['chunk_index']} | len={item['char_len']} | {item['title']} ---")
                print(item["text"])
                print()

    if missing:
        print(f"Not found in index: {', '.join(missing)}")


if __name__ == "__main__":
    main()
