import argparse
import hashlib
import json
import re
import string
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from ..config import CONFIG, PROJECT_ROOT
from ..generation.agent import (
    _SEARCH_FILTER_KEYS,
    _rerank_candidates_with_scores,
    format_chunk_for_agent,
    run_agent,
    run_agentic_rag,
)
from ..generation.generator import Generator
from ..models import Chunk
from ..retrieval.reranker import BGEReranker
from ..retrieval.retriever import Retriever
from ..retrieval.utils import split_filter_values
from .harness import (
    FactGrader,
    classify_failure,
    compute_doc_recall,
    compute_mrr,
    compute_page_recall,
    format_harness_report_markdown,
    summarize_harness_results,
)

DEFAULT_QUESTIONS_FILE = CONFIG.raw_data_dir / "questions.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "eval_results"

DATASET_DOC_ID_PATTERN = re.compile(r"(dsid_[A-Za-z0-9]+)")


@dataclass(frozen=True)
class QuestionRecord:
    question_id: str
    question_type: str
    source_types: list[str]
    question: str
    gold_answer: str
    expected_doc_ids: list[str]
    answer_facts: list[str]
    raw: dict[str, Any]
    expected_evidence_pages: list[dict[str, Any]] = field(default_factory=list)
    justification: str = ""
    company: str = ""
    question_reasoning: str = ""


@dataclass(frozen=True)
class EvaluationResult:
    question_id: str
    question_type: str
    source_types: list[str]
    question: str
    answer: str
    gold_answer: str
    answer_facts: list[str]
    expected_doc_ids: list[str]
    bm25_retrieved_doc_ids: list[str]
    bm25_retrieval_hit: bool
    bm25_retrieval_rank: int | None
    vector_retrieved_doc_ids: list[str]
    vector_retrieval_hit: bool
    vector_retrieval_rank: int | None
    rrf_retrieved_doc_ids: list[str]
    rrf_retrieval_hit: bool
    rrf_retrieval_rank: int | None
    retrieved_doc_ids: list[str]
    retrieval_hit: bool
    retrieval_rank: int | None
    exact_match: bool
    gold_answer_in_answer: bool
    contexts: list[dict[str, Any]]
    mode: str = "rag"
    all_doc_recall: float | None = None
    all_doc_hit: bool | None = None
    mrr: float = 0.0
    grader: str = "none"
    abstained: bool = False
    abstention_correct: bool | None = None
    fact_verdicts: list[bool] = field(default_factory=list)
    fact_recall: float | None = None
    faithfulness_score: float | None = None
    conflict_resolved: bool | None = None
    failure_mode: str = ""
    latency_ms: float | None = None
    agent_trace: dict[str, Any] | None = None
    judge_rationale: str | None = None
    judge_error: str | None = None
    company: str = ""
    justification: str = ""
    expected_evidence_pages: list[dict[str, Any]] = field(default_factory=list)
    answer_correct: bool | None = None
    bm25_page_recall: float | None = None
    vector_page_recall: float | None = None
    rrf_page_recall: float | None = None
    page_recall: float | None = None
    page_hit: bool | None = None
    page_all_hit: bool | None = None
    page_rank: int | None = None
    page_mrr: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "source_types": self.source_types,
            "question": self.question,
            "answer": self.answer,
            "gold_answer": self.gold_answer,
            "answer_facts": self.answer_facts,
            "expected_doc_ids": self.expected_doc_ids,
            "bm25_retrieved_doc_ids": self.bm25_retrieved_doc_ids,
            "bm25_retrieval_hit": self.bm25_retrieval_hit,
            "bm25_retrieval_rank": self.bm25_retrieval_rank,
            "vector_retrieved_doc_ids": self.vector_retrieved_doc_ids,
            "vector_retrieval_hit": self.vector_retrieval_hit,
            "vector_retrieval_rank": self.vector_retrieval_rank,
            "rrf_retrieved_doc_ids": self.rrf_retrieved_doc_ids,
            "rrf_retrieval_hit": self.rrf_retrieval_hit,
            "rrf_retrieval_rank": self.rrf_retrieval_rank,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "retrieval_hit": self.retrieval_hit,
            "retrieval_rank": self.retrieval_rank,
            "exact_match": self.exact_match,
            "gold_answer_in_answer": self.gold_answer_in_answer,
            "contexts": self.contexts,
            "mode": self.mode,
            "all_doc_recall": self.all_doc_recall,
            "all_doc_hit": self.all_doc_hit,
            "mrr": self.mrr,
            "grader": self.grader,
            "abstained": self.abstained,
            "abstention_correct": self.abstention_correct,
            "answer_correct": self.answer_correct,
            "fact_verdicts": self.fact_verdicts,
            "fact_recall": self.fact_recall,
            "faithfulness_score": self.faithfulness_score,
            "conflict_resolved": self.conflict_resolved,
            "failure_mode": self.failure_mode,
            "latency_ms": self.latency_ms,
            "agent_trace": self.agent_trace,
        }
        if self.company:
            payload["company"] = self.company
        if self.justification:
            payload["justification"] = self.justification
        if self.expected_evidence_pages:
            payload["expected_evidence_pages"] = self.expected_evidence_pages
            payload["bm25_page_recall"] = self.bm25_page_recall
            payload["vector_page_recall"] = self.vector_page_recall
            payload["rrf_page_recall"] = self.rrf_page_recall
            payload["page_recall"] = self.page_recall
            payload["page_hit"] = self.page_hit
            payload["page_all_hit"] = self.page_all_hit
            payload["page_rank"] = self.page_rank
            payload["page_mrr"] = self.page_mrr
        if self.judge_rationale is not None:
            payload["judge_rationale"] = self.judge_rationale
        if self.judge_error is not None:
            payload["judge_error"] = self.judge_error
        return payload


def _extract_financebench_evidence(payload: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract expected doc IDs and 1-indexed evidence pages from FinanceBench JSONL records."""
    doc_ids: list[str] = []
    seen_docs: set[str] = set()
    pages: list[dict[str, Any]] = []
    seen_pages: set[tuple[str, int]] = set()

    def _add_doc(val: Any) -> str:
        name = str(val or "").strip()
        if name and name.lower() not in seen_docs:
            seen_docs.add(name.lower())
            doc_ids.append(name)
        return name

    top_doc = _add_doc(payload.get("doc_name"))
    raw_evidence = payload.get("evidence")
    if isinstance(raw_evidence, list):
        for ev in raw_evidence:
            if not isinstance(ev, dict):
                continue
            ev_doc = _add_doc(ev.get("doc_name") or top_doc)
            raw_page = ev.get("evidence_page_num")
            if ev_doc and raw_page is not None and not isinstance(raw_page, bool):
                try:
                    # FinanceBench `evidence_page_num` is 0-indexed PDF page; pdf_cleaner/Qdrant stores 1-indexed pages.
                    page_1idx = int(raw_page) + 1
                except (TypeError, ValueError):
                    continue
                key = (ev_doc.lower(), page_1idx)
                if key not in seen_pages:
                    seen_pages.add(key)
                    pages.append({"doc_id": ev_doc, "page": page_1idx})

    return doc_ids, pages


def load_questions(path: Path) -> list[QuestionRecord]:
    records: list[QuestionRecord] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc

            fb_docs, fb_pages = _extract_financebench_evidence(payload)
            if "expected_doc_ids" in payload:
                expected_doc_ids = [str(item) for item in payload.get("expected_doc_ids", [])]
            else:
                expected_doc_ids = fb_docs

            question_id = str(payload.get("question_id") or payload.get("financebench_id") or f"line_{line_number}")
            gold_answer = str(
                payload["gold_answer"]
                if "gold_answer" in payload and payload["gold_answer"] is not None
                else (payload.get("answer") or "")
            )

            records.append(
                QuestionRecord(
                    question_id=question_id,
                    question_type=str(payload.get("question_type") or ""),
                    source_types=[str(item) for item in payload.get("source_types", [])],
                    question=str(payload.get("question") or ""),
                    gold_answer=gold_answer,
                    expected_doc_ids=expected_doc_ids,
                    answer_facts=[str(item) for item in payload.get("answer_facts", [])],
                    raw=payload,
                    expected_evidence_pages=fb_pages,
                    justification=str(payload.get("justification") or ""),
                    company=str(payload.get("company") or ""),
                    question_reasoning=str(payload.get("question_reasoning") or ""),
                )
            )

    return records


def source_type_matches(
        record_source_types: list[str],
        wanted_source_types: set[str] | None,
        match_mode: str,
) -> bool:
    if not wanted_source_types:
        return True

    record_types = set(record_source_types)
    if match_mode == "all":
        return wanted_source_types.issubset(record_types)
    if match_mode == "exact":
        return record_types == wanted_source_types

    return bool(record_types & wanted_source_types)


def filter_questions(
        records: Iterable[QuestionRecord],
        source_types: set[str] | None,
        source_match: str,
        question_types: set[str] | None,
        limit: int | None,
        companies: set[str] | None = None,
) -> list[QuestionRecord]:
    filtered: list[QuestionRecord] = []
    wanted_companies = {c.strip().lower() for c in companies if c.strip()} if companies else None

    for record in records:
        if not source_type_matches(record.source_types, source_types, source_match):
            continue
        if question_types and record.question_type not in question_types:
            continue
        if wanted_companies and record.company.strip().lower() not in wanted_companies:
            continue

        filtered.append(record)
        if limit is not None and len(filtered) >= limit:
            break

    return filtered


def extract_dataset_doc_id(chunk: Chunk) -> str:
    candidates = [
        str(chunk.metadata.get("dataset_doc_id", "")),
        str(chunk.metadata.get("doc_id", "")),
        str(chunk.metadata.get("source_relative_path", "")),
        str(chunk.metadata.get("source_path", "")),
    ]

    for candidate in candidates:
        match = DATASET_DOC_ID_PATTERN.search(candidate)
        if match:
            return match.group(1)

    return str(chunk.metadata.get("doc_id", ""))


def unique_in_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []

    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)

    return result


def expected_doc_rank(context_payloads: list[dict[str, Any]], expected_doc_ids: set[str]) -> int | None:
    expected_lower = {str(d).strip().lower() for d in expected_doc_ids if str(d).strip()}
    return next(
        (
            context["rank"]
            for context in context_payloads
            if str(context["doc_id"]).strip().lower() in expected_lower
        ),
        None,
    )


def retrieval_doc_ids(context_payloads: list[dict[str, Any]]) -> list[str]:
    return unique_in_order(
        str(context["doc_id"]) for context in context_payloads
    )


def normalize_answer(value: str) -> str:
    lowered = value.lower()
    without_punctuation = lowered.translate(str.maketrans("", "", string.punctuation))
    return " ".join(without_punctuation.split())


def build_context_payload(
        contexts: list[tuple[Chunk, float]],
        include_context_text: bool,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []

    for rank, (chunk, score) in enumerate(contexts, start=1):
        context_payload: dict[str, Any] = {
            "rank": rank,
            "score": score,
            "doc_id": extract_dataset_doc_id(chunk),
            "source_type": chunk.metadata.get("source_type"),
            "folder_path": chunk.metadata.get("folder_path"),
            "source_path": chunk.metadata.get("source_path"),
            "source_relative_path": chunk.metadata.get("source_relative_path"),
            "title": chunk.title,
            "chunk_index": chunk.index,
        }
        for extra_key in ("page", "page_start", "page_end", "company", "doc_type", "doc_period"):
            if chunk.metadata.get(extra_key):
                context_payload[extra_key] = chunk.metadata[extra_key]
        if include_context_text:
            context_payload["text"] = chunk.text
        else:
            context_payload["text_preview"] = chunk.text[:500]

        payloads.append(context_payload)

    return payloads


def evaluate_retrieval_question(
        record: QuestionRecord,
        retriever: Retriever,
        bm25_top_k: int,
        vector_top_k: int,
        top_k: int,
        include_context_text: bool,
        reranker: BGEReranker | None = None,
        rrf_top_k: int | None = None,
) -> dict[str, Any]:
    rrf_k = max(top_k, rrf_top_k or CONFIG.rrf_top_k) if reranker is not None else top_k
    stages = retriever.search_with_stages(
        query=record.question,
        bm25_top_k=bm25_top_k,
        vector_top_k=vector_top_k,
        rrf_top_k=rrf_k,
    )
    result: dict[str, Any] = {
        "question_id": record.question_id,
        "question_type": record.question_type,
        "source_types": record.source_types,
        "question": record.question,
        "expected_doc_ids": record.expected_doc_ids,
        "top_k": top_k,
    }
    if record.company:
        result["company"] = record.company
    if record.expected_evidence_pages:
        result["expected_evidence_pages"] = record.expected_evidence_pages

    stage_pairs: list[tuple[str, list[tuple[Chunk, float]]]] = [
        ("bm25", stages.bm25_results),
        ("vector", stages.vector_results),
        ("rrf", stages.candidates),
    ]
    if reranker is not None:
        reranked = reranker.rerank(record.question, stages.candidates, top_k=top_k)
        stage_pairs.append(("final", reranked))

    for name, chunks in stage_pairs:
        payload = build_context_payload(chunks[:top_k], include_context_text)
        rank = expected_doc_rank(payload, set(record.expected_doc_ids))
        all_recall, all_hit = compute_doc_recall(retrieval_doc_ids(payload), record.expected_doc_ids)
        result[name] = payload
        result[f"{name}_rank"] = rank
        result[f"{name}_hit"] = rank is not None
        result[f"{name}_all_doc_recall"] = all_recall
        result[f"{name}_all_doc_hit"] = all_hit
        result[f"{name}_mrr"] = compute_mrr(rank)
        if record.expected_evidence_pages:
            p_recall, p_all_hit, p_rank = compute_page_recall(payload, record.expected_evidence_pages)
            result[f"{name}_page_recall"] = p_recall
            result[f"{name}_page_hit"] = p_rank is not None
            result[f"{name}_page_all_hit"] = p_all_hit
            result[f"{name}_page_rank"] = p_rank
            result[f"{name}_page_mrr"] = compute_mrr(p_rank)
    return result


def summarize_retrieval_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    summary: dict[str, Any] = {"total": total, "top_k": results[0]["top_k"] if total else None}
    stages = ["bm25", "vector", "rrf"]
    if any("final_hit" in r for r in results):
        stages.append("final")
    for stage in stages:
        summary[f"{stage}_hit_rate"] = sum(result[f"{stage}_hit"] for result in results) / total if total else 0.0
        recalls = [r[f"{stage}_all_doc_recall"] for r in results if r.get(f"{stage}_all_doc_recall") is not None]
        if recalls:
            summary[f"{stage}_all_doc_recall"] = sum(recalls) / len(recalls)
        mrrs = [r[f"{stage}_mrr"] for r in results if r.get(f"{stage}_mrr") is not None]
        if mrrs:
            summary[f"{stage}_mrr"] = sum(mrrs) / len(mrrs)
        page_recalls = [r[f"{stage}_page_recall"] for r in results if r.get(f"{stage}_page_recall") is not None]
        if page_recalls:
            summary[f"{stage}_page_recall"] = sum(page_recalls) / len(page_recalls)
        page_hits = [r[f"{stage}_page_hit"] for r in results if r.get(f"{stage}_page_hit") is not None]
        if page_hits:
            summary[f"{stage}_page_hit_rate"] = sum(1 for h in page_hits if h) / len(page_hits)
        page_all_hits = [r[f"{stage}_page_all_hit"] for r in results if r.get(f"{stage}_page_all_hit") is not None]
        if page_all_hits:
            summary[f"{stage}_page_all_hit_rate"] = sum(1 for h in page_all_hits if h) / len(page_all_hits)
        page_mrrs = [r[f"{stage}_page_mrr"] for r in results if r.get(f"{stage}_page_mrr") is not None]
        if page_mrrs:
            summary[f"{stage}_page_mrr"] = sum(page_mrrs) / len(page_mrrs)
    return summary


def _finalize_evaluation_result(
    *,
    record: QuestionRecord,
    mode: str,
    answer: str,
    bm25_payloads: list[dict[str, Any]],
    vector_payloads: list[dict[str, Any]],
    rrf_payloads: list[dict[str, Any]],
    context_payloads: list[dict[str, Any]],
    grader: FactGrader | None,
    latency_ms: float,
    agent_trace: dict[str, Any] | None = None,
    judge_contexts: list[dict[str, Any]] | None = None,
) -> EvaluationResult:
    expected_doc_ids = set(record.expected_doc_ids)
    bm25_retrieved_doc_ids = retrieval_doc_ids(bm25_payloads)
    bm25_retrieval_rank = expected_doc_rank(bm25_payloads, expected_doc_ids)
    vector_retrieved_doc_ids = retrieval_doc_ids(vector_payloads)
    vector_retrieval_rank = expected_doc_rank(vector_payloads, expected_doc_ids)
    rrf_retrieved_doc_ids = retrieval_doc_ids(rrf_payloads)
    rrf_retrieval_rank = expected_doc_rank(rrf_payloads, expected_doc_ids)
    retrieved_doc_ids = retrieval_doc_ids(context_payloads)
    retrieval_rank = expected_doc_rank(context_payloads, expected_doc_ids)

    all_doc_recall, all_doc_hit = compute_doc_recall(retrieved_doc_ids, record.expected_doc_ids)
    mrr = compute_mrr(retrieval_rank)
    bm25_page_recall, _, _ = compute_page_recall(bm25_payloads, record.expected_evidence_pages)
    vector_page_recall, _, _ = compute_page_recall(vector_payloads, record.expected_evidence_pages)
    rrf_page_recall, _, _ = compute_page_recall(rrf_payloads, record.expected_evidence_pages)
    page_recall, page_all_hit, page_rank = compute_page_recall(context_payloads, record.expected_evidence_pages)
    page_hit = (page_rank is not None) if record.expected_evidence_pages else None
    page_mrr = compute_mrr(page_rank) if record.expected_evidence_pages else None
    normalized_answer = normalize_answer(answer)
    normalized_gold = normalize_answer(record.gold_answer)

    grade = (
        grader.grade(
            question=record.question,
            question_type=record.question_type,
            answer=answer,
            gold_answer=record.gold_answer,
            answer_facts=record.answer_facts,
            expected_doc_ids=record.expected_doc_ids,
            contexts=judge_contexts if judge_contexts is not None else context_payloads,
            justification=record.justification,
        )
        if grader is not None
        else {
            "grader": "none",
            "abstained": False,
            "abstention_correct": None,
            "answer_correct": None,
            "fact_verdicts": [],
            "fact_recall": None,
            "faithfulness_score": None,
            "conflict_resolved": None,
        }
    )

    provisional = {
        "question_type": record.question_type,
        "expected_doc_ids": record.expected_doc_ids,
        "retrieved_doc_ids": retrieved_doc_ids,
        "retrieval_hit": retrieval_rank is not None,
        "rrf_retrieval_hit": rrf_retrieval_rank is not None,
        "all_doc_recall": all_doc_recall,
        "answer": answer,
        "mode": mode,
        "agent_trace": agent_trace,
        **grade,
    }
    failure_mode = classify_failure(provisional)

    return EvaluationResult(
        question_id=record.question_id,
        question_type=record.question_type,
        source_types=record.source_types,
        question=record.question,
        answer=answer,
        gold_answer=record.gold_answer,
        answer_facts=record.answer_facts,
        expected_doc_ids=record.expected_doc_ids,
        bm25_retrieved_doc_ids=bm25_retrieved_doc_ids,
        bm25_retrieval_hit=bm25_retrieval_rank is not None,
        bm25_retrieval_rank=bm25_retrieval_rank,
        vector_retrieved_doc_ids=vector_retrieved_doc_ids,
        vector_retrieval_hit=vector_retrieval_rank is not None,
        vector_retrieval_rank=vector_retrieval_rank,
        rrf_retrieved_doc_ids=rrf_retrieved_doc_ids,
        rrf_retrieval_hit=rrf_retrieval_rank is not None,
        rrf_retrieval_rank=rrf_retrieval_rank,
        retrieved_doc_ids=retrieved_doc_ids,
        retrieval_hit=retrieval_rank is not None,
        retrieval_rank=retrieval_rank,
        exact_match=normalized_answer == normalized_gold,
        gold_answer_in_answer=bool(normalized_gold and normalized_gold in normalized_answer),
        contexts=context_payloads,
        mode=mode,
        all_doc_recall=all_doc_recall,
        all_doc_hit=all_doc_hit,
        mrr=mrr,
        grader=str(grade.get("grader", "none")),
        abstained=bool(grade.get("abstained", False)),
        abstention_correct=grade.get("abstention_correct"),
        fact_verdicts=list(grade.get("fact_verdicts", [])),
        fact_recall=grade.get("fact_recall"),
        faithfulness_score=grade.get("faithfulness_score"),
        conflict_resolved=grade.get("conflict_resolved"),
        failure_mode=failure_mode,
        latency_ms=round(latency_ms, 2),
        agent_trace=agent_trace,
        judge_rationale=grade.get("judge_rationale"),
        judge_error=grade.get("judge_error"),
        company=record.company,
        justification=record.justification,
        expected_evidence_pages=record.expected_evidence_pages,
        answer_correct=grade.get("answer_correct"),
        bm25_page_recall=bm25_page_recall,
        vector_page_recall=vector_page_recall,
        rrf_page_recall=rrf_page_recall,
        page_recall=page_recall,
        page_hit=page_hit,
        page_all_hit=page_all_hit,
        page_rank=page_rank,
        page_mrr=page_mrr,
    )


def evaluate_question(
        record: QuestionRecord,
        retriever: Retriever,
        reranker: BGEReranker | None,
        generator: Generator,
        bm25_top_k: int,
        vector_top_k: int,
        rrf_top_k: int,
        context_top_k: int,
        include_context_text: bool,
        grader: FactGrader | None = None,
) -> EvaluationResult:
    started = time.perf_counter()
    print(f"[eval] retrieving {record.question_id}", flush=True)
    rewritten_queries = generator.rewrite_queries(record.question)
    stage_results = retriever.search_with_stages(
        query=record.question,
        query_variants=rewritten_queries,
        bm25_top_k=bm25_top_k,
        vector_top_k=vector_top_k,
        rrf_top_k=rrf_top_k,
    )
    candidates = stage_results.candidates
    print(
        f"[eval] {record.question_id}: candidates "
        f"bm25={len(stage_results.bm25_results)}, "
        f"vector={len(stage_results.vector_results)}, merged={len(candidates)}",
        flush=True,
    )
    contexts = (
        reranker.rerank(record.question, candidates, top_k=context_top_k)
        if CONFIG.rerank_enabled and reranker is not None
        else candidates[:context_top_k]
    )
    print(f"[eval] {record.question_id}: generating answer from {len(contexts)} contexts", flush=True)
    answer = generator.generate(record.question, contexts)
    latency_ms = (time.perf_counter() - started) * 1000.0

    bm25_payloads = build_context_payload(stage_results.bm25_results, include_context_text=False)
    vector_payloads = build_context_payload(stage_results.vector_results, include_context_text=False)
    rrf_payloads = build_context_payload(candidates, include_context_text=False)
    context_payloads = build_context_payload(contexts, include_context_text)
    judge_context_payloads = (
        context_payloads
        if include_context_text
        else build_context_payload(contexts, include_context_text=True)
    )

    result = _finalize_evaluation_result(
        record=record,
        mode="rag",
        answer=answer,
        bm25_payloads=bm25_payloads,
        vector_payloads=vector_payloads,
        rrf_payloads=rrf_payloads,
        context_payloads=context_payloads,
        judge_contexts=judge_context_payloads,
        grader=grader,
        latency_ms=latency_ms,
    )
    print(
        f"[eval] {record.question_id}: "
        f"bm25_hit={result.bm25_retrieval_hit} "
        f"vector_hit={result.vector_retrieval_hit} "
        f"rrf_hit={result.rrf_retrieval_hit} "
        f"final_hit={result.retrieval_hit} "
        f"final_rank={result.retrieval_rank} "
        f"fact_recall={result.fact_recall} "
        f"failure={result.failure_mode}",
        flush=True,
    )
    return result


def evaluate_agent_question(
        record: QuestionRecord,
        retriever: Retriever,
        reranker: BGEReranker | None,
        generator: Generator | None,
        bm25_top_k: int,
        vector_top_k: int,
        rrf_top_k: int,
        context_top_k: int,
        max_searches: int,
        include_context_text: bool,
        grader: FactGrader | None = None,
        rewrite_in_agent: bool = False,
        agent_workflow: bool = False,
        rerank_min_score: float | None = None,
        rerank_cliff_ratio: float | None = None,
        extractive_compression: bool | None = None,
) -> EvaluationResult:
    started = time.perf_counter()
    print(f"[eval-agent] running {record.question_id} (max_searches={max_searches})", flush=True)

    effective_min_score = CONFIG.agent_rerank_min_score if rerank_min_score is None else rerank_min_score
    effective_cliff_ratio = CONFIG.agent_rerank_cliff_ratio if rerank_cliff_ratio is None else rerank_cliff_ratio
    effective_protect_top_k = CONFIG.agent_rerank_protect_top_k
    enable_extractive = (
        CONFIG.agent_extractive_compression
        if extractive_compression is None
        else extractive_compression
    )
    retriever_lock = threading.Lock()
    local_rerank_lock = threading.Lock()
    all_bm25: list[tuple[Chunk, float]] = []
    all_vector: list[tuple[Chunk, float]] = []
    all_rrf: list[tuple[Chunk, float]] = []
    all_final: list[tuple[Chunk, float]] = []
    seen_final_ids: set[str] = set()
    chunks_by_loc: dict[tuple[str, int], tuple[Chunk, float]] = {}

    def _record_final(chunks_with_scores: list[tuple[Chunk, float]]) -> None:
        for ch, sc in chunks_with_scores:
            doc_key = extract_dataset_doc_id(ch)
            loc_key = (doc_key, ch.index)
            prev = chunks_by_loc.get(loc_key)
            if prev is None or sc > prev[1]:
                chunks_by_loc[loc_key] = (ch, sc)
            cid = ch.metadata.get("chunk_id") or f"{doc_key}:{ch.index}"
            if cid not in seen_final_ids:
                seen_final_ids.add(cid)
                all_final.append((ch, sc))

    def search_tool(
        query: str,
        *,
        top_k: int | None = None,
        bm25_top_k: int | None = None,
        vector_top_k: int | None = None,
        rrf_top_k: int | None = None,
        **filters: Any,
    ) -> str:
        del bm25_top_k, vector_top_k, rrf_top_k  # respect evaluator-configured stage top_k
        variants = generator.rewrite_queries(query) if (rewrite_in_agent and generator is not None) else None
        effective_k = top_k if top_k is not None else context_top_k
        cleaned_filters = {k: v for k, v in filters.items() if k in _SEARCH_FILTER_KEYS and v}

        with retriever_lock:
            stages = retriever.search_with_stages(
                query=query,
                query_variants=variants,
                bm25_top_k=outer_bm25_top_k,
                vector_top_k=outer_vector_top_k,
                rrf_top_k=outer_rrf_top_k,
                **cleaned_filters,
            )
            all_bm25.extend(stages.bm25_results)
            all_vector.extend(stages.vector_results)
            all_rrf.extend(stages.candidates)

        contexts = _rerank_candidates_with_scores(
            reranker if CONFIG.rerank_enabled else None,
            query,
            stages.candidates,
            top_k=effective_k,
            min_score=effective_min_score,
            cliff_ratio=effective_cliff_ratio,
            protect_top_k=effective_protect_top_k,
            local_rerank_lock=local_rerank_lock,
        )

        with retriever_lock:
            _record_final(contexts)

        if not contexts:
            return "NO_RELEVANT_CHUNKS"
        return json.dumps(
            [format_chunk_for_agent(chunk, calibrated_score=score) for chunk, score in contexts],
            ensure_ascii=False,
        )

    outer_bm25_top_k = bm25_top_k
    outer_vector_top_k = vector_top_k
    outer_rrf_top_k = rrf_top_k
    search_tool.embedder = getattr(retriever, "embedder", None)  # type: ignore[attr-defined]
    search_tool._embedder_lock = retriever_lock  # type: ignore[attr-defined]

    read_tool = None
    if hasattr(retriever, "get_document_chunks"):
        def _read_surrounding(doc_id: str, start_index: int, end_index: int) -> str:
            with retriever_lock:
                chunks = retriever.get_document_chunks(doc_id, start_index=start_index, end_index=end_index)
                _record_final([(ch, 0.0) for ch in chunks])
            if not chunks:
                return "NO_SURROUNDING_CHUNKS"
            return json.dumps([format_chunk_for_agent(ch) for ch in chunks], ensure_ascii=False)

        read_tool = _read_surrounding

    if agent_workflow:
        trace = run_agentic_rag(
            record.question,
            search_tool,
            read_chunks=read_tool,
            max_searches=max_searches,
            allow_clarification=False,
            enable_compression=enable_extractive,
        )
    else:
        trace = run_agent(
            record.question,
            search_tool,
            max_searches=max_searches,
            read_chunks=read_tool,
            enable_compression=enable_extractive,
        )
    latency_ms = (time.perf_counter() - started) * 1000.0

    # Map Stage 4 final curated evidence back to full original Chunk objects for accurate
    # doc/page recall and uncompressed Faithfulness Judge evaluation.
    final_contexts: list[tuple[Chunk, float]] = []
    if trace.final_evidence:
        for ev in trace.final_evidence:
            matched = chunks_by_loc.get((ev.doc_id, ev.chunk_index))
            if matched is not None:
                final_contexts.append((matched[0], ev.calibrated_score))
            else:
                meta = {
                    "doc_id": ev.doc_id,
                    "chunk_index": ev.chunk_index,
                    **ev.metadata,
                }
                if ev.page:
                    meta.setdefault("page", ev.page)
                if ev.source:
                    meta.setdefault("source_relative_path", ev.source)
                if ev.title:
                    meta.setdefault("title", ev.title)
                final_contexts.append((Chunk(text=ev.text, metadata=meta), ev.calibrated_score))
    else:
        final_contexts = list(all_final)

    context_payloads = build_context_payload(final_contexts, include_context_text)
    judge_context_payloads = (
        context_payloads
        if include_context_text
        else build_context_payload(final_contexts, include_context_text=True)
    )

    result = _finalize_evaluation_result(
        record=record,
        mode="agent",
        answer=trace.answer,
        bm25_payloads=build_context_payload(all_bm25, include_context_text=False),
        vector_payloads=build_context_payload(all_vector, include_context_text=False),
        rrf_payloads=build_context_payload(all_rrf, include_context_text=False),
        context_payloads=context_payloads,
        judge_contexts=judge_context_payloads,
        grader=grader,
        latency_ms=latency_ms,
        agent_trace=trace.to_dict(),
    )
    print(
        f"[eval-agent] {record.question_id}: complexity={trace.complexity} "
        f"fast_path={trace.used_fast_path} searches={trace.num_searches} "
        f"reads={trace.num_reads} stop={trace.stop_reason} "
        f"final_hit={result.retrieval_hit} fact_recall={result.fact_recall} "
        f"failure={result.failure_mode}",
        flush=True,
    )
    return result


def summarize_results(results: list[EvaluationResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "bm25_retrieval_hit_rate": 0.0,
            "vector_retrieval_hit_rate": 0.0,
            "rrf_retrieval_hit_rate": 0.0,
            "retrieval_hit_rate": 0.0,
            "exact_match_rate": 0.0,
            "gold_answer_in_answer_rate": 0.0,
        }

    bm25_retrieval_hits = sum(1 for result in results if result.bm25_retrieval_hit)
    vector_retrieval_hits = sum(1 for result in results if result.vector_retrieval_hit)
    rrf_retrieval_hits = sum(1 for result in results if result.rrf_retrieval_hit)
    retrieval_hits = sum(1 for result in results if result.retrieval_hit)
    exact_matches = sum(1 for result in results if result.exact_match)
    gold_contains = sum(1 for result in results if result.gold_answer_in_answer)
    harness = summarize_harness_results([r.to_dict() for r in results])

    return {
        "total": total,
        "bm25_retrieval_hits": bm25_retrieval_hits,
        "bm25_retrieval_hit_rate": bm25_retrieval_hits / total,
        "vector_retrieval_hits": vector_retrieval_hits,
        "vector_retrieval_hit_rate": vector_retrieval_hits / total,
        "rrf_retrieval_hits": rrf_retrieval_hits,
        "rrf_retrieval_hit_rate": rrf_retrieval_hits / total,
        "retrieval_hits": retrieval_hits,
        "retrieval_hit_rate": retrieval_hits / total,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / total,
        "gold_answer_in_answer": gold_contains,
        "gold_answer_in_answer_rate": gold_contains / total,
        "all_doc_recall": harness.get("all_doc_recall"),
        "page_recall": harness.get("page_recall"),
        "page_hit_rate": harness.get("page_hit_rate"),
        "final_mrr": harness.get("final_mrr"),
        "accuracy": harness.get("accuracy"),
        "fact_recall_mean": harness.get("fact_recall_mean"),
        "faithfulness_mean": harness.get("faithfulness_mean"),
        "pass_rate": harness.get("pass_rate"),
        "harness": harness,
    }


def write_jsonl(path: Path, results: list[EvaluationResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")


def markdown_escape(value: str) -> str:
    return value.replace("|", "\\|")


def format_markdown_result(result: EvaluationResult) -> list[str]:
    return [
        f"### {result.question_id}",
        "",
        f"- Mode: {result.mode}",
        f"- Question type: {result.question_type}",
        f"- Source types: {', '.join(result.source_types)}",
        f"- Failure mode: `{result.failure_mode}`",
        f"- Fact recall: {result.fact_recall}",
        f"- All-doc recall: {result.all_doc_recall}",
        f"- BM25 retrieval hit: {result.bm25_retrieval_hit}",
        f"- BM25 retrieval rank: {result.bm25_retrieval_rank}",
        f"- Vector retrieval hit: {result.vector_retrieval_hit}",
        f"- Vector retrieval rank: {result.vector_retrieval_rank}",
        f"- RRF retrieval hit: {result.rrf_retrieval_hit}",
        f"- RRF retrieval rank: {result.rrf_retrieval_rank}",
        f"- Retrieval hit: {result.retrieval_hit}",
        f"- Retrieval rank: {result.retrieval_rank}",
        f"- Expected doc ids: {', '.join(result.expected_doc_ids)}",
        f"- BM25 retrieved doc ids: {', '.join(result.bm25_retrieved_doc_ids)}",
        f"- Vector retrieved doc ids: {', '.join(result.vector_retrieved_doc_ids)}",
        f"- RRF retrieved doc ids: {', '.join(result.rrf_retrieved_doc_ids)}",
        f"- Retrieved doc ids: {', '.join(result.retrieved_doc_ids)}",
        "",
        "**Question**",
        "",
        result.question,
        "",
        "**Answer**",
        "",
        result.answer,
        "",
        "**Golden Answer**",
        "",
        result.gold_answer,
        "",
    ]


def write_markdown(path: Path, results: list[EvaluationResult], summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RAG Evaluation",
        "",
        "## Summary",
        "",
        f"- Total: {summary['total']}",
        f"- BM25 retrieval hit rate: {summary['bm25_retrieval_hit_rate']:.2%}",
        f"- Vector retrieval hit rate: {summary['vector_retrieval_hit_rate']:.2%}",
        f"- RRF retrieval hit rate: {summary['rrf_retrieval_hit_rate']:.2%}",
        f"- Retrieval hit rate: {summary['retrieval_hit_rate']:.2%}",
        f"- Exact match rate: {summary['exact_match_rate']:.2%}",
        f"- Gold answer in answer rate: {summary['gold_answer_in_answer_rate']:.2%}",
        "",
        "## Results",
        "",
    ]

    for result in results:
        lines.extend(format_markdown_result(result))

    path.write_text("\n".join(lines), encoding="utf-8")


def format_retrieval_markdown_result(result: dict[str, Any]) -> list[str]:
    return [
        "",
        f"### {result['question_id']}",
        "",
        "```json",
        json.dumps(result, ensure_ascii=False, indent=2),
        "```",
    ]


def write_retrieval_markdown(path: Path, results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Retrieval Evaluation",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Results",
    ]
    for result in results:
        lines.extend(format_retrieval_markdown_result(result))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG and Agent answers against all_documents/questions.jsonl."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_FILE,
        help=f"JSONL question file. Default: {DEFAULT_QUESTIONS_FILE}",
    )
    parser.add_argument(
        "--mode",
        choices=["rag", "agent", "retrieval_only"],
        default="rag",
        help="Evaluation mode: static rag, multi-step agent, or retrieval_only.",
    )
    parser.add_argument(
        "--grader",
        choices=["lexical", "llm", "none"],
        default="lexical",
        help="Answer fact-level grading strategy (default: lexical).",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=CONFIG.agent_max_searches,
        help=f"Agent mode search budget. Default: {CONFIG.agent_max_searches}.",
    )
    parser.add_argument(
        "--agent-workflow",
        action="store_true",
        help="In agent mode, enable full multi-stage query decomposition, parallel Map-Reduce sub-agents, and aggregation.",
    )
    parser.add_argument(
        "--backend",
        choices=["pickle", "milvus", "qdrant"],
        help=f"Override retriever vector store backend (default: {CONFIG.vector_store}).",
    )
    parser.add_argument("--collection", help="Override Milvus/Qdrant collection name.")
    parser.add_argument("--embedding-provider", help="Override dense embedding provider.")
    parser.add_argument("--embedding-model", help="Override dense embedding model.")
    parser.add_argument("--sparse-model", help="Override sparse embedding model.")
    parser.add_argument(
        "--format",
        choices=["jsonl", "markdown"],
        default="jsonl",
        help="Output format.",
    )
    parser.add_argument(
        "--source-types",
        nargs="*",
        help="Filter by source types. Accepts spaces or commas, for example: github slack, or github,slack.",
    )
    parser.add_argument(
        "--source-match",
        choices=["any", "all", "exact"],
        default="exact",
        help="How --source-types should match multi-source questions. Defaults to exact.",
    )
    parser.add_argument(
        "--question-types",
        nargs="*",
        help="Optional filter by question_type. Accepts spaces or commas.",
    )
    parser.add_argument(
        "--companies",
        nargs="*",
        help="Optional filter by FinanceBench company name. Accepts spaces or commas.",
    )
    parser.add_argument("--limit", type=int, help="Maximum number of questions to run.")
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Alias for --mode retrieval_only.",
    )
    parser.add_argument(
        "--with-rerank",
        action="store_true",
        help="In retrieval_only mode, also run the reranker and report final post-rerank Doc/Page Recall@top-k.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help=(
            "In retrieval-only mode, evaluate and output at most K chunks per stage (default: 5). "
            "Otherwise, an alias for --rrf-top-k."
        ),
    )
    parser.add_argument(
        "--bm25-top-k",
        type=int,
        default=CONFIG.bm25_top_k,
        help=f"Number of BM25 candidates to fuse with RRF. Default: {CONFIG.bm25_top_k}.",
    )
    parser.add_argument(
        "--vector-top-k",
        type=int,
        default=CONFIG.vector_top_k,
        help=f"Number of vector candidates to fuse with RRF. Default: {CONFIG.vector_top_k}.",
    )
    parser.add_argument(
        "--rrf-top-k",
        type=int,
        default=CONFIG.rrf_top_k,
        help=f"Number of fused RRF candidates to evaluate and pass to reranking. Default: {CONFIG.rrf_top_k}.",
    )
    parser.add_argument(
        "--context-top-k",
        type=int,
        default=None,
        help=(
            "Number of final contexts passed to the generator/agent and used for "
            f"retrieval_hit/retrieval_rank. Defaults to {CONFIG.agent_search_top_k} in agent mode "
            f"and {CONFIG.context_top_k} in rag mode."
        ),
    )
    parser.add_argument(
        "--include-context-text",
        action="store_true",
        help="Include full retrieved chunk text in the output instead of 500-character previews.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an interrupted JSONL evaluation run by appending remaining questions to an existing .jsonl file.",
    )
    return parser.parse_args()


def load_resumed_results(path: Path, retrieval_only: bool) -> tuple[list[Any], set[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Resume file not found: {path}")

    results: list[Any] = []
    completed_ids: set[str] = set()
    valid_fields = set(EvaluationResult.__dataclass_fields__.keys())
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
            if not isinstance(payload, dict) or "question_id" not in payload:
                raise ValueError(f"Invalid evaluation record on {path}:{line_number}")

            is_rag_record = "answer" in payload
            if retrieval_only and is_rag_record:
                raise ValueError(f"Cannot resume RAG results in --retrieval-only mode: {path}")
            if not retrieval_only and not is_rag_record:
                raise ValueError(f"Cannot resume retrieval-only results in RAG mode: {path}")

            qid = str(payload["question_id"])
            if qid in completed_ids:
                continue
            completed_ids.add(qid)
            if retrieval_only:
                results.append(payload)
            else:
                filtered_payload = {k: v for k, v in payload.items() if k in valid_fields}
                results.append(EvaluationResult(**filtered_payload))

    return results, completed_ids


def _instantiate_retriever(args: argparse.Namespace) -> Retriever:
    kwargs: dict[str, Any] = {}
    if getattr(args, "backend", None):
        kwargs["backend"] = args.backend
    if getattr(args, "collection", None):
        kwargs["collection_name"] = args.collection
    if getattr(args, "embedding_provider", None):
        kwargs["embedding_provider"] = args.embedding_provider
    if getattr(args, "embedding_model", None):
        kwargs["embedding_model"] = args.embedding_model
    if getattr(args, "sparse_model", None):
        kwargs["sparse_model"] = args.sparse_model
    return Retriever(**kwargs) if kwargs else Retriever()


def main() -> None:
    args = parse_args()
    mode = "retrieval_only" if args.retrieval_only else args.mode
    retrieval_only = mode == "retrieval_only"

    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.bm25_top_k <= 0 or args.vector_top_k <= 0:
        raise ValueError("--bm25-top-k and --vector-top-k must be positive")
    effective_context_top_k = (
        args.context_top_k
        if args.context_top_k is not None
        else (CONFIG.agent_search_top_k if mode == "agent" else CONFIG.context_top_k)
    )
    if args.rrf_top_k <= 0 or effective_context_top_k <= 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("--rrf-top-k, --context-top-k and --limit must be positive")
    if args.resume is not None and args.format != "jsonl":
        raise ValueError("--resume only supports jsonl format")

    if args.resume is not None:
        resumed_results, completed_ids = load_resumed_results(args.resume, retrieval_only)
    else:
        resumed_results, completed_ids = [], set()

    print(f"[eval] loading questions from {args.questions}", flush=True)
    records = load_questions(args.questions)
    print(f"[eval] loaded {len(records)} questions", flush=True)
    source_types = split_filter_values(args.source_types)
    question_types = split_filter_values(args.question_types)
    companies = split_filter_values(args.companies)
    filtered_records = filter_questions(
        records=records,
        source_types=source_types,
        source_match=args.source_match,
        question_types=question_types,
        limit=args.limit,
        companies=companies,
    )

    if not filtered_records:
        raise RuntimeError("No questions matched the requested filters.")
    remaining_records = [record for record in filtered_records if record.question_id not in completed_ids]
    if args.resume is not None:
        print(
            f"[eval] resuming from {args.resume}: {len(resumed_results)} completed, "
            f"{len(remaining_records)} remaining of {len(filtered_records)} matched",
            flush=True,
        )
    else:
        print(f"[eval] evaluating {len(filtered_records)} questions (mode={mode}, grader={args.grader})", flush=True)

    print("[eval] loading retriever/index", flush=True)
    retriever = _instantiate_retriever(args)
    if args.resume is not None:
        output = args.resume
        output.parent.mkdir(parents=True, exist_ok=True)
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        output = OUTPUT_DIR / f"{run_name}.{'md' if args.format == 'markdown' else 'jsonl'}"

    backend_name = getattr(retriever, "backend", "pickle")
    if hasattr(retriever, "store"):
        store_stats = retriever.store.stats()
        indexed_document_count = None
        indexed_chunk_count = store_stats.get("row_count", 0)
        indexed_documents_list = None
    elif backend_name == "qdrant" and hasattr(retriever, "qdrant"):
        qdrant_stats = retriever.qdrant.stats()
        indexed_document_count = None
        indexed_chunk_count = qdrant_stats.get("row_count", 0)
        indexed_documents_list = None
    elif backend_name == "milvus" and hasattr(retriever, "milvus"):
        milvus_stats = retriever.milvus.stats()
        indexed_document_count = None
        indexed_chunk_count = milvus_stats.get("row_count", 0)
        indexed_documents_list = None
    else:
        documents = {}
        for chunk in getattr(retriever, "chunks", []):
            path = chunk.metadata.get("source_relative_path") or chunk.metadata.get("source_path")
            doc_id = extract_dataset_doc_id(chunk)
            key = (str(path or ""), doc_id)
            documents[key] = {"doc_id": doc_id, "path": path, "source_type": chunk.metadata.get("source_type")}
        indexed_document_count = len(documents)
        indexed_chunk_count = len(getattr(retriever, "chunks", []))
        indexed_documents_list = sorted(
            documents.values(),
            key=lambda item: (str(item["path"] or ""), item["doc_id"]),
        )

    top_k = args.top_k if args.top_k is not None else 5
    scope: dict[str, Any] = {
        "mode": mode,
        "backend": backend_name,
        "grader": None if retrieval_only else args.grader,
        "questions_file": str(args.questions.resolve()),
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "question_count": len(filtered_records),
        "question_ids": [record.question_id for record in filtered_records],
        "filters": {
            "source_types": sorted(source_types) if source_types else None,
            "source_match": args.source_match,
            "question_types": sorted(question_types) if question_types else None,
            "limit": args.limit,
        },
        "indexed_document_count": indexed_document_count,
        "indexed_chunk_count": indexed_chunk_count,
        "hit_unit": "document",
        "hit_definition": "Any expected document ID occurs among the evaluated chunks; rank counts chunks. All-doc recall measures fraction of expected_doc_ids retrieved.",
        "rerank_enabled": bool(
            (not retrieval_only and CONFIG.rerank_enabled)
            or (retrieval_only and args.with_rerank and CONFIG.rerank_enabled)
        ),
        "query_rewriting_enabled": mode == "rag",
        "candidate_top_k": {
            "bm25": args.bm25_top_k,
            "vector": args.vector_top_k,
            "rrf": top_k if retrieval_only else (args.top_k or args.rrf_top_k),
        },
        "rrf_weights": {
            "bm25": CONFIG.rrf_bm25_weight,
            "vector": CONFIG.rrf_vector_weight,
        },
        "evaluated_top_k": {
            "bm25": top_k if retrieval_only else None,
            "vector": top_k if retrieval_only else None,
            "rrf": top_k if retrieval_only else (args.top_k or args.rrf_top_k),
            "final": None if retrieval_only else effective_context_top_k,
        },
    }
    if mode == "agent":
        scope["agent_pipeline"] = "4_stage_state_machine"
        if CONFIG.rerank_enabled:
            scope["agent_rerank_cutoff"] = {
                "min_score": CONFIG.agent_rerank_min_score,
                "cliff_ratio": CONFIG.agent_rerank_cliff_ratio,
                "protect_top_k": CONFIG.agent_rerank_protect_top_k,
            }
        scope["agent_extractive_compression"] = {
            "enabled": CONFIG.agent_extractive_compression,
            "min_sim": CONFIG.agent_compress_min_sim,
            "window": CONFIG.agent_compress_window,
        }
    if indexed_documents_list is not None:
        scope["indexed_documents"] = indexed_documents_list

    if retrieval_only or not remaining_records:
        reranker = (
            BGEReranker()
            if (retrieval_only and args.with_rerank and remaining_records and CONFIG.rerank_enabled)
            else None
        )
        generator = None
        grader = None
    else:
        print("[eval] loading reranker" if CONFIG.rerank_enabled else "[eval] reranker disabled", flush=True)
        reranker = BGEReranker() if CONFIG.rerank_enabled else None
        if mode == "rag" or args.grader == "llm":
            print("[eval] loading generator", flush=True)
            generator = Generator()
        else:
            generator = None
        grader = FactGrader(mode=args.grader, generator=generator)

    rrf_top_k = args.top_k if args.top_k is not None else args.rrf_top_k
    results: list[Any] = list(resumed_results)
    summary: dict[str, Any] = {}
    if remaining_records:
        print(f"[eval] writing {args.format} results to {output} (streaming per record)", flush=True)
    try:
        if remaining_records:
            open_mode = "a" if args.resume is not None else "w"
            needs_leading_newline = (
                args.resume is not None
                and output.stat().st_size > 0
                and not output.read_bytes().endswith(b"\n")
            )
            offset = len(filtered_records) - len(remaining_records)
            with output.open(open_mode, encoding="utf-8") as file:
                if needs_leading_newline:
                    file.write("\n")
                if args.format == "markdown":
                    header = (
                        "# Retrieval Evaluation\n\n## Results\n"
                        if retrieval_only
                        else f"# {mode.upper()} Evaluation\n\n## Results\n\n"
                    )
                    file.write(header)
                    file.flush()

                for index, record in enumerate(remaining_records, start=offset + 1):
                    if retrieval_only:
                        print(f"[eval] progress {index}/{len(filtered_records)}: {record.question_id}", flush=True)
                        result = evaluate_retrieval_question(
                            record,
                            retriever,
                            args.bm25_top_k,
                            args.vector_top_k,
                            top_k,
                            args.include_context_text,
                            reranker=reranker,
                            rrf_top_k=args.rrf_top_k,
                        )
                    elif mode == "agent":
                        print(
                            f"[eval] progress {index}/{len(filtered_records)} "
                            f"({index / len(filtered_records) * 100:.1f}%): {record.question_id}",
                            flush=True,
                        )
                        result = evaluate_agent_question(
                            record=record,
                            retriever=retriever,
                            reranker=reranker,
                            generator=generator,
                            bm25_top_k=args.bm25_top_k,
                            vector_top_k=args.vector_top_k,
                            rrf_top_k=rrf_top_k,
                            context_top_k=effective_context_top_k,
                            max_searches=args.max_searches,
                            include_context_text=args.include_context_text,
                            grader=grader,
                            agent_workflow=args.agent_workflow,
                        )
                    else:
                        print(
                            f"[eval] progress {index}/{len(filtered_records)} "
                            f"({index / len(filtered_records) * 100:.1f}%): {record.question_id}",
                            flush=True,
                        )
                        result = evaluate_question(
                            record=record,
                            retriever=retriever,
                            reranker=reranker,
                            generator=generator,
                            bm25_top_k=args.bm25_top_k,
                            vector_top_k=args.vector_top_k,
                            rrf_top_k=rrf_top_k,
                            context_top_k=effective_context_top_k,
                            include_context_text=args.include_context_text,
                            grader=grader,
                        )

                    results.append(result)
                    if args.format == "jsonl":
                        payload = result if retrieval_only else result.to_dict()
                        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    else:
                        md_lines = (
                            format_retrieval_markdown_result(result)
                            if retrieval_only
                            else format_markdown_result(result)
                        )
                        file.write("\n".join(md_lines) + "\n")
                    file.flush()
    finally:
        if results:
            summary = summarize_retrieval_results(results) if retrieval_only else summarize_results(results)
            if args.format == "markdown":
                if retrieval_only:
                    write_retrieval_markdown(output, results, summary)
                else:
                    write_markdown(output, results, summary)
            summary_payload = {**scope, "metrics": summary}
            if not retrieval_only and "harness" in summary:
                summary_payload["harness"] = summary["harness"]
                if args.format == "jsonl":
                    harness_md = format_harness_report_markdown(
                        summary["harness"],
                        title=f"Harness Report ({mode}, {output.name})",
                    )
                    output.with_suffix(".harness.md").write_text(harness_md, encoding="utf-8")
            output.with_suffix(".summary.json").write_text(
                json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved {len(results)} results to {output}")


if __name__ == "__main__":
    main()
