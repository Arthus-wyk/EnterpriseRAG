from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
import inspect
import json
import re
import threading
import time
from typing import Any

from ..config import CONFIG
from ..models import Chunk
from ..retrieval.compressor import compress_chunks
from ..retrieval.reranker import BGEReranker
from ..retrieval.retriever import Retriever
from .agent_prompts import (
    CONVERSATION_SUMMARY_PROMPT,
    STAGE3_SUFFICIENCY_JUDGE_PROMPT,
    STAGE4_FINAL_SYNTHESIS_PROMPT,
    build_stage1_planner_prompt,
)
from .chat_client import chat_completion
from .generator import Generator

GICS_SECTORS = (
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Utilities",
)
_GICS_SECTOR_BY_LOWER = {sector.casefold(): sector for sector in GICS_SECTORS}
DEFAULT_SURROUNDING_RADIUS = 2

_SEARCH_FILTER_KEYS = ("gics_sector",)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_TOOL_CALL_TAG_RE = re.compile(r"</?tool_call\b", re.IGNORECASE)
_IGNORED_TOOL_PREFIXES = (
    "Duplicate ",
    "Invalid ",
    "Unknown chunk_ref",
    "Search budget exhausted",
    "Unsupported tool",
    "NO_SURROUNDING_CHUNKS",
    "NO_RELEVANT_CHUNKS",
    "RETRIEVAL_ERROR:",
)


@dataclass(frozen=True)
class DifficultyProfile:
    complexity: str
    max_sub_questions: int
    bm25_top_k: int
    vector_top_k: int
    rrf_top_k: int
    k_sub: int
    k_final: int
    max_followup_rounds: int
    k_followup: int


DIFFICULTY_PROFILES: dict[str, DifficultyProfile] = {
    "L1": DifficultyProfile(
        complexity="L1",
        max_sub_questions=1,
        bm25_top_k=50,
        vector_top_k=50,
        rrf_top_k=30,
        k_sub=8,
        k_final=8,
        max_followup_rounds=1,
        k_followup=4,
    ),
    "L2": DifficultyProfile(
        complexity="L2",
        max_sub_questions=2,
        bm25_top_k=50,
        vector_top_k=50,
        rrf_top_k=30,
        k_sub=6,
        k_final=12,
        max_followup_rounds=2,
        k_followup=4,
    ),
    "L3": DifficultyProfile(
        complexity="L3",
        max_sub_questions=3,
        bm25_top_k=50,
        vector_top_k=50,
        rrf_top_k=30,
        k_sub=5,
        k_final=14,
        max_followup_rounds=2,
        k_followup=4,
    ),
}


@dataclass(frozen=True)
class SubQuestion:
    query: str
    gics_sector: str | None = None


@dataclass
class QueryAnalysis:
    is_clear: bool
    questions: list[str] = field(default_factory=list)
    clarification_needed: str = ""
    complexity: str = "L2"
    sub_questions: list[SubQuestion] = field(default_factory=list)
    degraded: bool = False


@dataclass
class EvidenceChunk:
    ref: str
    doc_id: str
    chunk_index: int
    text: str
    calibrated_score: float
    source_tag: str
    source_rank: int
    source: str = ""
    title: str = ""
    company: str = ""
    doc_type: str = ""
    page: str = ""
    doc_period: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    origin_tags: set[str] = field(default_factory=set)
    origin_ranks: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_tag:
            self.origin_tags.add(self.source_tag)
            self.origin_ranks.setdefault(self.source_tag, self.source_rank)

    def clone(self, *, ref: str | None = None, text: str | None = None) -> EvidenceChunk:
        return EvidenceChunk(
            ref=self.ref if ref is None else ref,
            doc_id=self.doc_id,
            chunk_index=self.chunk_index,
            text=self.text if text is None else text,
            calibrated_score=self.calibrated_score,
            source_tag=self.source_tag,
            source_rank=self.source_rank,
            source=self.source,
            title=self.title,
            company=self.company,
            doc_type=self.doc_type,
            page=self.page,
            doc_period=self.doc_period,
            metadata=dict(self.metadata),
            origin_tags=set(self.origin_tags),
            origin_ranks=dict(self.origin_ranks),
        )


class ChunkRefRegistry:
    """Session-scoped registry mapping short chunk refs (C1, C2, ...) to (doc_id, chunk_index)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ref_to_loc: dict[str, tuple[str, int]] = {}
        self._loc_to_ref: dict[tuple[str, int], str] = {}

    def clear(self) -> None:
        with self._lock:
            self._ref_to_loc.clear()
            self._loc_to_ref.clear()

    def register(self, doc_id: str, chunk_index: int) -> str:
        norm_doc = doc_id.strip()
        key = (norm_doc, int(chunk_index))
        with self._lock:
            existing = self._loc_to_ref.get(key)
            if existing is not None:
                return existing
            ref = f"C{len(self._ref_to_loc) + 1}"
            self._loc_to_ref[key] = ref
            self._ref_to_loc[ref] = key
            return ref

    def register_existing(self, ref: str, doc_id: str, chunk_index: int) -> str:
        norm_ref = (ref or "").strip().upper()
        norm_doc = doc_id.strip()
        idx = int(chunk_index)
        if not norm_ref or not norm_doc:
            return self.register(norm_doc, idx)
        key = (norm_doc, idx)
        with self._lock:
            if norm_ref not in self._ref_to_loc:
                self._ref_to_loc[norm_ref] = key
                self._loc_to_ref.setdefault(key, norm_ref)
            return norm_ref

    def resolve(self, ref: str) -> tuple[str, int] | None:
        norm_ref = (ref or "").strip().upper()
        if not norm_ref:
            return None
        with self._lock:
            return self._ref_to_loc.get(norm_ref)


_ACTIVE_CHUNK_REF_REGISTRY: ContextVar[ChunkRefRegistry | None] = ContextVar(
    "_ACTIVE_CHUNK_REF_REGISTRY",
    default=None,
)


@dataclass
class AgentTrace:
    answer: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    num_searches: int = 0
    num_reads: int = 0
    unique_queries: int = 0
    redundant_queries: int = 0
    compressions: int = 0
    used_fallback: bool = False
    budget_exhausted: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    needs_clarification: bool = False
    clarification_question: str = ""
    rewritten_questions: list[str] = field(default_factory=list)
    sub_traces: list[dict[str, Any]] = field(default_factory=list)
    complexity: str = "L2"
    used_fast_path: bool = False
    followup_rounds: int = 0
    stop_reason: str = ""
    error: str = ""
    final_evidence: list[EvidenceChunk] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "complexity": self.complexity,
            "used_fast_path": self.used_fast_path,
            "followup_rounds": self.followup_rounds,
            "stop_reason": self.stop_reason,
            "num_searches": self.num_searches,
            "num_reads": self.num_reads,
            "unique_queries": self.unique_queries,
            "redundant_queries": self.redundant_queries,
            "compressions": self.compressions,
            "used_fallback": self.used_fallback,
            "budget_exhausted": self.budget_exhausted,
            "latency_ms": round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "steps": self.steps,
        }
        if self.needs_clarification:
            payload["needs_clarification"] = True
            payload["clarification_question"] = self.clarification_question
        if self.rewritten_questions:
            payload["rewritten_questions"] = self.rewritten_questions
        if self.sub_traces:
            payload["sub_traces"] = self.sub_traces
        if self.error:
            payload["error"] = self.error
        return payload


@dataclass
class _UsageAccumulator:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    has_usage: bool = False

    def add_message(self, message: dict[str, Any] | Any) -> None:
        usage = message.get("_usage") if isinstance(message, dict) else None
        if isinstance(usage, dict):
            self.has_usage = True
            self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)

    def add_trace(self, trace: AgentTrace) -> None:
        if trace.prompt_tokens is not None or trace.completion_tokens is not None:
            self.has_usage = True
            self.prompt_tokens += int(trace.prompt_tokens or 0)
            self.completion_tokens += int(trace.completion_tokens or 0)

    @property
    def prompt_total(self) -> int | None:
        return self.prompt_tokens if self.has_usage else None

    @property
    def completion_total(self) -> int | None:
        return self.completion_tokens if self.has_usage else None


@lru_cache(maxsize=1)
def _get_tiktoken_encoding():
    try:
        import tiktoken  # type: ignore[import-not-found]

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _get_tiktoken_encoding()
    if enc is not None:
        return len(enc.encode(text))
    # Fallback without tiktoken: CJK chars ~1 token, non-CJK ~4 chars/token.
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk_len = max(0, len(text) - cjk_count)
    return max(1, cjk_count + (non_cjk_len + 3) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and content:
            total += estimate_text_tokens(content)
    return total


def _call_stage_llm(
    messages: list[dict[str, Any]],
    *,
    response_format: dict[str, Any] | None = None,
    temperature: float | None = 0.0,
    timeout: int | float | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Invoke chat_completion with tools=None (no OpenAI Function Calling protocol)."""
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(chat_completion).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if response_format is not None and (has_varkw or "response_format" in params):
            kwargs["response_format"] = response_format
        if temperature is not None and (has_varkw or "temperature" in params):
            kwargs["temperature"] = temperature
        if timeout is not None and (has_varkw or "timeout" in params):
            kwargs["timeout"] = timeout
        if enable_thinking is not None and (has_varkw or "enable_thinking" in params):
            kwargs["enable_thinking"] = enable_thinking
    except (TypeError, ValueError):
        pass
    return chat_completion(messages, **kwargs)


def _normalize_gics_sector(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return _GICS_SECTOR_BY_LOWER.get(val.strip().casefold())
    return None


def _normalize_search_filters(args: dict[str, Any]) -> dict[str, Any]:
    canonical = _normalize_gics_sector(args.get("gics_sector"))
    return {"gics_sector": canonical} if canonical is not None else {}


def _clamp_surrounding_radius(radius: int, max_span: int | None = None) -> int:
    span = max(1, max_span if max_span is not None else CONFIG.agent_surrounding_max_span)
    max_radius = max(1, (span - 1) // 2) if span >= 3 else 1
    return max(1, min(radius, max_radius))


def _search_dedup_key(query: str, filters: dict[str, Any]) -> str:
    norm_q = " ".join(query.casefold().split())
    if not filters:
        return f"search::{norm_q}"
    norm_filters = {
        k: (
            [v.casefold() for v in val]
            if isinstance(val, list)
            else (val.casefold() if isinstance(val, str) else val)
        )
        for k, val in sorted(filters.items())
    }
    return f"search::{norm_q} | {json.dumps(norm_filters, sort_keys=True, ensure_ascii=False)}"


def _read_dedup_key(doc_id: str, start_index: int, end_index: int) -> str:
    return f"read::{doc_id.strip()}:{start_index}-{end_index}"


def _invoke_search(
    search: Callable[..., str],
    query: str,
    filters: dict[str, Any],
    *,
    top_k: int | None = None,
    bm25_top_k: int | None = None,
    vector_top_k: int | None = None,
    rrf_top_k: int | None = None,
) -> str:
    extra_named: dict[str, Any] = {}
    if top_k is not None:
        extra_named["top_k"] = top_k
    if bm25_top_k is not None:
        extra_named["bm25_top_k"] = bm25_top_k
    if vector_top_k is not None:
        extra_named["vector_top_k"] = vector_top_k
    if rrf_top_k is not None:
        extra_named["rrf_top_k"] = rrf_top_k

    try:
        sig = inspect.signature(search)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs: dict[str, Any] = {}
        # Pass retrieval sizing kwargs only when explicitly accepted by name so lightweight test doubles stay clean.
        for key, val in extra_named.items():
            if key in params:
                call_kwargs[key] = val
        for key, val in filters.items():
            if has_varkw or key in params:
                call_kwargs[key] = val
        return search(query, **call_kwargs)
    except (TypeError, ValueError):
        return search(query)


def _format_already_executed_block(executed_keys: set[str]) -> str:
    if not executed_keys:
        return "(none)"
    search_items = sorted(k[len("search::"):] for k in executed_keys if k.startswith("search::"))
    read_items = sorted(k[len("read::"):] for k in executed_keys if k.startswith("read::"))
    lines: list[str] = []
    if search_items:
        lines.append("Search queries already executed:")
        lines.extend(f"- {item}" for item in search_items)
    if read_items:
        lines.append("Surrounding chunk ranges already read:")
        lines.extend(f"- {item}" for item in read_items)
    return "\n".join(lines) if lines else "(none)"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _is_useful_tool_output(content: str) -> bool:
    stripped = (content or "").strip()
    if not stripped or stripped == "[]":
        return False
    return not stripped.startswith(_IGNORED_TOOL_PREFIXES)


def _has_tool_call_leak(text: str) -> bool:
    return bool(_TOOL_CALL_TAG_RE.search(text or ""))


def _is_valid_final_answer(content: Any) -> bool:
    return isinstance(content, str) and bool(content.strip()) and not _has_tool_call_leak(content)


def _parse_tool_output_to_chunks(
    raw_output: str,
    *,
    source_tag: str,
    default_score: float = 0.0,
) -> list[EvidenceChunk]:
    if not _is_useful_tool_output(raw_output):
        return []
    stripped = raw_output.strip()
    if stripped.startswith("["):
        try:
            payload = json.loads(stripped)
        except ValueError:
            payload = None
        if isinstance(payload, list):
            parsed: list[EvidenceChunk] = []
            for rank, item in enumerate(payload, start=1):
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "")
                if not text.strip():
                    continue
                doc_id = str(item.get("doc_id") or "").strip() or f"doc_{source_tag}"
                raw_idx = item.get("chunk_index")
                if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                    try:
                        chunk_idx = int(raw_idx) if raw_idx is not None else rank - 1
                    except (TypeError, ValueError):
                        chunk_idx = rank - 1
                else:
                    chunk_idx = raw_idx

                raw_cal = item.get("calibrated_score")
                if raw_cal is None:
                    raw_cal = item.get("score")
                if isinstance(raw_cal, (int, float)) and not isinstance(raw_cal, bool):
                    cal_score = max(0.0, min(1.0, float(raw_cal)))
                else:
                    cal_score = float(default_score)

                doc_period_raw = item.get("doc_period")
                doc_period: int | None = None
                if doc_period_raw is not None and not isinstance(doc_period_raw, bool):
                    try:
                        doc_period = int(doc_period_raw)
                    except (TypeError, ValueError):
                        doc_period = None

                extra_meta = {
                    k: v
                    for k, v in item.items()
                    if k
                    not in {
                        "ref",
                        "doc_id",
                        "chunk_index",
                        "text",
                        "calibrated_score",
                        "score",
                        "source",
                        "title",
                        "company",
                        "doc_type",
                        "page",
                        "doc_period",
                    }
                }
                parsed.append(
                    EvidenceChunk(
                        ref=str(item.get("ref") or "").strip().upper(),
                        doc_id=doc_id,
                        chunk_index=chunk_idx,
                        text=text,
                        calibrated_score=cal_score,
                        source_tag=source_tag,
                        source_rank=rank,
                        source=str(item.get("source") or ""),
                        title=str(item.get("title") or ""),
                        company=str(item.get("company") or ""),
                        doc_type=str(item.get("doc_type") or ""),
                        page=str(item.get("page") or ""),
                        doc_period=doc_period,
                        metadata=extra_meta,
                    )
                )
            return parsed

    # Plain-text fallback for simple custom search callables
    return [
        EvidenceChunk(
            ref="",
            doc_id=f"text_{source_tag}",
            chunk_index=0,
            text=stripped,
            calibrated_score=float(default_score),
            source_tag=source_tag,
            source_rank=1,
        )
    ]


def _merge_chunk_metadata(existing: EvidenceChunk, incoming: EvidenceChunk) -> None:
    if incoming.calibrated_score > existing.calibrated_score:
        existing.calibrated_score = incoming.calibrated_score
    existing.origin_tags.update(incoming.origin_tags)
    for tag, rank in incoming.origin_ranks.items():
        existing.origin_ranks[tag] = min(existing.origin_ranks.get(tag, rank), rank)
    if not existing.page and incoming.page:
        existing.page = incoming.page
    if not existing.title and incoming.title:
        existing.title = incoming.title
    if not existing.source and incoming.source:
        existing.source = incoming.source


def merge_evidence_quota_reserved(
    buckets: list[list[EvidenceChunk]],
    k_final: int,
    registry: ChunkRefRegistry,
) -> list[EvidenceChunk]:
    """
    Quota-Reserved Merge (no global reranking):
      1. Deduplicate by (doc_id, chunk_index) and assign short refs (C1, C2, ...) via ChunkRefRegistry.
      2. Phase 1 (Round-robin quota reservation): cycle rank-by-rank across sub-questions so each active
         sub-question receives at least floor(K_final / N) unique slots.
      3. Phase 2 (Score fill): if fewer than K_final chunks after deduplication, fill remaining slots
         with leftover candidates sorted by calibrated_score descending.
    """
    active_buckets = [bucket for bucket in buckets if bucket]
    if not active_buckets or k_final <= 0:
        return []

    n_buckets = len(active_buckets)
    quota = k_final // n_buckets
    selected: dict[tuple[str, int], EvidenceChunk] = {}

    def _add_fresh(item: EvidenceChunk) -> None:
        key = (item.doc_id, item.chunk_index)
        ref = registry.register(item.doc_id, item.chunk_index)
        selected[key] = item.clone(ref=ref)

    # Phase 1: Round-robin quota reservation
    taken = [0] * n_buckets
    cursors = [0] * n_buckets
    while len(selected) < k_final and quota > 0:
        progressed = False
        for b_idx, bucket in enumerate(active_buckets):
            if len(selected) >= k_final or taken[b_idx] >= quota:
                continue
            while cursors[b_idx] < len(bucket):
                cand = bucket[cursors[b_idx]]
                cursors[b_idx] += 1
                key = (cand.doc_id, cand.chunk_index)
                if key in selected:
                    _merge_chunk_metadata(selected[key], cand)
                    continue
                _add_fresh(cand)
                taken[b_idx] += 1
                progressed = True
                break
        if not progressed:
            break

    # Phase 2: Collect leftovers (also reconciling metadata for already-selected duplicates)
    leftovers: dict[tuple[str, int], EvidenceChunk] = {}
    for b_idx, bucket in enumerate(active_buckets):
        for cand in bucket[cursors[b_idx]:]:
            key = (cand.doc_id, cand.chunk_index)
            if key in selected:
                _merge_chunk_metadata(selected[key], cand)
            elif key in leftovers:
                _merge_chunk_metadata(leftovers[key], cand)
            else:
                leftovers[key] = cand.clone()

    if len(selected) < k_final and leftovers:
        ranked_leftovers = sorted(
            leftovers.values(),
            key=lambda c: (-c.calibrated_score, c.source_rank, c.doc_id, c.chunk_index),
        )
        for cand in ranked_leftovers:
            if len(selected) >= k_final:
                break
            _add_fresh(cand)

    return list(selected.values())


def reorder_evidence_by_document(evidence: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """
    Order documents by each document's highest calibrated_score descending,
    and within each doc_id strictly sort chunks by chunk_index ascending.
    """
    if not evidence:
        return []

    doc_groups: dict[str, list[EvidenceChunk]] = {}
    doc_first_pos: dict[str, int] = {}
    for pos, chunk in enumerate(evidence):
        if chunk.doc_id not in doc_groups:
            doc_groups[chunk.doc_id] = []
            doc_first_pos[chunk.doc_id] = pos
        doc_groups[chunk.doc_id].append(chunk)

    ordered_doc_ids = sorted(
        doc_groups.keys(),
        key=lambda doc_id: (
            -max(c.calibrated_score for c in doc_groups[doc_id]),
            doc_first_pos[doc_id],
        ),
    )

    reordered: list[EvidenceChunk] = []
    for doc_id in ordered_doc_ids:
        chunks = sorted(doc_groups[doc_id], key=lambda c: (c.chunk_index, c.ref))
        reordered.extend(chunks)
    return reordered


def _is_mandatory_evidence(chunk: EvidenceChunk) -> bool:
    if chunk.source_tag == "surrounding" or "surrounding" in chunk.origin_tags:
        return True
    for tag, rank in chunk.origin_ranks.items():
        if (tag.startswith("sub_") or tag.startswith("followup_")) and rank <= 2:
            return True
    return False


def _apply_local_extractive_compression(
    question: str,
    evidence: list[EvidenceChunk],
    *,
    embedder: Any,
    embedder_lock: threading.Lock | None = None,
) -> tuple[list[EvidenceChunk], bool]:
    if not evidence or embedder is None:
        return evidence, False
    chunk_pairs = [
        (
            Chunk(
                text=ev.text,
                metadata={
                    "doc_id": ev.doc_id,
                    "chunk_index": ev.chunk_index,
                    **ev.metadata,
                },
            ),
            ev.calibrated_score,
        )
        for ev in evidence
    ]
    try:
        if embedder_lock is not None:
            with embedder_lock:
                compressed_pairs = compress_chunks(question, chunk_pairs, embedder)
        else:
            compressed_pairs = compress_chunks(question, chunk_pairs, embedder)
    except Exception:
        return evidence, False

    if len(compressed_pairs) != len(evidence):
        return evidence, False
    updated = [
        ev.clone(text=comp_chunk.text)
        for ev, (comp_chunk, _score) in zip(evidence, compressed_pairs)
    ]
    return updated, True


def prepare_final_evidence(
    question: str,
    evidence_pool: list[EvidenceChunk],
    *,
    max_chunks: int | None = None,
    max_tokens: int | None = None,
    enable_compression: bool = True,
    embedder: Any = None,
    embedder_lock: threading.Lock | None = None,
) -> tuple[list[EvidenceChunk], int]:
    """
    Stage 4 evidence curation:
      1. If pool <= max_chunks and estimated tokens <= max_tokens -> keep all.
         Otherwise preserve mandatory chunks (each sub-question Top-2 + each follow-up round Top-2
         + all read_surrounding chunks) and fill remaining up to max_chunks by calibrated_score desc.
      2. If selected chunks still exceed max_tokens, run one local extractive compress_chunks pass
         (degrading cleanly to raw text on error).
      3. Reorder documents by max calibrated_score desc, and within each doc_id by chunk_index asc.
    """
    if not evidence_pool:
        return [], 0

    chunk_limit = CONFIG.agent_final_max_chunks if max_chunks is None else max(1, int(max_chunks))
    token_limit = CONFIG.agent_final_max_tokens if max_tokens is None else max(1, int(max_tokens))

    if len(evidence_pool) <= chunk_limit:
        selected = [ev.clone() for ev in evidence_pool]
    else:
        mandatory = [ev.clone() for ev in evidence_pool if _is_mandatory_evidence(ev)]
        optional = [ev.clone() for ev in evidence_pool if not _is_mandatory_evidence(ev)]
        optional.sort(key=lambda c: (-c.calibrated_score, c.source_rank, c.doc_id, c.chunk_index))
        remaining_slots = max(0, chunk_limit - len(mandatory))
        selected = mandatory + optional[:remaining_slots]

    compressions = 0
    selected_tokens = sum(estimate_text_tokens(ev.text) for ev in selected)
    if enable_compression and selected_tokens > token_limit and embedder is not None:
        selected, did_compress = _apply_local_extractive_compression(
            question,
            selected,
            embedder=embedder,
            embedder_lock=embedder_lock,
        )
        if did_compress:
            compressions = 1

    ordered = reorder_evidence_by_document(selected)
    return ordered, compressions


def _format_evidence_for_judge(evidence_pool: list[EvidenceChunk]) -> str:
    if not evidence_pool:
        return "(no evidence retrieved)"
    blocks: list[str] = []
    for ev in evidence_pool:
        meta_parts = [f"ref={ev.ref}", f"doc_id={ev.doc_id}", f"chunk_index={ev.chunk_index}"]
        if ev.page:
            meta_parts.append(f"page={ev.page}")
        meta_parts.append(f"source_tag={ev.source_tag}")
        meta_parts.append(f"score={ev.calibrated_score:.3f}")
        header = "[" + " | ".join(meta_parts) + "]"
        blocks.append(f"{header}\n{ev.text}")
    return "\n\n".join(blocks)


def _format_evidence_for_synthesis(
    evidence: list[EvidenceChunk],
    *,
    missing_info: str = "",
) -> str:
    if not evidence:
        body = "No relevant evidence was retrieved from the documents."
    else:
        blocks: list[str] = []
        for idx, ev in enumerate(evidence, start=1):
            meta_parts = [f"Evidence {idx}", f"doc_id={ev.doc_id}", f"chunk_index={ev.chunk_index}"]
            if ev.page:
                meta_parts.append(f"page={ev.page}")
            if ev.source:
                meta_parts.append(f"source={ev.source}")
            if ev.title:
                meta_parts.append(f"title={ev.title}")
            header = "[" + " | ".join(meta_parts) + "]"
            blocks.append(f"{header}\n{ev.text}")
        body = "\n\n".join(blocks)

    if missing_info.strip():
        body += (
            "\n\n---\n"
            f"Note on unretrieved information: The following information was not found in the retrieved documents: "
            f"{missing_info.strip()}. Do not fabricate any missing figures or facts."
        )
    return body


def _format_plain_history(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {msg.get('content', '')}")
    return "\n".join(lines)


def _parse_stage1_plan(
    raw_content: str,
    original_query: str,
    max_sub_queries: int,
) -> QueryAnalysis:
    parsed = _extract_json_object(raw_content)
    if parsed is None:
        return QueryAnalysis(
            is_clear=True,
            questions=[original_query],
            complexity="L2",
            sub_questions=[SubQuestion(query=original_query, gics_sector=None)],
            degraded=True,
        )

    is_clear = bool(parsed.get("is_clear", True))
    clarification_needed = str(parsed.get("clarification_needed") or "").strip()

    raw_complexity = str(parsed.get("complexity") or "L2").strip().upper()
    complexity = raw_complexity if raw_complexity in DIFFICULTY_PROFILES else "L2"
    profile = DIFFICULTY_PROFILES[complexity]
    allowed_count = min(profile.max_sub_questions, max(1, int(max_sub_queries)))

    raw_subs = parsed.get("sub_questions")
    if raw_subs is None and isinstance(parsed.get("questions"), list):
        raw_subs = [{"query": q, "gics_sector": None} for q in parsed["questions"]]

    sub_questions: list[SubQuestion] = []
    seen_keys: set[str] = set()
    if isinstance(raw_subs, list):
        for item in raw_subs:
            if isinstance(item, str):
                q_text = item.strip()
                sector = None
            elif isinstance(item, dict):
                q_text = str(item.get("query") or "").strip()
                sector = _normalize_gics_sector(item.get("gics_sector"))
            else:
                continue
            if not q_text:
                continue
            key = _search_dedup_key(q_text, {"gics_sector": sector} if sector else {})
            if key in seen_keys:
                continue
            seen_keys.add(key)
            sub_questions.append(SubQuestion(query=q_text, gics_sector=sector))
            if len(sub_questions) >= allowed_count:
                break

    if is_clear and not sub_questions:
        sub_questions = [SubQuestion(query=original_query, gics_sector=None)]

    return QueryAnalysis(
        is_clear=is_clear,
        questions=[sq.query for sq in sub_questions],
        clarification_needed=clarification_needed,
        complexity=complexity,
        sub_questions=sub_questions,
        degraded=False,
    )


def _synthesize_final_answer(
    *,
    question: str,
    final_evidence: list[EvidenceChunk],
    missing_info: str,
    usage_acc: _UsageAccumulator,
    already_compressed: bool,
    embedder: Any,
    embedder_lock: threading.Lock | None,
    final_timeout: int,
    total_deadline_seconds: float,
    started: float,
    steps: list[dict[str, Any]],
) -> tuple[str, bool, str, int]:
    """
    Stage 4 pure tool-free synthesis with 3-level degradation:
      - Primary: enable_thinking=True, timeout=75s (bounded by total deadline).
      - Level 1: truncate to Top-8 (reordered by doc/chunk_index) + local compress_chunks, enable_thinking=True.
      - Level 2: fast retry on Top-8 compacted evidence with enable_thinking=False, timeout=30s.
      - Level 3: explicit error message without raising uncaught exceptions.
    Returns (answer, used_fallback, error_text, extra_compressions).
    """
    elapsed = time.perf_counter() - started
    remaining_total = max(15.0, total_deadline_seconds - elapsed)
    primary_timeout = int(min(final_timeout, remaining_total))
    last_error = ""
    extra_compressions = 0

    def _build_messages(ev_list: list[EvidenceChunk]) -> list[dict[str, Any]]:
        formatted_ev = _format_evidence_for_synthesis(ev_list, missing_info=missing_info)
        return [
            {"role": "system", "content": STAGE4_FINAL_SYNTHESIS_PROMPT},
            {
                "role": "user",
                "content": f"User Question:\n{question}\n\nRetrieved Evidence:\n{formatted_ev}",
            },
        ]

    # Primary synthesis (thinking enabled, no tools)
    t0 = time.perf_counter()
    try:
        resp = _call_stage_llm(
            _build_messages(final_evidence),
            temperature=0.0,
            timeout=primary_timeout,
            enable_thinking=True,
        )
        usage_acc.add_message(resp)
        content = resp.get("content")
        if _is_valid_final_answer(content):
            steps.append({
                "stage": "stage4_synthesis",
                "attempt": "primary",
                "enable_thinking": True,
                "num_chunks": len(final_evidence),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
            return str(content).strip(), False, "", 0
        last_error = "invalid_or_tool_call_residual"
        steps.append({
            "stage": "stage4_synthesis",
            "attempt": "primary",
            "enable_thinking": True,
            "error": last_error,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
    except Exception as exc:
        last_error = str(exc)
        steps.append({
            "stage": "stage4_synthesis",
            "attempt": "primary",
            "enable_thinking": True,
            "error": last_error,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })

    # Level 1 degradation: compact to Top-8 by calibrated_score + local extractive compression
    top8 = sorted(
        enumerate(final_evidence),
        key=lambda pair: (-pair[1].calibrated_score, pair[0]),
    )[:8]
    compact_evidence = reorder_evidence_by_document([ev.clone() for _idx, ev in top8])
    if not already_compressed and embedder is not None and compact_evidence:
        compact_evidence, did_compress = _apply_local_extractive_compression(
            question,
            compact_evidence,
            embedder=embedder,
            embedder_lock=embedder_lock,
        )
        if did_compress:
            extra_compressions = 1

    t1 = time.perf_counter()
    try:
        resp1 = _call_stage_llm(
            _build_messages(compact_evidence),
            temperature=0.0,
            timeout=min(45, primary_timeout),
            enable_thinking=True,
        )
        usage_acc.add_message(resp1)
        content1 = resp1.get("content")
        if _is_valid_final_answer(content1):
            steps.append({
                "stage": "stage4_synthesis",
                "attempt": "degrade_level1_top8",
                "enable_thinking": True,
                "num_chunks": len(compact_evidence),
                "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2),
            })
            return str(content1).strip(), True, "", extra_compressions
        last_error = "invalid_or_tool_call_residual"
        steps.append({
            "stage": "stage4_synthesis",
            "attempt": "degrade_level1_top8",
            "enable_thinking": True,
            "error": last_error,
            "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2),
        })
    except Exception as exc:
        last_error = str(exc)
        steps.append({
            "stage": "stage4_synthesis",
            "attempt": "degrade_level1_top8",
            "enable_thinking": True,
            "error": last_error,
            "latency_ms": round((time.perf_counter() - t1) * 1000.0, 2),
        })

    # Level 2 degradation: disable thinking, fast retry (timeout=30s)
    t2 = time.perf_counter()
    try:
        resp2 = _call_stage_llm(
            _build_messages(compact_evidence),
            temperature=0.0,
            timeout=30,
            enable_thinking=False,
        )
        usage_acc.add_message(resp2)
        content2 = resp2.get("content")
        if _is_valid_final_answer(content2):
            steps.append({
                "stage": "stage4_synthesis",
                "attempt": "degrade_level2_no_thinking",
                "enable_thinking": False,
                "num_chunks": len(compact_evidence),
                "latency_ms": round((time.perf_counter() - t2) * 1000.0, 2),
            })
            return str(content2).strip(), True, "", extra_compressions
        last_error = "invalid_or_tool_call_residual"
        steps.append({
            "stage": "stage4_synthesis",
            "attempt": "degrade_level2_no_thinking",
            "enable_thinking": False,
            "error": last_error,
            "latency_ms": round((time.perf_counter() - t2) * 1000.0, 2),
        })
    except Exception as exc:
        last_error = str(exc)
        steps.append({
            "stage": "stage4_synthesis",
            "attempt": "degrade_level2_no_thinking",
            "enable_thinking": False,
            "error": last_error,
            "latency_ms": round((time.perf_counter() - t2) * 1000.0, 2),
        })

    # Level 3 fallback: explicit error response without raising uncaught exceptions
    fallback_msg = (
        "Unable to synthesize a final answer because the LLM request failed or timed out after retries."
    )
    return fallback_msg, True, last_error or "synthesis_failed", extra_compressions


def _run_four_stage_pipeline(
    *,
    original_query: str,
    plan: QueryAnalysis,
    search: Callable[..., str],
    read_chunks: Callable[[str, int, int], str] | None,
    usage_acc: _UsageAccumulator,
    started: float,
    ref_registry: ChunkRefRegistry,
    enable_compression: bool,
    surrounding_max_span: int | None,
    embedder: Any,
    embedder_lock: threading.Lock | None,
    max_followup_rounds_override: int | None,
    l1_fast_path_score: float,
    search_deadline_seconds: float,
    total_deadline_seconds: float,
    final_max_chunks: int,
    final_max_tokens: int,
    initial_steps: list[dict[str, Any]] | None = None,
) -> AgentTrace:
    profile = DIFFICULTY_PROFILES.get(plan.complexity, DIFFICULTY_PROFILES["L2"])
    sub_questions = plan.sub_questions or [SubQuestion(query=original_query, gics_sector=None)]
    max_followup_rounds = (
        max(0, int(max_followup_rounds_override))
        if max_followup_rounds_override is not None
        else profile.max_followup_rounds
    )

    steps: list[dict[str, Any]] = list(initial_steps or [])
    state_lock = threading.Lock()
    seen_keys: set[str] = set()
    executed_searches = 0
    executed_reads = 0
    redundant_queries = 0
    followup_rounds = 0
    used_fast_path = False
    budget_exhausted = False
    stop_reason = ""
    last_missing_info = ""

    def _execute_single_search(
        query: str,
        gics_sector: str | None,
        *,
        top_k: int,
        source_tag: str,
        stage_name: str,
        allow_duplicate: bool = False,
    ) -> tuple[list[EvidenceChunk], bool]:
        nonlocal executed_searches, redundant_queries

        filters = {"gics_sector": gics_sector} if gics_sector else {}
        dedup_key = _search_dedup_key(query, filters)
        with state_lock:
            if not allow_duplicate and dedup_key in seen_keys:
                redundant_queries += 1
                step_entry: dict[str, Any] = {
                    "step": len(steps) + 1,
                    "stage": stage_name,
                    "tool": "search_documents",
                    "source_tag": source_tag,
                    "query": query,
                    "blocked_duplicate": True,
                    "latency_ms": 0.0,
                }
                if filters:
                    step_entry["filters"] = filters
                steps.append(step_entry)
                return [], True
            seen_keys.add(dedup_key)
            executed_searches += 1

        t0 = time.perf_counter()
        raw_out = _invoke_search(
            search,
            query,
            filters,
            top_k=top_k,
            bm25_top_k=profile.bm25_top_k,
            vector_top_k=profile.vector_top_k,
            rrf_top_k=profile.rrf_top_k,
        )
        chunks = _parse_tool_output_to_chunks(raw_out, source_tag=source_tag)
        retried_without_sector = False

        # Automatic fallback: if filtered by gics_sector and returned empty, retry once without gics_sector.
        if not chunks and gics_sector:
            retry_key = _search_dedup_key(query, {})
            should_retry = False
            with state_lock:
                if retry_key not in seen_keys:
                    seen_keys.add(retry_key)
                    executed_searches += 1
                    should_retry = True
            if should_retry:
                retried_without_sector = True
                raw_retry = _invoke_search(
                    search,
                    query,
                    {},
                    top_k=top_k,
                    bm25_top_k=profile.bm25_top_k,
                    vector_top_k=profile.vector_top_k,
                    rrf_top_k=profile.rrf_top_k,
                )
                chunks = _parse_tool_output_to_chunks(raw_retry, source_tag=source_tag)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with state_lock:
            step_entry = {
                "step": len(steps) + 1,
                "stage": stage_name,
                "tool": "search_documents",
                "source_tag": source_tag,
                "query": query,
                "top_k": top_k,
                "num_results": len(chunks),
                "latency_ms": latency_ms,
            }
            if filters:
                step_entry["filters"] = filters
            if retried_without_sector:
                step_entry["retried_without_sector"] = True
            steps.append(step_entry)
        return chunks, False

    # ------------------------------------------------------------------
    # Stage 2: Concurrent initial retrieval + Quota-Reserved Merge
    # ------------------------------------------------------------------
    buckets: list[list[EvidenceChunk]] = [[] for _ in sub_questions]

    def _run_stage2_branch(idx: int, sq: SubQuestion) -> tuple[int, list[EvidenceChunk]]:
        source_tag = f"sub_{idx}"
        try:
            res_chunks, _ = _execute_single_search(
                sq.query,
                sq.gics_sector,
                top_k=profile.k_sub,
                source_tag=source_tag,
                stage_name="stage2_retrieve",
            )
            return idx, res_chunks
        except Exception as exc:
            with state_lock:
                steps.append({
                    "step": len(steps) + 1,
                    "stage": "stage2_retrieve",
                    "tool": "search_documents",
                    "source_tag": source_tag,
                    "query": sq.query,
                    "error": str(exc),
                    "degraded": True,
                })
            return idx, []

    if len(sub_questions) >= 2:
        with ThreadPoolExecutor(max_workers=len(sub_questions)) as executor:
            futures = [
                executor.submit(_run_stage2_branch, idx, sq)
                for idx, sq in enumerate(sub_questions)
            ]
            for fut in futures:
                idx, branch_chunks = fut.result()
                buckets[idx] = branch_chunks
    else:
        idx, branch_chunks = _run_stage2_branch(0, sub_questions[0])
        buckets[idx] = branch_chunks

    evidence_pool = merge_evidence_quota_reserved(buckets, profile.k_final, ref_registry)
    pool_by_loc: dict[tuple[str, int], EvidenceChunk] = {
        (ev.doc_id, ev.chunk_index): ev for ev in evidence_pool
    }

    def _merge_incremental(new_items: list[EvidenceChunk]) -> int:
        added = 0
        for item in new_items:
            key = (item.doc_id, item.chunk_index)
            if key in pool_by_loc:
                _merge_chunk_metadata(pool_by_loc[key], item)
                continue
            ref = ref_registry.register(item.doc_id, item.chunk_index)
            cloned = item.clone(ref=ref)
            pool_by_loc[key] = cloned
            evidence_pool.append(cloned)
            added += 1
        return added

    # ------------------------------------------------------------------
    # Stage 3: Post-merge sufficiency judge & follow-up loop
    # ------------------------------------------------------------------
    top1_score = max((ev.calibrated_score for ev in evidence_pool), default=0.0)
    if (
        profile.complexity == "L1"
        and len(evidence_pool) > 0
        and top1_score >= l1_fast_path_score
    ):
        used_fast_path = True
        stop_reason = "l1_fast_path"
        steps.append({
            "step": len(steps) + 1,
            "stage": "stage3_fast_path",
            "top1_calibrated_score": round(top1_score, 4),
            "threshold": l1_fast_path_score,
            "skipped_judge": True,
        })
    else:
        while True:
            # Hard Stop Condition 2: max follow-up rounds reached
            if followup_rounds >= max_followup_rounds:
                if not stop_reason:
                    stop_reason = "max_followup_rounds"
                if max_followup_rounds > 0:
                    budget_exhausted = True
                break

            # Hard Stop Condition 3: wall-clock search+judge deadline reached
            elapsed_now = time.perf_counter() - started
            if elapsed_now >= search_deadline_seconds:
                stop_reason = "search_deadline"
                budget_exhausted = True
                steps.append({
                    "step": len(steps) + 1,
                    "stage": "stage3_judge",
                    "stop_reason": "search_deadline",
                    "elapsed_seconds": round(elapsed_now, 2),
                })
                break

            remaining_rounds = max_followup_rounds - followup_rounds
            judge_user_prompt = (
                f"Original User Question:\n{original_query}\n\n"
                f"Planned Sub-Questions:\n"
                + "\n".join(f"- {sq.query}" for sq in sub_questions)
                + f"\n\nRemaining Follow-up Rounds: {remaining_rounds}\n\n"
                f"Already Executed:\n{_format_already_executed_block(seen_keys)}\n\n"
                f"Current Merged Evidence Pool ({len(evidence_pool)} chunks):\n"
                f"{_format_evidence_for_judge(evidence_pool)}"
            )

            judge_t0 = time.perf_counter()
            judge_parsed: dict[str, Any] | None = None
            judge_error = ""
            try:
                judge_resp = _call_stage_llm(
                    [
                        {"role": "system", "content": STAGE3_SUFFICIENCY_JUDGE_PROMPT},
                        {"role": "user", "content": judge_user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    timeout=CONFIG.agent_judge_timeout_seconds,
                    enable_thinking=False,
                )
                usage_acc.add_message(judge_resp)
                judge_parsed = _extract_json_object(str(judge_resp.get("content") or ""))
                if judge_parsed is None:
                    judge_error = "invalid_judge_json"
            except Exception as exc:
                judge_error = str(exc)

            # Stage 3 Judge Degradation on timeout/error/invalid JSON
            if judge_parsed is None:
                pool_top1 = max((ev.calibrated_score for ev in evidence_pool), default=0.0)
                steps.append({
                    "step": len(steps) + 1,
                    "stage": "stage3_judge",
                    "error": judge_error or "invalid_judge_json",
                    "degraded": True,
                    "latency_ms": round((time.perf_counter() - judge_t0) * 1000.0, 2),
                })
                if len(evidence_pool) >= 4 or pool_top1 >= 0.6:
                    stop_reason = "judge_error_degraded"
                    break
                # Fallback: run one search with original_query (unfiltered) before entering Stage 4
                try:
                    fb_chunks, _ = _execute_single_search(
                        original_query,
                        None,
                        top_k=profile.k_followup,
                        source_tag=f"followup_{followup_rounds + 1}",
                        stage_name="stage3_fallback_search",
                    )
                    _merge_incremental(fb_chunks)
                except Exception as fb_exc:
                    steps.append({
                        "step": len(steps) + 1,
                        "stage": "stage3_fallback_search",
                        "error": str(fb_exc),
                        "degraded": True,
                    })
                stop_reason = "judge_error_fallback_search"
                break

            sufficient = bool(judge_parsed.get("sufficient", False))
            action = str(judge_parsed.get("action") or "stop").strip().lower()
            missing_info = str(judge_parsed.get("missing_info") or "").strip()
            steps.append({
                "step": len(steps) + 1,
                "stage": "stage3_judge",
                "sufficient": sufficient,
                "action": action,
                "missing_info": missing_info,
                "latency_ms": round((time.perf_counter() - judge_t0) * 1000.0, 2),
            })

            # Hard Stop Condition 1: judge says sufficient or stop
            if sufficient or action == "stop":
                last_missing_info = "" if sufficient else missing_info
                stop_reason = "judge_sufficient" if sufficient else "judge_stop"
                break

            last_missing_info = missing_info
            round_idx = followup_rounds + 1
            new_chunks_added = 0
            executed_any = False

            if action == "search":
                raw_followups = judge_parsed.get("followup_queries")
                parsed_followups: list[SubQuestion] = []
                if isinstance(raw_followups, list):
                    for entry in raw_followups:
                        if isinstance(entry, str) and entry.strip():
                            parsed_followups.append(SubQuestion(query=entry.strip(), gics_sector=None))
                        elif isinstance(entry, dict):
                            q_str = str(entry.get("query") or "").strip()
                            if q_str:
                                parsed_followups.append(
                                    SubQuestion(
                                        query=q_str,
                                        gics_sector=_normalize_gics_sector(entry.get("gics_sector")),
                                    )
                                )
                        if len(parsed_followups) >= 2:
                            break

                followup_tag = f"followup_{round_idx}"

                def _run_followup_query(fq: SubQuestion) -> tuple[list[EvidenceChunk], bool]:
                    try:
                        return _execute_single_search(
                            fq.query,
                            fq.gics_sector,
                            top_k=profile.k_followup,
                            source_tag=followup_tag,
                            stage_name="stage3_followup_search",
                        )
                    except Exception as exc:
                        with state_lock:
                            steps.append({
                                "step": len(steps) + 1,
                                "stage": "stage3_followup_search",
                                "tool": "search_documents",
                                "source_tag": followup_tag,
                                "query": fq.query,
                                "error": str(exc),
                                "degraded": True,
                            })
                        return [], False

                if len(parsed_followups) >= 2:
                    with ThreadPoolExecutor(max_workers=len(parsed_followups)) as executor:
                        results_list = list(executor.map(_run_followup_query, parsed_followups))
                else:
                    results_list = [_run_followup_query(fq) for fq in parsed_followups]

                round_chunks: list[EvidenceChunk] = []
                for res_chunks, was_blocked in results_list:
                    if not was_blocked:
                        executed_any = True
                    round_chunks.extend(res_chunks)

                if len(parsed_followups) >= 2 and round_chunks:
                    # Rank combined multi-query follow-up round results by calibrated_score descending
                    # so each follow-up round contributes a well-defined Top-2 in Stage 4 pruning.
                    round_chunks.sort(
                        key=lambda c: (-c.calibrated_score, c.source_rank, c.doc_id, c.chunk_index)
                    )
                    for round_rank, item in enumerate(round_chunks, start=1):
                        item.source_rank = round_rank
                        item.origin_ranks[followup_tag] = round_rank

                new_chunks_added += _merge_incremental(round_chunks)

            elif action == "read_surrounding" and read_chunks is not None:
                raw_refs = judge_parsed.get("read_refs")
                parsed_refs: list[tuple[str, int]] = []
                if isinstance(raw_refs, list):
                    for entry in raw_refs:
                        if isinstance(entry, str) and entry.strip():
                            parsed_refs.append(
                                (
                                    entry.strip().upper(),
                                    _clamp_surrounding_radius(
                                        DEFAULT_SURROUNDING_RADIUS,
                                        max_span=surrounding_max_span,
                                    ),
                                )
                            )
                        elif isinstance(entry, dict):
                            ref_str = str(entry.get("chunk_ref") or "").strip().upper()
                            if not ref_str:
                                continue
                            rad_raw = entry.get("radius", DEFAULT_SURROUNDING_RADIUS)
                            if rad_raw is None or isinstance(rad_raw, bool):
                                rad = DEFAULT_SURROUNDING_RADIUS
                            else:
                                try:
                                    rad = max(1, int(rad_raw))
                                except (TypeError, ValueError):
                                    rad = DEFAULT_SURROUNDING_RADIUS
                            parsed_refs.append(
                                (
                                    ref_str,
                                    _clamp_surrounding_radius(rad, max_span=surrounding_max_span),
                                )
                            )
                        if len(parsed_refs) >= 2:
                            break

                for chunk_ref, radius in parsed_refs:
                    resolved = ref_registry.resolve(chunk_ref)
                    t_read = time.perf_counter()
                    if resolved is None:
                        steps.append({
                            "step": len(steps) + 1,
                            "stage": "stage3_read_surrounding",
                            "tool": "read_surrounding_chunks",
                            "chunk_ref": chunk_ref,
                            "radius": radius,
                            "error": "unknown_chunk_ref",
                            "latency_ms": 0.0,
                        })
                        continue
                    doc_id, center_idx = resolved
                    start_idx = max(0, center_idx - radius)
                    end_idx = center_idx + radius
                    dedup_key = _read_dedup_key(doc_id, start_idx, end_idx)
                    if dedup_key in seen_keys:
                        redundant_queries += 1
                        steps.append({
                            "step": len(steps) + 1,
                            "stage": "stage3_read_surrounding",
                            "tool": "read_surrounding_chunks",
                            "chunk_ref": chunk_ref,
                            "radius": radius,
                            "doc_id": doc_id,
                            "start_index": start_idx,
                            "end_index": end_idx,
                            "blocked_duplicate": True,
                            "latency_ms": 0.0,
                        })
                        continue

                    seen_keys.add(dedup_key)
                    executed_reads += 1
                    executed_any = True
                    try:
                        raw_read = read_chunks(doc_id, start_idx, end_idx)
                        surrounding_chunks = _parse_tool_output_to_chunks(
                            raw_read,
                            source_tag="surrounding",
                            default_score=0.0,
                        )
                        added_here = _merge_incremental(surrounding_chunks)
                        new_chunks_added += added_here
                        steps.append({
                            "step": len(steps) + 1,
                            "stage": "stage3_read_surrounding",
                            "tool": "read_surrounding_chunks",
                            "chunk_ref": chunk_ref,
                            "radius": radius,
                            "doc_id": doc_id,
                            "start_index": start_idx,
                            "end_index": end_idx,
                            "num_results": len(surrounding_chunks),
                            "new_chunks": added_here,
                            "latency_ms": round((time.perf_counter() - t_read) * 1000.0, 2),
                        })
                    except Exception as exc:
                        steps.append({
                            "step": len(steps) + 1,
                            "stage": "stage3_read_surrounding",
                            "tool": "read_surrounding_chunks",
                            "chunk_ref": chunk_ref,
                            "radius": radius,
                            "doc_id": doc_id,
                            "start_index": start_idx,
                            "end_index": end_idx,
                            "error": str(exc),
                            "degraded": True,
                            "latency_ms": round((time.perf_counter() - t_read) * 1000.0, 2),
                        })
            else:
                stop_reason = "judge_stop"
                break

            followup_rounds += 1

            # Hard Stop Condition 4: zero-gain circuit breaker
            if not executed_any or new_chunks_added == 0:
                stop_reason = "zero_gain"
                steps.append({
                    "step": len(steps) + 1,
                    "stage": "stage3_circuit_breaker",
                    "stop_reason": "zero_gain",
                    "executed_any": executed_any,
                    "new_chunks_added": new_chunks_added,
                })
                break

    # ------------------------------------------------------------------
    # Stage 4: Final evidence curation + tool-free synthesis
    # ------------------------------------------------------------------
    final_evidence, compressions = prepare_final_evidence(
        original_query,
        evidence_pool,
        max_chunks=final_max_chunks,
        max_tokens=final_max_tokens,
        enable_compression=enable_compression,
        embedder=embedder,
        embedder_lock=embedder_lock,
    )

    missing_note = (
        last_missing_info
        if stop_reason not in {"l1_fast_path", "judge_sufficient"}
        else ""
    )

    answer, used_fallback, synth_error, extra_compressions = _synthesize_final_answer(
        question=original_query,
        final_evidence=final_evidence,
        missing_info=missing_note,
        usage_acc=usage_acc,
        already_compressed=compressions > 0,
        embedder=embedder,
        embedder_lock=embedder_lock,
        final_timeout=CONFIG.agent_final_timeout_seconds,
        total_deadline_seconds=total_deadline_seconds,
        started=started,
        steps=steps,
    )
    compressions += extra_compressions
    if synth_error:
        stop_reason = "synthesis_failed"

    return AgentTrace(
        answer=answer,
        steps=steps,
        num_searches=executed_searches,
        num_reads=executed_reads,
        unique_queries=len(seen_keys),
        redundant_queries=redundant_queries,
        compressions=compressions,
        used_fallback=used_fallback,
        budget_exhausted=budget_exhausted,
        latency_ms=(time.perf_counter() - started) * 1000.0,
        prompt_tokens=usage_acc.prompt_total,
        completion_tokens=usage_acc.completion_total,
        rewritten_questions=[sq.query for sq in sub_questions],
        complexity=profile.complexity,
        used_fast_path=used_fast_path,
        followup_rounds=followup_rounds,
        stop_reason=stop_reason,
        error=synth_error,
        final_evidence=final_evidence,
    )


def _plan_stage1(
    *,
    original_query: str,
    context_prompt: str,
    max_sub_queries: int,
    usage_acc: _UsageAccumulator,
    steps: list[dict[str, Any]],
) -> QueryAnalysis:
    t0 = time.perf_counter()
    try:
        resp = _call_stage_llm(
            [
                {"role": "system", "content": build_stage1_planner_prompt(max_sub_queries)},
                {"role": "user", "content": context_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            timeout=CONFIG.agent_plan_timeout_seconds,
            enable_thinking=False,
        )
        usage_acc.add_message(resp)
        plan = _parse_stage1_plan(str(resp.get("content") or ""), original_query, max_sub_queries)
        steps.append({
            "step": len(steps) + 1,
            "stage": "stage1_plan",
            "complexity": plan.complexity,
            "num_sub_questions": len(plan.sub_questions),
            "degraded": plan.degraded,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return plan
    except Exception as exc:
        steps.append({
            "step": len(steps) + 1,
            "stage": "stage1_plan",
            "complexity": "L2",
            "num_sub_questions": 1,
            "error": str(exc),
            "degraded": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        })
        return QueryAnalysis(
            is_clear=True,
            questions=[original_query],
            complexity="L2",
            sub_questions=[SubQuestion(query=original_query, gics_sector=None)],
            degraded=True,
        )


def run_agent(
    question: str,
    search: Callable[..., str],
    max_searches: int | None = None,
    *,
    read_chunks: Callable[[str, int, int], str] | None = None,
    max_iterations: int | None = None,
    enable_compression: bool = True,
    base_token_threshold: int | None = None,
    token_growth_factor: float | None = None,
    surrounding_max_span: int | None = None,
    ref_registry: ChunkRefRegistry | None = None,
    embedder: Any = None,
    max_sub_queries: int | None = None,
    max_followup_rounds: int | None = None,
    l1_fast_path_score: float | None = None,
    search_deadline_seconds: float | None = None,
    total_deadline_seconds: float | None = None,
    final_max_chunks: int | None = None,
    final_max_tokens: int | None = None,
) -> AgentTrace:
    """
    Execute the 4-stage pure-Python Agentic RAG state machine:
      Stage 1: Difficulty grading & sub-question planning (no thinking, strict JSON)
      Stage 2: Concurrent initial retrieval + per-subquery rerank + Quota-Reserved Merge
      Stage 3: L1 fast-path or post-merge sufficiency judge + bounded follow-up loop
      Stage 4: Evidence curation (dedup / on-demand local extractive compression / intra-doc reorder)
               + pure tool-free final synthesis (thinking enabled)
    """
    del max_iterations, base_token_threshold, token_growth_factor  # retained for signature compatibility
    if max_searches is not None and max_searches < 1:
        raise ValueError("AGENT_MAX_SEARCHES must be a positive integer.")

    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    started = time.perf_counter()
    usage_acc = _UsageAccumulator()
    initial_steps: list[dict[str, Any]] = []
    active_registry = ref_registry or _ACTIVE_CHUNK_REF_REGISTRY.get() or ChunkRefRegistry()
    effective_embedder = embedder if embedder is not None else getattr(search, "embedder", None)
    effective_embedder_lock = getattr(search, "_embedder_lock", None)

    plan = _plan_stage1(
        original_query=cleaned_question,
        context_prompt=f"User Query:\n{cleaned_question}",
        max_sub_queries=max_sub_queries if max_sub_queries is not None else CONFIG.agent_max_sub_queries,
        usage_acc=usage_acc,
        steps=initial_steps,
    )

    registry_token = _ACTIVE_CHUNK_REF_REGISTRY.set(active_registry)
    try:
        return _run_four_stage_pipeline(
            original_query=cleaned_question,
            plan=plan,
            search=search,
            read_chunks=read_chunks,
            usage_acc=usage_acc,
            started=started,
            ref_registry=active_registry,
            enable_compression=enable_compression,
            surrounding_max_span=surrounding_max_span,
            embedder=effective_embedder,
            embedder_lock=effective_embedder_lock,
            max_followup_rounds_override=max_followup_rounds,
            l1_fast_path_score=(
                CONFIG.agent_l1_fast_path_score if l1_fast_path_score is None else float(l1_fast_path_score)
            ),
            search_deadline_seconds=(
                CONFIG.agent_search_deadline_seconds
                if search_deadline_seconds is None
                else float(search_deadline_seconds)
            ),
            total_deadline_seconds=(
                CONFIG.agent_total_deadline_seconds
                if total_deadline_seconds is None
                else float(total_deadline_seconds)
            ),
            final_max_chunks=(
                CONFIG.agent_final_max_chunks if final_max_chunks is None else int(final_max_chunks)
            ),
            final_max_tokens=(
                CONFIG.agent_final_max_tokens if final_max_tokens is None else int(final_max_tokens)
            ),
            initial_steps=initial_steps,
        )
    finally:
        _ACTIVE_CHUNK_REF_REGISTRY.reset(registry_token)


def answer_question(
    question: str,
    search: Callable[..., str],
    max_searches: int | None = None,
    *,
    read_chunks: Callable[[str, int, int], str] | None = None,
) -> str:
    return run_agent(question, search, max_searches, read_chunks=read_chunks).answer


class AgenticRAGSession:
    """
    Stateful multi-turn wrapper over the 4-stage Agentic RAG state machine:
      - Rolling conversation memory summarization & bounded plain history window
      - Stage 1 query difficulty grading, coreference resolution, HIL clarification, and sub-question planning
      - Stage 2 concurrent retrieval + Quota-Reserved Merge
      - Stage 3 L1 fast path or post-merge sufficiency judge & follow-up loop
      - Stage 4 final evidence curation + pure tool-free synthesis
    """

    def __init__(
        self,
        *,
        max_searches: int | None = None,
        max_iterations: int | None = None,
        max_sub_queries: int | None = None,
        history_messages_to_keep: int | None = None,
        base_token_threshold: int | None = None,
        token_growth_factor: float | None = None,
        surrounding_max_span: int | None = None,
        enable_compression: bool = True,
        allow_clarification: bool = True,
        max_followup_rounds: int | None = None,
        l1_fast_path_score: float | None = None,
        search_deadline_seconds: float | None = None,
        total_deadline_seconds: float | None = None,
        final_max_chunks: int | None = None,
        final_max_tokens: int | None = None,
    ) -> None:
        self.max_searches = max_searches if max_searches is not None else CONFIG.agent_max_searches
        self.max_iterations = max_iterations if max_iterations is not None else CONFIG.agent_max_iterations
        self.max_sub_queries = max(
            1, max_sub_queries if max_sub_queries is not None else CONFIG.agent_max_sub_queries
        )
        keep = (
            history_messages_to_keep
            if history_messages_to_keep is not None
            else CONFIG.agent_history_messages_to_keep
        )
        if keep < 2:
            raise ValueError("history_messages_to_keep must be at least 2.")
        self.history_messages_to_keep = keep
        self.base_token_threshold = (
            base_token_threshold
            if base_token_threshold is not None
            else CONFIG.agent_base_token_threshold
        )
        self.token_growth_factor = (
            token_growth_factor
            if token_growth_factor is not None
            else CONFIG.agent_token_growth_factor
        )
        self.surrounding_max_span = (
            surrounding_max_span
            if surrounding_max_span is not None
            else CONFIG.agent_surrounding_max_span
        )
        self.enable_compression = enable_compression
        self.allow_clarification = allow_clarification
        self.max_followup_rounds = max_followup_rounds
        self.l1_fast_path_score = l1_fast_path_score
        self.search_deadline_seconds = search_deadline_seconds
        self.total_deadline_seconds = total_deadline_seconds
        self.final_max_chunks = final_max_chunks
        self.final_max_tokens = final_max_tokens

        self.conversation_summary: str = ""
        self.history: list[dict[str, str]] = []
        self.pending_query: str = ""
        self.pending_clarifications: list[str] = []
        self.ref_registry = ChunkRefRegistry()

    def reset(self) -> None:
        self.conversation_summary = ""
        self.history.clear()
        self.pending_query = ""
        self.pending_clarifications.clear()
        self.ref_registry.clear()

    def _summarize_history(self, usage_acc: _UsageAccumulator) -> None:
        keep_before_turn = max(self.history_messages_to_keep - 2, 0)
        if len(self.history) <= keep_before_turn:
            return
        to_summarize = self.history[:-keep_before_turn] if keep_before_turn else list(self.history)
        self.history = self.history[-keep_before_turn:] if keep_before_turn else []

        prompt = (
            f"Existing summary:\n{self.conversation_summary or '(none)'}\n\n"
            f"New messages to merge into the summary:\n{_format_plain_history(to_summarize)}"
        )
        try:
            response = _call_stage_llm(
                [
                    {"role": "system", "content": CONVERSATION_SUMMARY_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                timeout=CONFIG.agent_plan_timeout_seconds,
                enable_thinking=False,
            )
            usage_acc.add_message(response)
            self.conversation_summary = str(response.get("content") or "").strip()
        except Exception:
            # Keep previous summary on transient memory summarization errors
            pass

    def _analyze_query(
        self,
        current_query: str,
        usage_acc: _UsageAccumulator,
        steps: list[dict[str, Any]],
    ) -> tuple[QueryAnalysis, str, list[str]]:
        context_parts: list[str] = []
        if self.conversation_summary:
            context_parts.append(f"Conversation Summary:\n{self.conversation_summary}")
        if self.history:
            context_parts.append(f"Recent Conversation:\n{_format_plain_history(self.history)}")

        if self.pending_query:
            clarifications = [*self.pending_clarifications, current_query]
            clarification_text = "\n".join(
                f"{idx}. {val}" for idx, val in enumerate(clarifications, start=1)
            )
            context_parts.append(
                f"Unresolved User Query:\n{self.pending_query}\n\n"
                f"User Clarifications:\n{clarification_text}"
            )
            original_query = f"{self.pending_query}\nClarifications:\n{clarification_text}"
        else:
            clarifications = []
            context_parts.append(f"User Query:\n{current_query}")
            original_query = current_query

        plan = _plan_stage1(
            original_query=original_query,
            context_prompt="\n\n".join(context_parts),
            max_sub_queries=self.max_sub_queries,
            usage_acc=usage_acc,
            steps=steps,
        )
        return plan, original_query, clarifications

    def ask(
        self,
        user_message: str,
        search: Callable[..., str],
        *,
        read_chunks: Callable[[str, int, int], str] | None = None,
        allow_clarification: bool | None = None,
        embedder: Any = None,
    ) -> AgentTrace:
        started = time.perf_counter()
        current_query = user_message.strip()
        if not current_query:
            raise ValueError("Question must not be empty.")

        usage_acc = _UsageAccumulator()
        initial_steps: list[dict[str, Any]] = []
        effective_allow_clarification = (
            self.allow_clarification if allow_clarification is None else allow_clarification
        )

        # Rolling conversation memory maintenance
        self._summarize_history(usage_acc)

        # Stage 1: Difficulty grading, coreference resolution, clarification check, and sub-question planning
        plan, original_query, clarifications = self._analyze_query(
            current_query,
            usage_acc,
            initial_steps,
        )
        if effective_allow_clarification and (not plan.is_clear or not plan.sub_questions):
            clarification_msg = (
                plan.clarification_needed
                if len(plan.clarification_needed) > 10
                else "I need more information to understand your question. Could you clarify?"
            )
            if not self.pending_query:
                self.pending_query = current_query
            else:
                self.pending_clarifications = clarifications
            return AgentTrace(
                answer=clarification_msg,
                steps=initial_steps,
                needs_clarification=True,
                clarification_question=clarification_msg,
                complexity=plan.complexity,
                stop_reason="needs_clarification",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                prompt_tokens=usage_acc.prompt_total,
                completion_tokens=usage_acc.completion_total,
            )

        self.pending_query = ""
        self.pending_clarifications = []

        effective_embedder = embedder if embedder is not None else getattr(search, "embedder", None)
        effective_embedder_lock = getattr(search, "_embedder_lock", None)

        registry_token = _ACTIVE_CHUNK_REF_REGISTRY.set(self.ref_registry)
        try:
            trace = _run_four_stage_pipeline(
                original_query=original_query,
                plan=plan,
                search=search,
                read_chunks=read_chunks,
                usage_acc=usage_acc,
                started=started,
                ref_registry=self.ref_registry,
                enable_compression=self.enable_compression,
                surrounding_max_span=self.surrounding_max_span,
                embedder=effective_embedder,
                embedder_lock=effective_embedder_lock,
                max_followup_rounds_override=self.max_followup_rounds,
                l1_fast_path_score=(
                    CONFIG.agent_l1_fast_path_score
                    if self.l1_fast_path_score is None
                    else float(self.l1_fast_path_score)
                ),
                search_deadline_seconds=(
                    CONFIG.agent_search_deadline_seconds
                    if self.search_deadline_seconds is None
                    else float(self.search_deadline_seconds)
                ),
                total_deadline_seconds=(
                    CONFIG.agent_total_deadline_seconds
                    if self.total_deadline_seconds is None
                    else float(self.total_deadline_seconds)
                ),
                final_max_chunks=(
                    CONFIG.agent_final_max_chunks
                    if self.final_max_chunks is None
                    else int(self.final_max_chunks)
                ),
                final_max_tokens=(
                    CONFIG.agent_final_max_tokens
                    if self.final_max_tokens is None
                    else int(self.final_max_tokens)
                ),
                initial_steps=initial_steps,
            )
        finally:
            _ACTIVE_CHUNK_REF_REGISTRY.reset(registry_token)

        self.history.append({"role": "user", "content": original_query})
        self.history.append({"role": "assistant", "content": trace.answer})
        if len(self.history) > self.history_messages_to_keep:
            self.history = self.history[-self.history_messages_to_keep:]
        return trace


def run_agentic_rag(
    question: str,
    search: Callable[..., str],
    *,
    read_chunks: Callable[[str, int, int], str] | None = None,
    max_searches: int | None = None,
    allow_clarification: bool = False,
    enable_compression: bool = True,
    embedder: Any = None,
    max_sub_queries: int | None = None,
    max_followup_rounds: int | None = None,
    l1_fast_path_score: float | None = None,
    search_deadline_seconds: float | None = None,
    total_deadline_seconds: float | None = None,
    final_max_chunks: int | None = None,
    final_max_tokens: int | None = None,
) -> AgentTrace:
    """Single-turn convenience entrypoint for the full 4-stage Agentic RAG workflow."""
    session = AgenticRAGSession(
        max_searches=max_searches,
        allow_clarification=allow_clarification,
        enable_compression=enable_compression,
        max_sub_queries=max_sub_queries,
        max_followup_rounds=max_followup_rounds,
        l1_fast_path_score=l1_fast_path_score,
        search_deadline_seconds=search_deadline_seconds,
        total_deadline_seconds=total_deadline_seconds,
        final_max_chunks=final_max_chunks,
        final_max_tokens=final_max_tokens,
    )
    return session.ask(
        question,
        search,
        read_chunks=read_chunks,
        allow_clarification=allow_clarification,
        embedder=embedder,
    )


def format_chunk_for_agent(
    chunk: Chunk,
    *,
    ref_registry: ChunkRefRegistry | None = None,
    calibrated_score: float | None = None,
) -> dict[str, Any]:
    meta = chunk.metadata
    doc_id = str(meta.get("dataset_doc_id") or meta.get("doc_id") or "")
    registry = ref_registry if ref_registry is not None else _ACTIVE_CHUNK_REF_REGISTRY.get()
    item: dict[str, Any] = {}
    if registry is not None and doc_id.strip():
        item["ref"] = registry.register(doc_id, chunk.index)
    item["doc_id"] = doc_id
    item["chunk_index"] = chunk.index
    item["source"] = meta.get("source_relative_path", chunk.source)
    item["text"] = chunk.text
    if calibrated_score is not None:
        item["calibrated_score"] = round(max(0.0, min(1.0, float(calibrated_score))), 6)
    for key in ("title", "company", "doc_type", "page"):
        val = meta.get(key)
        if val:
            item[key] = val
    if meta.get("doc_period"):
        item["doc_period"] = int(meta["doc_period"])
    return item


def _rerank_candidates_with_scores(
    reranker: Any,
    query: str,
    candidates: list[tuple[Chunk, float]],
    *,
    top_k: int,
    min_score: float | None,
    cliff_ratio: float | None,
    protect_top_k: int | None,
    local_rerank_lock: threading.Lock,
) -> list[tuple[Chunk, float]]:
    """
    Rerank candidates inside a single search call, returning [(Chunk, calibrated_score)].
    - Cloud API reranker runs concurrently without acquiring local_rerank_lock.
    - Local GPU/CPU reranker acquires local_rerank_lock.
    - On rerank exception, degrades cleanly to RRF candidates[:top_k] with conservative scores (< 0.85).
    """
    if not candidates:
        return []
    if reranker is None:
        return [
            (chunk, round(max(0.05, 0.50 - 0.02 * idx), 4))
            for idx, (chunk, _rrf_score) in enumerate(candidates[:top_k])
        ]

    is_api_reranker = getattr(reranker, "backend", None) == "api"
    has_details = isinstance(reranker, BGEReranker) or (
        getattr(type(reranker), "rerank_with_details", None) is not None
    )

    def _invoke() -> list[tuple[Chunk, float]]:
        if has_details:
            fn = reranker.rerank_with_details
            kwargs: dict[str, Any] = {
                "top_k": top_k,
                "min_score": min_score,
                "cliff_ratio": cliff_ratio,
            }
            try:
                if "protect_top_k" in inspect.signature(fn).parameters:
                    kwargs["protect_top_k"] = protect_top_k
            except (TypeError, ValueError):
                pass
            details = fn(query, candidates, **kwargs)
            return [(item.chunk, float(item.calibrated_score)) for item in details]

        fn = reranker.rerank
        kwargs = {
            "top_k": top_k,
            "min_score": min_score,
            "cliff_ratio": cliff_ratio,
        }
        try:
            params = inspect.signature(fn).parameters
            if "protect_top_k" in params and protect_top_k is not None:
                kwargs["protect_top_k"] = protect_top_k
        except (TypeError, ValueError):
            pass
        ranked = fn(query, candidates, **kwargs)
        return [(chunk, max(0.0, min(1.0, float(score)))) for chunk, score in ranked]

    try:
        if is_api_reranker:
            return _invoke()
        with local_rerank_lock:
            return _invoke()
    except Exception:
        # Rerank API retry exhaustion / error -> degrade to RRF top-k with conservative scores (< 0.85)
        return [
            (chunk, round(max(0.05, 0.50 - 0.02 * idx), 4))
            for idx, (chunk, _rrf_score) in enumerate(candidates[:top_k])
        ]


def build_retriever_tools(
    retriever: Retriever,
    reranker: BGEReranker | None = None,
    *,
    generator: Generator | None = None,
    rewrite_in_search: bool = False,
    bm25_top_k: int | None = None,
    vector_top_k: int | None = None,
    rrf_top_k: int | None = None,
    context_top_k: int | None = None,
    rerank_min_score: float | None = None,
    rerank_cliff_ratio: float | None = None,
    rerank_protect_top_k: int | None = None,
    extractive_compression: bool | None = None,
    compress_min_sim: float | None = None,
    compress_window: int | None = None,
    ref_registry: ChunkRefRegistry | None = None,
) -> tuple[Callable[..., str], Callable[[str, int, int], str] | None]:
    """
    Create thread-safe search and read_surrounding_chunks Python functions backed by Retriever.
    - Locks only local non-thread-safe Qdrant/Embedding operations; cloud API rerank calls run concurrently.
    - Keeps chunk text uncompressed by default (Stage 4 applies local extractive compression on demand).
    """
    retriever_lock = threading.Lock()
    local_rerank_lock = threading.Lock()
    default_final_k = context_top_k if context_top_k is not None else CONFIG.agent_search_top_k
    effective_min_score = CONFIG.agent_rerank_min_score if rerank_min_score is None else rerank_min_score
    effective_cliff_ratio = (
        CONFIG.agent_rerank_cliff_ratio if rerank_cliff_ratio is None else rerank_cliff_ratio
    )
    effective_protect_top_k = (
        CONFIG.agent_rerank_protect_top_k if rerank_protect_top_k is None else rerank_protect_top_k
    )
    # Stage 2 evidence pool keeps uncompressed original text unless explicitly opted in.
    enable_in_search_compression = bool(extractive_compression) if extractive_compression is not None else False
    fallback_registry = ref_registry or ChunkRefRegistry()

    def _active_registry() -> ChunkRefRegistry:
        return ref_registry or _ACTIVE_CHUNK_REF_REGISTRY.get() or fallback_registry

    def search(
        query: str,
        *,
        top_k: int | None = None,
        bm25_top_k: int | None = bm25_top_k,
        vector_top_k: int | None = vector_top_k,
        rrf_top_k: int | None = rrf_top_k,
        **filters: Any,
    ) -> str:
        variants = generator.rewrite_queries(query) if (rewrite_in_search and generator is not None) else None
        effective_k = top_k if top_k is not None else default_final_k
        cleaned_filters = {k: v for k, v in filters.items() if k in _SEARCH_FILTER_KEYS and v}

        with retriever_lock:
            candidates = retriever.search_with_stages(
                query=query,
                query_variants=variants,
                bm25_top_k=bm25_top_k,
                vector_top_k=vector_top_k,
                rrf_top_k=rrf_top_k,
                **cleaned_filters,
            ).candidates

        contexts = _rerank_candidates_with_scores(
            reranker,
            query,
            candidates,
            top_k=effective_k,
            min_score=effective_min_score,
            cliff_ratio=effective_cliff_ratio,
            protect_top_k=effective_protect_top_k,
            local_rerank_lock=local_rerank_lock,
        )

        if enable_in_search_compression and contexts:
            with retriever_lock:
                try:
                    contexts = compress_chunks(
                        query,
                        contexts,
                        getattr(retriever, "embedder", None),
                        min_sim=compress_min_sim,
                        window=compress_window,
                    )
                except Exception:
                    pass

        if not contexts:
            return "NO_RELEVANT_CHUNKS"
        registry = _active_registry()
        return json.dumps(
            [
                format_chunk_for_agent(chunk, ref_registry=registry, calibrated_score=cal_score)
                for chunk, cal_score in contexts
            ],
            ensure_ascii=False,
        )

    search.embedder = getattr(retriever, "embedder", None)  # type: ignore[attr-defined]
    search._embedder_lock = retriever_lock  # type: ignore[attr-defined]

    if not hasattr(retriever, "get_document_chunks"):
        return search, None

    def read_chunks(doc_id: str, start_index: int, end_index: int) -> str:
        with retriever_lock:
            chunks = retriever.get_document_chunks(doc_id, start_index=start_index, end_index=end_index)
        if not chunks:
            return "NO_SURROUNDING_CHUNKS"
        registry = _active_registry()
        return json.dumps(
            [format_chunk_for_agent(chunk, ref_registry=registry) for chunk in chunks],
            ensure_ascii=False,
        )

    return search, read_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Agentic RAG system a question.")
    parser.add_argument("question", nargs="?", help="Question to ask (omit with --interactive for chat mode).")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive multi-turn session with conversation memory and query clarification.",
    )
    parser.add_argument(
        "--single-agent",
        action="store_true",
        help="Run a single-turn 4-stage query directly without multi-turn session state.",
    )
    parser.add_argument(
        "--rewrite-in-search",
        action="store_true",
        help="Also generate extra LLM query variants inside each search call.",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=CONFIG.agent_max_searches,
        help=f"Search budget hint (default: {CONFIG.agent_max_searches}).",
    )
    args = parser.parse_args()
    if not args.interactive and not args.question:
        parser.error("Provide a question or pass --interactive.")

    generator = Generator() if args.rewrite_in_search else None
    retriever: Retriever | None = None
    reranker: BGEReranker | None = None
    tools_cache: tuple[Callable[..., str], Callable[[str, int, int], str] | None] | None = None
    init_lock = threading.Lock()

    def _ensure_tools() -> tuple[Callable[..., str], Callable[[str, int, int], str] | None]:
        nonlocal retriever, reranker, tools_cache
        if tools_cache is None:
            with init_lock:
                if tools_cache is None:
                    retriever = Retriever()
                    reranker = BGEReranker() if CONFIG.rerank_enabled else None
                    tools_cache = build_retriever_tools(
                        retriever,
                        reranker,
                        generator=generator,
                        rewrite_in_search=args.rewrite_in_search,
                    )
        return tools_cache

    class _LazySearchCallable:
        def __call__(
            self,
            query: str,
            *,
            top_k: int | None = None,
            bm25_top_k: int | None = None,
            vector_top_k: int | None = None,
            rrf_top_k: int | None = None,
            **filters: Any,
        ) -> str:
            search_fn, _ = _ensure_tools()
            return search_fn(
                query,
                top_k=top_k,
                bm25_top_k=bm25_top_k,
                vector_top_k=vector_top_k,
                rrf_top_k=rrf_top_k,
                **filters,
            )

        @property
        def embedder(self) -> Any:
            if tools_cache is None:
                return None
            return getattr(tools_cache[0], "embedder", None)

        @property
        def _embedder_lock(self) -> threading.Lock | None:
            if tools_cache is None:
                return None
            return getattr(tools_cache[0], "_embedder_lock", None)

    lazy_search = _LazySearchCallable()

    def lazy_read(doc_id: str, start_index: int, end_index: int) -> str:
        _, read_fn = _ensure_tools()
        return read_fn(doc_id, start_index, end_index) if read_fn is not None else "NO_SURROUNDING_CHUNKS"

    try:
        if args.interactive:
            session = AgenticRAGSession(max_searches=args.max_searches, allow_clarification=True)
            print("Interactive Agentic RAG session started. Type '/clear' to reset memory, '/exit' to quit.")
            while True:
                try:
                    user_input = input("\nYou> ").strip()
                except EOFError:
                    break
                if not user_input:
                    continue
                if user_input.lower() in {"/exit", "/quit"}:
                    break
                if user_input.lower() == "/clear":
                    session.reset()
                    print("Session memory cleared.")
                    continue
                trace = session.ask(user_input, lazy_search, read_chunks=lazy_read)
                prefix = "Assistant (Clarification)>" if trace.needs_clarification else "Assistant>"
                print(f"{prefix} {trace.answer}")
            return

        if args.single_agent:
            print(answer_question(args.question, lazy_search, args.max_searches, read_chunks=lazy_read))
        else:
            trace = run_agentic_rag(
                args.question,
                lazy_search,
                read_chunks=lazy_read,
                max_searches=args.max_searches,
                allow_clarification=False,
            )
            print(trace.answer)
    except (RuntimeError, ValueError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if retriever is not None:
            retriever.close()


if __name__ == "__main__":
    main()
