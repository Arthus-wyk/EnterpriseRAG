from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..generation.generator import Generator

ABSTENTION_PATTERNS = [
    re.compile(r"\bnot available in the retrieved context\b", re.I),
    re.compile(r"\b(?:does|do|did)\s+not\s+contain\s+(?:enough|sufficient)\s+(?:evidence|information)\b", re.I),
    re.compile(r"\bnot enough (?:evidence|information)\b", re.I),
    re.compile(r"\binsufficient (?:evidence|information|context)\b", re.I),
    re.compile(r"\b(?:cannot|can't|could not|unable to)\s+(?:be\s+)?(?:determined|answer|verify|confirm|find)\b", re.I),
    re.compile(r"\bnot\s+(?:fully\s+)?answerable\b", re.I),
    re.compile(r"\bnot\s+(?:fully\s+)?(?:specified|mentioned|provided(?!\s+for\b)|found)\b", re.I),
    re.compile(
        r"\bnot\s+(?:fully\s+)?available\b"
        r"(?!\s+(?:"
        r"to\s+(?:fund|pay|cover|satisfy|service|repay|meet|distribute|support|offset|borrow|withdraw|common|shareholders|stockholders|creditors|finance)"
        r"|for\s+(?:sale|distribution|borrowing|general|immediate|use|dividends?|repurchases?|withdrawal|pledge|collateral|offset|reinvestment)"
        r"|under\s+(?:the|our|its|this|any)"
        r"|as\s+(?:collateral|security)"
        r"))",
        re.I,
    ),
    re.compile(
        r"\bno\s+(?:relevant\s+)?(?:evidence|information|record|context|data)\b"
        r"(?!\s+(?:"
        r"gaps?|issues?|discrepanc(?:y|ies)|limitations?|omissions?|shortages?|missing"
        r"|was\s+missing|were\s+missing"
        r"|of\s+(?:impairment|fraud|default|breach|weakness|material)"
        r"))",
        re.I,
    ),
    re.compile(r"(?:未提及|没有提及|信息不足|证据不足|无法确定|无法回答|未找到相关信息)"),
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "in", "into", "is", "it",
    "its", "may", "might", "must", "of", "on", "or", "should", "that", "the", "their",
    "them", "there", "these", "they", "this", "to", "was", "we", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "only", "also", "about", "such",
    "example", "including", "includes", "include", "using", "used", "use", "based",
}

FACT_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_./:%-]*|[\u4e00-\u9fff]+")

MAX_JUDGE_CONTEXT_CHARS = 40_000

LLM_JUDGE_SYSTEM_PROMPT = """You are a strict enterprise RAG evaluation judge.
Given a question, its type, gold atomic answer_facts, retrieved context snippets, and a model answer:
1. For each atomic fact in answer_facts (in exact order), decide if the model answer clearly and accurately states that fact (true/false).
2. Score faithfulness (0.0 to 1.0): fraction of factual claims in the model answer that are directly supported by the retrieved context (1.0 if the model cleanly abstains when evidence is missing).
3. If question_type is "conflicting_info", set conflict_resolved to true only if the answer adopts the latest/authoritative conclusion (and does not present an outdated figure as the final answer); otherwise null.
4. If question_type is "info_not_found", set abstention_correct to true only if the answer clearly states the requested information is missing/unanswerable or caveats the gap without fabricating missing specifics; otherwise null.
5. Decide `abstained` (true/false): true ONLY if the model refuses or declines to answer the core question due to missing evidence; false if the model answers the core question, even when it includes a partial caveat or notes secondary missing details.

Return ONLY valid JSON matching the requested schema.
""".strip()

LLM_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "fact_verdicts": {
            "type": "array",
            "items": {"type": "boolean"},
        },
        "faithfulness_score": {"type": "number"},
        "conflict_resolved": {"type": ["boolean", "null"]},
        "abstention_correct": {"type": ["boolean", "null"]},
        "abstained": {"type": "boolean"},
        "brief_rationale": {"type": "string"},
    },
    "required": ["fact_verdicts", "faithfulness_score", "conflict_resolved", "abstention_correct"],
    "additionalProperties": False,
}

LLM_GOLD_ACCURACY_SYSTEM_PROMPT = """You are a strict financial QA evaluation judge (FinanceBench standard).
Given a financial question, the gold reference answer, optional justification, retrieved context snippets, and a model answer:
1. Decide `answer_correct` (true/false): whether the model answer agrees with the gold answer.
   - Accept equivalent units and formatting (e.g. "$1577.00" when the question asks in USD millions equals "$1,577 million" or "$1.577 billion").
   - Accept reasonable rounding differences (within ~2% relative tolerance) when the figure and methodology clearly match.
   - Accept standard sign conventions for outflows/expenses (e.g. "(1,577)" vs "1,577" for CapEx).
   - For qualitative or Yes/No questions, require the same conclusion/polarity and core supporting reasoning.
   - Mark false for wrong numbers, wrong entity/period, opposite conclusions, fabricated figures, or abstaining when the gold answer is answerable.
2. Score `faithfulness_score` (0.0 to 1.0): fraction of factual claims in the model answer supported by the retrieved context (1.0 if cleanly abstaining when context lacks evidence).
3. Decide `abstained` (true/false): true ONLY if the model refuses or declines to answer the core question due to missing evidence; false if the model answers the core question, even when it includes a partial caveat or notes secondary missing details.

Return ONLY valid JSON matching the requested schema.
""".strip()

LLM_GOLD_ACCURACY_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_correct": {"type": "boolean"},
        "faithfulness_score": {"type": "number"},
        "abstained": {"type": "boolean"},
        "brief_rationale": {"type": "string"},
    },
    "required": ["answer_correct", "faithfulness_score"],
    "additionalProperties": False,
}

_NUMBER_UNIT_RE = re.compile(
    r"(?P<paren>\(\s*)?"
    r"(?P<sign>[-+])?\s*\$?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<pct>%)?"
    r"(?(paren)\s*\))?"
    r"(?:\s*(?P<unit>trillion|billion|million|thousand|bn|mn|mm|k|b|m)\b)?",
    re.I,
)
_YES_NO_START_RE = re.compile(r"^\s*(yes|no)\b", re.I)
_PAGE_RANGE_STR_RE = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+))?\s*$")


def detect_abstention(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    return any(pattern.search(text) for pattern in ABSTENTION_PATTERNS)


def compute_doc_recall(retrieved_doc_ids: Iterable[str], expected_doc_ids: Iterable[str]) -> tuple[float | None, bool | None]:
    expected = {str(d).strip().lower() for d in expected_doc_ids if str(d).strip()}
    if not expected:
        return None, None
    retrieved = {str(d).strip().lower() for d in retrieved_doc_ids if str(d).strip()}
    matched = len(expected & retrieved)
    recall = matched / len(expected)
    return recall, matched == len(expected)


def _chunk_page_bounds(context: dict[str, Any]) -> tuple[int, int] | None:
    start = int(context.get("page_start") or 0)
    end = int(context.get("page_end") or 0)
    if start > 0 or end > 0:
        lo = start if start > 0 else end
        hi = end if end > 0 else start
        return (min(lo, hi), max(lo, hi))
    page_str = str(context.get("page") or "").strip()
    if page_str:
        match = _PAGE_RANGE_STR_RE.match(page_str)
        if match:
            p1 = int(match.group(1))
            p2 = int(match.group(2)) if match.group(2) else p1
            return (min(p1, p2), max(p1, p2))
    return None


def compute_page_recall(
    context_payloads: Iterable[dict[str, Any]],
    expected_evidence_pages: Iterable[dict[str, Any]],
) -> tuple[float | None, bool | None, int | None]:
    """
    Compute FinanceBench page-level recall across retrieved chunk payloads.
    Each target in `expected_evidence_pages` is `{"doc_id": "<doc_name>", "page": <1-indexed PDF page>}`.
    Returns `(page_recall, page_all_hit, first_page_rank)`.
    """
    targets: set[tuple[str, int]] = set()
    for item in expected_evidence_pages or ():
        doc_id = str(item.get("doc_id") or item.get("doc_name") or "").strip().lower()
        page_val = item.get("page")
        if doc_id and page_val is not None:
            targets.add((doc_id, int(page_val)))
    if not targets:
        return None, None, None

    matched: set[tuple[str, int]] = set()
    first_rank: int | None = None
    for fallback_rank, ctx in enumerate(context_payloads, start=1):
        doc_id = str(ctx.get("doc_id") or "").strip().lower()
        if not doc_id:
            continue
        bounds = _chunk_page_bounds(ctx)
        if bounds is None:
            continue
        lo, hi = bounds
        rank = int(ctx.get("rank") or fallback_rank)
        for target_doc, target_page in targets:
            if doc_id == target_doc and lo <= target_page <= hi:
                matched.add((target_doc, target_page))
                if first_rank is None:
                    first_rank = rank

    recall = len(matched) / len(targets)
    return recall, len(matched) == len(targets), first_rank


def _extract_numeric_candidates(text: str) -> list[tuple[float, str]]:
    """Extract numeric values (magnitude + unit tag) while skipping standalone calendar years (1990-2035)."""
    results: list[tuple[float, str]] = []
    for match in _NUMBER_UNIT_RE.finditer(text or ""):
        raw_num = match.group("num").replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        unit = (match.group("unit") or "").lower()
        is_pct = bool(match.group("pct"))
        has_currency = "$" in match.group(0)
        # Skip plain 4-digit calendar years (e.g. FY2018, 2022) when not marked as currency/percent/unit
        if not is_pct and not has_currency and not unit and "." not in raw_num and 1990 <= val <= 2035:
            continue
        results.append((abs(val), "%" if is_pct else unit))
    return results


def _numbers_equivalent(gold_val: float, gold_unit: str, pred_val: float, pred_unit: str, rel_tol: float = 0.02) -> bool:
    if gold_val == 0.0 and pred_val == 0.0:
        return True
    scale_factors = [1.0]
    unit_scale = {
        "thousand": 1e3, "k": 1e3,
        "million": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6,
        "billion": 1e9, "bn": 1e9, "b": 1e9,
        "trillion": 1e12,
    }
    if gold_unit in unit_scale and pred_unit in unit_scale:
        scale_factors = [unit_scale[pred_unit] / unit_scale[gold_unit]]
    elif gold_unit != "%" and pred_unit != "%":
        # Gold in FinanceBench often omits "million"/"billion" because the unit is stated in the question
        scale_factors = [1.0, 1e3, 1e-3, 1e6, 1e-6]
    elif gold_unit == "%" or pred_unit == "%":
        scale_factors = [1.0, 100.0, 0.01]

    for factor in scale_factors:
        scaled_pred = pred_val * factor
        denom = max(abs(gold_val), 1e-9)
        if abs(scaled_pred - gold_val) / denom <= rel_tol or abs(scaled_pred - gold_val) <= 0.02:
            return True
    return False


def grade_gold_answer_lexical(gold_answer: str, model_answer: str) -> tuple[bool, float]:
    """Fast zero-cost accuracy estimator for FinanceBench gold answers without atomic answer_facts."""
    gold = (gold_answer or "").strip()
    pred = (model_answer or "").strip()
    if not gold or not pred:
        return False, 0.0

    # Check Yes/No polarity first when the gold answer leads with Yes/No
    gold_yn = _YES_NO_START_RE.match(gold)
    if gold_yn:
        expected_yn = gold_yn.group(1).lower()
        pred_yn = _YES_NO_START_RE.match(pred)
        if pred_yn and pred_yn.group(1).lower() != expected_yn:
            return False, 0.0
        if not pred_yn:
            if expected_yn == "yes" and re.search(r"\bno[.,!\s]|not\s+(?:a\s+)?(?:capital|healthy|maintain)", pred[:120], re.I):
                return False, 0.0
            if expected_yn == "no" and re.search(r"^\s*yes\b", pred[:40], re.I):
                return False, 0.0

    gold_nums = _extract_numeric_candidates(gold)
    pred_nums = _extract_numeric_candidates(pred)
    if gold_nums:
        matched_nums = sum(
            1 for gv, gu in gold_nums
            if any(_numbers_equivalent(gv, gu, pv, pu) for pv, pu in pred_nums)
        )
        num_score = matched_nums / len(gold_nums)
        # Short numeric gold answers (e.g. "$1577.00", "$8.70", "24.26") rely directly on numeric match
        if len(gold.split()) <= 6:
            return num_score >= 1.0, num_score
        _tok_ok, tok_score = score_fact_lexical(gold, pred, threshold=0.45)
        combined = 0.7 * num_score + 0.3 * tok_score
        return (num_score >= 0.5 and combined >= 0.6), combined

    ok, tok_score = score_fact_lexical(gold, pred, threshold=0.5)
    if gold_yn:
        pred_yn = _YES_NO_START_RE.match(pred)
        if pred_yn and pred_yn.group(1).lower() == gold_yn.group(1).lower() and tok_score >= 0.25:
            return True, max(tok_score, 0.6)
    return ok, tok_score


def compute_mrr(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / float(rank)


def extract_salient_tokens(text: str) -> set[str]:
    lowered = (text or "").lower()
    raw_tokens = FACT_TOKEN_RE.findall(lowered)
    tokens: set[str] = set()
    for token in raw_tokens:
        if token in STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        tokens.add(token)
        # Split dotted/hyphenated tokens as backup while keeping exact token
        if any(sep in token for sep in ("_", "-", "/", ".")):
            for part in re.split(r"[_./-]+", token):
                if part and part not in STOPWORDS and (len(part) > 1 or part.isdigit()):
                    tokens.add(part)
    return tokens


def score_fact_lexical(fact: str, answer: str, threshold: float = 0.5) -> tuple[bool, float]:
    fact_tokens = extract_salient_tokens(fact)
    if not fact_tokens:
        return True, 1.0
    answer_tokens = extract_salient_tokens(answer)
    if not answer_tokens:
        return False, 0.0

    # Numbers and exact identifiers carry higher weight in enterprise facts
    weighted_total = 0.0
    weighted_hits = 0.0
    for token in fact_tokens:
        weight = 2.0 if any(ch.isdigit() for ch in token) or "_" in token or "." in token else 1.0
        weighted_total += weight
        if token in answer_tokens:
            weighted_hits += weight

    coverage = weighted_hits / weighted_total if weighted_total > 0 else 0.0
    return coverage >= threshold, coverage


def grade_record_lexical(
    *,
    question_type: str,
    answer: str,
    answer_facts: list[str],
    expected_doc_ids: list[str],
    contexts: list[dict[str, Any]] | None = None,
    gold_answer: str = "",
) -> dict[str, Any]:
    abstained = detect_abstention(answer)
    is_unanswerable = question_type == "info_not_found" or len(expected_doc_ids) == 0
    answer_correct: bool | None = None

    if is_unanswerable:
        abstention_correct: bool | None = abstained
        fact_verdicts = [abstained] if answer_facts else []
        fact_recall: float | None = 1.0 if abstained else 0.0
        answer_correct = abstained
    else:
        abstention_correct = None
        if answer_facts:
            verdicts_and_scores = [score_fact_lexical(fact, answer) for fact in answer_facts]
            fact_verdicts = [v for v, _ in verdicts_and_scores]
            fact_recall = sum(1 for v in fact_verdicts if v) / len(fact_verdicts)
            answer_correct = (not abstained) and fact_recall >= 0.6
        elif gold_answer.strip():
            if abstained:
                answer_correct = False
                fact_recall = 0.0
            else:
                answer_correct, score = grade_gold_answer_lexical(gold_answer, answer)
                fact_recall = 1.0 if answer_correct else score
            fact_verdicts = [bool(answer_correct)]
        else:
            fact_verdicts = []
            fact_recall = None

    # Estimate lexical grounding against retrieved context previews/texts
    faithfulness: float | None = None
    if contexts is not None:
        if abstained:
            faithfulness = 1.0
        else:
            ctx_text = " ".join(str(c.get("text") or c.get("text_preview") or "") for c in contexts)
            ans_tokens = extract_salient_tokens(answer)
            ctx_tokens = extract_salient_tokens(ctx_text)
            if ans_tokens and ctx_tokens:
                faithfulness = len(ans_tokens & ctx_tokens) / len(ans_tokens)
            elif ans_tokens:
                faithfulness = 0.0
            else:
                faithfulness = 1.0

    conflict_resolved: bool | None = None
    if question_type == "conflicting_info" and fact_recall is not None:
        conflict_resolved = (not abstained) and fact_recall >= 0.6

    return {
        "grader": "lexical",
        "abstained": abstained,
        "abstention_correct": abstention_correct,
        "answer_correct": answer_correct,
        "fact_verdicts": fact_verdicts,
        "fact_recall": fact_recall,
        "faithfulness_score": faithfulness,
        "conflict_resolved": conflict_resolved,
    }


class FactGrader:
    """Grades atomic answer_facts, faithfulness, conflict resolution, and abstention."""

    def __init__(self, mode: str = "lexical", generator: Generator | None = None) -> None:
        normalized = (mode or "lexical").strip().lower()
        if normalized not in {"none", "lexical", "llm"}:
            raise ValueError(f"Unsupported grader mode: {mode}")
        self.mode = normalized
        self.generator = generator

    def grade(
        self,
        *,
        question: str,
        question_type: str,
        answer: str,
        gold_answer: str,
        answer_facts: list[str],
        expected_doc_ids: list[str],
        contexts: list[dict[str, Any]] | None = None,
        justification: str = "",
    ) -> dict[str, Any]:
        if self.mode == "none":
            return {
                "grader": "none",
                "abstained": detect_abstention(answer),
                "abstention_correct": None,
                "answer_correct": None,
                "fact_verdicts": [],
                "fact_recall": None,
                "faithfulness_score": None,
                "conflict_resolved": None,
            }
        if self.mode == "lexical":
            return grade_record_lexical(
                question_type=question_type,
                answer=answer,
                answer_facts=answer_facts,
                expected_doc_ids=expected_doc_ids,
                contexts=contexts,
                gold_answer=gold_answer,
            )
        return self._grade_llm(
            question=question,
            question_type=question_type,
            answer=answer,
            gold_answer=gold_answer,
            answer_facts=answer_facts,
            expected_doc_ids=expected_doc_ids,
            contexts=contexts or [],
            justification=justification,
        )

    def _grade_llm(
        self,
        *,
        question: str,
        question_type: str,
        answer: str,
        gold_answer: str,
        answer_facts: list[str],
        expected_doc_ids: list[str],
        contexts: list[dict[str, Any]],
        justification: str = "",
    ) -> dict[str, Any]:
        gen = self.generator or Generator()
        self.generator = gen

        context_snippets: list[dict[str, Any]] = []
        used_chars = 0
        for c in contexts:
            text = str(c.get("text") or c.get("text_preview") or "")
            if context_snippets and used_chars + len(text) > MAX_JUDGE_CONTEXT_CHARS:
                break
            context_snippets.append({
                "doc_id": c.get("doc_id", ""),
                "page": c.get("page", ""),
                "source_type": c.get("source_type", ""),
                "title": c.get("title", ""),
                "text": text,
            })
            used_chars += len(text)
        abstained = detect_abstention(answer)
        is_unanswerable = question_type == "info_not_found" or len(expected_doc_ids) == 0

        # Direct FinanceBench / gold-answer accuracy judge when atomic answer_facts are not provided
        if not answer_facts and not is_unanswerable and gold_answer.strip():
            payload_in: dict[str, Any] = {
                "question_type": question_type,
                "question": question,
                "gold_answer": gold_answer,
                "model_answer": answer,
                "retrieved_contexts": context_snippets,
            }
            if justification.strip():
                payload_in["justification"] = justification.strip()
            prompt = (
                f"Required JSON schema:\n{json.dumps(LLM_GOLD_ACCURACY_SCHEMA)}\n\n"
                f"Evaluation payload:\n{json.dumps(payload_in, ensure_ascii=False)}"
            )
            try:
                raw = gen._generate_with_ollama(
                    prompt,
                    system_prompt=LLM_GOLD_ACCURACY_SYSTEM_PROMPT,
                    response_format=LLM_GOLD_ACCURACY_SCHEMA,
                )
                parsed = json.loads(raw)
                answer_correct = bool(parsed.get("answer_correct", False))
                raw_abstained = parsed.get("abstained")
                effective_abstained = bool(raw_abstained) if isinstance(raw_abstained, bool) else abstained
                # When LLM Judge explicitly determines the answer is correct, never classify as abstention.
                if answer_correct:
                    effective_abstained = False
                faithfulness = parsed.get("faithfulness_score")
                if isinstance(faithfulness, (int, float)):
                    faithfulness = max(0.0, min(1.0, float(faithfulness)))
                else:
                    faithfulness = None
                return {
                    "grader": "llm",
                    "abstained": effective_abstained,
                    "abstention_correct": None,
                    "answer_correct": answer_correct,
                    "fact_verdicts": [answer_correct],
                    "fact_recall": 1.0 if answer_correct else 0.0,
                    "faithfulness_score": faithfulness,
                    "conflict_resolved": None,
                    "judge_rationale": str(parsed.get("brief_rationale", "")),
                }
            except Exception as exc:
                fallback = grade_record_lexical(
                    question_type=question_type,
                    answer=answer,
                    answer_facts=answer_facts,
                    expected_doc_ids=expected_doc_ids,
                    contexts=contexts,
                    gold_answer=gold_answer,
                )
                fallback["grader"] = "lexical_fallback"
                fallback["judge_error"] = str(exc)
                return fallback

        payload_in = {
            "question_type": question_type,
            "question": question,
            "gold_answer": gold_answer,
            "answer_facts": answer_facts,
            "model_answer": answer,
            "retrieved_contexts": context_snippets,
        }
        prompt = (
            f"Required JSON schema:\n{json.dumps(LLM_JUDGE_SCHEMA)}\n\n"
            f"Evaluation payload:\n{json.dumps(payload_in, ensure_ascii=False)}"
        )
        try:
            raw = gen._generate_with_ollama(
                prompt,
                system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
                response_format=LLM_JUDGE_SCHEMA,
            )
            parsed = json.loads(raw)
            verdicts = [bool(v) for v in parsed.get("fact_verdicts", [])]
            if answer_facts and len(verdicts) != len(answer_facts):
                # Align length defensively
                verdicts = (verdicts + [False] * len(answer_facts))[:len(answer_facts)]
            fact_recall = (sum(1 for v in verdicts if v) / len(verdicts)) if verdicts else None
            faithfulness = parsed.get("faithfulness_score")
            if isinstance(faithfulness, (int, float)):
                faithfulness = max(0.0, min(1.0, float(faithfulness)))
            else:
                faithfulness = None
            raw_abstained = parsed.get("abstained")
            effective_abstained = bool(raw_abstained) if isinstance(raw_abstained, bool) else abstained
            abstention_correct = parsed.get("abstention_correct")
            if is_unanswerable and abstention_correct is None:
                abstention_correct = effective_abstained
            if is_unanswerable and abstention_correct is not None:
                fact_recall = 1.0 if abstention_correct else 0.0
            conflict_resolved = parsed.get("conflict_resolved")
            answer_correct = (
                bool(abstention_correct)
                if is_unanswerable
                else ((not effective_abstained) and fact_recall is not None and fact_recall >= 0.6)
            )
            return {
                "grader": "llm",
                "abstained": effective_abstained,
                "abstention_correct": abstention_correct if is_unanswerable else None,
                "answer_correct": answer_correct,
                "fact_verdicts": verdicts,
                "fact_recall": fact_recall,
                "faithfulness_score": faithfulness,
                "conflict_resolved": conflict_resolved if question_type == "conflicting_info" else None,
                "judge_rationale": str(parsed.get("brief_rationale", "")),
            }
        except Exception as exc:
            fallback = grade_record_lexical(
                question_type=question_type,
                answer=answer,
                answer_facts=answer_facts,
                expected_doc_ids=expected_doc_ids,
                contexts=contexts,
                gold_answer=gold_answer,
            )
            fallback["grader"] = "lexical_fallback"
            fallback["judge_error"] = str(exc)
            return fallback


def classify_failure(record: dict[str, Any], fact_pass_threshold: float = 0.6) -> str:
    """Assign a single deterministic root-cause bucket for Harness error analysis."""
    qtype = str(record.get("question_type", ""))
    expected = [d for d in record.get("expected_doc_ids", []) if d]
    abstained = bool(record.get("abstained", detect_abstention(str(record.get("answer", "")))))
    fact_recall = record.get("fact_recall")
    abstention_correct = record.get("abstention_correct")

    # 1. Unanswerable questions (info_not_found)
    if qtype == "info_not_found" or not expected:
        passed = abstention_correct if abstention_correct is not None else abstained
        return "pass" if passed else "hallucination_on_unanswerable"

    final_hit = bool(record.get("retrieval_hit", False))
    rrf_hit = record.get("rrf_retrieval_hit")
    all_doc_recall = record.get("all_doc_recall")
    if all_doc_recall is None:
        all_doc_recall, _ = compute_doc_recall(record.get("retrieved_doc_ids", []), expected)
    is_agent = record.get("agent_trace") is not None or record.get("mode") == "agent"

    # 2. Check pass first when graded.
    # When LLM Judge explicitly marks answer_correct=True, do not let regex veto into false_abstention.
    answer_correct = record.get("answer_correct")
    if answer_correct is True:
        conflict_ok = True
        if qtype == "conflicting_info" and record.get("conflict_resolved") is False:
            conflict_ok = False
        if conflict_ok:
            return "pass"
    if fact_recall is not None:
        conflict_ok = True
        if qtype == "conflicting_info" and record.get("conflict_resolved") is False:
            conflict_ok = False
        if not abstained and fact_recall >= fact_pass_threshold and conflict_ok:
            return "pass"

    # 3. Retrieval & Reranking root causes
    if not final_hit:
        if rrf_hit is True:
            return "rerank_drop"
        if is_agent:
            return "agent_navigation_error"
        return "retrieval_miss"

    # 4. Partial multi-doc miss
    if len(expected) > 1 and all_doc_recall is not None and all_doc_recall < 1.0:
        return "partial_multi_doc_miss"

    # 5. False abstention when evidence was retrieved
    if abstained:
        return "false_abstention"

    # 6. If no fact grader ran, retrieval hit counts as ungraded_retrieved
    if fact_recall is None:
        return "ungraded_retrieved"

    return "synthesis_or_conflict_error"


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def summarize_harness_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute full Phase 1 Harness metrics, 10-type slice breakdown, and failure taxonomy."""
    total = len(records)
    if total == 0:
        return {"total": 0, "by_question_type": {}, "failure_taxonomy": {}}

    answerable = [r for r in records if r.get("question_type") != "info_not_found" and r.get("expected_doc_ids")]
    unanswerable = [r for r in records if r.get("question_type") == "info_not_found" or not r.get("expected_doc_ids")]

    def hit_rate(rows: list[dict[str, Any]], key: str) -> float | None:
        if not rows:
            return None
        return sum(1 for r in rows if r.get(key)) / len(rows)

    all_doc_recalls: list[float] = []
    all_doc_hits: list[bool] = []
    page_recalls: list[float] = []
    page_hits: list[bool] = []
    page_all_hits: list[bool] = []
    page_mrrs: list[float] = []
    bm25_page_recalls: list[float] = []
    vector_page_recalls: list[float] = []
    rrf_page_recalls: list[float] = []
    answer_correct_list: list[bool] = []
    mrrs: list[float] = []
    rrf_mrrs: list[float] = []
    fact_recalls: list[float] = []
    faithfulness_scores: list[float] = []
    conflict_scores: list[bool] = []
    latencies: list[float] = []
    tool_calls_list: list[float] = []
    prompt_tokens_list: list[float] = []
    completion_tokens_list: list[float] = []
    budget_exhausted_count = 0
    redundant_queries_total = 0
    total_queries_total = 0

    # Abstention confusion matrix
    tp_abstain = 0  # unanswerable & abstained
    fp_abstain = 0  # answerable & abstained
    fn_abstain = 0  # unanswerable & did not abstain

    failure_counts: Counter[str] = Counter()
    by_type_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in records:
        qtype = str(r.get("question_type") or "unknown")
        by_type_rows[qtype].append(r)

        expected = r.get("expected_doc_ids") or []
        is_unanswerable = qtype == "info_not_found" or not expected
        abstained = bool(r.get("abstained", detect_abstention(str(r.get("answer", "")))))
        if not is_unanswerable and r.get("answer_correct") is True:
            abstained = False
        if is_unanswerable:
            if abstained:
                tp_abstain += 1
            else:
                fn_abstain += 1
        else:
            if abstained:
                fp_abstain += 1
            recall, all_hit = compute_doc_recall(r.get("retrieved_doc_ids", []), expected)
            if recall is not None:
                all_doc_recalls.append(recall)
            if all_hit is not None:
                all_doc_hits.append(all_hit)
            mrrs.append(compute_mrr(r.get("retrieval_rank")))
            rrf_mrrs.append(compute_mrr(r.get("rrf_retrieval_rank")))

            if r.get("page_recall") is not None:
                page_recalls.append(float(r["page_recall"]))
            if r.get("page_hit") is not None:
                page_hits.append(bool(r["page_hit"]))
            if r.get("page_all_hit") is not None:
                page_all_hits.append(bool(r["page_all_hit"]))
            if r.get("page_mrr") is not None:
                page_mrrs.append(float(r["page_mrr"]))
            if r.get("bm25_page_recall") is not None:
                bm25_page_recalls.append(float(r["bm25_page_recall"]))
            if r.get("vector_page_recall") is not None:
                vector_page_recalls.append(float(r["vector_page_recall"]))
            if r.get("rrf_page_recall") is not None:
                rrf_page_recalls.append(float(r["rrf_page_recall"]))

        if r.get("answer_correct") is not None:
            answer_correct_list.append(bool(r["answer_correct"]))
        if r.get("fact_recall") is not None:
            fact_recalls.append(float(r["fact_recall"]))
        if r.get("faithfulness_score") is not None:
            faithfulness_scores.append(float(r["faithfulness_score"]))
        if qtype == "conflicting_info" and r.get("conflict_resolved") is not None:
            conflict_scores.append(bool(r["conflict_resolved"]))

        if r.get("latency_ms") is not None:
            latencies.append(float(r["latency_ms"]))

        trace = r.get("agent_trace")
        if isinstance(trace, dict):
            n_searches = int(trace.get("num_searches", 0))
            tool_calls_list.append(float(n_searches))
            total_queries_total += n_searches
            redundant_queries_total += int(trace.get("redundant_queries", 0))
            if trace.get("budget_exhausted"):
                budget_exhausted_count += 1
            if trace.get("prompt_tokens") is not None:
                prompt_tokens_list.append(float(trace["prompt_tokens"]))
            if trace.get("completion_tokens") is not None:
                completion_tokens_list.append(float(trace["completion_tokens"]))

        failure = r.get("failure_mode") or classify_failure(r)
        failure_counts[failure] += 1

    abstain_precision = tp_abstain / (tp_abstain + fp_abstain) if (tp_abstain + fp_abstain) else None
    abstain_recall = tp_abstain / (tp_abstain + fn_abstain) if (tp_abstain + fn_abstain) else None
    if abstain_precision is not None and abstain_recall is not None and (abstain_precision + abstain_recall) > 0:
        abstain_f1 = 2 * abstain_precision * abstain_recall / (abstain_precision + abstain_recall)
    elif unanswerable:
        abstain_f1 = 0.0
    else:
        abstain_f1 = None

    by_question_type: dict[str, Any] = {}
    for qtype, rows in sorted(by_type_rows.items()):
        q_ans = [r for r in rows if r.get("expected_doc_ids")]
        q_fact_recalls = [float(r["fact_recall"]) for r in rows if r.get("fact_recall") is not None]
        q_acc = [bool(r["answer_correct"]) for r in rows if r.get("answer_correct") is not None]
        q_page_recalls = [float(r["page_recall"]) for r in q_ans if r.get("page_recall") is not None]
        q_all_recalls = [
            rec for r in q_ans
            if (rec := compute_doc_recall(r.get("retrieved_doc_ids", []), r.get("expected_doc_ids", []))[0]) is not None
        ]
        q_failures = Counter(r.get("failure_mode") or classify_failure(r) for r in rows)
        by_question_type[qtype] = {
            "count": len(rows),
            "rrf_hit_rate": hit_rate(q_ans, "rrf_retrieval_hit"),
            "final_hit_rate": hit_rate(q_ans, "retrieval_hit"),
            "all_doc_recall": _mean(q_all_recalls),
            "page_recall": _mean(q_page_recalls),
            "accuracy": (sum(1 for a in q_acc if a) / len(q_acc)) if q_acc else None,
            "fact_recall_mean": _mean(q_fact_recalls),
            "pass_rate": q_failures.get("pass", 0) / len(rows),
            "top_failure": next((k for k, _ in q_failures.most_common() if k != "pass"), None),
        }

    failure_taxonomy = {
        mode: {"count": count, "rate": count / total}
        for mode, count in failure_counts.most_common()
    }

    rerank_drop_count = failure_counts.get("rerank_drop", 0)
    rrf_hit_count = sum(1 for r in answerable if r.get("rrf_retrieval_hit"))

    summary: dict[str, Any] = {
        "total": total,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "accuracy": (sum(1 for a in answer_correct_list if a) / len(answer_correct_list)) if answer_correct_list else None,
        "bm25_retrieval_hit_rate_answerable": hit_rate(answerable, "bm25_retrieval_hit"),
        "vector_retrieval_hit_rate_answerable": hit_rate(answerable, "vector_retrieval_hit"),
        "rrf_retrieval_hit_rate_answerable": hit_rate(answerable, "rrf_retrieval_hit"),
        "final_retrieval_hit_rate_answerable": hit_rate(answerable, "retrieval_hit"),
        "all_doc_recall": _mean(all_doc_recalls),
        "all_doc_hit_rate": (sum(1 for h in all_doc_hits if h) / len(all_doc_hits)) if all_doc_hits else None,
        "bm25_page_recall": _mean(bm25_page_recalls),
        "vector_page_recall": _mean(vector_page_recalls),
        "rrf_page_recall": _mean(rrf_page_recalls),
        "page_recall": _mean(page_recalls),
        "page_hit_rate": (sum(1 for h in page_hits if h) / len(page_hits)) if page_hits else None,
        "page_all_hit_rate": (sum(1 for h in page_all_hits if h) / len(page_all_hits)) if page_all_hits else None,
        "page_mrr": _mean(page_mrrs),
        "rrf_mrr": _mean(rrf_mrrs),
        "final_mrr": _mean(mrrs),
        "rerank_drop_count": rerank_drop_count,
        "rerank_drop_rate_given_rrf_hit": (rerank_drop_count / rrf_hit_count) if rrf_hit_count else None,
        "fact_recall_mean": _mean(fact_recalls),
        "faithfulness_mean": _mean(faithfulness_scores),
        "conflict_resolution_rate": (sum(1 for c in conflict_scores if c) / len(conflict_scores)) if conflict_scores else None,
        "abstention": {
            "tp": tp_abstain,
            "fp": fp_abstain,
            "fn": fn_abstain,
            "precision": abstain_precision,
            "recall": abstain_recall,
            "f1": abstain_f1,
        },
        "latency_ms": {
            "avg": _mean(latencies),
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "agent_trajectory": {
            "avg_tool_calls": _mean(tool_calls_list),
            "budget_exhausted_rate": (budget_exhausted_count / len(tool_calls_list)) if tool_calls_list else None,
            "redundant_query_rate": (redundant_queries_total / total_queries_total) if total_queries_total else None,
            "avg_prompt_tokens": _mean(prompt_tokens_list),
            "avg_completion_tokens": _mean(completion_tokens_list),
        } if tool_calls_list else None,
        "pass_rate": failure_counts.get("pass", 0) / total,
        "failure_taxonomy": failure_taxonomy,
        "by_question_type": by_question_type,
    }
    return summary


def format_harness_report_markdown(summary: dict[str, Any], title: str = "Harness Diagnostic Report") -> str:
    def fmt_pct(val: float | None) -> str:
        return f"{val:.2%}" if isinstance(val, (int, float)) else "N/A"

    def fmt_num(val: float | None, suffix: str = "") -> str:
        return f"{val:.2f}{suffix}" if isinstance(val, (int, float)) else "N/A"

    lines = [
        f"# {title}",
        "",
        "## Core Metrics",
        "",
        f"- Total questions: **{summary.get('total', 0)}** (answerable={summary.get('answerable_count', 0)}, unanswerable={summary.get('unanswerable_count', 0)})",
        f"- Accuracy: **{fmt_pct(summary.get('accuracy'))}** | Pass rate: **{fmt_pct(summary.get('pass_rate'))}**",
        f"- Fact-level Recall (mean): **{fmt_pct(summary.get('fact_recall_mean'))}**",
        f"- Faithfulness (mean): **{fmt_pct(summary.get('faithfulness_mean'))}**",
        f"- Retrieval Any-Doc Hit (BM25 / Vector / RRF / Final): "
        f"{fmt_pct(summary.get('bm25_retrieval_hit_rate_answerable'))} / "
        f"{fmt_pct(summary.get('vector_retrieval_hit_rate_answerable'))} / "
        f"{fmt_pct(summary.get('rrf_retrieval_hit_rate_answerable'))} / "
        f"**{fmt_pct(summary.get('final_retrieval_hit_rate_answerable'))}**",
        f"- All-Doc Recall / All-Doc Hit: **{fmt_pct(summary.get('all_doc_recall'))}** / {fmt_pct(summary.get('all_doc_hit_rate'))}",
    ]
    if summary.get("page_recall") is not None:
        lines.append(
            f"- Page Recall (BM25 / Vector / RRF / Final): "
            f"{fmt_pct(summary.get('bm25_page_recall'))} / "
            f"{fmt_pct(summary.get('vector_page_recall'))} / "
            f"{fmt_pct(summary.get('rrf_page_recall'))} / "
            f"**{fmt_pct(summary.get('page_recall'))}** "
            f"(Any-Page Hit={fmt_pct(summary.get('page_hit_rate'))}, All-Page Hit={fmt_pct(summary.get('page_all_hit_rate'))}, Page MRR={fmt_num(summary.get('page_mrr'))})"
        )
    lines.extend([
        f"- MRR (RRF → Final): {fmt_num(summary.get('rrf_mrr'))} → **{fmt_num(summary.get('final_mrr'))}**",
        f"- Rerank Drop (given RRF hit): **{summary.get('rerank_drop_count', 0)}** ({fmt_pct(summary.get('rerank_drop_rate_given_rrf_hit'))})",
        f"- Conflict Resolution Rate: {fmt_pct(summary.get('conflict_resolution_rate'))}",
    ])

    ab = summary.get("abstention") or {}
    lines.append(
        f"- Abstention (P / R / F1): {fmt_pct(ab.get('precision'))} / {fmt_pct(ab.get('recall'))} / {fmt_pct(ab.get('f1'))} "
        f"(tp={ab.get('tp', 0)}, fp={ab.get('fp', 0)}, fn={ab.get('fn', 0)})"
    )

    lat = summary.get("latency_ms") or {}
    if lat.get("avg") is not None:
        lines.append(f"- Latency (avg / P50 / P95): {fmt_num(lat.get('avg'), ' ms')} / {fmt_num(lat.get('p50'), ' ms')} / {fmt_num(lat.get('p95'), ' ms')}")

    traj = summary.get("agent_trajectory")
    if traj:
        lines.append(
            f"- Agent Trajectory: avg_searches={fmt_num(traj.get('avg_tool_calls'))}, "
            f"budget_exhausted={fmt_pct(traj.get('budget_exhausted_rate'))}, "
            f"redundant_query_rate={fmt_pct(traj.get('redundant_query_rate'))}"
        )

    lines.extend(["", "## Failure Taxonomy", "", "| Failure Mode | Count | Rate |", "| :--- | ---: | ---: |"])
    for mode, info in (summary.get("failure_taxonomy") or {}).items():
        lines.append(f"| `{mode}` | {info['count']} | {fmt_pct(info['rate'])} |")

    lines.extend([
        "",
        "## Breakdown by Question Type",
        "",
        "| Question Type | Count | RRF Hit | Final Hit | Doc Recall | Page Recall | Accuracy | Pass Rate | Top Failure |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for qtype, info in (summary.get("by_question_type") or {}).items():
        lines.append(
            f"| `{qtype}` | {info['count']} | {fmt_pct(info.get('rrf_hit_rate'))} | "
            f"{fmt_pct(info.get('final_hit_rate'))} | {fmt_pct(info.get('all_doc_recall'))} | "
            f"{fmt_pct(info.get('page_recall'))} | {fmt_pct(info.get('accuracy'))} | "
            f"{fmt_pct(info.get('pass_rate'))} | {info.get('top_failure') or '-'} |"
        )

    return "\n".join(lines) + "\n"


def regrade_jsonl_file(input_path: Path, grader_mode: str = "lexical") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Offline re-grade & diagnose any existing evaluation JSONL file."""
    grader = FactGrader(mode=grader_mode)
    enriched: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "answer" not in row:
                continue
            grade = grader.grade(
                question=str(row.get("question", "")),
                question_type=str(row.get("question_type", "")),
                answer=str(row.get("answer", "")),
                gold_answer=str(row.get("gold_answer", "")),
                answer_facts=list(row.get("answer_facts", [])),
                expected_doc_ids=list(row.get("expected_doc_ids", [])),
                contexts=row.get("contexts"),
                justification=str(row.get("justification", "")),
            )
            all_doc_recall, all_doc_hit = compute_doc_recall(
                row.get("retrieved_doc_ids", []),
                row.get("expected_doc_ids", []),
            )
            row.update(grade)
            row["all_doc_recall"] = all_doc_recall
            row["all_doc_hit"] = all_doc_hit
            expected_pages = row.get("expected_evidence_pages") or []
            if expected_pages:
                p_recall, p_all_hit, p_rank = compute_page_recall(row.get("contexts") or [], expected_pages)
                row["page_recall"] = p_recall
                row["page_all_hit"] = p_all_hit
                row["page_rank"] = p_rank
                row["page_hit"] = p_rank is not None
                row["page_mrr"] = compute_mrr(p_rank)
            row["mrr"] = compute_mrr(row.get("retrieval_rank"))
            row["failure_mode"] = classify_failure(row)
            enriched.append(row)

    summary = summarize_harness_results(enriched)
    return enriched, summary


def compare_summaries(summary_a: dict[str, Any], summary_b: dict[str, Any], label_a: str = "Run A", label_b: str = "Run B") -> str:
    metrics = [
        ("Pass Rate", "pass_rate"),
        ("Fact Recall (mean)", "fact_recall_mean"),
        ("Faithfulness (mean)", "faithfulness_mean"),
        ("RRF Hit Rate", "rrf_retrieval_hit_rate_answerable"),
        ("Final Hit Rate", "final_retrieval_hit_rate_answerable"),
        ("All-Doc Recall", "all_doc_recall"),
        ("Final MRR", "final_mrr"),
        ("Conflict Resolution", "conflict_resolution_rate"),
    ]
    lines = [
        f"# Harness Comparison: {label_a} vs {label_b}",
        "",
        f"| Metric | {label_a} | {label_b} | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, key in metrics:
        va = summary_a.get(key)
        vb = summary_b.get(key)
        sa = f"{va:.2%}" if isinstance(va, (int, float)) else "N/A"
        sb = f"{vb:.2%}" if isinstance(vb, (int, float)) else "N/A"
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = f"{(vb - va):+.2%}"
        else:
            delta = "N/A"
        lines.append(f"| {name} | {sa} | {sb} | {delta} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Offline Harness grader, failure attribution, and run comparator.")
    parser.add_argument("--input", type=Path, help="Existing evaluation .jsonl file to grade and diagnose.")
    parser.add_argument("--grader", choices=["lexical", "llm", "none"], default="lexical", help="Grading mode.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("SUMMARY_A", "SUMMARY_B"), help="Compare two harness summary JSON files.")
    args = parser.parse_args(argv)

    if args.compare:
        path_a, path_b = args.compare
        data_a = json.loads(path_a.read_text(encoding="utf-8"))
        data_b = json.loads(path_b.read_text(encoding="utf-8"))
        sum_a = data_a.get("harness", data_a.get("metrics", data_a))
        sum_b = data_b.get("harness", data_b.get("metrics", data_b))
        print(compare_summaries(sum_a, sum_b, path_a.stem, path_b.stem))
        return

    if not args.input:
        parser.error("Provide --input <eval.jsonl> or --compare <summaryA.json> <summaryB.json>.")

    enriched, summary = regrade_jsonl_file(args.input, grader_mode=args.grader)
    out_jsonl = args.input.with_suffix(f".harness.{args.grader}.jsonl")
    out_summary = args.input.with_suffix(f".harness.{args.grader}.summary.json")
    out_md = args.input.with_suffix(f".harness.{args.grader}.md")

    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in enriched:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = format_harness_report_markdown(summary, title=f"Harness Report ({args.input.name}, grader={args.grader})")
    out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved: {out_summary} and {out_md}")


if __name__ == "__main__":
    main()
