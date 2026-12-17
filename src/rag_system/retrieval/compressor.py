from __future__ import annotations

import math
import re
from typing import Any

from ..config import CONFIG
from ..models import Chunk

_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[\"'])"
    r"(?:(?:[A-Za-z]\.){1,4}|"
    r"(?:Inc|Corp|Ltd|Co|No|Nos|Fig|Dr|Mr|Mrs|Ms|St|Jr|Sr|vs|etc|approx|Sec|Art|Item|Ref|Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec)\.)"
    r"$",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(
    r"(?:[。！？]+[”’」』）】\"'\)\]]*|[.!?]+[\"”’)\]]*(?=\s+|$))"
)
_HEADING_RE = re.compile(r"^#{1,6}\s+\S")


def _split_prose_sentences(paragraph: str) -> list[str]:
    text = paragraph.strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        candidate = text[start:end].strip()
        if not candidate:
            continue
        # Don't split English abbreviations like "U.S.", "Inc.", "Fig.", or single initials.
        if match.group(0).startswith(".") and _ABBREV_RE.search(candidate):
            continue
        sentences.append(candidate)
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [text]


def split_chunk_units(text: str) -> tuple[str | None, list[tuple[str, str]]]:
    """
    Split chunk text into (optional [Doc: ...] header, [(unit_text, sep_before), ...]).
    Preserves Markdown tables, fenced code blocks, and headings as atomic units so
    table headers/units and structured formatting are never torn apart.
    """
    if not text or not text.strip():
        return None, []

    lines = text.splitlines()
    header: str | None = None
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx < len(lines):
        first = lines[idx].strip()
        if first.startswith("[Doc: ") and first.endswith("]"):
            header = first
            idx += 1

    units: list[tuple[str, str]] = []
    prose_buf: list[str] = []

    def _flush_prose(sep_first: str = "\n\n") -> None:
        if not prose_buf:
            return
        paragraph = " ".join(part.strip() for part in prose_buf if part.strip())
        prose_buf.clear()
        for s_idx, sent in enumerate(_split_prose_sentences(paragraph)):
            units.append((sent, sep_first if s_idx == 0 else " "))

    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.strip()

        if not stripped:
            _flush_prose()
            idx += 1
            continue

        # Fenced code block: keep intact as one atomic unit.
        if stripped.startswith(("```", "~~~")):
            _flush_prose()
            fence = stripped[:3]
            block = [raw_line]
            idx += 1
            while idx < len(lines):
                block.append(lines[idx])
                if lines[idx].strip().startswith(fence):
                    idx += 1
                    break
                idx += 1
            units.append(("\n".join(block), "\n\n"))
            continue

        # Contiguous Markdown table lines: keep entire table intact to preserve headers & units.
        if stripped.startswith("|"):
            _flush_prose()
            table_lines = [raw_line]
            idx += 1
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_lines.append(lines[idx])
                idx += 1
            units.append(("\n".join(table_lines), "\n\n"))
            continue

        # Markdown heading: standalone unit so ±1 neighbor window pulls it in with its section.
        if _HEADING_RE.match(stripped):
            _flush_prose()
            units.append((stripped, "\n\n"))
            idx += 1
            continue

        prose_buf.append(raw_line)
        idx += 1

    _flush_prose()
    return header, units


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _assemble_selected(
    header: str | None,
    units: list[tuple[str, str]],
    selected_indices: list[int],
) -> str:
    parts: list[str] = []
    prev_idx: int | None = None
    for idx in selected_indices:
        unit_text, sep_before = units[idx]
        if prev_idx is None:
            parts.append(unit_text)
        elif idx == prev_idx + 1:
            parts.append(sep_before + unit_text)
        else:
            parts.append("\n...\n" + unit_text)
        prev_idx = idx
    body = "".join(parts)
    if header:
        return f"{header}\n{body}" if body else header
    return body


def compress_chunks(
    query: str,
    contexts: list[tuple[Chunk, float]],
    embedder: Any,
    *,
    min_sim: float | None = None,
    window: int | None = None,
) -> list[tuple[Chunk, float]]:
    """
    Verbatim extractive compression: keep only sentences/blocks whose query embedding
    similarity >= min_sim plus ±window neighbor context, always keeping the header and
    at least the top-scoring unit per chunk so recall is preserved with zero rewriting.
    """
    if (
        not query.strip()
        or not contexts
        or embedder is None
        or not hasattr(embedder, "embed_query")
        or not hasattr(embedder, "embed_texts")
    ):
        return contexts

    threshold = CONFIG.agent_compress_min_sim if min_sim is None else float(min_sim)
    radius = max(0, CONFIG.agent_compress_window if window is None else int(window))
    if threshold <= 0.0:
        return contexts

    parsed: list[tuple[str | None, list[tuple[str, str]]]] = []
    flat_texts: list[str] = []
    spans: list[tuple[int, int] | None] = []
    # With window=radius, a chunk of <= radius+1 units is always 100% covered by any single anchor.
    min_compressible_units = radius + 2

    for chunk, _score in contexts:
        header, units = split_chunk_units(chunk.text)
        parsed.append((header, units))
        if len(units) < min_compressible_units:
            spans.append(None)
            continue
        start = len(flat_texts)
        flat_texts.extend(u_text for u_text, _sep in units)
        spans.append((start, len(flat_texts)))

    if not flat_texts:
        return contexts

    query_vec = embedder.embed_query(query)
    unit_vecs = embedder.embed_texts(flat_texts)
    if len(unit_vecs) != len(flat_texts):
        return contexts

    compressed: list[tuple[Chunk, float]] = []
    for (chunk, score), (header, units), span in zip(contexts, parsed, spans):
        if span is None:
            compressed.append((chunk, score))
            continue

        start, end = span
        sims = [_cosine_similarity(query_vec, unit_vecs[i]) for i in range(start, end)]
        anchors = [i for i, sim in enumerate(sims) if sim >= threshold]
        if not anchors:
            # Chunk already passed rerank cutoff; keep best-matching unit (+ neighbors) for recall.
            best_idx = max(range(len(sims)), key=sims.__getitem__)
            anchors = [best_idx]

        kept_set: set[int] = set()
        n_units = len(units)
        for anchor in anchors:
            lo = max(0, anchor - radius)
            hi = min(n_units - 1, anchor + radius)
            kept_set.update(range(lo, hi + 1))

        if len(kept_set) >= n_units:
            compressed.append((chunk, score))
            continue

        new_text = _assemble_selected(header, units, sorted(kept_set))
        compressed.append((Chunk(text=new_text, metadata=chunk.metadata), score))

    return compressed
