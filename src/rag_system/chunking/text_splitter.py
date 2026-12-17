import re

from ..ingestion.cleaner import FENCE_OPEN_RE, match_fence_close, trim_blank_edges

# 句界与软标点匹配：中文可直接切分，英文需进一步校验后缀空白与缩写，避免误切标识符和版本号
CJK_SENTENCE_END_RE = re.compile(r"[。！？]+[”’」』）】》\"'\)]*")
EN_SENTENCE_END_RE = re.compile(r"(?:\.{3}|[.!?])[\"'\)\]}”’]*")
CJK_SOFT_PUNCT_RE = re.compile(r"[，；：、]")
EN_SOFT_PUNCT_RE = re.compile(r"[,;:]")

# 常见英文缩写：其末尾句号不视为句末
ABBREVIATIONS = {
    "approx",
    "dr",
    "e.g",
    "eg",
    "etc",
    "fig",
    "i.e",
    "ie",
    "inc",
    "jr",
    "ltd",
    "mr",
    "mrs",
    "ms",
    "no",
    "prof",
    "sr",
    "st",
    "vol",
    "vs",
}


def _is_valid_english_sentence_end(text: str, start: int, end: int) -> bool:
    """判断英文标点位置 text[start:end] 是否为真正的句末，而非标识符、版本号或缩写。"""
    # 英文句末后必须紧跟空白或位于整行末尾（用原文 text 判断，避免截断窗口误判）
    if end < len(text) and not text[end].isspace():
        return False

    punct = text[start:end].rstrip("\"'”’)]}")
    if punct != ".":
        return True

    # 过滤列表编号（如 "1. "）、常见缩写（如 "e.g."）以及单字母缩略词（如 "U.S."）
    prefix = text[:start]
    word_match = re.search(r"([A-Za-z0-9._-]+)$", prefix)
    if not word_match:
        return True

    word = word_match.group(1)
    if word.isdigit():
        return False
    lower = word.lower()
    if lower in ABBREVIATIONS:
        return False
    if re.fullmatch(r"(?:[a-z]\.)*[a-z]", lower):
        return False
    return True


def _iter_sentence_cuts(text: str, limit: int) -> list[int]:
    """返回 text[:limit] 内所有合法句末切分点（升序）。"""
    cuts: list[int] = []
    window = text[:limit]

    for m in CJK_SENTENCE_END_RE.finditer(window):
        cuts.append(m.end())

    for m in EN_SENTENCE_END_RE.finditer(window):
        if _is_valid_english_sentence_end(text, m.start(), m.end()):
            cuts.append(m.end())

    return sorted(set(cuts))


def _iter_soft_cuts(text: str, limit: int) -> list[int]:
    """返回 text[:limit] 内所有合法软标点切分点；英文逗号/冒号/分号需后接空白，避免切碎数字或时间。"""
    cuts: list[int] = []
    window = text[:limit]

    for m in CJK_SOFT_PUNCT_RE.finditer(window):
        cuts.append(m.end())

    for m in EN_SOFT_PUNCT_RE.finditer(window):
        end = m.end()
        if end == len(text) or text[end].isspace():
            cuts.append(end)

    return sorted(set(cuts))


def _last_whitespace_cut(text: str, limit: int) -> int:
    """返回 text[:limit] 中最靠右的空白边界，找不到时返回 -1。"""
    if limit < len(text) and text[limit].isspace():
        return limit
    for idx in range(limit - 1, 0, -1):
        if text[idx].isspace() and not text[idx - 1].isspace():
            return idx
    return -1


def find_cut_position(
    text: str,
    chunk_size: int,
    min_ratio: float = 2 / 3,
) -> int:
    """
    在 text 的前 chunk_size 个字符内寻找安全切分点。
    优先级：安全句界 -> 软标点 -> 空白词界 -> 较短回退边界 -> 硬切。
    """
    if len(text) <= chunk_size:
        return len(text)

    min_size = int(chunk_size * min_ratio)
    fallback_min = max(1, chunk_size // 3)

    sentence_cuts = _iter_sentence_cuts(text, chunk_size)
    if sentence_cuts and sentence_cuts[-1] >= min_size:
        return sentence_cuts[-1]

    soft_cuts = _iter_soft_cuts(text, chunk_size)
    if soft_cuts and soft_cuts[-1] >= min_size:
        return soft_cuts[-1]

    ws_cut = _last_whitespace_cut(text, chunk_size)
    if ws_cut >= min_size:
        return ws_cut

    # 满足 min_ratio 的切点均不存在时，放宽下限仍优先按句/标点/词边界切分
    if sentence_cuts and sentence_cuts[-1] >= fallback_min:
        return sentence_cuts[-1]

    if soft_cuts and soft_cuts[-1] >= fallback_min:
        return soft_cuts[-1]

    if ws_cut > 0:
        return ws_cut

    return chunk_size


def split_long_line(
    line: str,
    chunk_size: int,
    min_ratio: float = 2 / 3,
) -> list[str]:
    """
    将超过 chunk_size 的单行切分为多段；保留首段的行首缩进，仅清除续行左侧多余空白。
    """
    parts: list[str] = []
    remaining = line.rstrip(" \t")

    while len(remaining) > chunk_size:
        cut_pos = find_cut_position(
            text=remaining,
            chunk_size=chunk_size,
            min_ratio=min_ratio,
        )
        part = remaining[:cut_pos].rstrip(" \t")
        if part:
            parts.append(part)
        next_remaining = remaining[cut_pos:].lstrip(" \t")
        if len(next_remaining) >= len(remaining):
            # 防止极端全空白前缀导致切分无进展而死循环
            part = remaining[:chunk_size].rstrip(" \t")
            if part:
                parts.append(part)
            next_remaining = remaining[chunk_size:].lstrip(" \t")
        remaining = next_remaining

    if remaining:
        parts.append(remaining)

    return parts


def _is_fenced_block(unit: str) -> bool:
    """判断单个单元是否为完整闭合的代码围栏块。"""
    if "\n" not in unit:
        return False
    lines = unit.split("\n")
    open_match = FENCE_OPEN_RE.match(lines[0])
    if not open_match:
        return False
    fence_char = open_match.group(1)[0]
    fence_len = len(open_match.group(1))
    return match_fence_close(lines[-1], fence_char, fence_len)


def _split_code_block(
    block_lines: list[str],
    max_size: int,
    line_overlap: int = 0,
) -> list[str]:
    """
    保护代码围栏块：未超过 max_size 时整体保留；超长时仅按完整行切分，
    并为每个子块补齐原始开/闭围栏及行级重叠。
    """
    full_block = "\n".join(block_lines)
    if len(full_block) <= max_size:
        return [full_block]

    open_line = block_lines[0]
    open_match = FENCE_OPEN_RE.match(open_line)
    if open_match:
        fence_char = open_match.group(1)[0]
        fence_len = len(open_match.group(1))
    else:
        fence_char = "`"
        fence_len = 3

    has_close = len(block_lines) > 1 and match_fence_close(
        block_lines[-1], fence_char, fence_len
    )
    close_line = block_lines[-1] if has_close else fence_char * fence_len
    body_lines = block_lines[1:-1] if has_close else block_lines[1:]

    # 预留开围栏、闭围栏及两处换行符的字符预算
    wrapper_overhead = len(open_line) + len(close_line) + 2
    inner_budget = max_size - wrapper_overhead
    if inner_budget <= 0:
        # max_size 极小时无法容纳围栏壳，退回普通行切分
        return split_long_line(full_block, max_size)

    expanded_body: list[str] = []
    for line in body_lines:
        if len(line) <= inner_budget:
            expanded_body.append(line)
        else:
            expanded_body.extend(split_long_line(line, inner_budget))

    pieces: list[str] = []
    current: list[str] = []

    def _tail_lines(lines: list[str], budget: int) -> list[str]:
        """从上一代码子块末尾反向选取若干完整行作为下一子块的行级重叠。"""
        if budget <= 0 or not lines:
            return []
        selected: list[str] = []
        total = 0
        for item in reversed(lines):
            added = len(item) + (1 if selected else 0)
            if total + added > budget:
                break
            selected.append(item)
            total += added
        selected.reverse()
        return selected

    for line in expanded_body:
        candidate = current + [line]
        if joined_fits(candidate, inner_budget):
            current.append(line)
            continue

        if current:
            pieces.append("\n".join([open_line, *current, close_line]))
            overlap_budget = min(line_overlap, max(0, inner_budget - len(line) - 1))
            overlap_lines = _tail_lines(current, overlap_budget)
            current = [*overlap_lines, line]
        else:
            current = [line]

    if current:
        pieces.append("\n".join([open_line, *current, close_line]))

    return pieces or [full_block]


def _extract_blocks(lines: list[str]) -> list[tuple[str, list[str]]]:
    """将预处理后的行序列划分为 ('code', lines) 代码围栏块与 ('text', lines) 普通文本块。"""
    blocks: list[tuple[str, list[str]]] = []
    text_buf: list[str] = []
    code_buf: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in lines:
        if fence_char:
            code_buf.append(line)
            if match_fence_close(line, fence_char, fence_len):
                blocks.append(("code", code_buf))
                code_buf = []
                fence_char = ""
                fence_len = 0
            continue

        open_match = FENCE_OPEN_RE.match(line)
        if open_match:
            if text_buf:
                blocks.append(("text", text_buf))
                text_buf = []
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            code_buf = [line]
            continue

        text_buf.append(line)

    if code_buf:
        blocks.append(("code", code_buf))
    if text_buf:
        blocks.append(("text", text_buf))

    return blocks


def _balance_fence_in_overlap(chunk: str, overlap: str) -> str:
    """确保重叠片段中不会残留未闭合的代码围栏标记，避免污染下一块的 Markdown 结构。"""
    if "```" not in overlap and "~~~" not in overlap:
        return overlap

    # 检查 overlap 内部的围栏是否成对闭合
    fence_char = ""
    fence_len = 0
    for line in overlap.split("\n"):
        if fence_char:
            if match_fence_close(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
        else:
            m = FENCE_OPEN_RE.match(line)
            if m:
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))

    if not fence_char:
        return overlap

    # 结合完整 chunk 前文，判断 overlap 起点是否正处于某个未关闭的代码围栏内部
    overlap_start = chunk.rfind(overlap)
    if overlap_start == -1:
        return ""

    active_open = ""
    active_char = ""
    active_len = 0
    for line in chunk[:overlap_start].split("\n"):
        if active_char:
            if match_fence_close(line, active_char, active_len):
                active_open = ""
                active_char = ""
                active_len = 0
        else:
            m = FENCE_OPEN_RE.match(line)
            if m:
                active_open = line
                active_char = m.group(1)[0]
                active_len = len(m.group(1))

    if active_open:
        # overlap 从围栏内部起截并包含闭围栏：仅保留闭围栏之后的正文，否则舍弃残缺代码尾
        lines = overlap.split("\n")
        for idx, line in enumerate(lines):
            if match_fence_close(line, active_char, active_len):
                after = "\n".join(lines[idx + 1:]).lstrip("\n")
                return after
        return ""

    # overlap 包含开围栏但缺少闭围栏：截断到开围栏之前，保留前面的正文
    lines = overlap.split("\n")
    kept: list[str] = []
    for line in lines:
        if FENCE_OPEN_RE.match(line):
            break
        kept.append(line)
    return "\n".join(kept).rstrip()


def find_overlap(
    chunk: str,
    chunk_overlap: int,
    max_len: int | None = None,
) -> str:
    """
    从上一块末尾提取精确原文作为重叠上下文（不插入 '...'）。
    优先按行边界 -> 安全句界 -> 词边界对齐，且尽量保证长度不低于目标预算的一半。
    """
    limit = chunk_overlap if max_len is None else min(chunk_overlap, max_len)
    if limit <= 0:
        return ""

    trimmed = chunk.rstrip(" \t\n")
    if not trimmed:
        return ""

    if len(trimmed) <= limit:
        return _balance_fence_in_overlap(trimmed, trimmed)

    tail = trimmed[-limit:]
    min_useful = max(1, limit // 2)

    # 1. 优先从完整行起点开始重叠，且保留足够长度
    for idx, ch in enumerate(tail):
        if ch == "\n":
            candidate = tail[idx + 1:].lstrip("\n")
            if len(candidate) >= min_useful and candidate.strip():
                balanced = _balance_fence_in_overlap(trimmed, candidate)
                if balanced:
                    return balanced
            break

    # 2. 其次从窗口内的安全句末之后开始重叠
    sentence_cuts = _iter_sentence_cuts(tail, len(tail) - 1)
    for cut in sentence_cuts:
        candidate = tail[cut:].lstrip(" \t")
        if len(candidate) >= min_useful:
            balanced = _balance_fence_in_overlap(trimmed, candidate)
            if balanced:
                return balanced

    # 3. 再次对齐到空白词界，避免把英文单词或标识符拦腰截断
    ws_match = re.search(r"[ \t]+", tail)
    if ws_match:
        candidate = tail[ws_match.end():]
        if len(candidate) >= min_useful:
            balanced = _balance_fence_in_overlap(trimmed, candidate)
            if balanced:
                return balanced

    # 4. 连续无空格文本（如纯中文或超长 token）直接取精确后缀
    return _balance_fence_in_overlap(trimmed, tail)


def joined_length(parts: list[str]) -> int:
    if not parts:
        return 0
    return sum(len(part) for part in parts) + len(parts) - 1


def joined_fits(parts: list[str], chunk_size: int) -> bool:
    return joined_length(parts) <= chunk_size


def merge_units_to_chunks(
    units: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    将行、空行占位符 '' 和代码围栏块合并为不超过 chunk_size 的 chunk，
    并在相邻块间稳定保留原文重叠上下文。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    # 防止调用方传入过大的 chunk_overlap 导致有效推进空间不足
    effective_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    # 重叠低于该阈值时上下文过碎，对普通正文触发动态拆分，对原子代码块则跳过重叠
    min_viable_overlap = min(effective_overlap, max(16, effective_overlap // 2))

    chunks: list[str] = []
    current_parts: list[str] = []
    queue = list(units)
    idx = 0

    while idx < len(queue):
        unit = queue[idx]
        idx += 1

        # 跳过块首空行并折叠连续空行占位符
        if unit == "":
            if not current_parts or current_parts[-1] == "":
                continue
            if joined_fits(current_parts + [""], chunk_size):
                current_parts.append("")
            continue

        candidate = current_parts + [unit]
        if joined_fits(candidate, chunk_size):
            current_parts.append(unit)
            continue

        flushed_parts = trim_blank_edges(current_parts)
        if not flushed_parts:
            # 兜底处理直接传入 merge_units_to_chunks 的超长单元
            if _is_fenced_block(unit):
                pieces = _split_code_block(unit.split("\n"), chunk_size, effective_overlap)
                chunks.extend(pieces)
            else:
                unit_budget = max(1, chunk_size - effective_overlap - 1)
                pieces = split_long_line(unit, unit_budget)
                queue[idx:idx] = pieces
            current_parts = []
            continue

        current_text = "\n".join(flushed_parts)
        chunks.append(current_text)

        # 相邻两个闭合代码子块已在 _split_code_block 内做好行级重叠，无需再外部拼接
        overlap_content = ""
        if effective_overlap > 0 and not (
            _is_fenced_block(unit) and _is_fenced_block(flushed_parts[-1])
        ):
            available = chunk_size - len(unit) - 1
            if available >= min_viable_overlap:
                overlap_content = find_overlap(
                    current_text,
                    effective_overlap,
                    max_len=available,
                )
            elif not _is_fenced_block(unit):
                # 下一正文行接近 chunk_size 时，拆分该行以留出重叠空间，而非直接舍弃 overlap
                overlap_content = find_overlap(current_text, effective_overlap)
                unit_room = chunk_size - len(overlap_content) - 1 if overlap_content else chunk_size
                if unit_room >= max(1, chunk_size // 3) and len(unit) > unit_room:
                    cut = find_cut_position(unit, unit_room)
                    head = unit[:cut].rstrip(" \t")
                    tail = unit[cut:].lstrip(" \t")
                    if head and tail:
                        unit = head
                        queue.insert(idx, tail)
                else:
                    overlap_content = (
                        find_overlap(current_text, effective_overlap, max_len=available)
                        if available >= min_viable_overlap
                        else ""
                    )

        if overlap_content and joined_fits([overlap_content, unit], chunk_size):
            current_parts = [overlap_content, unit]
        else:
            current_parts = [unit]

    final_parts = trim_blank_edges(current_parts)
    if final_parts:
        chunks.append("\n".join(final_parts))

    return chunks


def format_prefix(text: str, chunk_size: int) -> str:
    """将上下文前缀限制在 chunk_size 的 1/4 内，避免挤压正文预算。"""
    clean = " ".join(text.split())
    max_len = max(16, chunk_size // 4)
    if len(clean) <= max_len:
        return f"[{clean}]"
    return f"[{clean[:max_len - 1].rstrip()}]"


def lines_to_units(
    lines: list[str],
    chunk_size: int,
    effective_overlap: int,
) -> list[str]:
    """将文本行序列转为合并单元：保护代码围栏，并对超长普通行按预留重叠预算切分。"""
    unit_budget = (
        max(1, chunk_size - effective_overlap - 1)
        if effective_overlap > 0
        else chunk_size
    )
    units: list[str] = []
    for kind, block_lines in _extract_blocks(lines):
        if kind == "code":
            # 未超限的代码块保持整体完整，超限时按完整行切分
            units.extend(
                _split_code_block(
                    block_lines,
                    max_size=chunk_size,
                    line_overlap=effective_overlap,
                )
            )
            continue

        for line in block_lines:
            if not line:
                units.append("")
            elif len(line) > chunk_size:
                units.extend(split_long_line(line=line, chunk_size=unit_budget))
            else:
                units.append(line)
    return units


def chunk_with_prefix(
    lines: list[str],
    chunk_size: int,
    effective_overlap: int,
    prefix: str = "",
    prefix_first: bool = False,
) -> list[str]:
    """
    切分单个逻辑区块，并按需为切出的块补充紧凑上下文前缀。
    prefix_first=False 时仅给续块（chunk 1..N）加前缀；True 时所有块都加前缀。
    """
    if not lines:
        return []

    # 预留前缀长度预算，确保拼接后所有块严格 <= chunk_size
    prefix_overhead = len(prefix) + 1 if prefix else 0
    body_budget = chunk_size - prefix_overhead
    if not prefix or body_budget < max(40, chunk_size // 2):
        units = lines_to_units(lines, chunk_size, effective_overlap)
        return merge_units_to_chunks(units, chunk_size, effective_overlap)

    eff_ov = min(effective_overlap, body_budget // 2)
    units = lines_to_units(lines, body_budget, eff_ov)
    raw_chunks = merge_units_to_chunks(units, body_budget, eff_ov)

    result: list[str] = []
    for idx, text in enumerate(raw_chunks):
        if prefix_first or idx > 0:
            result.append(f"{prefix}\n{text}")
        else:
            result.append(text)
    return result
