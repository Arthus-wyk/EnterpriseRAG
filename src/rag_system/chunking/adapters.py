import re

from ..ingestion.cleaner import (
    EMAIL_FROM_RE,
    EMAIL_HEADER_KEY_RE,
    FENCE_OPEN_RE,
    FIREFLIES_TURN_RE,
    SLACK_TURN_RE,
    match_fence_close,
    strip_gmail_quotes,
    trim_blank_edges,
)
from .text_splitter import (
    chunk_with_prefix,
    find_overlap,
    format_prefix,
    joined_fits,
    lines_to_units,
    merge_units_to_chunks,
)

FIREFLIES_DATE_RE = re.compile(r"^Date:\s*(.+)$", re.I)
FIREFLIES_DIVIDER_RE = re.compile(r"^(?:---+|\*{3,}|Transcript:?)\s*$", re.I)

MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
SETEXT_H1_RE = re.compile(r"^={3,}\s*$")
SETEXT_H2_RE = re.compile(r"^-{3,}\s*$")
TAB_HEADING_RE = re.compile(r"^TAB:\s+(.+)$")


# ---------------------------------------------------------------------------
# 适配器 1：Gmail 邮件拆封与引用裁剪
# ---------------------------------------------------------------------------


def _extract_email_prefix(lines: list[str], chunk_size: int) -> str:
    """从单封邮件头部提取精简发件人与日期，用于该邮件超长切分时的续块上下文。"""
    sender = ""
    date = ""
    for line in lines:
        if not line.strip():
            break
        m = EMAIL_HEADER_KEY_RE.match(line)
        if not m:
            break
        key = m.group(1).lower()
        val = m.group(2).strip()
        if key == "from" and not sender:
            # 存在显示名时仅保留姓名部分，使续块前缀紧凑且风格一致
            display_name = val.split("<", 1)[0].strip().strip('"') if "<" in val else ""
            sender = display_name or val
        elif key == "date" and not date:
            date = val

    parts = [p for p in (f"From: {sender}" if sender else "", f"Date: {date}" if date else "") if p]
    return format_prefix(" | ".join(parts), chunk_size) if parts else ""


def split_gmail_lines(
    lines: list[str],
    chunk_size: int,
    effective_overlap: int,
) -> list[str]:
    """先按 'From:' 将线程拆为单封邮件，再逐封裁剪历史引用并独立切块（绝不跨邮件混块）。"""
    messages: list[list[str]] = []
    current: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in lines:
        if fence_char:
            current.append(line)
            if match_fence_close(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            continue

        open_match = FENCE_OPEN_RE.match(line)
        if open_match:
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            current.append(line)
            continue

        if EMAIL_FROM_RE.match(line) and current:
            trimmed = trim_blank_edges(current)
            if trimmed:
                messages.append(trimmed)
            current = [line]
        else:
            current.append(line)

    trimmed = trim_blank_edges(current)
    if trimmed:
        messages.append(trimmed)

    # 未检测到标准 From: 邮件头时回退到默认切分
    if not any(EMAIL_FROM_RE.match(msg[0]) for msg in messages if msg):
        return chunk_with_prefix(lines, chunk_size, effective_overlap)

    chunks: list[str] = []
    for msg in messages:
        cleaned = strip_gmail_quotes(msg)
        # 安全兜底：若整封邮件都是引用导致正文清空，保留原内容防止丢信息
        has_body = any(
            line.strip() and not EMAIL_HEADER_KEY_RE.match(line) for line in cleaned
        )
        effective_msg = cleaned if has_body else msg
        prefix = _extract_email_prefix(effective_msg, chunk_size)
        chunks.extend(
            chunk_with_prefix(
                effective_msg,
                chunk_size=chunk_size,
                effective_overlap=effective_overlap,
                prefix=prefix,
                prefix_first=False,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# 适配器 2：Slack / Fireflies 对话 Turn 聚合
# ---------------------------------------------------------------------------


def _group_dialog_turns(lines: list[str], turn_re: re.Pattern[str]) -> list[list[str]]:
    """
    将对话行按发言人（Turn）聚合：同一发言后的代码围栏及续行绑定到该条发言，
    避免出现发言人与所发代码被拆散到不同 chunk 的情况。
    """
    turns: list[list[str]] = []
    current: list[str] = []
    fence_char = ""
    fence_len = 0

    for line in lines:
        if fence_char:
            current.append(line)
            if match_fence_close(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            continue

        open_match = FENCE_OPEN_RE.match(line)
        if open_match:
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            current.append(line)
            continue

        if not line:
            # 空行暂不切断 Turn，留给下一行判断是代码围栏还是新发言
            if current and current[-1] != "":
                current.append("")
            continue

        if turn_re.match(line) and current:
            trimmed = trim_blank_edges(current)
            if trimmed:
                turns.append(trimmed)
            current = [line]
        else:
            current.append(line)

    trimmed = trim_blank_edges(current)
    if trimmed:
        turns.append(trimmed)
    return turns


def _merge_turns_to_chunks(
    turns: list[list[str]],
    chunk_size: int,
    effective_overlap: int,
    prefix: str = "",
    prefix_first: bool = False,
) -> list[str]:
    """
    以完整 Turn 为聚合粒度合并 chunk；超长单条 Turn 单独安全切分，
    相邻块之间优先重叠完整的尾部 Turn（而非从发言中间硬截）。
    """
    prefix_overhead = len(prefix) + 1 if prefix else 0
    body_budget = chunk_size - prefix_overhead if prefix else chunk_size
    if body_budget < max(40, chunk_size // 2):
        prefix = ""
        body_budget = chunk_size

    eff_ov = min(effective_overlap, body_budget // 2)
    raw_chunks: list[str] = []
    current_turns: list[str] = []

    def _select_turn_overlap(done_turns: list[str], max_ov: int) -> list[str]:
        """优先从末尾选取完整 Turn 作为重叠；若最后一条超长则退回安全原文重叠。"""
        if max_ov <= 0 or not done_turns:
            return []
        selected: list[str] = []
        total = 0
        for item in reversed(done_turns):
            added = len(item) + (1 if selected else 0)
            if total + added > max_ov:
                break
            selected.append(item)
            total += added
        if selected:
            selected.reverse()
            return selected

        # 含代码围栏的发言若整条超出预算，不截断成丢失发言人的孤立代码块
        if "```" in done_turns[-1] or "~~~" in done_turns[-1]:
            return []

        fallback = find_overlap("\n".join(done_turns), max_ov)
        return [fallback] if fallback else []

    for turn_lines in turns:
        turn_text = "\n".join(turn_lines)
        if len(turn_text) <= body_budget:
            if joined_fits(current_turns + [turn_text], body_budget):
                current_turns.append(turn_text)
                continue

            if current_turns:
                raw_chunks.append("\n".join(current_turns))
                available = body_budget - len(turn_text) - 1
                ov_budget = min(eff_ov, available)
                ov_turns = (
                    _select_turn_overlap(current_turns, ov_budget)
                    if ov_budget >= min(eff_ov, 16)
                    else []
                )
                if ov_turns and joined_fits([*ov_turns, turn_text], body_budget):
                    current_turns = [*ov_turns, turn_text]
                else:
                    current_turns = [turn_text]
            else:
                current_turns = [turn_text]
            continue

        # 单条发言超过预算（如长段独白或含超大代码块）：先刷出已有内容，再按块安全拆解
        if current_turns:
            raw_chunks.append("\n".join(current_turns))
            current_turns = []
        sub_units = lines_to_units(turn_lines, body_budget, eff_ov)
        raw_chunks.extend(merge_units_to_chunks(sub_units, body_budget, eff_ov))

    if current_turns:
        raw_chunks.append("\n".join(current_turns))

    if not prefix:
        return raw_chunks
    return [
        f"{prefix}\n{text}" if (prefix_first or idx > 0) else text
        for idx, text in enumerate(raw_chunks)
    ]


def split_dialog_lines(
    lines: list[str],
    source_type: str,
    chunk_size: int,
    effective_overlap: int,
) -> list[str]:
    """
    对话与会议转写适配器：
    - Slack：按 speaker Turn 聚合（保留发言与紧随代码块的绑定）。
    - Fireflies：按首个时间戳发言切分「摘要/会议头区」与「逐字稿区」，逐字稿按 Turn 聚合且附带会议日期。
    """
    if source_type == "fireflies":
        first_ts = next(
            (i for i, line in enumerate(lines) if FIREFLIES_TURN_RE.match(line)),
            -1,
        )
        if first_ts == -1:
            return chunk_with_prefix(lines, chunk_size, effective_overlap)

        header_lines = list(lines[:first_ts])
        # 去掉分隔摘要与逐字稿的独立 '---' 或 'Transcript' 标题行
        while header_lines and (
            not header_lines[-1].strip() or FIREFLIES_DIVIDER_RE.match(header_lines[-1])
        ):
            header_lines.pop()

        # 从会议头提取日期，注入到逐字稿各块以保留时间上下文
        meeting_date = ""
        for line in header_lines:
            m = FIREFLIES_DATE_RE.match(line)
            if m:
                meeting_date = m.group(1).strip()
                break

        transcript_prefix = format_prefix(
            f"Transcript | Date: {meeting_date}" if meeting_date else "Transcript",
            chunk_size,
        )

        chunks: list[str] = []
        if header_lines:
            chunks.extend(chunk_with_prefix(header_lines, chunk_size, effective_overlap))

        transcript_turns = _group_dialog_turns(lines[first_ts:], FIREFLIES_TURN_RE)
        chunks.extend(
            _merge_turns_to_chunks(
                transcript_turns,
                chunk_size=chunk_size,
                effective_overlap=effective_overlap,
                prefix=transcript_prefix,
                prefix_first=True,
            )
        )
        return chunks

    # Slack：若检测到发言 Turn 则按 Turn 聚合，否则回退默认切分
    turns = _group_dialog_turns(lines, SLACK_TURN_RE)
    if len(turns) <= 1:
        return chunk_with_prefix(lines, chunk_size, effective_overlap)
    return _merge_turns_to_chunks(turns, chunk_size, effective_overlap)


# ---------------------------------------------------------------------------
# 适配器 3：Confluence / Google Drive 章节标题绑定
# ---------------------------------------------------------------------------


def _is_colon_section_heading(line: str, prev_blank: bool) -> bool:
    """
    识别非 Markdown 文档中的独立冒号小节标题（如 'Overview:'、'Executive summary:'）。
    要求前有空行、无缩进、以 ':' 结尾、含大写字母且非列表/URL，避免误判 YAML 键名或正文。
    """
    if not prev_blank or not line or line[0].isspace():
        return False
    if not line.endswith(":") or not (3 <= len(line) <= 80):
        return False
    if line.startswith(("-", "*", "•", "|", ">")) or "://" in line:
        return False
    title_part = line[:-1].strip()
    if not title_part or not any(ch.isupper() for ch in title_part):
        return False
    # 排除 "Key: Value:" 这类已含内联冒号的键值行
    if ": " in title_part:
        return False
    return True


def _parse_document_sections(lines: list[str]) -> list[tuple[str, list[str], list[str]]]:
    """
    将 Confluence / Drive 文档解析为 (章节路径, 标题原始行, 章节正文行) 列表。
    若出现无正文的父标题紧跟子标题（如 '## Considered options' 下直接接 '### Option A'），
    会将父标题并入子节标题行，防止产出空标题块。
    """
    has_md_headings = any(MD_HEADING_RE.match(line) for line in lines)

    raw_sections: list[tuple[str, list[str], list[str]]] = []
    stack: list[tuple[int, str]] = []
    pending_headings: list[str] = []
    body_lines: list[str] = []

    fence_char = ""
    fence_len = 0
    prev_blank = True
    i = 0

    def _flush_section() -> None:
        nonlocal pending_headings, body_lines
        trimmed_body = trim_blank_edges(body_lines)
        if trimmed_body:
            path = " > ".join(t for _, t in stack)
            raw_sections.append((path, pending_headings, trimmed_body))
            pending_headings = []
            body_lines = []

    while i < len(lines):
        line = lines[i]
        if fence_char:
            body_lines.append(line)
            if match_fence_close(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            prev_blank = False
            i += 1
            continue

        open_match = FENCE_OPEN_RE.match(line)
        if open_match:
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            body_lines.append(line)
            prev_blank = False
            i += 1
            continue

        heading_level = 0
        heading_title = ""
        heading_raw: list[str] = []
        step = 1

        md_match = MD_HEADING_RE.match(line)
        tab_match = TAB_HEADING_RE.match(line)
        if md_match:
            heading_level = len(md_match.group(1))
            heading_title = md_match.group(2).strip()
            heading_raw = [line]
        elif tab_match:
            heading_level = 1
            heading_title = line.strip()
            heading_raw = [line]
        elif (
            line
            and not line[0].isspace()
            and len(line) <= 80
            and not line.startswith(("-", "*", "•", "|", ">"))
            and i + 1 < len(lines)
            and (SETEXT_H1_RE.match(lines[i + 1]) or SETEXT_H2_RE.match(lines[i + 1]))
        ):
            heading_level = 1 if SETEXT_H1_RE.match(lines[i + 1]) else 2
            heading_title = line.strip()
            heading_raw = [line, lines[i + 1]]
            step = 2
        elif not has_md_headings and _is_colon_section_heading(line, prev_blank):
            heading_level = 2
            heading_title = line[:-1].strip()
            heading_raw = [line]

        if heading_level:
            _flush_section()
            while stack and stack[-1][0] >= heading_level:
                stack.pop()
            stack.append((heading_level, heading_title))
            pending_headings.extend(heading_raw)
            prev_blank = False
            i += step
            continue

        body_lines.append(line)
        prev_blank = not line.strip()
        i += 1

    # 文档收尾：若有正文则刷出；若末尾意外出现孤立标题则保留以防丢内容
    _flush_section()
    if pending_headings:
        path = " > ".join(t for _, t in stack)
        raw_sections.append((path, pending_headings, []))

    return raw_sections


def split_sectioned_lines(
    lines: list[str],
    chunk_size: int,
    effective_overlap: int,
) -> list[str]:
    """
    Confluence / Google Drive 章节标题绑定切分：
    - 小节整体能并入当前块时允许合并，避免短小节产生碎片块；
    - 放不下下一小节时，在标题之前立即刷出当前块，绝不把标题孤立留在上一块末尾；
    - 单个小节超长切分为多块时，为续块自动补齐 [章节路径] 前缀。
    """
    sections = _parse_document_sections(lines)
    if not sections or (len(sections) == 1 and not sections[0][1]):
        return chunk_with_prefix(lines, chunk_size, effective_overlap)

    chunks: list[str] = []
    pending_parts: list[str] = []

    for path, heading_lines, body_lines in sections:
        section_lines = [*heading_lines, *body_lines] if body_lines else list(heading_lines)
        section_text = "\n".join(section_lines)

        # 整节可与待定缓冲合并时直接打包，减少短小节碎片
        if len(section_text) <= chunk_size:
            if not pending_parts:
                pending_parts = [section_text]
                continue
            if joined_fits([*pending_parts, "", section_text], chunk_size):
                pending_parts.extend(["", section_text])
                continue
            # 放不下下一整节：先刷出当前块，让新标题从下一块开头与正文绑定
            chunks.append("\n".join(pending_parts))
            pending_parts = [section_text]
            continue

        # 当前小节自身超长：先刷出缓冲，再按章节独立切分并给续块加 [章节路径] 前缀
        if pending_parts:
            chunks.append("\n".join(pending_parts))
            pending_parts = []

        prefix = format_prefix(path, chunk_size) if path else ""
        chunks.extend(
            chunk_with_prefix(
                section_lines,
                chunk_size=chunk_size,
                effective_overlap=effective_overlap,
                prefix=prefix,
                prefix_first=False,
            )
        )

    if pending_parts:
        chunks.append("\n".join(pending_parts))

    return chunks
