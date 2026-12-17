import re
from pathlib import Path

from ..models import extract_source_type

# 按 CommonMark 规则识别最多缩进 3 格的代码围栏（``` 或 ~~~）
FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
# 从左到右匹配转义序列，优先吃掉 \\，从而天然区分真正的 \n 与被二次转义的 \\n
ESCAPE_SEQ_RE = re.compile(r'\\(\\|r\\n|n|t|")')

# 轻量来源适配器使用的结构边界正则
EMAIL_FROM_RE = re.compile(r"^From:\s+\S")
EMAIL_HEADER_KEY_RE = re.compile(r"^(From|To|Cc|Bcc|Date|Subject|Attachments?):\s*(.*)$", re.I)
EMAIL_ON_WROTE_RE = re.compile(r"^On .+ wrote:\s*$")
EMAIL_ORIG_MSG_RE = re.compile(r"^-{2,}\s*Original Message\b", re.I)

SLACK_TURN_RE = re.compile(r"^(?:\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s+)?[A-Za-z0-9_.\- ()@]{1,40}:\s+\S")
FIREFLIES_TURN_RE = re.compile(r"^\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s+[^:\n]{1,50}:\s*")

# 文件名标题清洗：剥离前缀 ID（如 dsid_<hex>__）与无语义的 Unix 时间戳前缀
FILENAME_ID_PREFIX_RE = re.compile(r"^(?:dsid_[A-Za-z0-9]+|[0-9a-f]{8,})__+", re.I)
FILENAME_UNIX_TS_RE = re.compile(r"^\d{9,13}[-_]+")
FILENAME_LEAD_KEY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}|[A-Za-z]{2,6}-\d+)(?:[\s_-]+|$)")
GENERIC_LOW_INFO_TITLES = {
    "document",
    "draft",
    "memo",
    "n/a",
    "note",
    "notes",
    "overview",
    "summary",
    "untitled",
}


def match_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """判断当前行是否为对应代码围栏的闭合行（同字符且长度不少于开围栏）。"""
    stripped = line.lstrip(" \t")
    if len(line) - len(stripped) > 3:
        return False
    stripped = stripped.rstrip(" \t")
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def trim_blank_edges(parts: list[str]) -> list[str]:
    """去除块首尾的空行占位符 ''，保留块内部的段落空行。"""
    start = 0
    end = len(parts)
    while start < end and parts[start] == "":
        start += 1
    while end > start and parts[end - 1] == "":
        end -= 1
    return parts[start:end]


def _unescape_serialized_line(line: str) -> str:
    """对疑似序列化压平的单条物理行，有条件地还原字面量 \\n / \\t / \\\"。"""
    lit_nl_count = sum(
        1 for m in ESCAPE_SEQ_RE.finditer(line) if m.group(1) in ("n", "r\\n")
    )
    # 短行或仅有 1~2 个 \n 的行通常是合法模板/格式化字符串，不做还原
    if lit_nl_count < 3 or (len(line) < 120 and lit_nl_count < 5):
        return line

    # 原始 JSON 片段中的 \" 属于语法转义，还原会破坏 JSON 结构
    unescape_quotes = not line.lstrip().startswith(("{", "["))

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        if token == "\\":
            return "\\\\"
        if token in ("n", "r\\n"):
            return "\n"
        if token == "t":
            return "\t"
        if token == '"':
            return '"' if unescape_quotes else '\\"'
        return match.group(0)

    return ESCAPE_SEQ_RE.sub(_replace, line)


def preprocess_text(text: str) -> str:
    """
    统一文本预处理：
    1. 统一换行符为 \\n；
    2. 对非代码围栏内的压平物理行做条件式 \\n 还原；
    3. 仅去除行尾空白，保留行首缩进（如 YAML/Python/SQL），并将正文连续空行折叠为单空行。
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # 阶段 1：扫描原始物理行，跳过已有代码围栏，仅对符合条件的普通行展开字面量 \n
    expanded_lines: list[str] = []
    fence_char = ""
    fence_len = 0
    for raw_line in normalized.split("\n"):
        if fence_char:
            expanded_lines.append(raw_line)
            if match_fence_close(raw_line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            continue

        open_match = FENCE_OPEN_RE.match(raw_line)
        if open_match:
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            expanded_lines.append(raw_line)
            continue

        unescaped = _unescape_serialized_line(raw_line)
        expanded_lines.extend(unescaped.split("\n"))

    # 阶段 2：规整空白；展开后可能出现新的代码围栏，因此重新追踪围栏状态以原样保留代码空行
    cleaned_lines: list[str] = []
    fence_char = ""
    fence_len = 0
    prev_blank = False

    for line in expanded_lines:
        clean_line = line.rstrip(" \t")
        if fence_char:
            cleaned_lines.append(clean_line)
            if match_fence_close(clean_line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            prev_blank = False
            continue

        open_match = FENCE_OPEN_RE.match(clean_line)
        if open_match:
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            cleaned_lines.append(clean_line)
            prev_blank = False
            continue

        if not clean_line:
            if not prev_blank:
                cleaned_lines.append("")
                prev_blank = True
        else:
            cleaned_lines.append(clean_line)
            prev_blank = False

    # 去除文档首尾多余空行，保留正文内部段落空行
    while cleaned_lines and not cleaned_lines[0]:
        cleaned_lines.pop(0)
    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)


def extract_title_from_source(source: str) -> str:
    """
    从文件名中剥离前缀 ID（如 dsid_<hex>__）和 Unix 时间戳，将剩余 slug 规整为可读标题，
    同时保留开头的工单/PR 编号（如 SUP-359481、pr-29012）或日期（YYYY-MM-DD）。
    """
    stem = Path(source).stem.strip()
    if not stem:
        return ""

    # 1. 去除前缀 ID；若去除后为空（纯 ID 文件名），返回空串
    cleaned = FILENAME_ID_PREFIX_RE.sub("", stem)
    if not cleaned:
        return ""

    # 2. 去除 Slack 等文件名开头的 9~13 位 Unix 时间戳噪声
    cleaned = FILENAME_UNIX_TS_RE.sub("", cleaned)
    if not cleaned:
        return ""

    # 3. 保留开头结构化编号/日期（不把其中的连字符拆成空格），其余连字符/下划线转为空格
    lead_key = ""
    rest = cleaned
    lead_match = FILENAME_LEAD_KEY_RE.match(cleaned)
    if lead_match:
        lead_key = lead_match.group(1)
        rest = cleaned[lead_match.end():]

    rest_text = re.sub(r"[-_]+", " ", rest).strip()
    return " ".join(part for part in (lead_key, rest_text) if part)


def _title_tokens(text: str) -> set[str]:
    """提取用于判断首行与文件名信息重叠度的小写词项集合。"""
    return {tok for tok in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower()) if len(tok) > 1}


def extract_title_and_body(lines: list[str], source: str) -> tuple[str, list[str]]:
    """
    结合首行与清洗后的文件名生成高信息量标题，并做边界兜底：
    - 首行直接是代码围栏、邮件头或对话发言：不吞掉首行，整个使用文件名标题并保留全文为正文；
    - 首行是低信息量占位词（如 Untitled/Notes）时：直接用文件名标题替换；
    - 首行较短且信息不足（如 Slack 频道名 eng-ml）而文件名包含更多主题词时：拼接为 "首行 | 文件名标题"；
    - 文件名带有首行缺失的结构化编号/日期（如 SUP-359481、pr-29012、2025-06-12）时：前置补齐到标题；
    - 单行文件：保留首行作为正文，避免产出 0 个 chunk。
    """
    first_line = lines[0]
    file_title = extract_title_from_source(source)
    source_type = extract_source_type(source)

    # 首行本身属于正文结构而非标题：全部保留为正文，直接用清洗后的文件名作标题
    # 注意 SLACK_TURN_RE 仅在 slack 生效，避免把 "ADR-017: ..."、"cost-pilot: ..." 等标题误判为发言
    if (
        FENCE_OPEN_RE.match(first_line)
        or EMAIL_FROM_RE.match(first_line)
        or FIREFLIES_TURN_RE.match(first_line)
        or (source_type == "slack" and SLACK_TURN_RE.match(first_line))
    ):
        return file_title or Path(source).stem, lines

    first_title = first_line.strip()
    body = lines[1:]
    while body and not body[0]:
        body.pop(0)

    if not body:
        body = [first_line]

    if not file_title:
        return first_title, body

    first_lower = first_title.lower()
    # 首行是无信息占位词时，直接用文件名标题代替
    if first_lower in GENERIC_LOW_INFO_TITLES or len(first_title) <= 2:
        return file_title, body

    first_tokens = _title_tokens(first_title)
    file_tokens = _title_tokens(file_title) - {"company"}
    extra_tokens = file_tokens - first_tokens

    # 首行较短（如频道名 eng-ml 或简短名称）且文件名提供至少 2 个新主题词时，合并二者
    is_short_first = len(first_title) <= 20 or (len(first_tokens) <= 2 and " " not in first_title)
    if is_short_first and len(extra_tokens) >= 2 and len(file_title) > len(first_title):
        return f"{first_title} | {file_title}", body

    # 首行本身已是完整标题，但文件名含首行未出现的工单/PR 编号或日期时，前置补齐以便精确检索
    lead_match = FILENAME_LEAD_KEY_RE.match(file_title)
    if lead_match:
        lead_key = lead_match.group(1)
        if lead_key.lower() not in first_lower:
            return f"{lead_key} | {first_title}", body

    return first_title, body


def strip_gmail_quotes(lines: list[str]) -> list[str]:
    """裁剪邮件中的 '>' 引用回复块、对应 'On ... wrote:' 引导行及 'Original Message' 尾部。"""
    kept: list[str] = []
    fence_char = ""
    fence_len = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        if fence_char:
            kept.append(line)
            if match_fence_close(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            i += 1
            continue

        open_match = FENCE_OPEN_RE.match(line)
        if open_match:
            fence_char = open_match.group(1)[0]
            fence_len = len(open_match.group(1))
            kept.append(line)
            i += 1
            continue

        # 遇到 "-----Original Message-----" 且前面已有有效正文时，截断后续历史引用
        if EMAIL_ORIG_MSG_RE.match(line) and any(x.strip() for x in kept):
            break

        # 跳过以 '>' 开头的引用行
        if line.lstrip(" \t").startswith(">"):
            i += 1
            continue

        # 若 "On ... wrote:" 后紧跟引用行或邮件末尾，则一并裁剪
        if EMAIL_ON_WROTE_RE.match(line):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines) or lines[j].lstrip(" \t").startswith(">"):
                i += 1
                continue

        kept.append(line)
        i += 1

    # 折叠裁剪后可能出现的连续空行，并去首尾空行
    compacted: list[str] = []
    prev_blank = False
    for line in kept:
        if not line:
            if not prev_blank:
                compacted.append("")
                prev_blank = True
        else:
            compacted.append(line)
            prev_blank = False
    return trim_blank_edges(compacted)
