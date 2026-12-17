"""
面向长财报 Markdown 文档的五阶段结构化切分流水线（入库步骤 1 ~ 5 核心逻辑）。

完整流程概览：
  Step 1 - 二次清洗与原子块识别：
           先解析 `<!-- page: N -->` / `<!-- page: N->M -->` 页码映射，再清洗 PDF 转换残余噪声
           （如单元格内 `<br>` 断字、`<u>`/`<sup>` HTML 标签、扫描页占位注释），最后按严格优先级
           用正则识别不可随意截断的“原子块”：代码块、公式块、Markdown 表格、图片链接 + VLM 描述文本。
  Step 2 - 按 Markdown 标题一级切分、TOC 剔除与按层级动态合并：
           支持 `#` 到 `######` 全 6 级标题维护完整标题路径；用正则 + 内容结构双重特征剔除目录（TOC）；
           按层级动态合并短节——无正文父标题并入首个子块，同级过短小节合并至达到 `min_chunk_size`，
           严格约束合并后不超过 `chunk_size` 且绝不跨越高级别标题合并；多标题用 `; ` 拼接，页码单页为 `x`、多页为 `x-y`。
  Step 3 - 按目标 Embedding 模型官方 Tokenizer 做二级递归切分：
           预先扣除块首元数据/标题路径前缀占用的 Token 预算，对超过预算的章节按“段落 -> 换行 -> 安全句界 -> 软标点 -> 词界 -> Token 硬切”
           递归切分并保留 `chunk_overlap`（单位：Token）；对超大表格按行切分并在每个子块顶部重新拼接完整表头行与分隔行；
           无论一个章节拆出多少个子块，全部继承完整标题路径。
  Step 4 - 注入标题路径与挂载 FinanceBench 元数据：
           按 `doc_name` 从 `financebench_document_information.jsonl` 挂载 `company`、`gics_sector`、`doc_type`、`doc_period`
           以及章节 `title`、`heading_path`、`page` 等元数据；将文档名、公司、年份、类型与标题路径统一拼入待向量化文本块开头。
  Step 5 - 过滤无效极短块与 `max_seq_length` 硬上限校验：
           在纯正文口径下剔除低于 `min_chunk_tokens`（默认 20 Tokens）或无实质文本的无效块，重排连续 `chunk_index`，
           最后用官方 Tokenizer（含 special tokens）二次校验每个最终块严格不超过 `max_seq_length` 上限。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from ..ingestion.cleaner import FENCE_OPEN_RE, match_fence_close
from ..models import Chunk, extract_folder_metadata, extract_source_relative_path, extract_source_type
from .text_splitter import _iter_sentence_cuts, _iter_soft_cuts

BlockKind = Literal["heading", "table", "code", "formula", "image", "text"]

# ---------------------------------------------------------------------------
# 正则规则定义（供 Step 1 清洗/原子块识别与 Step 2 标题/TOC 识别复用）
# ---------------------------------------------------------------------------

# 匹配 pdf_cleaner.py 写入的分页注释：
#   <!-- page: 5 -->       表示后续内容位于第 5 页
#   <!-- page: 3->4 -->    表示紧邻其前方的跨页合并段落/表格跨越了第 3 页到第 4 页
PAGE_MARKER_RE = re.compile(r"^\s*<!--\s*page:\s*(\d+)(?:\s*->\s*(\d+))?\s*-->\s*$", re.I)

# 匹配 pdf_cleaner.py 产出的无 OCR 扫描页占位符注释，这类占位行无语义，应直接剔除
SCANNED_PLACEHOLDER_RE = re.compile(r"^\s*<!--\s*\[PAGE\s+\d+:\s*SCANNED_OR_IMAGE_PAGE_NO_OCR\]\s*-->\s*$", re.I)

# 匹配其余单行 HTML 注释（非分页标记），避免注释污染向量与 BM25
HTML_COMMENT_LINE_RE = re.compile(r"^\s*<!--.*?-->\s*$")

# 匹配 Markdown 全 6 级 ATX 标题（实测 SEC 10-K 中 PyMuPDF 会输出 #### / ##### / ###### 级正文标题）
MD_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")

# 匹配块级公式起止标记：支持 `$$...$$` 单行/多行公式块与 `\[...\]` LaTeX 展示公式块
FORMULA_SINGLE_DOLLAR_RE = re.compile(r"^\s*\$\$(.+)\$\$\s*$")
FORMULA_FENCE_DOLLAR_RE = re.compile(r"^\s*\$\$\s*$")
FORMULA_SINGLE_BRACKET_RE = re.compile(r"^\s*\\\[(.+)\\\]\s*$")
FORMULA_OPEN_BRACKET_RE = re.compile(r"^\s*\\\[\s*$")
FORMULA_CLOSE_BRACKET_RE = re.compile(r"^\s*\\\]\s*$")

# 匹配 Markdown 表格分隔行（例如 |---|---| 或 | :--- | ---: |）
TABLE_SEP_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+(?:\s*:?-{2,}:?\s*)?\|?\s*$")

# 匹配图片链接行：支持标准 `![alt](url)`、带超链接嵌套 `[![alt](url)](link)` 以及 `<img ...>`
IMAGE_LINE_RE = re.compile(
    r"^\s*(?:!\[[^\]]*\]\([^)]+\)|\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)|<img\b[^>]*>)\s*$",
    re.I,
)
# 匹配紧随图片链接后的 VLM 描述文本行（涵盖引用块、常见英文/中文 VLM 前缀、XML/注释标签）
VLM_LABEL_RE = re.compile(
    r"^\s*(?:"
    r"(?:\*\*|__)?(?:vlm|image\s*description|figure\s*description|chart\s*description|visual\s*summary|caption|alt\s*text|图片描述|图像描述|图表描述|图注)(?:\*\*|__)?\s*[:：]"
    r"|\[(?:vlm|image|figure|chart|图片描述|图表描述)[^\]]*\]"
    r"|<image_description\b|<vlm\b|<!--\s*vlm_start\s*-->"
    r")",
    re.I,
)
VLM_END_TAG_RE = re.compile(r"(?:</image_description>|</vlm>|<!--\s*vlm_end\s*-->)", re.I)

# 匹配显式目录（TOC）标题名称
TOC_HEADING_RE = re.compile(
    r"^(?:table\s+of\s+contents|contents|index\s+to\s+financial\s+statements|目\s*录)$",
    re.I,
)
# 匹配目录条目特征：行尾页码、点线引导符（...... 12）、SEC 财报目录关键字
TOC_DOT_LEADER_RE = re.compile(r"\.{3,}\s*(?:\d{1,4}|[ivxlcdm]+|[A-Z]-\d+)\s*$", re.I)
TOC_TABLE_PAGE_CELL_RE = re.compile(r"^(?:\d{1,4}|[ivxlcdm]+|[A-Z]-\d+|f-\d+|e-\d+)$", re.I)
TOC_KEYWORDS_RE = re.compile(
    r"\b(?:part\s+[ivx]+|item\s+\d+[a-z]?|note\s+\d+|beginning\s+page|page\s+no\.?|"
    r"risk\s+factors|financial\s+statements|selected\s+financial\s+data|properties|"
    r"legal\s+proceedings|controls\s+and\s+procedures|signatures|exhibit\s+index)\b"
    r"|第[一二三四五六七八九十\d]+[章节部]",
    re.I,
)
# 财务数值表格特征（含货币符号或百分号），用于防止把真正的财务报表误判为目录删掉
FINANCIAL_VALUE_RE = re.compile(r"[\$€£¥%]")

# 清理内联 HTML 装饰标签与不可见控制字符
INLINE_HTML_TAG_RE = re.compile(r"</?(?:u|sup|sub|span|b|i|em|strong|font)[^>]*>", re.I)
ZERO_WIDTH_CTRL_RE = re.compile(r"[\u200b-\u200f\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MEANINGFUL_CONTENT_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# Tokenizer 适配层：统一使用目标 Embedding 模型的官方 Tokenizer 统计与截断
# ---------------------------------------------------------------------------


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...
    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str: ...


class TokenCounter:
    """
    封装 HuggingFace Tokenizer，为切分与入库校验提供精确 Token 计数和 Token 级兜底截断。
    为什么要封装而不是直接数字符？
    - 英文财报、数字表格、Markdown 管道符的字符/Token 比例波动极大（表格里每列 `|` 都会占独立 Token）；
    - 使用目标 Embedding 模型自己的 Tokenizer 统计，才能保证绝不触发模型静默截断。
    """

    def __init__(self, tokenizer: TokenizerLike) -> None:
        self.tokenizer = tokenizer

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        try:
            return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))
        except TypeError:
            return list(self.tokenizer.encode(text))

    def count(self, text: str, *, add_special_tokens: bool = False) -> int:
        if not text:
            return 0
        return len(self.encode(text, add_special_tokens=add_special_tokens))

    def truncate(self, text: str, max_tokens: int, *, add_special_tokens: bool = True) -> str:
        """
        当单个极端块（如无空格超长串）仍超过上限时，按精确 Token 序列安全截断。
        保留 special tokens 所需的槽位，确保截断后 `count(result, add_special_tokens=True) <= max_tokens`。
        """
        if max_tokens <= 0 or not text:
            return ""
        ids_with_special = self.encode(text, add_special_tokens=add_special_tokens)
        if len(ids_with_special) <= max_tokens:
            return text
        raw_ids = self.encode(text, add_special_tokens=False)
        special_overhead = max(0, len(ids_with_special) - len(raw_ids))
        keep = max(1, max_tokens - special_overhead)
        trimmed_ids = raw_ids[:keep]
        try:
            truncated = self.tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()
        except TypeError:
            truncated = self.tokenizer.decode(trimmed_ids).strip()
        # 极少数 BPE 边界重新编码后可能多出 1~2 个 Token，循环回退直至严格达标
        while keep > 1 and self.count(truncated, add_special_tokens=add_special_tokens) > max_tokens:
            keep = max(1, keep - max(1, (self.count(truncated, add_special_tokens=add_special_tokens) - max_tokens)))
            try:
                truncated = self.tokenizer.decode(raw_ids[:keep], skip_special_tokens=True).strip()
            except TypeError:
                truncated = self.tokenizer.decode(raw_ids[:keep]).strip()
        return truncated

    def slice_by_tokens(self, text: str, max_tokens: int) -> list[str]:
        """当单行文本没有任何标点或空格可切分时，按 Token 窗口硬切作为最终兜底。"""
        if not text:
            return []
        ids = self.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return [text]
        pieces: list[str] = []
        step = max(1, max_tokens)
        for start in range(0, len(ids), step):
            chunk_ids = ids[start:start + step]
            try:
                piece = self.tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
            except TypeError:
                piece = self.tokenizer.decode(chunk_ids).strip()
            if piece:
                pieces.append(piece)
        return pieces


# ---------------------------------------------------------------------------
# 中间数据结构与统计对象
# ---------------------------------------------------------------------------


@dataclass
class AtomicBlock:
    """Step 1 产出的原子块单元，携带块类型和精确页码范围。"""

    kind: BlockKind
    text: str
    page_start: int | None = None
    page_end: int | None = None
    heading_level: int = 0
    heading_title: str = ""
    # 标记该块是否为超大表格/代码切分后的续块（续块之间不额外叠加正文 overlap，防止重复行）
    allow_overlap: bool = True


@dataclass
class SectionNode:
    """Step 2 按标题一级切分并动态合并后的逻辑章节节点。"""

    level: int
    parent_node_id: int
    parent_path: str
    titles: list[str]
    heading_paths: list[str]
    blocks: list[AtomicBlock] = field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None

    @property
    def merged_title(self) -> str:
        """多个同级合并章节的标题用 `; ` 拼接记录，保留完整主题信息。"""
        return "; ".join(t for t in self.titles if t)

    @property
    def merged_heading_path(self) -> str:
        """多个同级合并章节的完整标题路径用 `; ` 拼接记录。"""
        return "; ".join(p for p in self.heading_paths if p)


@dataclass
class DocumentMetadataRecord:
    """从 financebench_document_information.jsonl 读取的文档级元数据。"""

    doc_name: str
    company: str
    gics_sector: str
    doc_type: str
    doc_period: int
    doc_link: str = ""


@dataclass
class ChunkingStats:
    """记录单文档或全量切分过程的可观测指标，方便排查切分质量。"""

    toc_removed: int = 0
    sections_before_merge: int = 0
    sections_after_merge: int = 0
    giant_tables_split: int = 0
    filtered_short_chunks: int = 0
    truncated_chunks: int = 0
    output_chunks: int = 0

    def merge(self, other: "ChunkingStats") -> None:
        self.toc_removed += other.toc_removed
        self.sections_before_merge += other.sections_before_merge
        self.sections_after_merge += other.sections_after_merge
        self.giant_tables_split += other.giant_tables_split
        self.filtered_short_chunks += other.filtered_short_chunks
        self.truncated_chunks += other.truncated_chunks
        self.output_chunks += other.output_chunks


# ---------------------------------------------------------------------------
# 元数据加载与辅助格式化函数（供 Step 2 / Step 4 复用）
# ---------------------------------------------------------------------------


def format_page_range(page_start: int | None, page_end: int | None) -> str:
    """
    格式化页码元数据：
    - 单页时输出单数字字符串（例如 `"5"`）；
    - 跨多页时输出 `"x-y"`（例如 `"5-7"`）；
    - 无页码标记时输出 `""`。
    """
    if page_start is None and page_end is None:
        return ""
    start = page_start if page_start is not None else page_end
    end = page_end if page_end is not None else page_start
    assert start is not None and end is not None
    if start > end:
        start, end = end, start
    return str(start) if start == end else f"{start}-{end}"


def _merge_page_bounds(
    a_start: int | None,
    a_end: int | None,
    b_start: int | None,
    b_end: int | None,
) -> tuple[int | None, int | None]:
    starts = [p for p in (a_start, b_start) if p is not None]
    ends = [p for p in (a_end, b_end) if p is not None]
    return (min(starts) if starts else None, max(ends) if ends else None)


def _dedup_extend(target: list[str], items: list[str]) -> None:
    seen = set(target)
    for item in items:
        if item and item not in seen:
            target.append(item)
            seen.add(item)


def load_financebench_metadata(
    jsonl_path: Path | str,
) -> dict[str, DocumentMetadataRecord]:
    """
    加载 `financebench_document_information.jsonl` 文档元数据映射表（按 `doc_name` 索引）。

    处理真实数据集中的已知脏点：
    1. 重复 `doc_name`（如 `FOOTLOCKER_2023_annualreport` 同时出现 2023 与 2022 两条记录）：
       优先保留 `doc_period` 与文件名中年份一致的记录，否则保留首条，避免静默覆盖成错误年份；
    2. 字段类型规整：将 `doc_period` 统一转为 `int`，便于 Qdrant 建立整数索引支持年份精确与范围过滤。
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise RuntimeError(f"FinanceBench metadata file not found: {path}")

    records: dict[str, DocumentMetadataRecord] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}") from exc

            doc_name = str(obj.get("doc_name", "")).strip()
            if not doc_name:
                continue

            raw_period = obj.get("doc_period", 0)
            try:
                doc_period = int(raw_period)
            except (TypeError, ValueError):
                year_match = re.search(r"(20\d{2}|19\d{2})", str(raw_period or doc_name))
                doc_period = int(year_match.group(1)) if year_match else 0

            record = DocumentMetadataRecord(
                doc_name=doc_name,
                company=str(obj.get("company", "")).strip(),
                gics_sector=str(obj.get("gics_sector", "")).strip(),
                doc_type=str(obj.get("doc_type", "")).strip(),
                doc_period=doc_period,
                doc_link=str(obj.get("doc_link", "")).strip(),
            )

            if doc_name in records:
                # 若 JSONL 中存在重复 doc_name，优先选择与文件名内年份匹配的记录
                existing = records[doc_name]
                year_in_name = re.search(r"_(20\d{2}|19\d{2})(?:Q\d)?_", doc_name)
                if year_in_name:
                    expected_year = int(year_in_name.group(1))
                    if record.doc_period == expected_year and existing.doc_period != expected_year:
                        records[doc_name] = record
                continue

            records[doc_name] = record

    return records


def lookup_document_metadata(
    doc_name: str,
    metadata_map: dict[str, DocumentMetadataRecord],
) -> DocumentMetadataRecord | None:
    """
    根据文件名 `doc_name`（不含扩展名）查找 FinanceBench 元数据。
    先做精确匹配，再做大小写无关精确匹配；若仍未命中返回 None（由调用方直接跳过该文档）。
    """
    if doc_name in metadata_map:
        return metadata_map[doc_name]
    lowered = doc_name.lower()
    for key, rec in metadata_map.items():
        if key.lower() == lowered:
            return rec
    return None


def build_chunk_prefix(
    doc_meta: DocumentMetadataRecord,
    heading_path: str,
    token_counter: TokenCounter | None = None,
    max_prefix_tokens: int | None = None,
) -> str:
    """
    Step 4：构造拼接在每个待向量化文本块开头的上下文前缀。
    包含文档名、公司、年份、文档类型与完整章节标题路径，既存入 Qdrant `text`，也同时参与稠密向量和 BM25 编码：
        [Doc: 3M_2015_10K | Company: 3M | Period: 2015 | Type: 10k | Section: PART I > Item 1. Business]
    """
    base_parts = [f"Doc: {doc_meta.doc_name}"]
    if doc_meta.company:
        base_parts.append(f"Company: {doc_meta.company}")
    if doc_meta.doc_period:
        base_parts.append(f"Period: {doc_meta.doc_period}")
    if doc_meta.doc_type:
        base_parts.append(f"Type: {doc_meta.doc_type}")

    clean_section = " ".join(heading_path.split()).strip()
    if not clean_section:
        return "[" + " | ".join(base_parts) + "]"

    full_prefix = "[" + " | ".join([*base_parts, f"Section: {clean_section}"]) + "]"
    if token_counter is None or max_prefix_tokens is None:
        return full_prefix

    if token_counter.count(full_prefix, add_special_tokens=False) <= max_prefix_tokens:
        return full_prefix

    # 若合并了多个很长的标题路径导致前缀过长，仅裁剪 Section 部分，保留完整文档/公司/年份/类型信息
    base_only = "[" + " | ".join([*base_parts, "Section: "]) + "]"
    section_budget = max(16, max_prefix_tokens - token_counter.count(base_only, add_special_tokens=False))
    clipped_section = token_counter.truncate(clean_section, section_budget, add_special_tokens=False)
    return "[" + " | ".join([*base_parts, f"Section: {clipped_section}"]) + "]"


# ---------------------------------------------------------------------------
# Step 1：二次清洗与原子块识别
# ---------------------------------------------------------------------------


def clean_heading_text(raw_title: str) -> str:
    """
    清洗 Markdown 标题中的 PDF 转换残余噪声：
    - 移除 `<u>`、`<sup>`、`<sub>` 等装饰性 HTML 标签；
    - 修复 PyMuPDF 导致的加粗断字（例如 `**Busines** **s.**` -> `Business.`）；
    - 去除冗余 `**` / `__` 和外层斜体 `_..._`，还原干净可读的标题文本，防止污染标题路径和 BM25。
    """
    text = INLINE_HTML_TAG_RE.sub("", raw_title)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    # 修复类似 `**Item 1. Busines** **s.**` 的 PDF 样式断裂（首个 `**` 可能在更前面的词之前）
    text = re.sub(r"([A-Za-z]{2,})\*\*\s+\*\*([a-z]{1,2}[.:]?)\*\*", r"\1\2", text)
    text = re.sub(r"\*\*|__", "", text)
    text = text.strip()
    # 剥离包裹整段标题的单层斜体符号（如 `_Overview_`），但不误伤单词内部下划线
    if len(text) >= 2 and ((text[0] == "_" and text[-1] == "_") or (text[0] == "*" and text[-1] == "*")):
        text = text[1:-1].strip()
    return " ".join(text.split())


def _clean_table_cell(cell: str) -> str:
    """
    二次清洗 Markdown 表格单元格内容（针对 PyMuPDF 导出的真实财报表格问题）：
    1. 去除单元格首尾多余 `<br>`；
    2. 合并被 `<br>` 切断的数字（如 `201<br>5` -> `2015`、`Note 1<br>1` -> `Note 11`）；
    3. 修复货币符号与数值间的换行（如 `**$**<br>**30,274**` -> `**$30,274**`）；
    4. 其余 `<br>` 转为空格、剥离装饰性 HTML 标签，保持单元格在一行内且检索词完整。
    """
    text = cell.strip()
    if not text:
        return ""
    text = re.sub(r"^(?:\s*<br\s*/?>\s*)+", "", text, flags=re.I)
    text = re.sub(r"(?:\s*<br\s*/?>\s*)+$", "", text, flags=re.I)
    # 循环修复连续数字断行（如 20<br>1<br>5 -> 2015）
    for _ in range(2):
        text = re.sub(r"(\d)\s*<br\s*/?>\s*(\d)", r"\1\2", text, flags=re.I)
    text = re.sub(r"\s*<br\s*/?>\s*([.,;:%\)\]])", r"\1", text, flags=re.I)
    text = re.sub(r"((?:\*\*|__)?[\$€£¥](?:\*\*|__)?)\s*<br\s*/?>\s*", r"\1 ", text, flags=re.I)
    text = re.sub(r"\s*<br\s*/?>\s*", " ", text, flags=re.I)
    text = INLINE_HTML_TAG_RE.sub("", text)
    # 合并被拆开的加粗货币符号与数字（如 `**$** **30,274**` -> `**$30,274**`）
    text = re.sub(r"\*\*([\$€£¥])\*\*\s*\*\*([\d,.\(\)%-]+)\*\*", r"**\1\2**", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _clean_table_lines(table_lines: list[str]) -> list[str]:
    """逐行清洗 Markdown 表格，保留合法的 `| col |` 结构与分隔行。"""
    cleaned: list[str] = []
    for raw_line in table_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if TABLE_SEP_ROW_RE.match(stripped):
            cleaned.append(stripped)
            continue
        inner = stripped
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        cells = [_clean_table_cell(c) for c in inner.split("|")]
        cleaned.append("|" + "|".join(cells) + "|")
    return cleaned


def _clean_regular_line(line: str) -> str:
    """二次清洗普通正文行：剥离内联 HTML 标签，修复 `<br>`，规范化多余空格。"""
    text = INLINE_HTML_TAG_RE.sub("", line)
    text = re.sub(r"\s*<br\s*/?>\s*", " ", text, flags=re.I)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.rstrip(" \t")


def _looks_like_pipe_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def clean_and_parse_atomic_blocks(raw_markdown: str) -> list[AtomicBlock]:
    """
    Step 1：对 Markdown 执行二次清洗并按严格优先级扫描识别原子块。

    识别顺序（避免低优先级规则误伤高优先级结构）：
    1. 分页注释提取（先记录页码，再剥离注释文本本身）；
    2. 代码块（``` / ~~~）—— 内部原样保留，不清洗也不切分标题/表格；
    3. 公式块（$$...$$ / \\[...\\]）—— 整体保护；
    4. Markdown 标题（# ~ ######）—— 清洗标题噪声后作为一级切分边界；
    5. Markdown 表格（连续 `|...|` 行）—— 清洗单元格 `<br>` 断字并整体标记为 `table` 原子块；
    6. 图片链接 + 紧随的 VLM 描述文本 —— 绑定为单个 `image` 原子块，防止图文分离；
    7. 普通文本段落 —— 按空行聚段标记为 `text`。
    """
    if not raw_markdown:
        return []

    # 基础归一化：统一换行符、清除零宽及非打印控制字符
    normalized = ZERO_WIDTH_CTRL_RE.sub("", raw_markdown).replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    blocks: list[AtomicBlock] = []
    text_buf: list[str] = []
    text_page_start: int | None = None
    text_page_end: int | None = None
    current_page: int | None = None

    def flush_text() -> None:
        nonlocal text_buf, text_page_start, text_page_end
        if not text_buf:
            return
        body = "\n".join(text_buf).strip()
        if body:
            blocks.append(
                AtomicBlock(
                    kind="text",
                    text=body,
                    page_start=text_page_start,
                    page_end=text_page_end,
                )
            )
        text_buf = []
        text_page_start = None
        text_page_end = None

    i = 0
    total_lines = len(lines)
    while i < total_lines:
        line = lines[i]

        # 1a. 提取分页标记：<!-- page: N --> 或 <!-- page: N->M -->
        page_match = PAGE_MARKER_RE.match(line)
        if page_match:
            p1 = int(page_match.group(1))
            p2 = int(page_match.group(2)) if page_match.group(2) else None
            if p2 is not None:
                # pdf_cleaner.py 将跨页标记 `N->M` 写在已合并的跨页段/表之后，
                # 因此先把当前缓冲落块，再将该跨页范围回填到紧邻的前一个块
                flush_text()
                if blocks:
                    prev = blocks[-1]
                    prev.page_start = min(prev.page_start, p1) if prev.page_start is not None else p1
                    prev.page_end = max(prev.page_end, p2) if prev.page_end is not None else p2
                current_page = p2
            else:
                current_page = p1
            i += 1
            continue

        # 1b. 剔除无意义的扫描页占位注释与其他单行 HTML 注释
        if SCANNED_PLACEHOLDER_RE.match(line) or HTML_COMMENT_LINE_RE.match(line):
            i += 1
            continue

        # 2. 原子块：代码围栏块（``` 或 ~~~）
        fence_match = FENCE_OPEN_RE.match(line)
        if fence_match:
            flush_text()
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            code_lines = [line.rstrip(" \t")]
            p_start = current_page
            p_end = current_page
            i += 1
            while i < total_lines:
                curr = lines[i]
                code_lines.append(curr.rstrip(" \t"))
                i += 1
                if match_fence_close(curr, fence_char, fence_len):
                    break
            blocks.append(
                AtomicBlock(
                    kind="code",
                    text="\n".join(code_lines),
                    page_start=p_start,
                    page_end=p_end,
                )
            )
            continue

        # 3. 原子块：展示公式块（$$...$$ 或 \[...\]）
        if FORMULA_SINGLE_DOLLAR_RE.match(line) or FORMULA_SINGLE_BRACKET_RE.match(line):
            flush_text()
            blocks.append(
                AtomicBlock(
                    kind="formula",
                    text=line.strip(),
                    page_start=current_page,
                    page_end=current_page,
                )
            )
            i += 1
            continue

        if FORMULA_FENCE_DOLLAR_RE.match(line) or FORMULA_OPEN_BRACKET_RE.match(line):
            flush_text()
            closing_re = FORMULA_FENCE_DOLLAR_RE if FORMULA_FENCE_DOLLAR_RE.match(line) else FORMULA_CLOSE_BRACKET_RE
            formula_lines = [line.rstrip(" \t")]
            p_start = current_page
            p_end = current_page
            i += 1
            while i < total_lines:
                curr = lines[i]
                pm = PAGE_MARKER_RE.match(curr)
                if pm:
                    current_page = int(pm.group(2) or pm.group(1))
                    p_end = current_page
                    i += 1
                    continue
                formula_lines.append(curr.rstrip(" \t"))
                i += 1
                if closing_re.match(curr):
                    break
            blocks.append(
                AtomicBlock(
                    kind="formula",
                    text="\n".join(formula_lines),
                    page_start=p_start,
                    page_end=p_end,
                )
            )
            continue

        # 4. Markdown 标题行（支持 # 到 ###### 全 6 级）
        heading_match = MD_HEADING_RE.match(line)
        if heading_match:
            flush_text()
            level = len(heading_match.group(1))
            clean_title = clean_heading_text(heading_match.group(2))
            if clean_title:
                blocks.append(
                    AtomicBlock(
                        kind="heading",
                        text=f"{'#' * level} {clean_title}",
                        page_start=current_page,
                        page_end=current_page,
                        heading_level=level,
                        heading_title=clean_title,
                    )
                )
            i += 1
            continue

        # 5. 原子块：Markdown 表格（连续 `|...|` 行）
        if _looks_like_pipe_row(line):
            j = i
            raw_table_lines: list[str] = []
            p_start = current_page
            p_end = current_page
            while j < total_lines:
                curr = lines[j]
                if _looks_like_pipe_row(curr):
                    raw_table_lines.append(curr)
                    j += 1
                    continue
                # 表格中间偶尔出现分页标记时更新页码并尝试继续拼接同一表格
                pm = PAGE_MARKER_RE.match(curr)
                if pm and j + 1 < total_lines and _looks_like_pipe_row(lines[j + 1]):
                    p1 = int(pm.group(1))
                    p2 = int(pm.group(2)) if pm.group(2) else p1
                    p_start = min(p_start, p1) if p_start is not None else p1
                    p_end = max(p_end, p2) if p_end is not None else p2
                    current_page = p2
                    j += 1
                    continue
                break

            has_sep = any(TABLE_SEP_ROW_RE.match(ln) for ln in raw_table_lines[:4])
            if len(raw_table_lines) >= 2 and (has_sep or len(raw_table_lines) >= 3):
                flush_text()
                cleaned_rows = _clean_table_lines(raw_table_lines)
                if cleaned_rows:
                    blocks.append(
                        AtomicBlock(
                            kind="table",
                            text="\n".join(cleaned_rows),
                            page_start=p_start,
                            page_end=p_end,
                        )
                    )
                i = j
                continue

        # 6. 原子块：图片链接 + 对应的 VLM 描述文本
        if IMAGE_LINE_RE.match(line):
            flush_text()
            img_lines = [line.strip()]
            p_start = current_page
            p_end = current_page
            j = i + 1

            # 跳过图片与 VLM 描述之间最多 1 个空行（或分页标记）
            blank_skipped = 0
            probe = j
            while probe < total_lines:
                if not lines[probe].strip() and blank_skipped < 1:
                    blank_skipped += 1
                    probe += 1
                    continue
                break

            if probe < total_lines:
                next_line = lines[probe]
                # 情形 A：图片下方紧跟 Markdown 引用块 `> ...` 作为 VLM 描述
                if next_line.lstrip().startswith(">"):
                    j = probe
                    while j < total_lines and lines[j].lstrip().startswith(">"):
                        img_lines.append(_clean_regular_line(lines[j]))
                        j += 1
                # 情形 B：图片下方紧跟带显式 VLM 标签的描述段落或标签块
                elif VLM_LABEL_RE.match(next_line):
                    j = probe
                    has_explicit_end_tag = bool(
                        re.search(r"<image_description\b|<vlm\b|<!--\s*vlm_start\s*-->", next_line, re.I)
                    )
                    while j < total_lines:
                        curr = lines[j]
                        if has_explicit_end_tag:
                            img_lines.append(_clean_regular_line(curr))
                            j += 1
                            if VLM_END_TAG_RE.search(curr):
                                break
                            continue
                        if (
                            not curr.strip()
                            or MD_HEADING_RE.match(curr)
                            or FENCE_OPEN_RE.match(curr)
                            or _looks_like_pipe_row(curr)
                            or IMAGE_LINE_RE.match(curr)
                            or PAGE_MARKER_RE.match(curr)
                        ):
                            break
                        img_lines.append(_clean_regular_line(curr))
                        j += 1

            blocks.append(
                AtomicBlock(
                    kind="image",
                    text="\n".join(ln for ln in img_lines if ln.strip()),
                    page_start=p_start,
                    page_end=p_end,
                )
            )
            i = j
            continue

        # 7. 空行：作为普通文本的段落分隔符
        if not line.strip():
            flush_text()
            i += 1
            continue

        # 8. 普通正文行：清洗后追加到当前段落缓冲，同时维护该段落的页码起止
        cleaned_line = _clean_regular_line(line)
        if cleaned_line.strip():
            if not text_buf:
                text_page_start = current_page
                text_page_end = current_page
            elif current_page is not None:
                text_page_start = min(text_page_start, current_page) if text_page_start is not None else current_page
                text_page_end = max(text_page_end, current_page) if text_page_end is not None else current_page
            text_buf.append(cleaned_line)
        i += 1

    flush_text()
    return blocks


# ---------------------------------------------------------------------------
# Step 2：按 Markdown 标题一级切分、TOC 剔除与按层级动态合并
# ---------------------------------------------------------------------------


def _is_toc_table_or_list(block: AtomicBlock) -> bool:
    """
    结合内容正则与结构特征判断一个块是否为目录（TOC）本体：
    - 兼容两种真实形态：
      1) Markdown 表格型目录（如 3M_2017_10K 无“Table of Contents”标题，直接用 `|ITEM 1|Business|4|` 呈现）；
      2) 点线引导符列表型目录（如 `Item 1. Business ...... 3`）。
    - 保护规则：若表格中包含货币/百分比符号（`$`, `€`, `%`），判定为业务财务表，绝不误删。
    """
    lines = [ln.strip() for ln in block.text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False

    # 形态 1：点线引导符目录（如 "Item 1. Business .......... 3"）
    dot_leader_hits = sum(1 for ln in lines if TOC_DOT_LEADER_RE.search(ln))
    if dot_leader_hits >= 3 and dot_leader_hits / len(lines) >= 0.45:
        return True

    # 形态 2：Markdown 表格型目录
    if block.kind == "table":
        data_rows = [ln for ln in lines if not TABLE_SEP_ROW_RE.match(ln)]
        if len(data_rows) < 4:
            return False
        # 财务报表常出现货币或百分比，目录表几乎不出现，借此避免误删财务摘要表
        if FINANCIAL_VALUE_RE.search(block.text):
            return False

        page_tail_rows = 0
        keyword_hits = 0
        for row in data_rows:
            inner = row.strip("|")
            cells = [c.strip() for c in inner.split("|")]
            last_non_empty = next((c for c in reversed(cells) if c), "")
            if last_non_empty and TOC_TABLE_PAGE_CELL_RE.match(last_non_empty):
                page_tail_rows += 1
            if TOC_KEYWORDS_RE.search(row):
                keyword_hits += 1

        if page_tail_rows >= 4 and (page_tail_rows / len(data_rows)) >= 0.45 and keyword_hits >= 3:
            return True

    return False


def _is_toc_section(section: SectionNode) -> bool:
    """
    判断整个章节是否为目录（TOC）章节：
    - 显式命中 `Table of Contents` / `目录` 标题时：
      - 若正文为空（如 SEC 财报每页顶部的“Table of Contents”返回锚点），直接剔除该空标题壳；
      - 若正文为目录表格/列表（或仅含极短说明 + 目录表），整节剔除；
      - 若正文其实是长段叙事文字，不做误删，保护正文信息。
    """
    if not section.titles:
        return False
    is_explicit_toc_title = any(TOC_HEADING_RE.match(t.strip()) for t in section.titles)
    if not is_explicit_toc_title:
        return False

    if not section.blocks:
        return True

    # 检查是否存在目录表/点线列表，且不夹杂大量非目录长段落
    has_toc_body = any(_is_toc_table_or_list(b) for b in section.blocks)
    if has_toc_body:
        return True

    # 部分目录仅有少量文本行且全部符合 `Item 1 ... 3` 模式
    all_lines = [ln.strip() for b in section.blocks for ln in b.text.splitlines() if ln.strip()]
    if all_lines:
        kw_hits = sum(1 for ln in all_lines if TOC_KEYWORDS_RE.search(ln))
        if kw_hits >= 3 and kw_hits / len(all_lines) >= 0.5:
            return True

    return False


def split_blocks_into_sections(
    blocks: list[AtomicBlock],
    stats: ChunkingStats | None = None,
) -> list[SectionNode]:
    """
    Step 2a：按 Markdown 标题（# ~ ######）做一级切分，提取完整标题路径，并剔除目录（TOC）。

    关键设计：
    - 为标题栈上每个标题节点分配单调递增的 `node_id`；每个章节记录其 `parent_node_id`，
      从而在后续动态合并阶段通过比较 `(parent_node_id, level)` 100% 保证“绝不跨高级别标题合并”，
      即使文档中不同大章下出现重名子标题也不会误合并。
    """
    raw_sections: list[SectionNode] = []
    # 标题栈元素：(node_id, level, clean_title)
    heading_stack: list[tuple[int, int, str]] = []
    next_node_id = 1

    current_section: SectionNode | None = None

    for block in blocks:
        if block.kind == "heading":
            # 遇到独立锚点型 `Table of Contents`（常见于 SEC 财报页首跳转链接）时，
            # 先推入以待检查其正文是否为真目录，若为空锚点则在 TOC 过滤阶段剔除，不污染标题栈。
            if current_section is not None:
                raw_sections.append(current_section)

            # 维护层级标题栈：遇到同级或更高级别标题时弹出旧分支
            while heading_stack and heading_stack[-1][1] >= block.heading_level:
                heading_stack.pop()

            parent_node_id = heading_stack[-1][0] if heading_stack else 0
            parent_path = " > ".join(t for _, _, t in heading_stack)

            node_id = next_node_id
            next_node_id += 1
            heading_stack.append((node_id, block.heading_level, block.heading_title))
            full_path = " > ".join(t for _, _, t in heading_stack)

            current_section = SectionNode(
                level=block.heading_level,
                parent_node_id=parent_node_id,
                parent_path=parent_path,
                titles=[block.heading_title],
                heading_paths=[full_path],
                blocks=[],
                page_start=block.page_start,
                page_end=block.page_end,
            )
            continue

        # 文档开头第一个标题之前的导言/封面正文：作为 level=0 章节保留
        if current_section is None:
            current_section = SectionNode(
                level=0,
                parent_node_id=0,
                parent_path="",
                titles=[],
                heading_paths=[],
                blocks=[],
                page_start=block.page_start,
                page_end=block.page_end,
            )

        current_section.blocks.append(block)
        current_section.page_start, current_section.page_end = _merge_page_bounds(
            current_section.page_start,
            current_section.page_end,
            block.page_start,
            block.page_end,
        )

    if current_section is not None:
        raw_sections.append(current_section)

    # Step 2b：TOC 目录剔除（同时覆盖显式目录章节和前几页无“Table of Contents”标题的表格型目录）
    filtered_sections: list[SectionNode] = []
    for sec in raw_sections:
        if _is_toc_section(sec):
            if stats is not None:
                stats.toc_removed += 1
            continue

        # 对文档前 6 页内的章节，再逐块检查是否包含无标题的表格型目录（如 3M_2017_10K 第 2 页）
        if sec.blocks and (sec.page_start is None or sec.page_start <= 6):
            kept_blocks: list[AtomicBlock] = []
            removed_here = False
            for blk in sec.blocks:
                if _is_toc_table_or_list(blk):
                    removed_here = True
                    if stats is not None:
                        stats.toc_removed += 1
                else:
                    kept_blocks.append(blk)
            if removed_here:
                sec.blocks = kept_blocks
                if not sec.blocks:
                    continue

        filtered_sections.append(sec)

    if stats is not None:
        stats.sections_before_merge = len(filtered_sections)

    return filtered_sections


def _render_section_body(section: SectionNode) -> str:
    return "\n\n".join(b.text for b in section.blocks if b.text.strip())


def _merge_sections_dynamically(
    sections: list[SectionNode],
    token_counter: TokenCounter,
    doc_meta: DocumentMetadataRecord,
    chunk_size: int,
    min_chunk_size: int,
    stats: ChunkingStats | None = None,
) -> list[SectionNode]:
    """
    Step 2c：按层级对过短章节执行动态合并。

    严格遵循以下规则：
    1. 父标题下无正文（`blocks` 为空）：向下合并到紧邻的第一个子块（`next.level > curr.level`），
       子块本就继承了包含该父标题的完整 `heading_path`，同时合并父标题页码范围，避免产出空壳块；
    2. 同级标题下内容过短（Token 数 < `min_chunk_size`）：
       与相邻同级章节合并以达到 `min_chunk_size`；
    3. 严格约束边界：
       - **绝不跨高级别标题合并**：仅当 `prev.parent_node_id == curr.parent_node_id` 且 `prev.level == curr.level` 时允许合并；
       - **合并上限 <= `chunk_size`**：估算合并后（含拼接后的前缀与正文）的总 Token 数，一旦会超过 `chunk_size` 立即停止合并，
         避免先合超大块再在 Step 3 拆碎；
    4. 元数据合并规范：
       - 多个同级标题与标题路径通过 `; ` 拼接记录；
       - 页码取合并后最小起始页与最大结束页（单页 `x`，多页 `x-y`）。
    """
    if not sections:
        return []

    # 第一轮：处理无正文父标题（blocks 为空）—— 并入下面的第一个子块或同级首块
    collapsed: list[SectionNode] = []
    idx = 0
    while idx < len(sections):
        sec = sections[idx]
        if sec.blocks:
            collapsed.append(sec)
            idx += 1
            continue

        # 当前标题下无正文：检查下一个章节
        if idx + 1 < len(sections):
            nxt = sections[idx + 1]
            if nxt.level > sec.level:
                # 情形 1：父标题无正文 -> 并入第一个子块；子块的 heading_paths 已包含父标题，
                # 这里仅补齐页码起止，并把父标题行以结构文本保留在子块开头以增强上下文可读性
                nxt.page_start, nxt.page_end = _merge_page_bounds(
                    sec.page_start, sec.page_end, nxt.page_start, nxt.page_end
                )
                idx += 1
                continue
            if nxt.level == sec.level and nxt.parent_node_id == sec.parent_node_id and sec.level > 0:
                # 情形 2：连续两个同级标题且前者无正文（如封面多行标题），将标题以分号并入下一个同级块
                merged_titles = list(sec.titles)
                _dedup_extend(merged_titles, nxt.titles)
                merged_paths = list(sec.heading_paths)
                _dedup_extend(merged_paths, nxt.heading_paths)
                nxt.titles = merged_titles
                nxt.heading_paths = merged_paths
                nxt.page_start, nxt.page_end = _merge_page_bounds(
                    sec.page_start, sec.page_end, nxt.page_start, nxt.page_end
                )
                idx += 1
                continue

        # 孤立的末尾空标题或跨级无正文空壳：直接丢弃，避免产生废块
        idx += 1

    # 估算单个章节（含块首前缀）的总 Token 数，用于校验 min_chunk_size 与 chunk_size 上限
    def section_tokens_with_prefix(node: SectionNode) -> int:
        prefix = build_chunk_prefix(
            doc_meta,
            node.merged_heading_path,
            token_counter=token_counter,
            max_prefix_tokens=max(48, chunk_size // 3),
        )
        body = _render_section_body(node)
        full = f"{prefix}\n{body}" if body else prefix
        return token_counter.count(full, add_special_tokens=False)

    def section_body_tokens(node: SectionNode) -> int:
        return token_counter.count(_render_section_body(node), add_special_tokens=False)

    def can_merge_siblings(left: SectionNode, right: SectionNode) -> bool:
        """校验是否满足同级合并条件：同父节点、同级别、且合并后总 Token <= chunk_size。"""
        if left.level <= 0 or left.level != right.level or left.parent_node_id != right.parent_node_id:
            return False
        trial_paths = list(left.heading_paths)
        _dedup_extend(trial_paths, right.heading_paths)
        merged_prefix = build_chunk_prefix(
            doc_meta,
            "; ".join(trial_paths),
            token_counter=token_counter,
            max_prefix_tokens=max(48, chunk_size // 3),
        )
        # 合并时保留左右两节各自的小标题行，让语义分界清晰可见，因此估算时也计入左/右标题行 Token
        parts: list[str] = []
        if len(left.titles) == 1 and left.titles[0]:
            left_hdr = f"{'#' * left.level} {left.titles[0]}"
            if not left.blocks or left.blocks[0].text != left_hdr:
                parts.append(left_hdr)
        parts.append(_render_section_body(left))
        if right.merged_title:
            right_hdr = f"{'#' * right.level} {right.merged_title}"
            if not right.blocks or right.blocks[0].text != right_hdr:
                parts.append(right_hdr)
        parts.append(_render_section_body(right))
        combined_body = "\n\n".join(p for p in parts if p)
        total = token_counter.count(f"{merged_prefix}\n{combined_body}", add_special_tokens=True)
        return total <= chunk_size

    def do_merge_into(left: SectionNode, right: SectionNode) -> None:
        """将 right 同级章节就地合并到 left 中，用分号记录多个标题与标题路径并更新页码范围。"""
        # 若 left 原本只含正文、尚未在正文开头写自身标题，补上左节小标题以便区分合并后的两节
        if len(left.titles) == 1 and left.titles[0]:
            left_hdr = f"{'#' * left.level} {left.titles[0]}"
            if not left.blocks or left.blocks[0].text != left_hdr:
                left.blocks.insert(
                    0,
                    AtomicBlock(
                        kind="text",
                        text=left_hdr,
                        page_start=left.page_start,
                        page_end=left.page_start,
                    ),
                )
        if right.merged_title:
            right_hdr = f"{'#' * right.level} {right.merged_title}"
            if not right.blocks or right.blocks[0].text != right_hdr:
                left.blocks.append(
                    AtomicBlock(
                        kind="text",
                        text=right_hdr,
                        page_start=right.page_start,
                        page_end=right.page_start,
                    )
                )
        left.blocks.extend(right.blocks)
        _dedup_extend(left.titles, right.titles)
        _dedup_extend(left.heading_paths, right.heading_paths)
        left.page_start, left.page_end = _merge_page_bounds(
            left.page_start, left.page_end, right.page_start, right.page_end
        )

    # 第二轮：同级短节向前合并 + 末尾同级短尾节向后回并（绝不越级、绝不超 chunk_size）
    merged: list[SectionNode] = []
    for pos, sec in enumerate(collapsed):
        if not merged:
            merged.append(sec)
            continue

        prev = merged[-1]
        is_same_sibling = (
            prev.level > 0
            and prev.level == sec.level
            and prev.parent_node_id == sec.parent_node_id
        )
        if not is_same_sibling:
            merged.append(sec)
            continue

        prev_body_tok = section_body_tokens(prev)
        sec_body_tok = section_body_tokens(sec)

        # 情况 A：前一个同级块还未达到 min_chunk_size -> 尝试把当前同级块合入前块
        if prev_body_tok < min_chunk_size and can_merge_siblings(prev, sec):
            do_merge_into(prev, sec)
            continue

        # 情况 B：前块已够长，但当前块自身过短（< min_chunk_size）：
        #   - 如果后面还有同级兄弟可继续向后合并，则让当前块独立起步去合后面的兄弟；
        #   - 如果当前块已是本级最后一个兄弟（后面跨级或文档结束），则在不超 chunk_size 时回并到前块，减少碎尾块。
        has_next_sibling = (
            pos + 1 < len(collapsed)
            and collapsed[pos + 1].level == sec.level
            and collapsed[pos + 1].parent_node_id == sec.parent_node_id
        )
        if sec_body_tok < min_chunk_size and not has_next_sibling and can_merge_siblings(prev, sec):
            do_merge_into(prev, sec)
            continue

        # 兜底校验：仅做记录，不强行合并（此时 prev 已 >= min_chunk_size 且合并会超限或后续有同级块）
        _ = section_tokens_with_prefix
        merged.append(sec)

    if stats is not None:
        stats.sections_after_merge = len(merged)

    return merged


# ---------------------------------------------------------------------------
# Step 3：按官方 Tokenizer 做二级递归切分 + 超大表格按行切分复写表头
# ---------------------------------------------------------------------------


def _split_giant_table(
    block: AtomicBlock,
    body_budget: int,
    token_counter: TokenCounter,
    stats: ChunkingStats | None = None,
) -> list[AtomicBlock]:
    """
    超大 Markdown 表格专用切分器：
    - 识别表头行与分隔行（支持单行表头与多行表头）；
    - 按完整数据行切分，并在每个子块顶部重新拼接完整的表头行和分隔行，确保每个子块都是独立可读的合法表格；
    - 极端兜底（如 3M_2020_10K 中单行表格就高达上千字符）：对超长单行按列内容递归拆分并保留表头与首列标签，
      保证所有子块严格 <= `body_budget`。
    """
    lines = [ln for ln in block.text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return [block]

    sep_idx = next((idx for idx, ln in enumerate(lines[:4]) if TABLE_SEP_ROW_RE.match(ln)), None)
    if sep_idx is None or sep_idx == 0:
        header_lines = lines[:1]
        data_rows = lines[1:]
    else:
        header_lines = lines[:sep_idx + 1]
        data_rows = lines[sep_idx + 1:]

    if not data_rows:
        return [block]

    if stats is not None:
        stats.giant_tables_split += 1

    header_text = "\n".join(header_lines)
    header_tokens = token_counter.count(header_text + "\n", add_special_tokens=False)
    # 极端情况：表头本身就已经接近或超过 body_budget，退化为普通文本递归切分避免死循环
    if header_tokens >= max(1, body_budget - 32):
        return [
            AtomicBlock(
                kind="table",
                text=piece,
                page_start=block.page_start,
                page_end=block.page_end,
                allow_overlap=False,
            )
            for piece in _recursive_split_text(block.text, body_budget, token_counter)
        ]

    row_budget = body_budget - header_tokens

    def split_oversized_single_row(row: str) -> list[str]:
        """当表格的某一行自身超过 `row_budget` 时，将该行拆分为多个仍带首列标识的合法子行。"""
        inner = row.strip()
        if inner.startswith("|"):
            inner = inner[1:]
        if inner.endswith("|"):
            inner = inner[:-1]
        cells = [c.strip() for c in inner.split("|")]
        if len(cells) <= 1:
            return _recursive_split_text(row, row_budget, token_counter)

        # 将长行的各个“列名: 单元格内容”展开，按 row_budget 递归切分并保留首列主题标签
        header_cells = [c.strip() for c in header_lines[0].strip().strip("|").split("|")]
        row_label = cells[0]
        labeled_segments: list[str] = []
        for col_idx, cell_val in enumerate(cells):
            if not cell_val:
                continue
            col_name = header_cells[col_idx] if col_idx < len(header_cells) and header_cells[col_idx] else f"Col{col_idx + 1}"
            labeled_segments.append(f"{col_name}: {cell_val}")

        flattened = " | ".join(labeled_segments) if labeled_segments else row
        sub_budget = max(32, row_budget - token_counter.count(f"| {row_label} | ", add_special_tokens=False) - 8)
        sub_pieces = _recursive_split_text(flattened, sub_budget, token_counter)
        # 保持表格行格式，同时防止单行再次超标
        return [f"| {piece} |" for piece in sub_pieces]

    expanded_rows: list[str] = []
    for row in data_rows:
        if token_counter.count(row, add_special_tokens=False) <= row_budget:
            expanded_rows.append(row)
        else:
            expanded_rows.extend(split_oversized_single_row(row))

    sub_tables: list[AtomicBlock] = []
    current_rows: list[str] = []

    for row in expanded_rows:
        candidate = "\n".join([*header_lines, *current_rows, row])
        if token_counter.count(candidate, add_special_tokens=False) <= body_budget:
            current_rows.append(row)
            continue

        if current_rows:
            sub_tables.append(
                AtomicBlock(
                    kind="table",
                    text="\n".join([*header_lines, *current_rows]),
                    page_start=block.page_start,
                    page_end=block.page_end,
                    allow_overlap=False,
                )
            )
        current_rows = [row]

    if current_rows:
        sub_tables.append(
            AtomicBlock(
                kind="table",
                text="\n".join([*header_lines, *current_rows]),
                page_start=block.page_start,
                page_end=block.page_end,
                allow_overlap=False,
            )
        )

    return sub_tables or [block]


def _split_giant_code(
    block: AtomicBlock,
    body_budget: int,
    token_counter: TokenCounter,
) -> list[AtomicBlock]:
    """超大代码块按完整行切分，并为每个子块补齐原始开/闭围栏。"""
    lines = block.text.splitlines()
    if len(lines) < 2:
        return [block]
    open_line = lines[0]
    fence_match = FENCE_OPEN_RE.match(open_line)
    fence_char = fence_match.group(1)[0] if fence_match else "`"
    fence_len = len(fence_match.group(1)) if fence_match else 3
    has_close = match_fence_close(lines[-1], fence_char, fence_len)
    close_line = lines[-1] if has_close else (fence_char * fence_len)
    body_lines = lines[1:-1] if has_close else lines[1:]

    wrapper_tokens = token_counter.count(f"{open_line}\n\n{close_line}", add_special_tokens=False)
    inner_budget = body_budget - wrapper_tokens
    if inner_budget <= 16:
        return [
            AtomicBlock(kind="code", text=p, page_start=block.page_start, page_end=block.page_end, allow_overlap=False)
            for p in _recursive_split_text(block.text, body_budget, token_counter)
        ]

    pieces: list[AtomicBlock] = []
    current: list[str] = []
    for line in body_lines:
        sub_lines = [line] if token_counter.count(line, add_special_tokens=False) <= inner_budget else _recursive_split_text(line, inner_budget, token_counter)
        for sub in sub_lines:
            candidate = "\n".join([open_line, *current, sub, close_line])
            if token_counter.count(candidate, add_special_tokens=False) <= body_budget:
                current.append(sub)
            else:
                if current:
                    pieces.append(
                        AtomicBlock(
                            kind="code",
                            text="\n".join([open_line, *current, close_line]),
                            page_start=block.page_start,
                            page_end=block.page_end,
                            allow_overlap=False,
                        )
                    )
                current = [sub]
    if current:
        pieces.append(
            AtomicBlock(
                kind="code",
                text="\n".join([open_line, *current, close_line]),
                page_start=block.page_start,
                page_end=block.page_end,
                allow_overlap=False,
            )
        )
    return pieces or [block]


def _split_giant_image(
    block: AtomicBlock,
    body_budget: int,
    token_counter: TokenCounter,
) -> list[AtomicBlock]:
    """超大“图片链接 + VLM 长描述”原子块：保留顶部图片链接，仅对 VLM 描述部分做递归切分。"""
    lines = block.text.splitlines()
    if len(lines) <= 1:
        return [block]
    img_header = lines[0]
    vlm_body = "\n".join(lines[1:]).strip()
    if not vlm_body:
        return [block]

    header_tokens = token_counter.count(img_header + "\n", add_special_tokens=False)
    desc_budget = body_budget - header_tokens
    if desc_budget <= 32:
        return [
            AtomicBlock(kind="image", text=p, page_start=block.page_start, page_end=block.page_end, allow_overlap=False)
            for p in _recursive_split_text(block.text, body_budget, token_counter)
        ]

    desc_pieces = _recursive_split_text(vlm_body, desc_budget, token_counter)
    return [
        AtomicBlock(
            kind="image",
            text=f"{img_header}\n{piece}",
            page_start=block.page_start,
            page_end=block.page_end,
            allow_overlap=False,
        )
        for piece in desc_pieces
    ]


def _split_by_safe_sentences(text: str) -> list[str]:
    """使用中英文安全句界规则切分句子（保护小数金额 `$1.763`、缩写 `Inc.`、`U.S.` 和列表号 `1.`）。"""
    cuts = _iter_sentence_cuts(text, len(text))
    if not cuts:
        return [text]
    sentences: list[str] = []
    start = 0
    for cut in cuts:
        part = text[start:cut].strip()
        if part:
            sentences.append(part)
        start = cut
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [text]


def _split_by_soft_punct(text: str) -> list[str]:
    """次级回退：按中英文软标点（逗号、分号、冒号、顿号）切分，避免切碎数字或时间。"""
    cuts = _iter_soft_cuts(text, len(text))
    if not cuts:
        return [text]
    parts: list[str] = []
    start = 0
    for cut in cuts:
        part = text[start:cut].strip()
        if part:
            parts.append(part)
        start = cut
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts or [text]


def _pack_segments_by_tokens(
    segments: list[str],
    sep: str,
    max_tokens: int,
    token_counter: TokenCounter,
) -> list[str]:
    """贪心将同一层级的短片段打包，尽量填满 `max_tokens` 且不超限。"""
    packed: list[str] = []
    current: list[str] = []
    for seg in segments:
        if not seg.strip():
            continue
        candidate = sep.join([*current, seg]) if current else seg
        if token_counter.count(candidate, add_special_tokens=False) <= max_tokens:
            current.append(seg)
        else:
            if current:
                packed.append(sep.join(current))
            current = [seg]
    if current:
        packed.append(sep.join(current))
    return packed


def _recursive_split_text(
    text: str,
    max_tokens: int,
    token_counter: TokenCounter,
    level: int = 0,
) -> list[str]:
    """
    Step 3 核心递归切分器（按官方 Tokenizer 统计 Token 数）。
    切分优先级严格从粗到细，最大程度保留完整语义：
      0: 段落（空行 `\\n\\n`）
      1: 换行（`\\n`）
      2: 安全句界（中文 `。！？` 与英文 `.!?`，带缩写/小数保护）
      3: 软标点（`，；：、,;:`）
      4: 空白词界（空格）
      5: 官方 Tokenizer Token 窗口硬切兜底
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if token_counter.count(cleaned, add_special_tokens=False) <= max_tokens:
        return [cleaned]

    if level == 0:
        parts = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
        sep = "\n\n"
    elif level == 1:
        parts = [p.strip() for p in cleaned.split("\n") if p.strip()]
        sep = "\n"
    elif level == 2:
        parts = _split_by_safe_sentences(cleaned)
        sep = " "
    elif level == 3:
        parts = _split_by_soft_punct(cleaned)
        sep = " "
    elif level == 4:
        parts = [p for p in cleaned.split(" ") if p]
        sep = " "
    else:
        return token_counter.slice_by_tokens(cleaned, max_tokens)

    # 若当前层级无法将文本一分为二，直接下降到更细粒度层级
    if len(parts) <= 1:
        return _recursive_split_text(cleaned, max_tokens, token_counter, level=level + 1)

    # 先把超限子段递归拆小，再把拆出的小段重新紧凑打包
    normalized_parts: list[str] = []
    for part in parts:
        if token_counter.count(part, add_special_tokens=False) <= max_tokens:
            normalized_parts.append(part)
        else:
            normalized_parts.extend(_recursive_split_text(part, max_tokens, token_counter, level=level + 1))

    return _pack_segments_by_tokens(normalized_parts, sep, max_tokens, token_counter)


def _extract_token_overlap(
    prev_text: str,
    overlap_tokens: int,
    token_counter: TokenCounter,
) -> str:
    """
    从上一个正文子块末尾提取不超过 `overlap_tokens` 的精确原文作为下一块重叠上下文。
    优先对齐到换行/完整句子/词边界，避免把英文单词或财务数字拦腰截断。
    """
    if overlap_tokens <= 0 or not prev_text.strip():
        return ""
    trimmed = prev_text.strip()
    if token_counter.count(trimmed, add_special_tokens=False) <= overlap_tokens:
        return trimmed

    # 优先尝试从末尾按句反向累加，获得语义最完整的重叠后缀
    sentences = _split_by_safe_sentences(trimmed)
    if len(sentences) > 1:
        selected: list[str] = []
        for sent in reversed(sentences):
            candidate = " ".join([sent, *selected]) if selected else sent
            if token_counter.count(candidate, add_special_tokens=False) <= overlap_tokens:
                selected.insert(0, sent)
            else:
                break
        if selected:
            return " ".join(selected)

    # 若最后一句本身就超过 overlap_tokens，则按 Token 尾部精确截取并对齐到词边界
    ids = token_counter.encode(trimmed, add_special_tokens=False)
    tail_ids = ids[-overlap_tokens:]
    try:
        tail = token_counter.tokenizer.decode(tail_ids, skip_special_tokens=True).strip()
    except TypeError:
        tail = token_counter.tokenizer.decode(tail_ids).strip()

    # 若存在空白词界且截掉半个残词后仍保留至少一半长度，则对齐词界
    ws = re.search(r"\s+", tail)
    if ws and len(tail) - ws.end() >= max(10, len(tail) // 2):
        tail = tail[ws.end():].strip()
    return tail


def _resolve_chunk_type(kinds: list[BlockKind]) -> str:
    unique = set(kinds)
    if "table" in unique:
        return "table" if unique == {"table"} else "mixed"
    if len(unique) == 1:
        return next(iter(unique))
    return "mixed"


def split_section_into_chunks(
    section: SectionNode,
    doc_meta: DocumentMetadataRecord,
    source_path: str,
    token_counter: TokenCounter,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    stats: ChunkingStats | None = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    """
    对单个章节执行 Step 3（Tokenizer 二级递归切分）与 Step 4（前缀注入与元数据准备）。

    返回 `(full_text, pure_body_text, partial_metadata)` 列表：
    - 无论该章节拆出多少个 chunk，每一个子块都严格带有完整的 `heading_path` 和 `[Doc | Company | Period | Type | Section]` 前缀；
    - 保留 `pure_body_text` 供 Step 5 在“拼接前缀前”准确统计正文长度并剔除 `< 20 Tokens` 无效块。
    """
    heading_path = section.merged_heading_path
    title = section.merged_title or doc_meta.doc_name

    # Step 4 前缀预先生成，用于精准扣除前缀 Token 预算，确保 `prefix + "\n" + body <= chunk_size`
    max_prefix_tokens = max(48, chunk_size // 3)
    prefix = build_chunk_prefix(
        doc_meta,
        heading_path,
        token_counter=token_counter,
        max_prefix_tokens=max_prefix_tokens,
    )
    prefix_tokens = token_counter.count(prefix + "\n", add_special_tokens=True)
    body_budget = max(64, chunk_size - prefix_tokens)
    effective_overlap = max(0, min(chunk_overlap, body_budget // 2))

    # 1. 先展开所有自身超过 `body_budget` 的原子块或长文本段落
    expanded_units: list[AtomicBlock] = []
    for blk in section.blocks:
        if not blk.text.strip():
            continue
        blk_tokens = token_counter.count(blk.text, add_special_tokens=False)
        if blk_tokens <= body_budget:
            expanded_units.append(blk)
            continue

        if blk.kind == "table":
            expanded_units.extend(_split_giant_table(blk, body_budget, token_counter, stats=stats))
        elif blk.kind == "code":
            expanded_units.extend(_split_giant_code(blk, body_budget, token_counter))
        elif blk.kind == "image":
            expanded_units.extend(_split_giant_image(blk, body_budget, token_counter))
        elif blk.kind == "formula":
            # 超大公式块按行或 Token 安全切分，避免截断失败
            for piece in _recursive_split_text(blk.text, body_budget, token_counter):
                expanded_units.append(
                    AtomicBlock(
                        kind="formula",
                        text=piece,
                        page_start=blk.page_start,
                        page_end=blk.page_end,
                        allow_overlap=False,
                    )
                )
        else:
            # 超长正文段落按 段落 -> 换行 -> 句界 -> 软标点 -> 词界 递归切分
            # 为正文续块预留 overlap 空间，避免每段卡满 body_budget 导致无法保留重叠
            unit_budget = max(32, body_budget - effective_overlap) if effective_overlap > 0 else body_budget
            for piece in _recursive_split_text(blk.text, unit_budget, token_counter):
                expanded_units.append(
                    AtomicBlock(
                        kind="text",
                        text=piece,
                        page_start=blk.page_start,
                        page_end=blk.page_end,
                        allow_overlap=True,
                    )
                )

    if not expanded_units:
        return []

    # 2. 将展开后的单元重新打包为 `<= body_budget` 的最终子块，并在正文子块间保留 Token 级 overlap
    packed_chunks: list[tuple[list[AtomicBlock], str]] = []
    current_units: list[AtomicBlock] = []
    current_overlap_prefix = ""

    def current_text(units: list[AtomicBlock], ov: str) -> str:
        parts = [ov] if ov else []
        parts.extend(u.text for u in units)
        return "\n\n".join(parts)

    for unit in expanded_units:
        trial = current_text([*current_units, unit], current_overlap_prefix)
        if token_counter.count(trial, add_special_tokens=False) <= body_budget:
            current_units.append(unit)
            continue

        if current_units:
            flushed_text = current_text(current_units, current_overlap_prefix)
            packed_chunks.append((list(current_units), flushed_text))

            # 仅在相邻两端都是允许重叠的普通正文块时提取 overlap：
            # 绝不从表格、代码块、公式块、图片块内部截取半截文本污染下一块
            next_overlap = ""
            if (
                effective_overlap > 0
                and current_units[-1].kind == "text"
                and current_units[-1].allow_overlap
                and unit.kind == "text"
                and unit.allow_overlap
            ):
                unit_tokens = token_counter.count(unit.text, add_special_tokens=False)
                ov_budget = min(effective_overlap, body_budget - unit_tokens - 4)
                if ov_budget >= min(16, effective_overlap):
                    next_overlap = _extract_token_overlap(flushed_text, ov_budget, token_counter)
                    # 双重确认拼上 overlap 后仍严格 <= body_budget
                    if next_overlap and token_counter.count(f"{next_overlap}\n\n{unit.text}", add_special_tokens=False) > body_budget:
                        next_overlap = ""

            current_overlap_prefix = next_overlap
            current_units = [unit]
        else:
            # 单单元兜底（理论上展开阶段已保证 <= body_budget）
            packed_chunks.append(([unit], unit.text))
            current_overlap_prefix = ""
            current_units = []

    if current_units:
        packed_chunks.append((list(current_units), current_text(current_units, current_overlap_prefix)))

    # 3. 为该章节切出的每一个子块组装前缀与元数据
    relative_path = extract_source_relative_path(source_path)
    source_type = extract_source_type(source_path)
    folder_meta = extract_folder_metadata(source_path)

    results: list[tuple[str, str, dict[str, Any]]] = []
    for primary_units, body_text in packed_chunks:
        p_start: int | None = None
        p_end: int | None = None
        for u in primary_units:
            p_start, p_end = _merge_page_bounds(p_start, p_end, u.page_start, u.page_end)
        if p_start is None and p_end is None:
            p_start, p_end = section.page_start, section.page_end

        full_text = f"{prefix}\n{body_text}"
        meta: dict[str, Any] = {
            "doc_id": doc_meta.doc_name,
            "doc_name": doc_meta.doc_name,
            "company": doc_meta.company,
            "gics_sector": doc_meta.gics_sector,
            "doc_type": doc_meta.doc_type,
            "doc_period": doc_meta.doc_period,
            "title": title,
            "heading_path": heading_path,
            "page": format_page_range(p_start, p_end),
            "page_start": int(p_start or 0),
            "page_end": int(p_end or 0),
            "chunk_type": _resolve_chunk_type([u.kind for u in primary_units]),
            "source_path": source_path,
            "source_relative_path": relative_path,
            "source_type": source_type,
            **folder_meta,
        }
        results.append((full_text, body_text, meta))

    return results


# ---------------------------------------------------------------------------
# 端到端单文档入口（串联 Step 1 -> Step 5 过滤与上限校验）
# ---------------------------------------------------------------------------


def chunk_markdown_document(
    raw_markdown: str,
    source_path: str,
    doc_meta: DocumentMetadataRecord,
    token_counter: TokenCounter,
    *,
    chunk_size: int = 800,
    min_chunk_size: int = 120,
    chunk_overlap: int = 100,
    min_chunk_tokens: int = 20,
    max_seq_length: int = 1024,
) -> tuple[list[Chunk], ChunkingStats]:
    """
    将单份 FinanceBench Markdown 文档完整走通 Step 1 ~ Step 5（切分、元数据挂载、过滤与 Token 上限校验），
    返回可直接送入 Dense/Sparse Embedding 与 Qdrant 入库的 `Chunk` 列表及统计信息。
    """
    stats = ChunkingStats()

    # Step 1：二次清洗与原子块识别（含页码提取）
    atomic_blocks = clean_and_parse_atomic_blocks(raw_markdown)
    if not atomic_blocks:
        return [], stats

    # Step 2a & 2b：按 Markdown 标题做一级切分 + 正则/结构剔除目录（TOC）
    sections = split_blocks_into_sections(atomic_blocks, stats=stats)
    if not sections:
        return [], stats

    # Step 2c：按层级动态合并短节（合并后严格 <= chunk_size，绝不跨高级别标题）
    merged_sections = _merge_sections_dynamically(
        sections,
        token_counter=token_counter,
        doc_meta=doc_meta,
        chunk_size=chunk_size,
        min_chunk_size=min_chunk_size,
        stats=stats,
    )

    # Step 3 & Step 4：二级 Tokenizer 递归切分（超大表复写表头）+ 前缀拼接 + 挂载元数据
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for sec in merged_sections:
        candidates.extend(
            split_section_into_chunks(
                sec,
                doc_meta=doc_meta,
                source_path=source_path,
                token_counter=token_counter,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                stats=stats,
            )
        )

    # Step 5a：剔除无效块（按“纯正文”统计 Token 数 < min_chunk_tokens，防止前缀把空壳撑过阈值）
    final_chunks: list[Chunk] = []
    for full_text, pure_body, meta in candidates:
        # 剔除仅由标题行或符号构成的空壳块：仅统计去除纯 `# 标题` 行后的实质正文
        substantive_lines = [ln for ln in pure_body.splitlines() if ln.strip() and not MD_HEADING_RE.match(ln)]
        substantive_body = "\n".join(substantive_lines).strip()
        if not substantive_body or not MEANINGFUL_CONTENT_RE.search(substantive_body):
            stats.filtered_short_chunks += 1
            continue

        body_tokens = token_counter.count(substantive_body, add_special_tokens=False)
        if body_tokens < min_chunk_tokens:
            stats.filtered_short_chunks += 1
            continue

        # Step 5b：再次校验最终待向量化文本（含前缀 + special tokens）严格不超过 max_seq_length 上限
        effective_text = full_text
        total_tokens = token_counter.count(effective_text, add_special_tokens=True)
        if total_tokens > max_seq_length:
            effective_text = token_counter.truncate(
                effective_text,
                max_seq_length,
                add_special_tokens=True,
            )
            total_tokens = token_counter.count(effective_text, add_special_tokens=True)
            stats.truncated_chunks += 1

        chunk_index = len(final_chunks)
        chunk_id = f"{doc_meta.doc_name}_chunk_{chunk_index:04d}"
        meta["chunk_index"] = chunk_index
        meta["chunk_id"] = chunk_id
        meta["token_count"] = total_tokens
        meta["body_token_count"] = body_tokens
        final_chunks.append(Chunk(text=effective_text, metadata=meta))

    stats.output_chunks = len(final_chunks)
    return final_chunks, stats
