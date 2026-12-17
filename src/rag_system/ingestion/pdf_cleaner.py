from __future__ import annotations

import io
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..config import CONFIG, RagConfig

if TYPE_CHECKING:
    import pymupdf

# 禁用 HuggingFace tokenizers 多线程并行，避免多进程/模型加载场景下的警告或死锁
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# 可选的页面级 OCR 回调函数类型：接收 pymupdf.Page，返回识别出的文本或 Markdown
OcrPageFn = Callable[["pymupdf.Page"], str]


@dataclass
class PdfCleanConfig:
    """PDF 转 Markdown 清洗配置。"""

    docs_dir: str | Path = CONFIG.raw_data_dir
    markdown_dir: str | Path = CONFIG.pdf_markdown_dir
    overwrite: bool = CONFIG.pdf_overwrite
    header_footer: bool = CONFIG.pdf_header_footer  # 是否保留页眉页脚（默认关闭以减少检索噪声）
    page_separators: bool = CONFIG.pdf_page_separators  # 是否保留分页标记，便于溯源与跨页拼接
    ignore_images: bool = CONFIG.pdf_ignore_images  # 是否忽略嵌入图片导出
    min_chars_for_digital_page: int = CONFIG.ocr_min_chars  # 单页有效字符数低于该阈值且图像占比高时视为扫描/图片页
    min_image_area_ratio: float = CONFIG.ocr_min_image_area_ratio  # 单页图像面积占比阈值
    merge_cross_page_paragraphs: bool = CONFIG.pdf_merge_cross_page_paragraphs  # 是否合并跨页被截断的段落/句子
    workers: int = CONFIG.pdf_workers  # 批量转换并发进程数（1 为串行）
    common_noise_patterns: list[str] = field(
        default_factory=lambda: [
            r"^\s*第?\s*\d+\s*页\s*(?:/\s*\d+\s*页?)?\s*\$",  # 独立页码行，如“第 1 页”或“1 / 20”
            r"^\s*-\s*\d+\s*-\s*\$",  # 横线页码，如“- 3 -”
            r"^\s*Page\s+\d+\s*(?:of\s+\d+)?\s*\$",  # 英文页码，如“Page 2 of 10”
        ]
    )


def sanitize_utf8_text(text: str) -> str:
    """清洗非法 UTF-8 代理字符与不可见控制字符。"""
    # 关键清洗步骤 1：处理 PDF 提取时可能产生的孤立 surrogate 字符，防止 UTF-8 编码报错
    safe_text = text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")
    # 移除零宽字符与非打印控制字符（保留 \n、\r、\t）
    safe_text = re.sub(r"[\u200b-\u200f\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", safe_text)
    # 统一换行符为 \n
    return safe_text.replace("\r\n", "\n").replace("\r", "\n")


def is_scanned_or_image_page(
    page: pymupdf.Page,
    min_chars: int = 40,
    min_image_area_ratio: float = 0.70,
) -> bool:
    """双指标判断单页是否为扫描件或图片型页面。"""
    # 关键清洗步骤 2：统计去除空白后的有效字符数，并计算图像块占整页面积的比例
    visible_text = "".join(page.get_text("text").split())
    char_count = len(visible_text)

    page_area = abs(page.rect.width * page.rect.height)
    if page_area <= 0:
        return False

    image_area = 0.0
    for img in page.get_image_info(xrefs=True):
        bbox = img.get("bbox")
        if bbox and len(bbox) == 4:
            width = max(0.0, bbox[2] - bbox[0])
            height = max(0.0, bbox[3] - bbox[1])
            image_area += width * height

    image_ratio = min(1.0, image_area / page_area)
    return char_count < min_chars and image_ratio >= min_image_area_ratio


def build_ocr_page_fn(rag_config: RagConfig = CONFIG) -> OcrPageFn | None:
    """根据全局 RagConfig 构建本地轻量 OCR 回调（延迟加载模型，避免纯文本 PDF 额外开销）。"""
    if not rag_config.ocr_enabled:
        return None

    engine_name = rag_config.ocr_engine
    if engine_name not in {"rapidocr", "paddleocr"}:
        raise ValueError(
            f"Unsupported OCR_ENGINE: {engine_name!r} (supported: 'rapidocr', 'paddleocr')"
        )

    engine = None

    def _ocr_page(page: pymupdf.Page) -> str:
        nonlocal engine
        img_bytes = page.get_pixmap(dpi=rag_config.ocr_dpi).tobytes("png")

        if engine_name == "rapidocr":
            if engine is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                except ImportError:
                    try:
                        from rapidocr import RapidOCR
                    except ImportError as exc:
                        raise ImportError(
                            "未安装 RapidOCR，请先执行: pip install rapidocr-onnxruntime"
                        ) from exc
                engine = RapidOCR()

            output = engine(img_bytes)
            if hasattr(output, "txts"):
                return "\n".join(t for t in (output.txts or []) if t)
            result = output[0] if isinstance(output, tuple) else output
            return "\n".join(item[1] for item in (result or []) if len(item) >= 2 and item[1])

        if engine is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ImportError("未安装 PaddleOCR，请先执行: pip install paddleocr") from exc
            engine = PaddleOCR(
                use_angle_cls=True,
                lang=rag_config.ocr_lang,
                use_gpu=rag_config.ocr_use_gpu,
                show_log=False,
            )

        import numpy as np
        from PIL import Image

        img_arr = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
        result = engine.ocr(img_arr, cls=True)
        lines: list[str] = []
        for page_res in result or []:
            for item in page_res or []:
                if len(item) >= 2 and item[1]:
                    lines.append(str(item[1][0]))
        return "\n".join(lines)

    return _ocr_page


@lru_cache(maxsize=4)
def _get_default_ocr_page_fn(rag_config: RagConfig = CONFIG) -> OcrPageFn | None:
    return build_ocr_page_fn(rag_config)


def _extract_scanned_page_markdown(
    page: pymupdf.Page,
    page_index: int,
    ocr_page_fn: OcrPageFn | None = None,
) -> str:
    if ocr_page_fn is not None:
        ocr_text = sanitize_utf8_text(ocr_page_fn(page)).strip()
        if ocr_text:
            return ocr_text
    return f"<!-- [PAGE {page_index + 1}: SCANNED_OR_IMAGE_PAGE_NO_OCR] -->"


def extract_page_markdown(
    doc: pymupdf.Document,
    page_index: int,
    config: PdfCleanConfig,
    ocr_page_fn: OcrPageFn | None = None,
) -> str:
    """提取单页内容为 Markdown；若为扫描/图片页且提供了 OCR 函数则走兜底识别。"""
    page = doc[page_index]

    # 关键清洗步骤 3：针对扫描/图片页触发可选 OCR 兜底，避免丢掉整页信息
    if is_scanned_or_image_page(
        page,
        min_chars=config.min_chars_for_digital_page,
        min_image_area_ratio=config.min_image_area_ratio,
    ):
        return _extract_scanned_page_markdown(page, page_index, ocr_page_fn=ocr_page_fn)

    # 关键清洗步骤 4：对单页转换为 Markdown，关闭页眉页脚、图片导出与内置 OCR
    single_page_md = doc.to_markdown(
        pages=[page_index],
        header=config.header_footer,
        footer=config.header_footer,
        page_separators=False,
        ignore_images=config.ignore_images,
        write_images=False,
        image_path=None,
        use_ocr=False,
    )
    return sanitize_utf8_text(single_page_md).strip()


def clean_page_lines(page_text: str, noise_patterns: list[str]) -> str:
    """清洗单页内的页码/常见噪声行、行尾多余空格与连续空行。"""
    compiled_patterns = [re.compile(pat) for pat in noise_patterns]
    cleaned_lines: list[str] = []

    for raw_line in page_text.split("\n"):
        # 关键清洗步骤 5：过滤独立页码行和常见版面噪声行
        stripped_line = raw_line.strip()
        if stripped_line and any(p.match(stripped_line) for p in compiled_patterns):
            continue

        # 清理行尾空白，并合并连续多个普通空格（保留 Markdown 表格/缩进可读性）
        line = raw_line.rstrip()
        if not line.lstrip().startswith("|"):
            line = re.sub(r"[ \t]{2,}", " ", line)
        cleaned_lines.append(line)

    # 关键清洗步骤 6：压缩连续多余空行（最多保留 2 个换行，即 1 个空行）
    merged = "\n".join(cleaned_lines)
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    return merged.strip()


def _looks_like_structural_block(text: str) -> bool:
    """判断文本块是否为标题、表格、代码块、列表或分页注释。"""
    first_line = text.lstrip().splitlines()[0] if text.strip() else ""
    if not first_line:
        return False
    if first_line.startswith(("#", "|", "```", "<!--", ">", "---", "***")):
        return True
    if re.match(r"^([-*+]|\d+\.)\s+", first_line):
        return True
    return False


def _ends_with_sentence_terminator(text: str) -> bool:
    """判断文本末尾是否已经有明确的句末标点。"""
    tail = text.rstrip()
    if not tail:
        return True
    return tail[-1] in "。！？!?.;；:：\"'”’）)]}"

def _split_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    # 只剥离最外层各一个 '|'，避免首列或尾列为空（如 '||A|B|'）时少算列数
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


def _is_sep_row(line: str) -> bool:
    cells = _split_cells(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def merge_cross_page_tables(prev_table: str, curr_table: str) -> tuple[str, bool]:
    """合并跨页相邻的 Markdown 表格，重复表头去重；成功返回 (合并后表格, True)。"""
    prev_lines = [ln.rstrip() for ln in prev_table.strip().splitlines() if ln.strip()]
    curr_lines = [ln.rstrip() for ln in curr_table.strip().splitlines() if ln.strip()]
    if len(prev_lines) < 2 or len(curr_lines) < 2:
        return prev_table, False

    prev_sep_idx = next((i for i, ln in enumerate(prev_lines[:3]) if _is_sep_row(ln)), None)
    if prev_sep_idx is None or prev_sep_idx == 0:
        return prev_table, False

    # 校验列数一致，防止误拼不同表格
    prev_cols = len(_split_cells(prev_lines[0]))
    curr_first_non_sep = next((ln for ln in curr_lines if not _is_sep_row(ln)), "")
    if not prev_cols or prev_cols != len(_split_cells(curr_first_non_sep)):
        return prev_table, False

    prev_headers = prev_lines[:prev_sep_idx]
    prev_sep = prev_lines[prev_sep_idx]
    prev_data = prev_lines[prev_sep_idx + 1 :]

    # 若当前表带表头分隔行，仅表头一致时去重拼接；表头不同视为新表，避免误拼和残留分隔行
    curr_sep_idx = next((i for i, ln in enumerate(curr_lines[:3]) if _is_sep_row(ln)), None)
    if curr_sep_idx is not None and curr_sep_idx > 0:
        same_header = [_split_cells(h) for h in prev_headers] == [
            _split_cells(h) for h in curr_lines[:curr_sep_idx]
        ]
        if not same_header:
            return prev_table, False
        curr_data = curr_lines[curr_sep_idx + 1 :]
    else:
        curr_data = [ln for ln in curr_lines if not _is_sep_row(ln)]

    merged = "\n".join(prev_headers + [prev_sep] + prev_data + curr_data)
    return merged, True

def _is_table_block(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(lines) and all(ln.startswith("|") for ln in lines)


def merge_pages_to_markdown(
    pages_markdown: list[tuple[int, str]],
    config: PdfCleanConfig,
) -> str:
    """将各页 Markdown 合并为完整文档，并处理跨页断句、跨页表格与分页标记。"""
    if not pages_markdown:
        return ""

    # 关键清洗步骤 7：处理跨页表格、跨页断句/半截段落，并在需要时保留分页标记与页码元数据
    output_parts: list[str] = []
    prev_page_num: int | None = None
    prev_block: str = ""
    prev_block_idx: int = -1

    for page_num, page_md in pages_markdown:
        if not page_md:
            continue

        blocks = [b.strip() for b in re.split(r"\n\s*\n", page_md) if b.strip()]
        if not blocks:
            continue

        first_block = blocks[0]
        remaining_blocks = blocks[1:]

        merged_table = ""
        table_merged = False
        if (
            prev_block
            and prev_block_idx >= 0
            and _is_table_block(prev_block)
            and _is_table_block(first_block)
        ):
            merged_table, table_merged = merge_cross_page_tables(prev_block, first_block)

        can_merge_with_prev = (
            not table_merged
            and config.merge_cross_page_paragraphs
            and prev_block
            and prev_block_idx >= 0
            and not _looks_like_structural_block(prev_block)
            and not _looks_like_structural_block(first_block)
            and not _ends_with_sentence_terminator(prev_block)
        )

        if table_merged:
            output_parts[prev_block_idx] = merged_table
            prev_block = merged_table
            if config.page_separators and prev_page_num is not None:
                output_parts.append(f"<!-- page: {prev_page_num}->{page_num} -->")
        elif can_merge_with_prev:
            # 将下一页开头的续写段落拼到上一页末尾段落后，并记录跨页页码区间
            connector = "" if re.search(r"[\u4e00-\u9fff]$", prev_block) else " "
            merged_prev = f"{prev_block}{connector}{first_block}"
            output_parts[prev_block_idx] = merged_prev
            prev_block = merged_prev
            if config.page_separators and prev_page_num is not None:
                output_parts.append(f"<!-- page: {prev_page_num}->{page_num} -->")
        else:
            if config.page_separators:
                output_parts.append(f"<!-- page: {page_num} -->")
            output_parts.append(first_block)
            prev_block_idx = len(output_parts) - 1
            prev_block = first_block

        for blk in remaining_blocks:
            output_parts.append(blk)
            prev_block_idx = len(output_parts) - 1
            prev_block = blk

        prev_page_num = page_num

    # 关键清洗步骤 8：最终全文空白与空行规范化
    final_md = "\n\n".join(output_parts)
    final_md = re.sub(r"\n{3,}", "\n\n", final_md).strip()
    return f"{final_md}\n" if final_md else ""


def extract_pdf_markdown(
    pdf_path: str | Path,
    config: PdfCleanConfig | None = None,
    ocr_page_fn: OcrPageFn | None = None,
) -> str:
    """将单个 PDF 清洗并转换为 Markdown 文本（供入库与批量导出复用）。"""
    import pymupdf

    cfg = config or PdfCleanConfig()
    effective_ocr_fn = ocr_page_fn if ocr_page_fn is not None else _get_default_ocr_page_fn(CONFIG)
    cleaned_pages: list[tuple[int, str]] = []
    # 使用上下文管理器确保 PDF 文件句柄及时关闭
    with pymupdf.open(Path(pdf_path)) as doc:
        total_pages = len(doc)
        scanned_indices: set[int] = set()
        digital_indices: list[int] = []
        for page_idx in range(total_pages):
            if is_scanned_or_image_page(
                doc[page_idx],
                min_chars=cfg.min_chars_for_digital_page,
                min_image_area_ratio=cfg.min_image_area_ratio,
            ):
                scanned_indices.add(page_idx)
            else:
                digital_indices.append(page_idx)

        # 关键清洗步骤 4：数字页一次性批量转 Markdown，关闭内置 OCR 避免逐页重复初始化
        digital_md_by_idx: dict[int, str] = {}
        if digital_indices:
            chunks = doc.to_markdown(
                pages=digital_indices,
                header=cfg.header_footer,
                footer=cfg.header_footer,
                page_separators=False,
                ignore_images=cfg.ignore_images,
                write_images=False,
                image_path=None,
                page_chunks=True,
                use_ocr=False,
            )
            for pos, chunk in enumerate(chunks):
                if isinstance(chunk, dict):
                    page_no = chunk.get("metadata", {}).get("page_number")
                    idx = (int(page_no) - 1) if page_no is not None else digital_indices[pos]
                    raw_text = chunk.get("text", "")
                else:
                    idx = digital_indices[pos]
                    raw_text = str(chunk)
                digital_md_by_idx[idx] = sanitize_utf8_text(raw_text).strip()

        for page_idx in range(total_pages):
            if page_idx in scanned_indices:
                raw_page_md = _extract_scanned_page_markdown(doc[page_idx], page_idx, ocr_page_fn=effective_ocr_fn)
            else:
                raw_page_md = digital_md_by_idx.get(page_idx, "")
            clean_page_md = clean_page_lines(raw_page_md, cfg.common_noise_patterns)
            if clean_page_md:
                cleaned_pages.append((page_idx + 1, clean_page_md))

    return merge_pages_to_markdown(cleaned_pages, cfg)


def convert_pdf_to_markdown(
    pdf_path: str | Path,
    output_dir: str | Path,
    config: PdfCleanConfig | None = None,
    ocr_page_fn: OcrPageFn | None = None,
) -> Path:
    """将单个 PDF 清洗并转换为 Markdown 文件。"""
    src_path = Path(pdf_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_markdown = extract_pdf_markdown(src_path, config=config, ocr_page_fn=ocr_page_fn)

    # 关键清洗步骤 9：先写临时文件再原子替换，避免中断留下半截 .md 导致断点重跑误跳过
    target_md_path = (out_dir / src_path.name).with_suffix(".md")
    tmp_md_path = target_md_path.with_name(f"{target_md_path.name}.tmp")
    tmp_md_path.write_bytes(final_markdown.encode("utf-8"))
    tmp_md_path.replace(target_md_path)
    return target_md_path


def _convert_pdf_worker(pdf_path: Path, target_dir: Path, cfg: PdfCleanConfig) -> Path:
    """多进程 worker 顶层入口（Windows spawn 要求可序列化）。"""
    return convert_pdf_to_markdown(pdf_path=pdf_path, output_dir=target_dir, config=cfg)


def batch_pdfs_to_markdowns(
    config: PdfCleanConfig | None = None,
    ocr_page_fn: OcrPageFn | None = None,
) -> list[Path]:
    """批量转换目录下（含子目录）所有 PDF 为清洗后的 Markdown（支持多进程并发、进度显示与断点续跑）。"""
    cfg = config or PdfCleanConfig()
    docs_dir = Path(cfg.docs_dir)
    md_dir = Path(cfg.markdown_dir)
    md_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(docs_dir.rglob("*.pdf"))
    pending: list[tuple[Path, Path]] = []
    skipped_count = 0
    for pdf_path in pdf_files:
        rel_parent = pdf_path.relative_to(docs_dir).parent
        target_dir = md_dir / rel_parent
        target_md_path = (target_dir / pdf_path.name).with_suffix(".md")
        if not cfg.overwrite and target_md_path.exists():
            skipped_count += 1
            continue
        pending.append((pdf_path, target_dir))

    # 自定义 ocr_page_fn 通常不可跨进程序列化，此时自动回退单进程
    effective_workers = 1 if ocr_page_fn is not None else max(1, min(cfg.workers, len(pending) or 1))
    print(
        f"[pdf] total={len(pdf_files)}, skipped={skipped_count}, pending={len(pending)}, workers={effective_workers}",
        flush=True,
    )
    if not pending:
        return []

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    converted_files: list[Path] = []
    failed_count = 0

    if effective_workers > 1:
        pbar = tqdm(total=len(pending), desc="PDF->MD", unit="file") if tqdm is not None else None
        try:
            with ProcessPoolExecutor(max_workers=effective_workers) as executor:
                future_to_pdf = {
                    executor.submit(_convert_pdf_worker, pdf_path, target_dir, cfg): pdf_path
                    for pdf_path, target_dir in pending
                }
                for done_idx, future in enumerate(as_completed(future_to_pdf), start=1):
                    pdf_path = future_to_pdf[future]
                    try:
                        saved_path = future.result()
                        converted_files.append(saved_path)
                    except Exception as exc:
                        # 单个损坏或加密 PDF 失败时不中断整批任务，记录错误后继续
                        failed_count += 1
                        msg = f"[warn] failed to convert {pdf_path.name}: {exc}"
                        tqdm.write(msg) if tqdm is not None else print(msg, flush=True)
                    if pbar is not None:
                        pbar.set_postfix_str(pdf_path.name)
                        pbar.update(1)
                    else:
                        print(f"[pdf] [{done_idx}/{len(pending)}] finished {pdf_path.name}", flush=True)
        finally:
            if pbar is not None:
                pbar.close()
    else:
        effective_ocr_fn = ocr_page_fn if ocr_page_fn is not None else _get_default_ocr_page_fn(CONFIG)
        iterator = tqdm(pending, desc="PDF->MD", unit="file") if tqdm is not None else pending
        for idx, (pdf_path, target_dir) in enumerate(iterator, start=1):
            if tqdm is not None:
                iterator.set_postfix_str(pdf_path.name)
            else:
                print(f"[pdf] [{idx}/{len(pending)}] converting {pdf_path.name}", flush=True)
            try:
                saved_path = convert_pdf_to_markdown(
                    pdf_path=pdf_path,
                    output_dir=target_dir,
                    config=cfg,
                    ocr_page_fn=effective_ocr_fn,
                )
                converted_files.append(saved_path)
            except Exception as exc:
                failed_count += 1
                msg = f"[warn] failed to convert {pdf_path.name}: {exc}"
                tqdm.write(msg) if tqdm is not None else print(msg, flush=True)

    converted_files.sort()
    print(
        f"[pdf] done: converted={len(converted_files)}, skipped={skipped_count}, failed={failed_count}",
        flush=True,
    )
    return converted_files


if __name__ == "__main__":
    clean_config = PdfCleanConfig(
        docs_dir=CONFIG.raw_data_dir,
        markdown_dir=CONFIG.pdf_markdown_dir,
        overwrite=CONFIG.pdf_overwrite,
        page_separators=CONFIG.pdf_page_separators,
        merge_cross_page_paragraphs=CONFIG.pdf_merge_cross_page_paragraphs,
        workers=CONFIG.pdf_workers,
    )
    results = batch_pdfs_to_markdowns(config=clean_config)
    print(f"[done] converted {len(results)} PDF files to '{clean_config.markdown_dir}'.")