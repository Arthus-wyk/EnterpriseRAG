"""
文档加载模块（入库流程第 0 步：Load）。

职责：
1. 递归扫描 `pdf_markdown_dir` 目录（及其子目录）中支持的文档文件；
2. 按路径字典序稳定流式产出文件，避免一次性把全部长财报读入内存，同时保证每次建库顺序可复现；
3. 统一以 UTF-8 安全读取 Markdown / 文本内容（若目录中仍混有 PDF，则自动交由 pdf_cleaner 清洗转换）。
"""

from pathlib import Path
from typing import Iterable, Iterator

from ..models import Document

# 默认支持的文档后缀；主入库流程主要读取经 PDF 清洗后的 .md 文件
SUPPORTED_DOCUMENT_SUFFIXES = {".txt", ".md", ".pdf"}
MARKDOWN_SUFFIXES = {".md"}


def resolve_scan_dirs(
    directory: Path,
    source_types: Iterable[str] | None = None,
) -> list[Path]:
    """校验文档根目录是否存在，并在指定 source_types 时定位到对应子目录。"""
    if not directory.exists():
        raise RuntimeError(f"Document directory not found: {directory}")

    if not directory.is_dir():
        raise RuntimeError(f"Document path is not a directory: {directory}")

    if source_types:
        available = {path.name: path for path in directory.iterdir() if path.is_dir()}
        wanted = sorted(set(source_types))
        missing = [name for name in wanted if name not in available]
        if missing:
            available_list = ", ".join(sorted(available)) or "(none)"
            raise ValueError(
                f"Unknown source type(s): {', '.join(missing)}. "
                f"Available in {directory}: {available_list}"
            )
        return [available[name] for name in wanted]

    return [directory]


def iter_document_file_paths(
    directory: Path,
    suffixes: set[str] = SUPPORTED_DOCUMENT_SUFFIXES,
    source_types: Iterable[str] | None = None,
) -> Iterator[Path]:
    """
    流式遍历目标目录下所有受支持的文件路径。
    使用 sorted() 保证遍历顺序确定，便于断点续传日志排查与测试复现。
    """
    for scan_dir in resolve_scan_dirs(directory, source_types=source_types):
        for path in sorted(scan_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in suffixes:
                yield path


def iter_document_paths(
    directory: Path,
    suffixes: set[str] = SUPPORTED_DOCUMENT_SUFFIXES,
) -> list[Path]:
    """一次性返回排序后的所有受支持文档路径列表。"""
    return list(iter_document_file_paths(directory, suffixes=suffixes))


def read_document_text(path: Path) -> str:
    """
    读取单个文档文本内容：
    - Markdown / 纯文本：使用 utf-8 + errors='replace' 读取，防止个别非法字节中断整批入库；
    - 兜底支持 .pdf：调用 pdf_cleaner 转换为 Markdown 文本。
    """
    if path.suffix.lower() == ".pdf":
        from .pdf_cleaner import extract_pdf_markdown

        return extract_pdf_markdown(path).strip()
    return path.read_text(encoding="utf-8", errors="replace").strip()


def load_documents(
    directory: Path,
    suffixes: set[str] = SUPPORTED_DOCUMENT_SUFFIXES,
    progress_every: int = 0,
    source_types: Iterable[str] | None = None,
) -> list[Document]:
    """批量加载目录下全部受支持文档为 Document 列表（小批量/测试场景使用）。"""
    documents: list[Document] = []
    scanned_count = 0

    for path in iter_document_file_paths(
        directory,
        suffixes=suffixes,
        source_types=source_types,
    ):
        scanned_count += 1
        text = read_document_text(path)
        if text:
            documents.append(Document(source=str(path), text=text))
        if progress_every and scanned_count % progress_every == 0:
            print(
                f"[load] scanned {scanned_count} files, loaded {len(documents)} documents",
                flush=True,
            )

    if progress_every:
        print(
            f"[load] finished scanning {scanned_count} files, loaded {len(documents)} documents",
            flush=True,
        )

    return documents
