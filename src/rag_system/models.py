import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CONFIG


@dataclass(frozen=True)
class Document:
    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    text: str
    metadata: dict[str, Any]

    @property
    def source(self) -> str:
        return str(self.metadata.get("source_path", ""))

    @property
    def index(self) -> int:
        return int(self.metadata.get("chunk_index", 0))

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", ""))


def extract_source_relative_path(source: str) -> str:
    path = Path(source)
    for base_dir in (CONFIG.pdf_markdown_dir, CONFIG.raw_data_dir):
        try:
            return path.relative_to(base_dir).as_posix()
        except ValueError:
            continue

    parts = path.parts
    for marker in ("markdown_docs", "all_documents"):
        if marker in parts:
            index = parts.index(marker)
            return Path(*parts[index + 1:]).as_posix()

    return path.name


def extract_source_type(source: str) -> str:
    relative_path = extract_source_relative_path(source)
    parts = Path(relative_path).parts
    return parts[0] if parts else "unknown"


def extract_folder_metadata(source: str) -> dict[str, Any]:
    relative_path = extract_source_relative_path(source)
    parts = Path(relative_path).parts
    folder_parts = parts[:-1]
    metadata: dict[str, Any] = {
        "folder_path": Path(*folder_parts).as_posix() if folder_parts else "",
        "folder_depth": len(folder_parts),
    }

    for index, part in enumerate(folder_parts[:5], start=1):
        metadata[f"folder_l{index}"] = part

    return metadata


def make_doc_id(source: str) -> str:
    stem = Path(source).stem
    if "__pr" in stem:
        return stem.split("__pr", 1)[0]

    relative_path = extract_source_relative_path(source)
    return hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:16]


def make_chunk_metadata(source: str, title: str, chunk_index: int) -> dict[str, Any]:
    doc_id = make_doc_id(source)
    source_relative_path = extract_source_relative_path(source)
    chunk_id = f"{doc_id}_chunk_{chunk_index:04d}"

    metadata = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "source_path": source,
        "source_relative_path": source_relative_path,
        "source_type": extract_source_type(source),
        "title": title,
        "chunk_index": chunk_index,
    }
    metadata.update(extract_folder_metadata(source))
    return metadata
