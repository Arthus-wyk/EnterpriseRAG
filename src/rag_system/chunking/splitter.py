from ..ingestion.cleaner import extract_title_and_body, preprocess_text
from ..models import Chunk, extract_source_type, make_chunk_metadata
from .adapters import split_dialog_lines, split_gmail_lines, split_sectioned_lines
from .text_splitter import chunk_with_prefix


def split_documents(
    documents,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    effective_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    chunks: list[Chunk] = []

    for document in documents:
        preprocessed = preprocess_text(document.text)
        if not preprocessed:
            continue

        lines = preprocessed.split("\n")
        title, content_lines = extract_title_and_body(lines, document.source)
        source_type = extract_source_type(document.source)

        # 按来源结构族分流到对应轻量适配器，其余来源沿用统一底层切分
        if source_type == "gmail":
            chunk_texts = split_gmail_lines(content_lines, chunk_size, effective_overlap)
        elif source_type in {"slack", "fireflies"}:
            chunk_texts = split_dialog_lines(
                content_lines, source_type, chunk_size, effective_overlap
            )
        elif source_type in {"confluence", "google_drive"}:
            chunk_texts = split_sectioned_lines(content_lines, chunk_size, effective_overlap)
        else:
            chunk_texts = chunk_with_prefix(content_lines, chunk_size, effective_overlap)

        for chunk_index, chunk_text in enumerate(chunk_texts):
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata=make_chunk_metadata(
                        source=document.source,
                        title=title,
                        chunk_index=chunk_index,
                    ),
                )
            )

    return chunks
