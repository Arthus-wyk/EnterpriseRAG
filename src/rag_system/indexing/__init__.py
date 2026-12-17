"""向量库存储与入库索引模块（入库主链路默认 Qdrant）。"""

from ..config import CONFIG, normalize_model_provider
from .milvus_store import IndexCheckpoint, MilvusStore
from .qdrant_store import QdrantCheckpoint, QdrantStore

VECTOR_STORE_BACKENDS = ("qdrant", "milvus")


def create_vector_store(
    backend: str | None = None,
    collection_name: str | None = None,
) -> QdrantStore | MilvusStore:
    selected = normalize_model_provider(backend or CONFIG.vector_store)
    if selected == "qdrant":
        return QdrantStore(collection_name=collection_name)
    if selected == "milvus":
        return MilvusStore(collection_name=collection_name)
    raise ValueError(
        f"Unsupported vector store backend: {selected!r}. "
        f"Expected one of: {', '.join(VECTOR_STORE_BACKENDS)}."
    )


__all__ = [
    "VECTOR_STORE_BACKENDS",
    "IndexCheckpoint",
    "MilvusStore",
    "QdrantCheckpoint",
    "QdrantStore",
    "create_vector_store",
]
