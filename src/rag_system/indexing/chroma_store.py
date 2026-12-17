from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT

DEFAULT_CHROMA_PATH = PROJECT_ROOT / "vector_db"
DEFAULT_CHROMA_COLLECTION = "enterprise_rag"
DEFAULT_CHROMA_BATCH_SIZE = 64


def save_chroma_index(
    ids: list[str],
    documents: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]],
    path: Path | None = None,
    collection_name: str | None = None,
    batch_size: int = DEFAULT_CHROMA_BATCH_SIZE,
) -> None:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "Chroma is not installed. Run `pip install chromadb`."
        ) from exc

    client = chromadb.PersistentClient(path=str(path or DEFAULT_CHROMA_PATH))
    collection = client.get_or_create_collection(collection_name or DEFAULT_CHROMA_COLLECTION)

    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
