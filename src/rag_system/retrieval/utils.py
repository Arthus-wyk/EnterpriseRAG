import os
import pickle
import re
from pathlib import Path

from ..config import PROJECT_ROOT
from ..models import Chunk

DEFAULT_INDEX_DIR = Path(os.getenv("INDEX_DIR", str(PROJECT_ROOT / "all_documents" / "github")))
INDEX_FILE = DEFAULT_INDEX_DIR / "github" / "ollama_embeddings_index.pkl"
BM25_INDEX_FILE = DEFAULT_INDEX_DIR / "github" / "bm25_index.pkl"


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "src.rag_system.splitter" and name == "Chunk":
            return Chunk
        return super().find_class(module, name)


def load_pickle_compat(file_obj):
    return _CompatUnpickler(file_obj).load()


def tokenize(text: str) -> list[str]:
    text = text.lower()

    raw_tokens = re.findall(
        r"[a-z0-9_./:-]+|[\u4e00-\u9fff]+",
        text
    )

    tokens = []

    for token in raw_tokens:
        tokens.append(token)

        parts = re.split(r"[./:_\-]+", token)
        tokens.extend(part for part in parts if part)

    return tokens


def split_filter_values(values: list[str] | None) -> set[str] | None:
    if not values:
        return None

    tokens: set[str] = set()
    for value in values:
        for token in value.split(","):
            token = token.strip()
            if token:
                tokens.add(token)

    return tokens or None
