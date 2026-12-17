import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag_system.indexing.hnsw_index import load_or_build_hnsw
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import Retriever


class HnswIndexTest(unittest.TestCase):
    def test_build_reload_and_rebuild_when_source_changes(self):
        vectors = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "vectors.pkl"
            source.write_bytes(b"first")
            index = load_or_build_hnsw(vectors, source)
            labels, _ = index.knn_query([1.0, 0.0], k=2)
            self.assertEqual([0, 1], labels[0].tolist())
            with patch("builtins.print", side_effect=AssertionError("should load cache")):
                loaded = load_or_build_hnsw(vectors, source)
            self.assertEqual(0, int(loaded.knn_query([1.0, 0.0], k=1)[0][0][0]))
            source.write_bytes(b"changed content")
            rebuilt = load_or_build_hnsw([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]], source)
            self.assertEqual(1, int(rebuilt.knn_query([1.0, 0.0], k=1)[0][0][0]))

    def test_retriever_converts_cosine_distance_and_caps_k(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "vectors.pkl"
            source.write_bytes(b"data")
            retriever = Retriever.__new__(Retriever)
            retriever.chunks = [Chunk(text="x", metadata={"chunk_id": "x", "chunk_index": 0})]
            retriever.vector_index = load_or_build_hnsw([[1.0, 0.0]], source)
            retriever.embedder = type("Embedder", (), {"embed_query": lambda self, q: [1.0, 0.0]})()
            self.assertAlmostEqual(1.0, retriever.vector_search("query", 10)[0][1])


if __name__ == "__main__":
    unittest.main()
