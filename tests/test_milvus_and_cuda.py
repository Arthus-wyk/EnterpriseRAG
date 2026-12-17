import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.rag_system import models
from src.rag_system.config import CONFIG
from src.rag_system.embedding.client import LocalTorchEmbeddingClient, OllamaEmbeddingClient, create_embedding_client
from src.rag_system.indexing import indexer, milvus_store
from src.rag_system.indexing.milvus_store import (
    IndexCheckpoint,
    build_filter_expr,
    extract_dataset_doc_id,
    extract_doc_date,
    hit_to_chunk,
    truncate_utf8,
)
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import Retriever


class MilvusHelpersTest(unittest.TestCase):
    def test_extract_doc_date_handles_iso_compact_and_email_headers(self):
        self.assertEqual(
            20250612,
            extract_doc_date(
                {"source_relative_path": "fireflies/dsid_abc__2025-06-12-security-review.txt"}
            ),
        )
        self.assertEqual(
            20250514,
            extract_doc_date(
                {"source_relative_path": "gmail/dsid_abc__20250514-private-upgrade.txt"}
            ),
        )
        self.assertEqual(
            20250514,
            extract_doc_date(
                {"source_relative_path": "gmail/thread.txt"},
                text="From: a@b.com\nDate: Wed, May 14, 2025 10:00\nSubject: Hi",
            ),
        )
        self.assertEqual(0, extract_doc_date({"source_relative_path": "slack/no_date.txt"}))

    def test_extract_dataset_doc_id_and_utf8_truncation(self):
        self.assertEqual(
            "dsid_ae068ee4aa9640159427cd941bef0238",
            extract_dataset_doc_id(
                {"source_relative_path": "github/dsid_ae068ee4aa9640159427cd941bef0238__pr-1.txt"}
            ),
        )
        truncated = truncate_utf8("你好世界abcdef", 7)
        self.assertLessEqual(len(truncated.encode("utf-8")), 7)
        self.assertEqual("你好", truncated)

    def test_build_filter_expr_combines_scalar_clauses(self):
        expr = build_filter_expr(
            source_types=["jira", "confluence"],
            folder_prefix="confluence/eng-sre/",
            date_after=20250101,
            date_before=20260131,
            doc_ids=["dsid_123"],
        )
        self.assertIn('source_type in ["confluence", "jira"]', expr)
        self.assertIn('folder_path like "confluence/eng-sre%"', expr)
        self.assertIn("doc_date >= 20250101", expr)
        self.assertIn("doc_date <= 20260131", expr)
        self.assertIn('doc_id == "dsid_123"', expr)

    def test_hit_to_chunk_roundtrips_metadata(self):
        chunk, score = hit_to_chunk(
            {
                "distance": 0.88,
                "entity": {
                    "chunk_id": "c1",
                    "doc_id": "dsid_1",
                    "source_type": "jira",
                    "folder_path": "jira/ops",
                    "source_relative_path": "jira/ops/dsid_1__SUP-1.txt",
                    "title": "SUP-1",
                    "doc_date": 20260120,
                    "chunk_index": 2,
                    "text": "body text",
                },
            }
        )
        self.assertAlmostEqual(0.88, score)
        self.assertEqual("body text", chunk.text)
        self.assertEqual("dsid_1", chunk.metadata["doc_id"])
        self.assertEqual(20260120, chunk.metadata["doc_date"])
        self.assertEqual(2, chunk.index)

    def test_index_checkpoint_tracks_resumes_and_computes_sparse_idf(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "ckpt.sqlite3"
            ckpt = IndexCheckpoint(path=db_path, collection_name="col_a")
            try:
                self.assertFalse(ckpt.is_indexed("github/a.txt", 100, 50))
                ckpt.mark_batch([("github/a.txt", 100, 50, 3)])
                self.assertTrue(ckpt.is_indexed("github/a.txt", 100, 50))
                self.assertFalse(ckpt.is_indexed("github/a.txt", 101, 50))

                # Token 1 appears in all 3 docs (low IDF); token 2 appears in 1 doc (higher IDF).
                ckpt.record_sparse_docs([([1, 2], [1.0, 1.0]), ([1], [1.0]), ([1], [1.0])])
                ids, weights = ckpt.weight_sparse_query(([1, 2], [1.0, 1.0]))
                self.assertEqual([1, 2], ids)
                self.assertGreater(weights[1], weights[0])

                ckpt.clear_collection()
                self.assertFalse(ckpt.is_indexed("github/a.txt", 100, 50))
                # After clearing, weighting gracefully falls back to unweighted 1.0.
                self.assertEqual(([1, 2], [1.0, 1.0]), ckpt.weight_sparse_query(([1, 2], [1.0, 1.0])))
            finally:
                ckpt.close()


class MilvusPipelineUnitTest(unittest.TestCase):
    def test_create_embedding_client_routes_providers(self):
        client = create_embedding_client(provider="openai", model="m", base_url="http://x/v1", api_key="k")
        self.assertIsInstance(client, OllamaEmbeddingClient)

        with patch.object(LocalTorchEmbeddingClient, "__init__", return_value=None) as init_mock:
            local = create_embedding_client(provider="local_torch", model="BAAI/bge-small-en-v1.5")
            self.assertIsInstance(local, LocalTorchEmbeddingClient)
            init_mock.assert_called_once()

    def test_build_milvus_index_streams_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            docs_dir = Path(directory) / "markdown_docs"
            for name in ("a.txt", "b.txt"):
                p = docs_dir / "github" / f"dsid_{name[0]}__{name}"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f"Title {name}\nDetails about {name}.", encoding="utf-8")

            ckpt_path = Path(directory) / "ckpt.sqlite3"
            cfg = replace(
                CONFIG,
                pdf_markdown_dir=docs_dir,
                embedding_provider="local_torch",
            )
            upserted_ids: list[str] = []

            class FakeLocalEmbedder:
                embedding_dim = 4

                def embed_texts(self, texts, **_kwargs):
                    return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

            class FakeSparseEmbedder:
                def embed_texts(self, texts, **_kwargs):
                    return [([10, 20], [1.2, 0.8]) for _ in texts]

            class FakeMilvusStore:
                backend_name = "milvus"

                def __init__(self, backend=None, collection_name=None):
                    self.collection_name = collection_name or "test_col"
                    self.checkpoint_path = ckpt_path

                def ensure_collection(self, dense_dim, drop_existing=False):
                    assert dense_dim == 4

                def upsert_chunks(self, chunks, dense_embeddings, sparse_embeddings):
                    assert len(chunks) == len(dense_embeddings) == len(sparse_embeddings)
                    upserted_ids.extend(c.metadata["chunk_id"] for c in chunks)
                    return len(chunks)

                def flush(self):
                    pass

                def close(self):
                    pass

                def stats(self):
                    return {"collection": self.collection_name, "exists": True, "row_count": len(upserted_ids)}

            with (
                patch.object(indexer, "CONFIG", cfg),
                patch.object(models, "CONFIG", cfg),
                patch.object(milvus_store, "DEFAULT_MILVUS_CHECKPOINT_PATH", ckpt_path),
                patch.object(indexer, "create_embedding_client", return_value=FakeLocalEmbedder()),
                patch.object(indexer, "create_sparse_embedding_client", return_value=FakeSparseEmbedder()),
                patch.object(indexer, "create_vector_store", FakeMilvusStore),
            ):
                first = indexer.build_milvus_index(source_types={"github"}, batch_docs=1, collection_name="test_col")
                self.assertEqual(2, first["indexed_docs"])
                self.assertEqual(0, first["skipped_docs"])

                second = indexer.build_milvus_index(source_types={"github"}, batch_docs=1, collection_name="test_col")
                self.assertEqual(0, second["indexed_docs"])
                self.assertEqual(2, second["skipped_docs"])

    def test_retriever_milvus_search_with_stages_fuses_and_filters(self):
        c1 = Chunk("text 1", {"chunk_id": "1", "doc_id": "dsid_1", "chunk_index": 0})
        c2 = Chunk("text 2", {"chunk_id": "2", "doc_id": "dsid_2", "chunk_index": 0})
        seen_filters: list[dict] = []

        class FakeStore:
            collection_name = "test_col"
            location = "http://localhost:19530"

            def has_collection(self):
                return True

            def load(self):
                pass

            def close(self):
                pass

            def search_sparse(self, sparse_vector, top_k, **filters):
                assert sparse_vector == ([7], [1.0])
                seen_filters.append(filters)
                return [(c1, 10.0), (c2, 5.0)]

            def search_vector(self, query_vector, top_k, **filters):
                seen_filters.append(filters)
                return [(c2, 0.9), (c1, 0.8)]

            def get_document_chunks(self, doc_id, start_index=None, end_index=None):
                return [c1]

        class FakeEmbedder:
            def embed_query(self, query):
                return [1.0, 0.0]

        class FakeSparseEmbedder:
            def embed_queries(self, queries):
                return [([7], [1.0]) for _ in queries]

        with (
            patch("src.rag_system.retrieval.retriever.create_vector_store", return_value=FakeStore()),
            patch("src.rag_system.retrieval.retriever.create_embedding_client", return_value=FakeEmbedder()),
            patch("src.rag_system.retrieval.retriever.create_sparse_embedding_client", return_value=FakeSparseEmbedder()),
        ):
            ret = Retriever(backend="milvus")
            res = ret.search_with_stages("query", source_types=["jira"], date_after=20250101, rrf_top_k=2)
            self.assertEqual(2, len(res.candidates))
            self.assertTrue(all(f["source_types"] == ["jira"] and f["date_after"] == 20250101 for f in seen_filters))
            self.assertEqual([c1], ret.get_document_chunks("dsid_1"))


if __name__ == "__main__":
    unittest.main()
