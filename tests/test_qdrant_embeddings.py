import json
import os
import re
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from src.rag_system import models
from src.rag_system.config import CONFIG
from src.rag_system.embedding.client import DEFAULT_LOCAL_MAX_LENGTH, LocalTorchEmbeddingClient
from src.rag_system.indexing import create_vector_store, indexer, qdrant_store
from src.rag_system.indexing.qdrant_store import QdrantStore, build_qdrant_filter
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import Retriever


class _FakeTokenizer:
    _TOK = re.compile(r"\S+")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [i + 10 for i, _ in enumerate(self._TOK.findall(text))]
        return [1, *ids, 2] if (add_special_tokens and ids) else ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{tid}" for tid in token_ids if not (skip_special_tokens and tid in (1, 2)))


class Qwen3EmbeddingLogicTest(unittest.TestCase):
    def test_qwen3_default_pooling_and_query_instruction(self):
        self.assertEqual("last_token", LocalTorchEmbeddingClient._default_pooling("Qwen/Qwen3-Embedding-0.6B"))
        self.assertEqual(4096, DEFAULT_LOCAL_MAX_LENGTH)
        self.assertEqual("cls", LocalTorchEmbeddingClient._default_pooling("BAAI/bge-small-en-v1.5"))
        self.assertEqual("mean", LocalTorchEmbeddingClient._default_pooling("sentence-transformers/all-MiniLM-L6-v2"))

        client = object.__new__(LocalTorchEmbeddingClient)
        client.model = "Qwen/Qwen3-Embedding-0.6B"
        formatted = client.format_query("What was Q4 revenue?")
        self.assertTrue(formatted.startswith("Instruct: Given a web search query"))
        self.assertTrue(formatted.endswith("\nQuery:What was Q4 revenue?"))
        self.assertEqual(formatted, client.format_query(formatted))

    def test_last_token_pooling_handles_left_and_right_padding(self):
        client = object.__new__(LocalTorchEmbeddingClient)
        client._torch = torch
        client.device = "cpu"
        client.fp16 = False
        client.max_length = 16
        client.pooling = "last_token"

        # Left-padded batch: both rows end at last column (-1).
        left_mask = torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.long)
        hidden = torch.tensor(
            [
                [[9.0, 9.0], [1.0, 2.0], [3.0, 4.0]],
                [[1.0, 0.0], [2.0, 0.0], [0.0, 5.0]],
            ],
            dtype=torch.float32,
        )
        client.tokenizer = lambda texts, **_kw: {"attention_mask": left_mask}
        client.encoder = lambda **_kw: types.SimpleNamespace(last_hidden_state=hidden)
        vecs = client._embed_batch(["a", "b"])
        self.assertAlmostEqual(0.6, vecs[0][0], places=5)
        self.assertAlmostEqual(0.8, vecs[0][1], places=5)
        self.assertAlmostEqual(0.0, vecs[1][0], places=5)
        self.assertAlmostEqual(1.0, vecs[1][1], places=5)

        # Right-padded batch: row 0 ends at index 1, row 1 ends at index 2.
        right_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long)
        client.tokenizer = lambda texts, **_kw: {"attention_mask": right_mask}
        vecs_right = client._embed_batch(["a", "b"])
        norm0 = (1.0**2 + 2.0**2) ** 0.5
        self.assertAlmostEqual(1.0 / norm0, vecs_right[0][0], places=5)
        self.assertAlmostEqual(2.0 / norm0, vecs_right[0][1], places=5)
        self.assertAlmostEqual(1.0, vecs_right[1][1], places=5)


class QdrantStoreAndPipelineTest(unittest.TestCase):
    def test_qdrant_store_hybrid_upsert_filter_and_document_chunks(self):
        store = QdrantStore(url="", path=":memory:", collection_name="unit_test_col")
        try:
            store.ensure_collection(dense_dim=2, drop_existing=True)
            c1 = Chunk(
                "Q4 revenue grew 25 percent",
                {
                    "chunk_id": "dsid_1_chunk_0000",
                    "doc_id": "dsid_1",
                    "source_type": "finance",
                    "folder_path": "finance/2025/q4",
                    "source_relative_path": "finance/2025/q4/dsid_1__2025-12-31-report.txt",
                    "title": "Q4 Report",
                    "chunk_index": 0,
                },
            )
            c2 = Chunk(
                "Kubernetes ingress timeout runbook",
                {
                    "chunk_id": "dsid_2_chunk_0001",
                    "doc_id": "dsid_2",
                    "source_type": "confluence",
                    "folder_path": "confluence/eng-sre",
                    "source_relative_path": "confluence/eng-sre/dsid_2__2024-05-01-k8s.txt",
                    "title": "K8s Runbook",
                    "chunk_index": 1,
                },
            )
            dense = [[1.0, 0.0], [0.0, 1.0]]
            sparse = [([10, 20], [1.2, 0.8]), ([30, 40], [1.5, 0.9])]
            self.assertEqual(2, store.upsert_chunks([c1, c2], dense, sparse))
            # Re-upserting identical chunk_ids should be idempotent.
            store.upsert_chunks([c1], [[1.0, 0.0]], [([10, 20], [1.2, 0.8])])
            self.assertEqual(2, store.stats()["row_count"])

            dense_hits = store.search_vector([1.0, 0.0], top_k=2)
            self.assertEqual("dsid_1_chunk_0000", dense_hits[0][0].metadata["chunk_id"])

            sparse_hits = store.search_sparse(([30], [1.0]), top_k=2)
            self.assertEqual("dsid_2_chunk_0001", sparse_hits[0][0].metadata["chunk_id"])

            filt = build_qdrant_filter(
                source_types=["finance"],
                folder_prefix="finance/2025/",
                date_after=20250101,
            )
            filtered_hits = store.search_vector([0.0, 1.0], top_k=5, query_filter=filt)
            self.assertEqual(1, len(filtered_hits))
            self.assertEqual("dsid_1", filtered_hits[0][0].metadata["doc_id"])

            hybrid_hits = store.hybrid_search(([10], [1.0]), [1.0, 0.0], sparse_top_k=2, vector_top_k=2, rrf_top_k=2)
            self.assertEqual("dsid_1_chunk_0000", hybrid_hits[0][0].metadata["chunk_id"])

            doc_chunks = store.get_document_chunks("dsid_2", start_index=1, end_index=1)
            self.assertEqual(1, len(doc_chunks))
            self.assertEqual("K8s Runbook", doc_chunks[0].title)
        finally:
            store.close()

    def test_build_qdrant_index_streams_resumes_and_retrieves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs_dir = root / "markdown_docs"
            qdrant_dir = root / "qdrant_data"
            ckpt_path = qdrant_dir / "index_checkpoint.sqlite3"
            meta_file = root / "financebench_meta.jsonl"
            meta_file.write_text(
                "\n".join(
                    [
                        json.dumps({
                            "doc_name": "3M_2015_10K",
                            "company": "3M",
                            "gics_sector": "Industrials",
                            "doc_type": "10k",
                            "doc_period": 2015,
                        }),
                        json.dumps({
                            "doc_name": "APPLE_2022_10K",
                            "company": "Apple",
                            "gics_sector": "Information Technology",
                            "doc_type": "10k",
                            "doc_period": 2022,
                        }),
                    ]
                ),
                encoding="utf-8",
            )
            for name, body in (
                (
                    "3M_2015_10K.md",
                    "<!-- page: 1 -->\n## Revenue Summary\n\n"
                    "Annual revenue grew sharply in 2015 across 3M industrial and health care divisions "
                    "driven by organic volume growth and disciplined operating margin management.\n",
                ),
                (
                    "APPLE_2022_10K.md",
                    "<!-- page: 4 -->\n## Infrastructure\n\n"
                    "Database p99 latency dropped significantly after cloud indexing improvements across "
                    "Apple global services data centers supporting enterprise customer workloads and analytics.\n",
                ),
            ):
                p = docs_dir / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            cfg = replace(
                CONFIG,
                pdf_markdown_dir=docs_dir,
                doc_metadata_file=meta_file,
                vector_store="qdrant",
                embedding_provider="local_torch",
            )

            class FakeDenseEmbedder:
                model = "Qwen/Qwen3-Embedding-0.6B"
                embedding_dim = 2
                max_length = 4096

                def __init__(self):
                    self.tokenizer = _FakeTokenizer()
                    self.batched_queries: list[list[str]] = []

                def _vec(self, text: str) -> list[float]:
                    return [1.0, 0.0] if "revenue" in text.lower() else [0.0, 1.0]

                def embed_texts(self, texts, **_kwargs):
                    return [self._vec(t) for t in texts]

                def embed_query(self, query: str):
                    return self._vec(query)

                def embed_queries(self, queries):
                    q_list = list(queries)
                    self.batched_queries.append(q_list)
                    return [self._vec(q) for q in q_list]

            class FakeSparseEmbedder:
                model = "Qdrant/bm25"

                def _vec(self, text: str) -> tuple[list[int], list[float]]:
                    tokens = {w.strip(".,[]|:").lower() for w in text.split() if len(w.strip(".,[]|:")) > 2}
                    indices = sorted({abs(hash(tok)) % 10000 for tok in tokens})
                    return (indices, [1.0] * len(indices))

                def embed_texts(self, texts, **_kwargs):
                    return [self._vec(t) for t in texts]

                def embed_queries(self, queries):
                    return [self._vec(q) for q in queries]

            dense = FakeDenseEmbedder()
            sparse = FakeSparseEmbedder()

            with (
                patch.dict(os.environ, {"QDRANT_URL": ""}, clear=False),
                patch.object(indexer, "CONFIG", cfg),
                patch.object(models, "CONFIG", cfg),
                patch.object(qdrant_store, "DEFAULT_QDRANT_URL", ""),
                patch.object(qdrant_store, "DEFAULT_QDRANT_PATH", qdrant_dir),
                patch.object(qdrant_store, "DEFAULT_QDRANT_CHECKPOINT_PATH", ckpt_path),
                patch.object(indexer, "create_embedding_client", return_value=dense),
                patch.object(indexer, "create_sparse_embedding_client", return_value=sparse),
            ):
                first = indexer.build_qdrant_index(batch_docs=1, collection_name="test_qdrant_col")
                self.assertEqual(2, first["indexed_docs"])
                self.assertEqual(0, first["skipped_docs"])
                self.assertEqual(2, first["total_rows"])

                second = indexer.build_qdrant_index(batch_docs=1, collection_name="test_qdrant_col")
                self.assertEqual(0, second["indexed_docs"])
                self.assertEqual(2, second["skipped_docs"])

            with (
                patch.dict(os.environ, {"QDRANT_URL": ""}, clear=False),
                patch("src.rag_system.retrieval.retriever.CONFIG", cfg),
                patch.object(qdrant_store, "DEFAULT_QDRANT_URL", ""),
                patch.object(qdrant_store, "DEFAULT_QDRANT_PATH", qdrant_dir),
                patch.object(qdrant_store, "DEFAULT_QDRANT_CHECKPOINT_PATH", ckpt_path),
                patch("src.rag_system.retrieval.retriever.create_embedding_client", return_value=dense),
                patch("src.rag_system.retrieval.retriever.create_sparse_embedding_client", return_value=sparse),
            ):
                retriever = Retriever(backend="qdrant", collection_name="test_qdrant_col")
                try:
                    res = retriever.search_with_stages(
                        "annual revenue growth",
                        query_variants=["2015 revenue"],
                        bm25_top_k=2,
                        vector_top_k=2,
                        rrf_top_k=2,
                    )
                    self.assertEqual(1, len(dense.batched_queries))
                    self.assertEqual("3M_2015_10K", res.candidates[0][0].metadata["doc_id"])
                    self.assertEqual("3M", res.candidates[0][0].metadata["company"])
                    self.assertEqual(1, len(retriever.get_document_chunks("APPLE_2022_10K")))
                finally:
                    retriever.close()

    def test_qdrant_remote_client_uses_grpc_and_explicit_hnsw_params(self):
        fake_client = types.SimpleNamespace(
            collection_exists=lambda _name: False,
            create_collection_calls=[],
            payload_index_calls=[],
            query_calls=[],
            close=lambda: None,
        )
        fake_client.create_collection = lambda **kwargs: fake_client.create_collection_calls.append(kwargs)
        fake_client.create_payload_index = lambda **kwargs: fake_client.payload_index_calls.append(kwargs)

        def _fake_query_points(**kwargs):
            fake_client.query_calls.append(kwargs)
            return types.SimpleNamespace(points=[])

        fake_client.query_points = _fake_query_points

        with patch("qdrant_client.QdrantClient", return_value=fake_client) as mock_ctor:
            store = QdrantStore(
                url="http://127.0.0.1:6333",
                api_key="secret",
                collection_name="enterprise_col",
                prefer_grpc=True,
                timeout=45.0,
                hnsw_m=24,
                hnsw_ef_construct=256,
                hnsw_ef_search=128,
            )
            mock_ctor.assert_called_once_with(
                url="http://127.0.0.1:6333",
                api_key="secret",
                prefer_grpc=True,
                timeout=45.0,
                grpc_options={"grpc.enable_http_proxy": 0},
            )

            store.ensure_collection(dense_dim=1024)
            self.assertEqual(1, len(fake_client.create_collection_calls))
            dense_params = fake_client.create_collection_calls[0]["vectors_config"]["dense"]
            self.assertEqual(1024, dense_params.size)
            self.assertEqual(24, dense_params.hnsw_config.m)
            self.assertEqual(256, dense_params.hnsw_config.ef_construct)
            self.assertGreaterEqual(len(fake_client.payload_index_calls), 8)

            store.search_vector([0.1, 0.2], top_k=10)
            self.assertEqual(128, fake_client.query_calls[0]["search_params"].hnsw_ef)

            store.hybrid_search(([1], [1.0]), [0.1, 0.2], sparse_top_k=50, vector_top_k=80, rrf_top_k=50)
            self.assertEqual(160, fake_client.query_calls[1]["prefetch"][0].params.hnsw_ef)

    def test_create_vector_store_switches_backends(self):
        with (
            patch("src.rag_system.indexing.QdrantStore", return_value="qdrant_obj") as q_cls,
            patch("src.rag_system.indexing.MilvusStore", return_value="milvus_obj") as m_cls,
        ):
            self.assertEqual("qdrant_obj", create_vector_store(backend="qdrant", collection_name="c1"))
            self.assertEqual("milvus_obj", create_vector_store(backend="milvus", collection_name="c2"))
            q_cls.assert_called_once_with(collection_name="c1")
            m_cls.assert_called_once_with(collection_name="c2")
        with self.assertRaises(ValueError):
            create_vector_store(backend="unknown")


if __name__ == "__main__":
    unittest.main()
