import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.rag_system import models
from src.rag_system.config import CONFIG
from src.rag_system.indexing import indexer
from src.rag_system.indexing.qdrant_store import QdrantStore, build_qdrant_filter


class FakeTokenizer:
    _TOK = re.compile(r"\S+")

    def __init__(self) -> None:
        self._id_to_tok: dict[int, str] = {}
        self._tok_to_id: dict[str, int] = {}
        self._next = 10

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for tok in self._TOK.findall(text):
            tid = self._tok_to_id.setdefault(tok, self._next)
            if tid == self._next:
                self._id_to_tok[tid] = tok
                self._next += 1
            ids.append(tid)
        return [1, *ids, 2] if (add_special_tokens and ids) else ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(
            self._id_to_tok.get(tid, f"t{tid}")
            for tid in token_ids
            if not (skip_special_tokens and tid in (1, 2))
        )


class FakeDenseEmbedder:
    model = "Qwen/Qwen3-Embedding-0.6B"
    embedding_dim = 2
    max_length = 4096

    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()

    def embed_texts(self, texts, **_kwargs):
        return [
            [1.0, 0.0] if "3m" in text.lower() else [0.0, 1.0]
            for text in texts
        ]


class FakeSparseEmbedder:
    model = "Qdrant/bm25"

    def embed_texts(self, texts, **_kwargs):
        out = []
        for text in texts:
            toks = sorted({abs(hash(w.strip(".,[]|:").lower())) % 10000 for w in text.split() if len(w) > 2})
            out.append((toks or [1], [1.0] * len(toks or [1])))
        return out


class QdrantIndexerPipelineTest(unittest.TestCase):
    def _write_metadata(self, path: Path) -> None:
        records = [
            {
                "doc_name": "3M_2015_10K",
                "company": "3M",
                "gics_sector": "Industrials",
                "doc_type": "10k",
                "doc_period": 2015,
            },
            {
                "doc_name": "APPLE_2023Q3_10Q",
                "company": "Apple",
                "gics_sector": "Information Technology",
                "doc_type": "10q",
                "doc_period": 2023,
            },
        ]
        path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    def test_indexer_mounts_metadata_skips_unmatched_and_filters_qdrant(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            md_dir = root / "markdown"
            md_dir.mkdir(parents=True)
            meta_file = root / "financebench_document_information.jsonl"
            qdrant_dir = root / "qdrant_data"
            self._write_metadata(meta_file)

            (md_dir / "3M_2015_10K.md").write_text(
                "<!-- page: 5 -->\n"
                "## Item 1. Business\n\n"
                "3M Company is a diversified global technology and industrials manufacturer "
                "operating across safety, graphics, health care, electronics, and consumer markets.\n",
                encoding="utf-8",
            )
            (md_dir / "APPLE_2023Q3_10Q.md").write_text(
                "<!-- page: 2 -->\n"
                "## Products and Services\n\n"
                "Apple designs, manufactures and markets smartphones, personal computers, tablets, "
                "wearables and accessories, and sells a variety of related cloud services worldwide.\n",
                encoding="utf-8",
            )
            # 未出现在 FinanceBench JSONL 中的文档应直接跳过
            (md_dir / "UNKNOWN_COMPANY_2024_10K.md").write_text(
                "## Overview\n\nThis unmatched document has enough words to pass length checks "
                "but must be skipped because its doc_name is absent from metadata jsonl.\n",
                encoding="utf-8",
            )

            cfg = replace(
                CONFIG,
                pdf_markdown_dir=md_dir,
                doc_metadata_file=meta_file,
                qdrant_path=qdrant_dir,
                qdrant_url="",
            )
            store = QdrantStore(url="", path=qdrant_dir, collection_name="test_finbench")
            try:
                with (
                    patch.object(indexer, "CONFIG", cfg),
                    patch.object(models, "CONFIG", cfg),
                    patch.object(indexer, "create_embedding_client", return_value=FakeDenseEmbedder()),
                    patch.object(indexer, "create_sparse_embedding_client", return_value=FakeSparseEmbedder()),
                ):
                    result = indexer.build_qdrant_index(
                        markdown_dir=md_dir,
                        metadata_file=meta_file,
                        collection_name="test_finbench",
                        store=store,
                    )
                    self.assertEqual(3, result["scanned_docs"])
                    self.assertEqual(2, result["indexed_docs"])
                    self.assertEqual(1, result["skipped_unmatched_docs"])
                    self.assertEqual(["UNKNOWN_COMPANY_2024_10K"], result["unmatched_doc_names"])
                    self.assertEqual(2, result["total_rows"])

                    # 再次运行应命中 Checkpoint 全部跳过
                    second = indexer.build_qdrant_index(
                        markdown_dir=md_dir,
                        metadata_file=meta_file,
                        collection_name="test_finbench",
                        store=store,
                    )
                    self.assertEqual(0, second["indexed_docs"])
                    self.assertEqual(2, second["skipped_docs"])

                # 校验元数据过滤：company / gics_sector / doc_type / doc_period 均可独立或组合过滤
                hits_3m = store.search_vector(
                    [0.0, 1.0],
                    top_k=5,
                    company="3M",
                    gics_sector="Industrials",
                    doc_type="10k",
                    doc_period=2015,
                )
                self.assertEqual(1, len(hits_3m))
                chunk_3m = hits_3m[0][0]
                self.assertEqual("3M", chunk_3m.metadata["company"])
                self.assertEqual("Industrials", chunk_3m.metadata["gics_sector"])
                self.assertEqual("10k", chunk_3m.metadata["doc_type"])
                self.assertEqual(2015, chunk_3m.metadata["doc_period"])
                self.assertEqual("5", chunk_3m.metadata["page"])
                self.assertTrue(
                    chunk_3m.text.startswith(
                        "[Doc: 3M_2015_10K | Company: 3M | Period: 2015 | Type: 10k | Section: Item 1. Business]"
                    )
                )

                # 按年份区间过滤应仅命中 Apple 2023
                hits_recent = store.search_vector(
                    [1.0, 0.0],
                    top_k=5,
                    query_filter=build_qdrant_filter(doc_period_after=2020, doc_type="10q"),
                )
                self.assertEqual(1, len(hits_recent))
                self.assertEqual("Apple", hits_recent[0][0].metadata["company"])
            finally:
                store.close()

    def test_reindex_cleans_stale_tail_chunks_when_document_shrinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            md_dir = root / "markdown"
            md_dir.mkdir(parents=True)
            meta_file = root / "meta.jsonl"
            qdrant_dir = root / "qdrant_data"
            self._write_metadata(meta_file)

            doc_path = md_dir / "3M_2015_10K.md"
            long_text = " ".join(f"revenue_metric_{i}" for i in range(180))
            doc_path.write_text(f"<!-- page: 1 -->\n## Financials\n\n{long_text}\n", encoding="utf-8")

            cfg = replace(CONFIG, pdf_markdown_dir=md_dir, doc_metadata_file=meta_file, qdrant_path=qdrant_dir)
            store = QdrantStore(url="", path=qdrant_dir, collection_name="test_shrink")
            try:
                with (
                    patch.object(indexer, "CONFIG", cfg),
                    patch.object(models, "CONFIG", cfg),
                    patch.object(indexer, "create_embedding_client", return_value=FakeDenseEmbedder()),
                    patch.object(indexer, "create_sparse_embedding_client", return_value=FakeSparseEmbedder()),
                ):
                    first = indexer.build_qdrant_index(
                        markdown_dir=md_dir,
                        metadata_file=meta_file,
                        chunk_size=100,
                        min_chunk_size=30,
                        chunk_overlap=10,
                        max_seq_length=150,
                        store=store,
                    )
                    self.assertGreaterEqual(first["total_rows"], 2)

                    # 文档修改并大幅变短后重新入库：旧的尾部 chunk 必须被清理，不留脏数据
                    short_text = " ".join(f"updated_summary_{i}" for i in range(30))
                    doc_path.write_text(f"<!-- page: 1 -->\n## Financials\n\n{short_text}\n", encoding="utf-8")

                    second = indexer.build_qdrant_index(
                        markdown_dir=md_dir,
                        metadata_file=meta_file,
                        chunk_size=100,
                        min_chunk_size=30,
                        chunk_overlap=10,
                        max_seq_length=150,
                        store=store,
                    )
                    self.assertEqual(1, second["indexed_docs"])
                    self.assertEqual(1, second["total_rows"])
                    remaining = store.get_document_chunks("3M_2015_10K")
                    self.assertEqual(1, len(remaining))
                    self.assertIn("updated_summary_0", remaining[0].text)
            finally:
                store.close()

    def test_remote_qdrant_creates_metadata_payload_indexes(self) -> None:
        created_indexes: list[tuple[str, str]] = []

        class FakeRemoteClient:
            def __init__(self, url: str, api_key=None, **_kwargs):
                self.url = url
                self._exists = False

            def collection_exists(self, name: str) -> bool:
                return self._exists

            def create_collection(self, **_kwargs) -> None:
                self._exists = True

            def create_payload_index(self, collection_name: str, field_name: str, field_schema) -> None:
                created_indexes.append((field_name, str(field_schema)))

            def close(self) -> None:
                pass

        with patch("qdrant_client.QdrantClient", FakeRemoteClient):
            store = QdrantStore(url="http://127.0.0.1:6333", collection_name="remote_test")
            store.ensure_collection(dense_dim=1024, drop_existing=False)
            store.close()

        indexed_fields = {name for name, _ in created_indexes}
        self.assertTrue({"company", "gics_sector", "doc_type", "doc_period", "doc_id"}.issubset(indexed_fields))


if __name__ == "__main__":
    unittest.main()
