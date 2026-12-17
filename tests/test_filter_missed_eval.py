import json
import tempfile
import unittest
from pathlib import Path

from src.lib.filter_missed_eval import default_output_path, filter_missed_samples, resolve_log_paths, write_output
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import RetrievalResults


class FilterMissedEvalTest(unittest.TestCase):
    def test_filters_top_k_misses_and_writes_csv_with_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "all_documents"
            log = root / "run.jsonl"
            summary = root / "run.summary.json"

            rows = [
                {
                    "question_id": "q1", "question_type": "basic", "source_types": ["github"],
                    "question": "Hit in top_k?", "expected_doc_ids": ["dsid_1"],
                    "bm25_retrieval_rank": 1, "vector_retrieval_rank": 12,
                    "rrf_retrieval_rank": 3, "retrieval_rank": 2,
                },
                {
                    "question_id": "q2", "question_type": "basic", "source_types": ["github"],
                    "question": "In rrf_top_k but outside top_k?", "expected_doc_ids": ["dsid_2"],
                    "bm25_retrieval_rank": 4, "vector_retrieval_rank": None,
                    "rrf_retrieval_rank": 12, "retrieval_rank": None,
                },
                {
                    "question_id": "q3", "question_type": "semantic", "source_types": ["github"],
                    "question": "Both missed?", "expected_doc_ids": ["dsid_3"],
                    "bm25_retrieval_rank": None, "vector_retrieval_rank": None,
                    "rrf_retrieval_rank": None, "retrieval_rank": None,
                },
            ]
            log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            summary.write_text(json.dumps({
                "questions_file": str(docs / "questions.jsonl"),
                "candidate_top_k": {"bm25": 50, "vector": 50, "rrf": 100},
                "evaluated_top_k": {"bm25": None, "vector": None, "rrf": 100, "final": 5},
                "indexed_documents": [
                    {"doc_id": "dsid_1", "path": "github/dsid_1__a.txt"},
                    {"doc_id": "dsid_2", "path": "github/dsid_2__b.txt"},
                ],
            }), encoding="utf-8")

            resolved_log, resolved_summary = resolve_log_paths(summary, None)
            self.assertEqual(log, resolved_log)
            self.assertEqual(summary, resolved_summary)

            missed, total, cutoffs = filter_missed_samples(log, summary, stage="top_k", top_k=5)
            self.assertEqual(3, total)
            self.assertEqual({"bm25_top_k": 50, "vector_top_k": 50, "rrf_top_k": 100, "top_k": 5}, cutoffs)
            self.assertEqual(["q2", "q3"], [m["question_id"] for m in missed])

            q2, q3 = missed
            self.assertTrue(q2["bm25_top_k_hit"])
            self.assertEqual(4, q2["bm25_rank"])
            self.assertFalse(q2["vector_top_k_hit"])
            self.assertTrue(q2["rrf_top_k_hit"])
            self.assertEqual(12, q2["rrf_rank"])
            self.assertFalse(q2["top_k_hit"])
            self.assertEqual("rrf_hit_but_outside_top_k", q2["miss_bucket"])
            self.assertEqual([str(docs / "github/dsid_2__b.txt")], q2["expected_doc_paths"])
            self.assertEqual("unindexed", q3["miss_bucket"])

            csv_out = default_output_path(log, "top_k", 5)
            self.assertEqual(root / "run.missed_top_k_top5.csv", csv_out)
            write_output(csv_out, missed)
            csv_text = csv_out.read_text(encoding="utf-8-sig")
            self.assertIn("bm25_rank", csv_text)
            self.assertIn("vector_rank", csv_text)
            self.assertIn("rrf_rank", csv_text)

    def test_auto_probe_computes_exact_ranks_including_beyond_top_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "run.jsonl"
            summary = root / "run.summary.json"
            log.write_text(json.dumps({
                "question_id": "q1", "question_type": "basic", "source_types": ["github"],
                "question": "q?", "expected_doc_ids": ["dsid_target"],
                "bm25_rank": None, "vector_rank": None, "rrf_rank": None,
            }) + "\n", encoding="utf-8")
            summary.write_text(json.dumps({
                "candidate_top_k": {"bm25": 2, "vector": 2, "rrf": 5},
                "evaluated_top_k": {"bm25": 1, "vector": 1, "rrf": 1, "final": None},
                "indexed_documents": [{"doc_id": "dsid_target", "path": "github/dsid_target__x.txt"}],
            }), encoding="utf-8")

            c0 = Chunk(text="a", metadata={"doc_id": "dsid_other0", "chunk_id": "c0", "chunk_index": 0})
            c1 = Chunk(text="b", metadata={"doc_id": "dsid_other1", "chunk_id": "c1", "chunk_index": 1})
            c2 = Chunk(text="c", metadata={"doc_id": "dsid_other2", "chunk_id": "c2", "chunk_index": 2})
            target = Chunk(text="y", metadata={"doc_id": "dsid_target", "chunk_id": "c3", "chunk_index": 3})

            class FakeBM25:
                def get_scores(self, tokens):
                    return [10.0, 9.0, 8.0, 5.0]

            class FakeEmbedder:
                def embed_query(self, query):
                    return [1.0, 0.0]

            class FakeRetriever:
                chunks = [c0, c1, c2, target]
                bm25 = FakeBM25()
                matrix = [[1.0, 0.0], [0.9, 0.435], [0.8, 0.6], [0.5, 0.866]]
                embedder = FakeEmbedder()

                def search_with_stages(self, query, bm25_top_k, vector_top_k, rrf_top_k):
                    return RetrievalResults([(c0, 10.0), (c1, 9.0)], [(c0, 1.0), (target, 0.5)], [(c0, 0.1), (c1, 0.05), (target, 0.02)])

            missed, _, _ = filter_missed_samples(
                log, summary, stage="top_k", top_k=1, rrf_top_k=10, retriever=FakeRetriever()
            )
            row = missed[0]
            self.assertFalse(row["bm25_top_k_hit"])
            self.assertEqual(4, row["bm25_rank"])       # global BM25 rank even though missed bm25_top_k=2
            self.assertTrue(row["vector_top_k_hit"])
            self.assertEqual(2, row["vector_rank"])
            self.assertTrue(row["rrf_top_k_hit"])
            self.assertEqual(3, row["rrf_rank"])
            self.assertFalse(row["top_k_hit"])
            self.assertIsNone(row["top_k_rank"])
            self.assertEqual("rrf_hit_but_outside_top_k", row["miss_bucket"])


if __name__ == "__main__":
    unittest.main()
