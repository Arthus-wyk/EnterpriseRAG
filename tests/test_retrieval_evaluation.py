import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.rag_system.evaluation.evaluator import CONFIG, QuestionRecord, evaluate_retrieval_question, main, summarize_retrieval_results
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import RetrievalResults


class RetrievalEvaluationTest(unittest.TestCase):
    def test_top_k_limits_each_stage_and_hit_rate_without_generation(self):
        chunks = [
            Chunk(text=f"text {i}", metadata={"chunk_id": str(i), "doc_id": f"doc-{i}", "chunk_index": i})
            for i in range(3)
        ]

        class Retriever:
            def search_with_stages(self, query, **kwargs):
                assert query == "question"
                assert kwargs["bm25_top_k"] == 10
                assert kwargs["vector_top_k"] == 10
                results = [(chunk, 1.0) for chunk in chunks]
                return RetrievalResults(results, results[::-1], results)

        record = QuestionRecord("q1", "basic", ["github"], "question", "answer", ["doc-2"], [], {})
        result = evaluate_retrieval_question(record, Retriever(), 10, 10, 2, False)

        self.assertEqual(2, len(result["bm25"]))
        self.assertFalse(result["bm25_hit"])
        self.assertTrue(result["vector_hit"])
        self.assertEqual(1, result["vector_rank"])
        self.assertFalse(result["rrf_hit"])
        self.assertNotIn("answer", result)
        self.assertEqual(0.0, summarize_retrieval_results([result])["rrf_hit_rate"])

    def test_cli_retrieval_only_writes_filtered_results_without_llm(self):
        chunk = Chunk(text="evidence", metadata={"chunk_id": "1", "doc_id": "doc-1", "chunk_index": 0})

        class Retriever:
            chunks = [chunk]
            def search_with_stages(self, query, **kwargs):
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        with tempfile.TemporaryDirectory() as directory:
            questions = Path(directory) / "questions.jsonl"
            questions.write_text(json.dumps({"question_id": "q1", "source_types": ["github"],
                                             "question": "question", "expected_doc_ids": ["doc-1"]}) + "\n",
                                 encoding="utf-8")
            args = ["evaluator", "--retrieval-only", "--source-types", "github", "--top-k", "1",
                    "--questions", str(questions)]
            with patch("sys.argv", args), patch("src.rag_system.evaluation.evaluator.Retriever", Retriever), \
                    patch("src.rag_system.evaluation.evaluator.OUTPUT_DIR", Path(directory) / "results"), \
                    patch("src.rag_system.evaluation.evaluator.Generator", side_effect=AssertionError("LLM invoked")), \
                    patch("src.rag_system.evaluation.evaluator.BGEReranker", side_effect=AssertionError("reranker invoked")):
                main()
            output = next((Path(directory) / "results").glob("*.jsonl"))
            result = json.loads(output.read_text(encoding="utf-8"))
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(1, summary["question_count"])
            self.assertEqual(["q1"], summary["question_ids"])
            self.assertEqual(1, summary["indexed_document_count"])
            self.assertEqual("document", summary["hit_unit"])
            self.assertFalse(summary["rerank_enabled"])
            self.assertEqual(1, summary["evaluated_top_k"]["rrf"])
            self.assertEqual("q1", result["question_id"])
            self.assertTrue(result["rrf_hit"])
            self.assertEqual(1, result["top_k"])

    def test_streams_jsonl_per_record_and_preserves_completed_on_failure(self):
        chunk = Chunk(text="evidence", metadata={"chunk_id": "1", "doc_id": "doc-1", "chunk_index": 0})

        class Retriever:
            chunks = [chunk]

            def search_with_stages(self, query, **kwargs):
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory) / "results"
            questions = Path(directory) / "questions.jsonl"
            questions.write_text(
                "\n".join([
                    json.dumps({"question_id": "q1", "source_types": ["github"], "question": "first",
                                "gold_answer": "ans1", "expected_doc_ids": ["doc-1"]}),
                    json.dumps({"question_id": "q2", "source_types": ["github"], "question": "second",
                                "gold_answer": "ans2", "expected_doc_ids": ["doc-1"]}),
                ]) + "\n",
                encoding="utf-8",
            )
            observed_lines_before_q2 = []

            class FakeGenerator:
                def rewrite_queries(self, query):
                    return [query]

                def generate(self, query, contexts):
                    if query == "second":
                        output = next(results_dir.glob("*.jsonl"))
                        observed_lines_before_q2.extend(output.read_text(encoding="utf-8").splitlines())
                        raise ConnectionError("network interrupted")
                    return "ans1"

            args = ["evaluator", "--source-types", "github", "--questions", str(questions)]
            with patch("sys.argv", args), patch("src.rag_system.evaluation.evaluator.Retriever", Retriever), \
                    patch("src.rag_system.evaluation.evaluator.OUTPUT_DIR", results_dir), \
                    patch("src.rag_system.evaluation.evaluator.Generator", FakeGenerator), \
                    patch("src.rag_system.evaluation.evaluator.CONFIG", replace(CONFIG, rerank_enabled=False)):
                with self.assertRaises(ConnectionError):
                    main()

            self.assertEqual(1, len(observed_lines_before_q2))
            self.assertEqual("q1", json.loads(observed_lines_before_q2[0])["question_id"])
            output = next(results_dir.glob("*.jsonl"))
            saved_lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(1, len(saved_lines))
            self.assertEqual("ans1", json.loads(saved_lines[0])["answer"])
            summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(1, summary["metrics"]["total"])

    def test_streams_markdown_per_record_and_finalizes_summary(self):
        chunk = Chunk(text="evidence", metadata={"chunk_id": "1", "doc_id": "doc-1", "chunk_index": 0})

        class Retriever:
            chunks = [chunk]

            def search_with_stages(self, query, **kwargs):
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory) / "results"
            questions = Path(directory) / "questions.jsonl"
            questions.write_text(
                "\n".join([
                    json.dumps({"question_id": "q1", "source_types": ["github"], "question": "first",
                                "gold_answer": "ans1", "expected_doc_ids": ["doc-1"]}),
                    json.dumps({"question_id": "q2", "source_types": ["github"], "question": "second",
                                "gold_answer": "ans2", "expected_doc_ids": ["doc-1"]}),
                ]) + "\n",
                encoding="utf-8",
            )
            seen_mid_run = []

            class FakeGenerator:
                def rewrite_queries(self, query):
                    return [query]

                def generate(self, query, contexts):
                    if query == "second":
                        output = next(results_dir.glob("*.md"))
                        seen_mid_run.append(output.read_text(encoding="utf-8"))
                    return "ans"

            args = ["evaluator", "--source-types", "github", "--format", "markdown", "--questions", str(questions)]
            with patch("sys.argv", args), patch("src.rag_system.evaluation.evaluator.Retriever", Retriever), \
                    patch("src.rag_system.evaluation.evaluator.OUTPUT_DIR", results_dir), \
                    patch("src.rag_system.evaluation.evaluator.Generator", FakeGenerator), \
                    patch("src.rag_system.evaluation.evaluator.CONFIG", replace(CONFIG, rerank_enabled=False)):
                main()

            self.assertEqual(1, len(seen_mid_run))
            self.assertIn("### q1", seen_mid_run[0])
            final_md = next(results_dir.glob("*.md")).read_text(encoding="utf-8")
            self.assertIn("## Summary", final_md)
            self.assertIn("### q1", final_md)
            self.assertIn("### q2", final_md)

    def test_resume_skips_completed_questions_and_appends_remaining(self):
        chunk = Chunk(text="evidence", metadata={"chunk_id": "1", "doc_id": "doc-1", "chunk_index": 0})

        class Retriever:
            chunks = [chunk]

            def search_with_stages(self, query, **kwargs):
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory) / "results"
            questions = Path(directory) / "questions.jsonl"
            questions.write_text(
                "\n".join([
                    json.dumps({"question_id": "q1", "source_types": ["github"], "question": "first",
                                "gold_answer": "ans1", "expected_doc_ids": ["doc-1"]}),
                    json.dumps({"question_id": "q2", "source_types": ["github"], "question": "second",
                                "gold_answer": "ans2", "expected_doc_ids": ["doc-1"]}),
                ]) + "\n",
                encoding="utf-8",
            )
            generated_queries = []

            class FailingGenerator:
                def rewrite_queries(self, query):
                    return [query]

                def generate(self, query, contexts):
                    generated_queries.append(query)
                    if query == "second":
                        raise ConnectionError("network interrupted")
                    return "ans1"

            args = ["evaluator", "--source-types", "github", "--questions", str(questions)]
            with patch("sys.argv", args), patch("src.rag_system.evaluation.evaluator.Retriever", Retriever), \
                    patch("src.rag_system.evaluation.evaluator.OUTPUT_DIR", results_dir), \
                    patch("src.rag_system.evaluation.evaluator.Generator", FailingGenerator), \
                    patch("src.rag_system.evaluation.evaluator.CONFIG", replace(CONFIG, rerank_enabled=False)):
                with self.assertRaises(ConnectionError):
                    main()

            resume_file = next(results_dir.glob("*.jsonl"))
            generated_queries.clear()

            class ResumingGenerator:
                def rewrite_queries(self, query):
                    return [query]

                def generate(self, query, contexts):
                    generated_queries.append(query)
                    return "ans2"

            resume_args = ["evaluator", "--source-types", "github", "--questions", str(questions),
                           "--resume", str(resume_file)]
            with patch("sys.argv", resume_args), patch("src.rag_system.evaluation.evaluator.Retriever", Retriever), \
                    patch("src.rag_system.evaluation.evaluator.OUTPUT_DIR", results_dir), \
                    patch("src.rag_system.evaluation.evaluator.Generator", ResumingGenerator), \
                    patch("src.rag_system.evaluation.evaluator.CONFIG", replace(CONFIG, rerank_enabled=False)):
                main()

            self.assertEqual(["second"], generated_queries)
            saved = [json.loads(line) for line in resume_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(["q1", "q2"], [row["question_id"] for row in saved])
            self.assertEqual(["ans1", "ans2"], [row["answer"] for row in saved])
            summary = json.loads(resume_file.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(2, summary["metrics"]["total"])
            self.assertEqual(2, summary["metrics"]["exact_matches"])

    def test_resume_retrieval_only_when_all_completed_skips_eval(self):
        chunk = Chunk(text="evidence", metadata={"chunk_id": "1", "doc_id": "doc-1", "chunk_index": 0})

        class Retriever:
            chunks = [chunk]

            def search_with_stages(self, query, **kwargs):
                raise AssertionError("should not re-run completed question")

        with tempfile.TemporaryDirectory() as directory:
            resume_file = Path(directory) / "prev.jsonl"
            resume_file.write_text(
                json.dumps({
                    "question_id": "q1", "question_type": "basic", "source_types": ["github"],
                    "question": "q", "expected_doc_ids": ["doc-1"], "top_k": 1,
                    "bm25": [], "bm25_rank": 1, "bm25_hit": True,
                    "vector": [], "vector_rank": 1, "vector_hit": True,
                    "rrf": [], "rrf_rank": 1, "rrf_hit": True,
                }) + "\n",
                encoding="utf-8",
            )
            questions = Path(directory) / "questions.jsonl"
            questions.write_text(
                json.dumps({"question_id": "q1", "source_types": ["github"], "question": "q",
                            "expected_doc_ids": ["doc-1"]}) + "\n",
                encoding="utf-8",
            )
            args = ["evaluator", "--retrieval-only", "--source-types", "github", "--top-k", "1",
                    "--questions", str(questions), "--resume", str(resume_file)]
            with patch("sys.argv", args), patch("src.rag_system.evaluation.evaluator.Retriever", Retriever):
                main()

            summary = json.loads(resume_file.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(1, summary["metrics"]["total"])
            self.assertEqual(1.0, summary["metrics"]["rrf_hit_rate"])


if __name__ == "__main__":
    unittest.main()
