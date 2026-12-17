import unittest
from unittest.mock import patch

from src.rag_system.evaluation.evaluator import QuestionRecord, evaluate_question
from src.rag_system.generation.generator import Generator
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import RetrievalResults, Retriever


class QueryRewriteRetrievalTest(unittest.TestCase):
    def test_search_with_stages_falls_back_to_original_query(self) -> None:
        retriever = Retriever.__new__(Retriever)
        retriever.chunks = [
            Chunk(text="result", metadata={"chunk_id": "chunk-0", "chunk_index": 0})
        ]

        def search(query: str, candidate_k: int) -> list[tuple[int, float]]:
            self.assertEqual("original question", query)
            return [(0, 1.0)]

        retriever.bm25_search = search
        retriever.vector_search = search

        results = retriever.search_with_stages(
            query="original question",
            bm25_top_k=1,
            vector_top_k=1,
            rrf_top_k=1,
        )

        self.assertEqual("result", results.rrf_results[0][0].text)

    def test_searches_original_plus_two_variants_with_batched_embeddings(self) -> None:
        retriever = Retriever.__new__(Retriever)
        retriever.chunks = [Chunk(text=str(i), metadata={"chunk_id": str(i)}) for i in range(4)]
        expected_queries = ["original", "standard term", "scenario"]
        bm25_queries: list[str] = []
        embed_batches: list[list[str]] = []

        class FakeEmbedder:
            def embed_query(self, query: str):
                raise AssertionError("variant retrieval should use batch embed_texts")

            def embed_texts(self, texts):
                batch = list(texts)
                embed_batches.append(batch)
                return [[float(idx)] for idx in range(len(batch))]

        class FakeVectorIndex:
            def knn_query(self, vectors, k: int):
                labels = [[0, int(vec[0]) + 1][:k] for vec in vectors]
                distances = [[0.0, 0.5][:k] for _ in vectors]
                return labels, distances

        def bm25_search(query: str, k: int) -> list[tuple[int, float]]:
            bm25_queries.append(query)
            return [(0, 1.0), (expected_queries.index(query) + 1, 0.5)][:k]

        retriever.embedder = FakeEmbedder()
        retriever.vector_index = FakeVectorIndex()
        retriever.bm25_search = bm25_search

        result = retriever.search_with_stages(
            query="original",
            query_variants=["standard term", "scenario"],
            bm25_top_k=2,
            vector_top_k=2,
            rrf_top_k=4,
        )

        self.assertCountEqual(expected_queries, bm25_queries)
        self.assertEqual([expected_queries], embed_batches)
        self.assertEqual(["0", "1", "2", "3"], [chunk.text for chunk, _ in result.candidates])

    def test_stage_results_use_rrf_and_cap_to_stage_top_k(self) -> None:
        retriever = Retriever.__new__(Retriever)
        retriever.chunks = [Chunk(text=str(i), metadata={"chunk_id": str(i)}) for i in range(5)]
        per_query = {
            "orig": [(0, 10.0), (1, 9.0)],
            "v1": [(2, 10.0), (3, 9.0)],
            "v2": [(2, 10.0), (4, 9.0)],
        }
        retriever.bm25_search = lambda query, k: per_query[query][:k]
        retriever.vector_search_batch = lambda queries, k: [per_query[q][:k] for q in queries]

        result = retriever.search_with_stages(
            query="orig",
            query_variants=["v1", "v2"],
            bm25_top_k=2,
            vector_top_k=2,
            rrf_top_k=3,
        )

        self.assertEqual(["2", "0"], [chunk.text for chunk, _ in result.bm25_results])
        self.assertEqual(["2", "0"], [chunk.text for chunk, _ in result.vector_results])

    def test_bm25_search_filters_non_positive_scores(self) -> None:
        retriever = Retriever.__new__(Retriever)
        retriever.bm25 = type("FakeBM25", (), {"get_scores": lambda self, tokens: [0.0, 2.5, 0.0, 1.0]})()

        self.assertEqual([(1, 2.5), (3, 1.0)], retriever.bm25_search("token", 4))

    def test_rewrite_queries_deduplicates_and_truncates_extra_variants(self) -> None:
        generator = Generator(model="test", base_url="http://localhost:11434", provider="ollama")
        with patch.object(
            generator,
            "_generate_with_ollama",
            return_value='{"queries": ["Original Question", "variant one", "variant one", "variant two", "variant three"]}',
        ):
            self.assertEqual(["variant one", "variant two"], generator.rewrite_queries("original question"))

        with patch.object(
            generator,
            "_generate_with_ollama",
            return_value='{"queries": ["original question", "only one"]}',
        ):
            self.assertEqual(["only one"], generator.rewrite_queries("original question"))

        with patch.object(
            generator,
            "_generate_with_ollama",
            return_value='{"queries": ["original question", ""]}',
        ):
            self.assertEqual([], generator.rewrite_queries("original question"))

    def test_search_with_stages_accepts_fewer_than_two_variants(self) -> None:
        retriever = Retriever.__new__(Retriever)
        retriever.chunks = [Chunk(text=str(i), metadata={"chunk_id": str(i)}) for i in range(3)]
        bm25_calls: list[str] = []
        vector_batch_calls: list[list[str]] = []
        vector_single_calls: list[str] = []

        def bm25_search(query: str, k: int) -> list[tuple[int, float]]:
            bm25_calls.append(query)
            return [(0, 1.0)]

        def vector_search_batch(queries: list[str], k: int) -> list[list[tuple[int, float]]]:
            vector_batch_calls.append(queries)
            return [[(1, 0.9)] for _ in queries]

        def vector_search(query: str, k: int) -> list[tuple[int, float]]:
            vector_single_calls.append(query)
            return [(2, 0.8)]

        retriever.bm25_search = bm25_search
        retriever.vector_search_batch = vector_search_batch
        retriever.vector_search = vector_search

        one_variant = retriever.search_with_stages("orig", query_variants=["v1"], bm25_top_k=2, vector_top_k=2, rrf_top_k=2)
        self.assertEqual(["orig", "v1"], bm25_calls)
        self.assertEqual([["orig", "v1"]], vector_batch_calls)
        self.assertEqual(["1", "0"], [chunk.text for chunk, _ in one_variant.candidates])

        bm25_calls.clear()
        no_variant = retriever.search_with_stages("orig", query_variants=[], bm25_top_k=2, vector_top_k=2, rrf_top_k=2)
        self.assertEqual(["orig"], bm25_calls)
        self.assertEqual(["orig"], vector_single_calls)
        self.assertEqual(["2", "0"], [chunk.text for chunk, _ in no_variant.candidates])

    def test_rrf_promotes_result_found_by_both_retrievers(self):
        retriever = Retriever.__new__(Retriever)
        retriever.chunks = [Chunk(text=str(i), metadata={"chunk_id": str(i), "chunk_index": i}) for i in range(3)]
        retriever.bm25_search = lambda query, k: [(0, 100.0), (2, 1.0)]
        retriever.vector_search = lambda query, k: [(1, 0.9), (2, 0.8)]
        result = retriever.search_with_stages("q", bm25_top_k=2, vector_top_k=2, rrf_top_k=3)
        self.assertEqual(["2", "1", "0"], [chunk.text for chunk, _ in result.candidates])
        self.assertAlmostEqual(1.0 / 62, result.candidates[0][1])
        self.assertAlmostEqual(0.75 / 61, result.candidates[1][1])
        self.assertAlmostEqual(0.25 / 61, result.candidates[2][1])

    def test_weighted_rrf_respects_custom_weights_and_validates(self):
        retriever = Retriever.__new__(Retriever)
        retriever.chunks = [Chunk(text=str(i), metadata={"chunk_id": str(i), "chunk_index": i}) for i in range(2)]
        retriever.bm25_search = lambda query, k: [(0, 10.0)]
        retriever.vector_search = lambda query, k: [(1, 0.9)]

        bm25_heavy = retriever.search_with_stages("q", bm25_top_k=1, vector_top_k=1, rrf_top_k=2, bm25_weight=0.8, vector_weight=0.2)
        self.assertEqual(["0", "1"], [chunk.text for chunk, _ in bm25_heavy.candidates])

        with self.assertRaises(ValueError):
            retriever.search_with_stages("q", bm25_top_k=1, vector_top_k=1, rrf_top_k=2, bm25_weight=0.0, vector_weight=0.0)

    def test_evaluator_uses_rewritten_queries_for_their_retrievers(self) -> None:
        chunk = Chunk(
            text="answer evidence",
            metadata={
                "chunk_id": "chunk-1",
                "doc_id": "doc-1",
                "chunk_index": 0,
                "title": "title",
            },
        )

        class FakeRetriever:
            def search_with_stages(self, query, *, query_variants, **_kwargs):
                self.query = query
                self.queries = query_variants
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        class FakeGenerator:
            rewrite_calls = 0

            def rewrite_queries(self, question: str) -> list[str]:
                self.rewrite_calls += 1
                return ["compact keyword query", "standalone semantic query"]

            def generate(self, question: str, contexts) -> str:
                return "answer"

        class FakeReranker:
            query = None

            def rerank(self, query: str, candidates, top_k: int):
                self.query = query
                return candidates[:top_k]

        retriever = FakeRetriever()
        generator = FakeGenerator()
        reranker = FakeReranker()
        record = QuestionRecord(
            question_id="q1",
            question_type="semantic",
            source_types=["github"],
            question="original question",
            gold_answer="answer",
            expected_doc_ids=["doc-1"],
            answer_facts=[],
            raw={},
        )

        evaluate_question(
            record=record,
            retriever=retriever,
            reranker=reranker,
            generator=generator,
            bm25_top_k=1,
            vector_top_k=1,
            rrf_top_k=1,
            context_top_k=1,
            include_context_text=False,
        )

        self.assertEqual(1, generator.rewrite_calls)
        self.assertEqual("original question", retriever.query)
        self.assertEqual(["compact keyword query", "standalone semantic query"], retriever.queries)
        self.assertEqual("original question", reranker.query)


if __name__ == "__main__":
    unittest.main()
