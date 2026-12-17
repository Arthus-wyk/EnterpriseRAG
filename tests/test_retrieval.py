import json
import unittest
from unittest.mock import Mock

from src.rag_system.generation.generator import Generator
from src.rag_system.models import Chunk
from src.rag_system.retrieval.reranker import BGEReranker
from src.rag_system.retrieval.retriever import Retriever


WANTED = {"qst_0207", "qst_0243"}


def best_rank(results, target_indices):
    return next(
        (
            (rank, index, score)
            for rank, (index, score) in enumerate(results, 1)
            if index in target_indices
        ),
        None,
    )


def print_comparison(name, original, rewritten) -> None:
    print(f"{name} original:", original)
    print(f"{name} rewritten:", rewritten)
    if original and rewritten:
        print(f"{name} rank improvement:", original[0] - rewritten[0])


def main() -> None:
    with open("all_documents/questions.jsonl", encoding="utf-8") as file:
        questions = {
            row["question_id"]: row
            for line in file
            if (row := json.loads(line))["question_id"] in WANTED
        }

    generator = Generator()
    retriever = Retriever()
    total = len(retriever.chunks)

    for question_id, row in questions.items():
        question = row["question"]
        rewritten = generator.rewrite_queries(question)
        expected = set(row["expected_doc_ids"])
        target_indices = {
            index
            for index, chunk in enumerate(retriever.chunks)
            if chunk.metadata.get("doc_id") in expected
        }

        original_bm25 = best_rank(
            retriever.bm25_search(question, total),
            target_indices,
        )
        rewritten_bm25 = best_rank(
            retriever.bm25_search(rewritten[0], total),
            target_indices,
        )
        original_vector = best_rank(
            retriever.vector_search(question, total),
            target_indices,
        )
        rewritten_vector = best_rank(
            retriever.vector_search(rewritten[1], total),
            target_indices,
        )

        print("\n", question_id)
        print("question:", question)
        print("query variants:", rewritten)
        print("expected:", expected)
        print("target chunk count:", len(target_indices))
        print_comparison("BM25", original_bm25, rewritten_bm25)
        print_comparison("Vector", original_vector, rewritten_vector)


class RerankerProtectionUnitTest(unittest.TestCase):
    def _make_reranker(self, backend: str, scores: list[float]) -> BGEReranker:
        r = object.__new__(BGEReranker)
        r.backend = backend
        r.batch_size = 16
        r.rerank_weight = 1.0
        r.retrieval_weight = 0.0
        r.reranker = Mock(compute_score=Mock(return_value=scores))
        return r

    def test_top2_exempt_from_cliff_ratio_while_rank3_filtered(self) -> None:
        chunks = [
            (Chunk(text=f"Chunk {i}", metadata={"chunk_id": f"c{i}", "doc_id": "d1", "chunk_index": i}), 1.0 - i * 0.05)
            for i in range(5)
        ]
        # Rank 1=0.96, Rank 2=0.18 (< 0.96*0.25=0.24, but protected in Top-2!), Rank 3=0.17 (< 0.24, cut!)
        reranker = self._make_reranker("api", [0.96, 0.18, 0.17, 0.16, 0.05])
        details = reranker.rerank_with_details("q", chunks, top_k=5, min_score=0.15, cliff_ratio=0.25, protect_top_k=2)
        self.assertEqual([d.chunk.metadata["chunk_id"] for d in details], ["c0", "c1"])
        self.assertAlmostEqual(details[0].calibrated_score, 0.96)
        self.assertAlmostEqual(details[1].calibrated_score, 0.18)

    def test_rank3_above_cliff_and_floor_is_retained(self) -> None:
        chunks = [
            (Chunk(text=f"Chunk {i}", metadata={"chunk_id": f"c{i}", "doc_id": "d1", "chunk_index": i}), 1.0 - i * 0.05)
            for i in range(4)
        ]
        reranker = self._make_reranker("api", [0.90, 0.50, 0.30, 0.10])
        ranked = reranker.rerank("q", chunks, top_k=4, min_score=0.15, cliff_ratio=0.25, protect_top_k=2)
        self.assertEqual([c.metadata["chunk_id"] for c, _ in ranked], ["c0", "c1", "c2"])
        self.assertAlmostEqual(ranked[2][1], 0.30)


if __name__ == "__main__":
    main()
