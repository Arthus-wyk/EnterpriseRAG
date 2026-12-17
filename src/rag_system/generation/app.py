import argparse

from ..config import CONFIG
from ..retrieval.reranker import BGEReranker
from ..retrieval.retriever import Retriever
from .generator import Generator


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against the RAG index.")
    parser.add_argument("question", help="Question to ask")
    args = parser.parse_args()
    generator = Generator()
    rewrite_question = generator.rewrite_queries(args.question)
    retriever = Retriever()
    reranker = BGEReranker() if CONFIG.rerank_enabled else None

    candidates = retriever.search_with_stages(
        query=args.question,
        query_variants=rewrite_question,
    ).candidates
    contexts = (
        reranker.rerank(args.question, candidates, top_k=CONFIG.context_top_k)
        if CONFIG.rerank_enabled and reranker is not None
        else candidates[:CONFIG.context_top_k]
    )
    answer = generator.generate(args.question, contexts)
    print(answer)


if __name__ == "__main__":
    main()
