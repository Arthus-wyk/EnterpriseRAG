from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from ..config import CONFIG, normalize_model_provider
from ..embedding.client import (
    create_embedding_client,
    create_sparse_embedding_client,
)
from ..indexing import VECTOR_STORE_BACKENDS, create_vector_store
from ..indexing.hnsw_index import load_or_build_hnsw
from ..indexing.milvus_store import compute_bm25_idf
from ..models import Chunk
from .utils import BM25_INDEX_FILE, INDEX_FILE, load_pickle_compat, tokenize


@dataclass(frozen=True)
class RetrievalResults:
    bm25_results: list[tuple[Chunk, float]]
    vector_results: list[tuple[Chunk, float]]
    candidates: list[tuple[Chunk, float]]

    @property
    def rrf_results(self) -> list[tuple[Chunk, float]]:
        return self.candidates


class Retriever:
    def __init__(
        self,
        backend: str | None = None,
        collection_name: str | None = None,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
        sparse_model: str | None = None,
    ) -> None:
        self.backend = normalize_model_provider(backend or CONFIG.vector_store)
        if self.backend in VECTOR_STORE_BACKENDS:
            self.store = create_vector_store(backend=self.backend, collection_name=collection_name)
            if not self.store.has_collection():
                location = self.store.location
                col_name = self.store.collection_name
                self.store.close()
                raise RuntimeError(
                    f"{self.backend} collection '{col_name}' not found at {location}. "
                    f"Run: python -m src.rag_system.indexing.indexer --backend {self.backend}"
                )
            self.store.load()
            if self.backend == "milvus":
                self.milvus = self.store
            elif self.backend == "qdrant":
                self.qdrant = self.store
            self.embedder = create_embedding_client(
                provider=embedding_provider,
                model=embedding_model,
            )
            self.sparse_embedder = create_sparse_embedding_client(model=sparse_model)
            self.chunks: list[Chunk] = []
            return

        if not INDEX_FILE.exists():
            raise RuntimeError(
                f"Index not found at {INDEX_FILE}. Run: python -m src.rag_system.indexing.indexer"
            )

        with INDEX_FILE.open("rb") as file:
            payload = load_pickle_compat(file)
        with BM25_INDEX_FILE.open("rb") as f:
            bm25_payload = load_pickle_compat(f)

        self.matrix = payload.get("embeddings", payload.get("matrix"))
        self.chunks = payload["chunks"]
        # HNSW 的整数标签与 chunks 的位置一一对应；已有向量可直接建图，无需重新向量化。
        self.vector_index = load_or_build_hnsw(self.matrix, INDEX_FILE)
        self.embedder = create_embedding_client(
            model=embedding_model or payload["embedding_model"],
            base_url=payload.get("embedding_base_url"),
            provider=embedding_provider or payload.get("embedding_provider"),
        )

        self.bm25_ids = bm25_payload["ids"]
        self.bm25_documents = bm25_payload["documents"]
        self.bm25_metadatas = bm25_payload["metadatas"]
        self.sparse_postings: dict[int, list[tuple[int, float]]] | None = None
        self.sparse_idf: dict[int, float] = {}
        self.sparse_doc_count: int = len(self.chunks)

        if "sparse_vectors" in bm25_payload:
            postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for doc_idx, (indices, values) in enumerate(bm25_payload["sparse_vectors"]):
                for tid, val in zip(indices, values):
                    if float(val) != 0.0:
                        postings[int(tid)].append((doc_idx, float(val)))
            self.sparse_postings = dict(postings)
            self.sparse_idf = {int(k): float(v) for k, v in bm25_payload.get("sparse_idf", {}).items()}
            self.sparse_doc_count = int(bm25_payload.get("doc_count", len(self.chunks)))
            self.sparse_embedder = create_sparse_embedding_client(
                model=sparse_model or bm25_payload.get("sparse_model"),
            )
            self.bm25 = None
        else:
            self.bm25 = bm25_payload["bm25"]

    def close(self) -> None:
        store = getattr(self, "store", None)
        if store is not None:
            store.close()

    def vector_search(self, query: str, candidate_k: int) -> list[tuple[int, float]]:
        # 先将问题编码为向量，再沿 HNSW 图搜索近邻；返回的是近似 Top-K。
        query_vector = self.embedder.embed_query(query)
        labels, distances = self.vector_index.knn_query(query_vector, k=min(candidate_k, len(self.chunks)))
        # cosine 距离 = 1 - cosine 相似度，转回相似度以保持上层接口一致。
        return [(int(index), 1.0 - float(distance)) for index, distance in zip(labels[0], distances[0])]

    def vector_search_batch(self, queries: list[str], candidate_k: int) -> list[list[tuple[int, float]]]:
        if not queries:
            return []
        query_vectors = (
            self.embedder.embed_queries(queries)
            if hasattr(self.embedder, "embed_queries")
            else self.embedder.embed_texts(queries)
        )
        k = min(candidate_k, len(self.chunks))
        labels_batch, distances_batch = self.vector_index.knn_query(query_vectors, k=k)
        return [
            [(int(index), 1.0 - float(distance)) for index, distance in zip(labels, distances)]
            for labels, distances in zip(labels_batch, distances_batch)
        ]

    def sparse_scores(self, query: str) -> list[float]:
        scores = [0.0] * len(self.chunks)
        postings = getattr(self, "sparse_postings", None)
        if not postings:
            return scores
        indices, values = self.sparse_embedder.embed_query(query)
        default_idf = compute_bm25_idf(self.sparse_doc_count, 0)
        for tid, q_val in zip(indices, values):
            doc_hits = postings.get(int(tid))
            if not doc_hits:
                continue
            weight = float(q_val) * self.sparse_idf.get(int(tid), default_idf)
            for doc_idx, doc_tf in doc_hits:
                scores[doc_idx] += weight * doc_tf
        return scores

    def bm25_search(self, query: str, candidate_k: int) -> list[tuple[int, float]]:
        if getattr(self, "sparse_postings", None) is not None:
            scores = self.sparse_scores(query)
        else:
            # 兼容历史 rank_bm25 pickle 索引。
            scores = self.bm25.get_scores(tokenize(query))
        positive_indices = [index for index, score in enumerate(scores) if float(score) > 0.0]
        top_indices = sorted(positive_indices, key=scores.__getitem__, reverse=True)[:candidate_k]
        return [(index, float(scores[index])) for index in top_indices]

    def folder_boost_score(self, query: str, chunk: Chunk) -> float:
        query_tokens = {
            token
            for token in tokenize(query)
            if len(token) > 2
        }
        if not query_tokens:
            return 0.0

        folder_text = " ".join(
            str(chunk.metadata.get(key, ""))
            for key in [
                "folder_path",
                "folder_l1",
                "folder_l2",
                "folder_l3",
                "folder_l4",
                "folder_l5",
            ]
        )
        folder_tokens = {
            token
            for token in tokenize(folder_text)
            if len(token) > 2
        }
        if not folder_tokens:
            return 0.0

        overlap = query_tokens & folder_tokens
        return min(len(overlap) / len(query_tokens), 1.0)

    def get_document_chunks(
        self,
        doc_id: str,
        start_index: int | None = None,
        end_index: int | None = None,
    ) -> list[Chunk]:
        if getattr(self, "backend", "pickle") in VECTOR_STORE_BACKENDS:
            return self.store.get_document_chunks(doc_id, start_index=start_index, end_index=end_index)
        matched = [
            chunk
            for chunk in self.chunks
            if (chunk.metadata.get("dataset_doc_id") == doc_id or chunk.metadata.get("doc_id") == doc_id)
            and (start_index is None or chunk.index >= start_index)
            and (end_index is None or chunk.index <= end_index)
        ]
        matched.sort(key=lambda c: c.index)
        return matched

    @staticmethod
    def _rrf_single_stage(rankings: list[list[tuple[Chunk, float]]], top_k: int) -> list[tuple[Chunk, float]]:
        if not rankings:
            return []
        if len(rankings) == 1:
            unique: dict[str, tuple[Chunk, float]] = {}
            for chunk, score in rankings[0]:
                unique.setdefault(chunk.metadata["chunk_id"], (chunk, float(score)))
            return list(unique.values())[:top_k]

        scores: dict[str, float] = {}
        chunks_by_id: dict[str, Chunk] = {}
        for ranking in rankings:
            seen: set[str] = set()
            for rank, (chunk, _score) in enumerate(ranking, start=1):
                chunk_id = chunk.metadata["chunk_id"]
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                chunks_by_id[chunk_id] = chunk
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (len(rankings) * (60 + rank))
        ordered = sorted(scores, key=scores.get, reverse=True)
        return [(chunks_by_id[chunk_id], scores[chunk_id]) for chunk_id in ordered[:top_k]]

    @classmethod
    def _fuse_chunk_rankings(
        cls,
        bm25_lists: list[list[tuple[Chunk, float]]],
        vector_lists: list[list[tuple[Chunk, float]]],
        bm25_top_k: int,
        vector_top_k: int,
        rrf_top_k: int,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> RetrievalResults:
        bm25_chunks = cls._rrf_single_stage(bm25_lists, bm25_top_k)
        vector_chunks = cls._rrf_single_stage(vector_lists, vector_top_k)

        w_bm25 = CONFIG.rrf_bm25_weight if bm25_weight is None else float(bm25_weight)
        w_vector = CONFIG.rrf_vector_weight if vector_weight is None else float(vector_weight)
        if w_bm25 < 0 or w_vector < 0 or (w_bm25 == 0 and w_vector == 0):
            raise ValueError("RRF weights must be non-negative and not both zero.")

        scores: dict[str, float] = {}
        chunks_by_id: dict[str, Chunk] = {}
        for rankings, weight in ((bm25_lists, w_bm25), (vector_lists, w_vector)):
            if not rankings or weight <= 0:
                continue
            for ranking in rankings:
                seen: set[str] = set()
                for rank, (chunk, _score) in enumerate(ranking, start=1):
                    chunk_id = chunk.metadata["chunk_id"]
                    if chunk_id in seen:
                        continue
                    seen.add(chunk_id)
                    chunks_by_id[chunk_id] = chunk
                    scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (len(rankings) * (60 + rank))

        ordered = sorted(scores, key=scores.get, reverse=True)
        candidates = [(chunks_by_id[chunk_id], scores[chunk_id]) for chunk_id in ordered[:rrf_top_k]]
        return RetrievalResults(
            bm25_results=bm25_chunks,
            vector_results=vector_chunks,
            candidates=candidates,
        )

    @staticmethod
    def _build_query_list(
        query: str,
        extra: Iterable[str | None] | None = None,
    ) -> list[str]:
        queries: list[str] = [query]
        seen = {query.strip().lower()}
        for item in extra or ():
            if not item or not item.strip():
                continue
            key = item.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            queries.append(item.strip())
        return queries

    @staticmethod
    def _matches_metadata_filters(
        chunk: Chunk,
        *,
        company: str | Iterable[str] | None = None,
        gics_sector: str | Iterable[str] | None = None,
        doc_type: str | Iterable[str] | None = None,
        doc_period: int | Iterable[int] | None = None,
        doc_period_after: int | None = None,
        doc_period_before: int | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
    ) -> bool:
        meta = chunk.metadata

        def _norm_strs(val: str | Iterable[str] | None) -> set[str]:
            if val is None:
                return set()
            if isinstance(val, str):
                cleaned = val.strip().lower()
                return {cleaned} if cleaned else set()
            return {str(v).strip().lower() for v in val if v is not None and str(v).strip()}

        for field_name, expected in (
            ("company", company),
            ("gics_sector", gics_sector),
            ("doc_type", doc_type),
            ("source_type", source_types),
        ):
            allowed = _norm_strs(expected)
            if allowed and str(meta.get(field_name, "")).strip().lower() not in allowed:
                return False

        if doc_period is not None:
            periods = {int(doc_period)} if isinstance(doc_period, int) else {int(v) for v in doc_period}
            if int(meta.get("doc_period", 0) or 0) not in periods:
                return False
        if doc_period_after is not None and int(meta.get("doc_period", 0) or 0) < int(doc_period_after):
            return False
        if doc_period_before is not None and int(meta.get("doc_period", 0) or 0) > int(doc_period_before):
            return False

        if folder_prefix and folder_prefix.strip():
            prefix = folder_prefix.strip().strip("/").lower()
            folder = str(meta.get("folder_path", "")).strip().strip("/").lower()
            if folder != prefix and not folder.startswith(prefix + "/"):
                return False

        if date_after is not None and int(meta.get("doc_date", 0) or 0) < int(date_after):
            return False
        if date_before is not None and int(meta.get("doc_date", 0) or 0) > int(date_before):
            return False
        return True

    def search_with_stages(
        self,
        query: str,
        query_variants: list[str] | None = None,
        bm25_query: str | None = None,
        vector_query: str | None = None,
        bm25_top_k: int | None = None,
        vector_top_k: int | None = None,
        rrf_top_k: int | None = None,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
        company: str | Iterable[str] | None = None,
        gics_sector: str | Iterable[str] | None = None,
        doc_type: str | Iterable[str] | None = None,
        doc_period: int | Iterable[int] | None = None,
        doc_period_after: int | None = None,
        doc_period_before: int | None = None,
        source_types: Iterable[str] | None = None,
        folder_prefix: str | None = None,
        date_after: int | None = None,
        date_before: int | None = None,
    ) -> RetrievalResults:
        bm25_k = bm25_top_k or CONFIG.bm25_top_k
        vector_k = vector_top_k or CONFIG.vector_top_k
        final_k = rrf_top_k or CONFIG.rrf_top_k

        bm25_queries = self._build_query_list(query, [*(query_variants or ()), bm25_query])
        vector_queries = self._build_query_list(query, [*(query_variants or ()), vector_query])

        if getattr(self, "backend", "pickle") in VECTOR_STORE_BACKENDS:
            filter_kwargs: dict[str, Any] = {
                "source_types": source_types,
                "folder_prefix": folder_prefix,
                "date_after": date_after,
                "date_before": date_before,
            }
            if self.backend == "qdrant":
                filter_kwargs.update(
                    company=company,
                    gics_sector=gics_sector,
                    doc_type=doc_type,
                    doc_period=doc_period,
                    doc_period_after=doc_period_after,
                    doc_period_before=doc_period_before,
                )

            sparse_vectors = self.sparse_embedder.embed_queries(bm25_queries)
            bm25_lists = [
                self.store.search_sparse(vec, bm25_k, **filter_kwargs)
                for vec in sparse_vectors
            ]
            if len(vector_queries) > 1:
                if hasattr(self.embedder, "embed_queries"):
                    vectors = self.embedder.embed_queries(vector_queries)
                else:
                    vectors = self.embedder.embed_texts(vector_queries)
            else:
                vectors = [self.embedder.embed_query(vector_queries[0])]
            vector_lists = [
                self.store.search_vector(vec, vector_k, **filter_kwargs)
                for vec in vectors
            ]
            return self._fuse_chunk_rankings(
                bm25_lists,
                vector_lists,
                bm25_k,
                vector_k,
                final_k,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
            )

        has_filters = any(
            val is not None
            for val in (
                company, gics_sector, doc_type, doc_period, doc_period_after,
                doc_period_before, source_types, folder_prefix, date_after, date_before,
            )
        )
        raw_bm25_k = len(self.chunks) if has_filters else bm25_k
        raw_vector_k = len(self.chunks) if has_filters else vector_k

        bm25_index_lists = [self.bm25_search(q, raw_bm25_k) for q in bm25_queries]
        if len(vector_queries) > 1:
            vector_index_lists = self.vector_search_batch(vector_queries, raw_vector_k)
        else:
            vector_index_lists = [self.vector_search(vector_queries[0], raw_vector_k)]

        def _filter_ranking(ranking: list[tuple[int, float]], limit: int) -> list[tuple[Chunk, float]]:
            if not has_filters:
                return [(self.chunks[index], score) for index, score in ranking]
            matched: list[tuple[Chunk, float]] = []
            for index, score in ranking:
                chunk = self.chunks[index]
                if self._matches_metadata_filters(
                    chunk,
                    company=company,
                    gics_sector=gics_sector,
                    doc_type=doc_type,
                    doc_period=doc_period,
                    doc_period_after=doc_period_after,
                    doc_period_before=doc_period_before,
                    source_types=source_types,
                    folder_prefix=folder_prefix,
                    date_after=date_after,
                    date_before=date_before,
                ):
                    matched.append((chunk, score))
                    if len(matched) >= limit:
                        break
            return matched

        bm25_chunk_lists = [_filter_ranking(ranking, bm25_k) for ranking in bm25_index_lists]
        vector_chunk_lists = [_filter_ranking(ranking, vector_k) for ranking in vector_index_lists]
        return self._fuse_chunk_rankings(
            bm25_chunk_lists,
            vector_chunk_lists,
            bm25_k,
            vector_k,
            final_k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
        )

    def search(
        self,
        query: str,
        rewrite_query: dict[str, str] | list[str] | None = None,
        top_k: int | None = None,
        bm25_top_k: int | None = None,
        vector_top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        if isinstance(rewrite_query, dict):
            return self.search_with_stages(
                query=query,
                bm25_query=rewrite_query.get("keyword_query"),
                vector_query=rewrite_query.get("semantic_query"),
                bm25_top_k=bm25_top_k,
                vector_top_k=vector_top_k,
                rrf_top_k=top_k,
            ).candidates
        return self.search_with_stages(
            query=query,
            query_variants=list(rewrite_query or ()),
            bm25_top_k=bm25_top_k,
            vector_top_k=vector_top_k,
            rrf_top_k=top_k,
        ).candidates
