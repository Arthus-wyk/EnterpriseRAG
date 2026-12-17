from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import math
import time
from urllib import error, request

from ..config import CONFIG
from ..embedding.client import configure_hf_cache, load_pretrained_local_first
from ..models import Chunk


@dataclass
class RerankResult:
    chunk: Chunk
    retrieval_score: float
    rerank_score: float
    final_score: float
    calibrated_score: float = 0.0


class _TransformersCrossEncoder:
    """Lightweight CUDA-capable cross-encoder fallback when FlagEmbedding is absent."""

    def __init__(self, model_name: str, use_fp16: bool, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self.max_length = max_length
        self.tokenizer = load_pretrained_local_first(AutoTokenizer, model_name)
        self.model = load_pretrained_local_first(AutoModelForSequenceClassification, model_name)
        self.model.eval()
        self.model.to(self.device)
        if self.use_fp16:
            self.model.half()

    def compute_score(self, pairs: list[list[str]], batch_size: int = 8) -> list[float]:
        torch = self._torch
        scores: list[float] = []
        for start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[start:start + batch_size]
            encoded = self.tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device, non_blocking=True) for key, value in encoded.items()}
            with torch.inference_mode():
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self.model(**encoded).logits
                else:
                    logits = self.model(**encoded).logits
                batch_scores = logits.squeeze(-1).float().cpu().tolist()
                if isinstance(batch_scores, float):
                    scores.append(batch_scores)
                else:
                    scores.extend(float(s) for s in batch_scores)
        return scores


class _ApiReranker:
    """OpenAI/SiliconFlow/Jina-compatible `/rerank` HTTP client with retry on 429/5xx."""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str = "",
        timeout: int = 60,
        max_retries: int = 3,
    ) -> None:
        base = base_url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            raise ValueError(f"Invalid RERANK_BASE_URL: {base_url!r}")
        self.model_name = model_name
        self.endpoint = base if base.endswith("/rerank") else f"{base}/rerank"
        self.api_key = api_key.strip()
        self.timeout = max(1, int(timeout))
        self.max_retries = max(0, int(max_retries))

    def _open(self, req: request.Request):
        if any(host in req.full_url.lower() for host in ("127.0.0.1", "localhost")):
            return request.build_opener(request.ProxyHandler({})).open(req, timeout=self.timeout)
        return request.urlopen(req, timeout=self.timeout)

    def compute_score(self, pairs: list[list[str]], batch_size: int = 16) -> list[float]:
        if not pairs:
            return []
        query = pairs[0][0]
        documents = [doc for _q, doc in pairs]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(
            {
                "model": self.model_name,
                "query": query,
                "documents": documents,
                "return_documents": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        attempts = self.max_retries + 1
        payload: dict | None = None
        for attempt in range(attempts):
            req = request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with self._open(req) as resp:
                    payload = json.load(resp)
                break
            except error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="ignore")
                retryable = exc.code in {429, 500, 502, 503, 504}
                if not retryable or attempt >= attempts - 1:
                    raise RuntimeError(
                        f"Rerank API request failed with HTTP {exc.code} at {self.endpoint} "
                        f"(model={self.model_name}): {details}"
                    ) from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = 2.0 * (2 ** attempt)
                if retry_after:
                    try:
                        delay = max(0.0, float(retry_after))
                    except ValueError:
                        pass
                time.sleep(delay)
            except (error.URLError, TimeoutError, http.client.IncompleteRead, http.client.RemoteDisconnected) as exc:
                if attempt >= attempts - 1:
                    raise RuntimeError(
                        f"Rerank API connection failed at {self.endpoint} (model={self.model_name}): {exc}"
                    ) from exc
                time.sleep(2.0 * (2 ** attempt))

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            raise RuntimeError(f"Unexpected Rerank API response from {self.endpoint}: {payload}")

        scores = [0.0] * len(documents)
        for item in results:
            if not isinstance(item, dict) or "index" not in item:
                continue
            idx = int(item["index"])
            if 0 <= idx < len(scores):
                raw_score = item.get("relevance_score", item.get("score", 0.0))
                scores[idx] = float(raw_score)
        return scores


class BGEReranker:
    """
    使用 BGE reranker 对第一轮检索结果进行重排序。
    配置了 RERANK_BASE_URL 时优先走远程 `/rerank` API（如 SiliconFlow / Jina / vLLM）；
    否则优先使用本地 FlagEmbedding，未安装时回退到 transformers 本地 CUDA 推理。
    """

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = 16,
        use_fp16: bool | None = None,
        rerank_weight: float = 1,
        retrieval_weight: float = 0,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: int | None = None,
    ) -> None:
        self.model_name = model_name or CONFIG.rerank_model
        self.batch_size = batch_size
        self.rerank_weight = rerank_weight
        self.retrieval_weight = retrieval_weight

        effective_base_url = (CONFIG.rerank_base_url if base_url is None else base_url).strip()
        effective_api_key = (CONFIG.rerank_api_key if api_key is None else api_key).strip()
        effective_timeout = CONFIG.rerank_timeout_seconds if timeout is None else timeout

        if effective_base_url:
            self.reranker = _ApiReranker(
                model_name=self.model_name,
                base_url=effective_base_url,
                api_key=effective_api_key,
                timeout=effective_timeout,
            )
            self.backend = "api"
            return

        configure_hf_cache()
        if use_fp16 is None:
            use_fp16 = self._has_cuda()

        try:
            from FlagEmbedding import FlagReranker

            self.reranker = FlagReranker(
                self.model_name,
                use_fp16=use_fp16,
            )
            self.backend = "flag_embedding"
        except ImportError:
            self.reranker = _TransformersCrossEncoder(
                self.model_name,
                use_fp16=use_fp16,
            )
            self.backend = "transformers"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 5,
        *,
        min_score: float | None = None,
        cliff_ratio: float | None = None,
        protect_top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not query.strip():
            return candidates[:top_k]

        if not candidates:
            return []

        rerank_results = self.rerank_with_details(
            query,
            candidates,
            top_k=top_k,
            min_score=min_score,
            cliff_ratio=cliff_ratio,
            protect_top_k=protect_top_k,
        )
        return [
            (item.chunk, item.calibrated_score if self.retrieval_weight == 0 else item.final_score)
            for item in rerank_results
        ]

    def rerank_with_details(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 5,
        *,
        min_score: float | None = None,
        cliff_ratio: float | None = None,
        protect_top_k: int | None = None,
    ) -> list[RerankResult]:
        if not candidates:
            return []
        if not query.strip():
            return [
                RerankResult(
                    chunk=chunk,
                    retrieval_score=float(score),
                    rerank_score=0.0,
                    final_score=float(score),
                    calibrated_score=0.0,
                )
                for chunk, score in candidates[:top_k]
            ]

        pairs = [
            [query, self._format_chunk(chunk)]
            for chunk, _retrieval_score in candidates
        ]
        scores = self.reranker.compute_score(pairs, batch_size=self.batch_size)
        scores = self._normalize_scores(scores)
        rerank_results = self._build_rerank_results(candidates, scores)[:top_k]
        return self._filter_by_score(
            rerank_results,
            min_score=min_score,
            cliff_ratio=cliff_ratio,
            protect_top_k=protect_top_k,
        )

    @staticmethod
    def _sigmoid(score: float) -> float:
        if score >= 0.0:
            z = math.exp(-score)
            return 1.0 / (1.0 + z)
        z = math.exp(score)
        return z / (1.0 + z)

    def _calibrate_scores(self, raw_scores: list[float]) -> list[float]:
        if not raw_scores:
            return []
        # Local cross-encoders emit unbounded logits; /rerank APIs typically emit [0, 1] probabilities.
        use_sigmoid = getattr(self, "backend", None) != "api" or any(s < 0.0 or s > 1.0 for s in raw_scores)
        if use_sigmoid:
            return [self._sigmoid(float(s)) for s in raw_scores]
        return [max(0.0, min(1.0, float(s))) for s in raw_scores]

    def _to_relevance_probs(self, rerank_results: list[RerankResult]) -> list[float]:
        return self._calibrate_scores([item.rerank_score for item in rerank_results])

    def _filter_by_score(
        self,
        rerank_results: list[RerankResult],
        *,
        min_score: float | None = None,
        cliff_ratio: float | None = None,
        protect_top_k: int | None = None,
    ) -> list[RerankResult]:
        if not rerank_results or (min_score is None and cliff_ratio is None):
            return rerank_results

        abs_floor = float(min_score) if min_score is not None and min_score > 0.0 else None
        rel_ratio = float(cliff_ratio) if cliff_ratio is not None and cliff_ratio > 0.0 else None
        if abs_floor is None and rel_ratio is None:
            return rerank_results

        protect_k = max(
            1,
            int(CONFIG.agent_rerank_protect_top_k if protect_top_k is None else protect_top_k),
        )
        probs = self._to_relevance_probs(rerank_results)
        kept: list[RerankResult] = []
        top_prob: float | None = None
        for item, prob in zip(rerank_results, probs):
            if abs_floor is not None and prob < abs_floor:
                continue
            if top_prob is None:
                top_prob = prob
                kept.append(item)
                continue
            # Top-protect_k (default Top-2) are exempt from relative cliff_ratio cutoff.
            if len(kept) >= protect_k and rel_ratio is not None and top_prob > 0.0 and prob < top_prob * rel_ratio:
                break
            kept.append(item)
        return kept

    def _format_chunk(self, chunk: Chunk) -> str:
        text = getattr(chunk, "text", "")
        if text.lstrip().startswith("[Doc: "):
            return text
        metadata = getattr(chunk, "metadata", {}) or {}
        title = metadata.get("title", "")
        source_type = metadata.get("source_type", "")
        folder_path = metadata.get("folder_path", "")
        relative_path = metadata.get("source_relative_path", "")

        parts = [
            f"Title: {title}" if title else "",
            f"Source_type: {source_type}" if source_type else "",
            f"Folder: {folder_path}" if folder_path else "",
            f"Path: {relative_path}" if relative_path else "",
            f"Text: {text}" if text else "",
        ]

        return "\n".join(part for part in parts if part.strip())

    def _build_rerank_results(
        self,
        candidates: list[tuple[Chunk, float]],
        rerank_scores: list[float],
    ) -> list[RerankResult]:
        retrieval_scores = [float(score) for _chunk, score in candidates]
        normalized_retrieval_scores = self._minmax_scores(retrieval_scores)
        normalized_rerank_scores = self._minmax_scores(rerank_scores)
        calibrated_scores = self._calibrate_scores(rerank_scores)

        rerank_results: list[RerankResult] = []
        for index, ((chunk, retrieval_score), rerank_score) in enumerate(
            zip(candidates, rerank_scores)
        ):
            final_score = (
                self.rerank_weight * normalized_rerank_scores[index]
                + self.retrieval_weight * normalized_retrieval_scores[index]
            )
            rerank_results.append(
                RerankResult(
                    chunk=chunk,
                    retrieval_score=float(retrieval_score),
                    rerank_score=float(rerank_score),
                    final_score=float(final_score),
                    calibrated_score=float(calibrated_scores[index]),
                )
            )

        rerank_results.sort(key=lambda item: (item.final_score, item.calibrated_score), reverse=True)
        return rerank_results

    def _minmax_scores(self, scores: list[float]) -> list[float]:
        if not scores:
            return []

        minimum = min(scores)
        maximum = max(scores)
        if maximum == minimum:
            return [1.0 for _score in scores]

        return [
            (score - minimum) / (maximum - minimum)
            for score in scores
        ]

    def _normalize_scores(self, scores: object) -> list[float]:
        if isinstance(scores, (float, int)):
            return [float(scores)]

        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        return [float(score) for score in scores]

    def _has_cuda(self) -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False
