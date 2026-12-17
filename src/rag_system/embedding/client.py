import json
import math
import os
import time
from pathlib import Path
from typing import Iterable
from urllib import error, request

from ..config import CONFIG, normalize_model_provider
from ..http_client import urlopen_with_provider_limits

LOCAL_TORCH_PROVIDERS = {"local_torch", "local", "torch", "cuda"}

DEFAULT_API_BATCH_SIZE = 16
DEFAULT_API_TIMEOUT_SECONDS = 300
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_CLOUD_BASE_URL = "https://ollama.com"

DEFAULT_LOCAL_DEVICE = "auto"
DEFAULT_LOCAL_BATCH_SIZE = 64
# 本地 PyTorch 编码器默认最大序列长度设为 4096：
# Qwen3-Embedding-0.6B 原生支持长上下文，调高默认上限可避免 >512 Token 的财报/表格 chunk 被静默截断；
# 同时推理时采用动态 padding（padding=True），不会按 4096 浪费显存。
DEFAULT_LOCAL_MAX_LENGTH = 4096
DEFAULT_LOCAL_FP16 = True


def configure_hf_cache(hf_home: str | None = None) -> None:
    """配置 HuggingFace 本地缓存并禁用 TensorFlow，加速模型与 Tokenizer 加载。"""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    target = (hf_home or CONFIG.hf_home or "").strip()
    if target and not os.environ.get("HF_HOME") and Path(target).exists():
        os.environ["HF_HOME"] = target


def load_pretrained_local_first(loader_cls, model_name: str):
    """优先从本地 HF 缓存离线加载（秒级启动且不依赖外网），本地未命中时再联网拉取。"""
    try:
        return loader_cls.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return loader_cls.from_pretrained(model_name)


def load_embedding_tokenizer(
    model_name: str | None = None,
    hf_home: str | None = None,
):
    """
    独立加载目标 Embedding 模型的官方 HuggingFace Tokenizer。
    用途：供二级递归切分和入库前 Token 长度校验使用，保证切分统计与模型真实输入完全一致。
    """
    configure_hf_cache(hf_home)
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Loading the embedding tokenizer requires transformers. Run: pip install transformers"
        ) from exc
    resolved_model = model_name or CONFIG.embedding_model
    return load_pretrained_local_first(AutoTokenizer, resolved_model)


class OllamaEmbeddingClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        provider: str | None = None,
        batch_size: int = DEFAULT_API_BATCH_SIZE,
    ) -> None:
        self.provider = normalize_model_provider(provider or CONFIG.embedding_provider)
        self.model = model or CONFIG.embedding_model
        self.base_url = (base_url or self._default_base_url()).rstrip("/")
        self.api_key = self._default_api_key() if api_key is None else api_key
        self.batch_size = batch_size

    def embed_texts(
        self,
        texts: Iterable[str],
        progress_label: str | None = None,
        total: int | None = None,
    ) -> list[list[float]]:
        embeddings: list[list[float]] = []
        batch: list[str] = []
        embedded_count = 0
        batch_count = 0

        for text in texts:
            batch.append(text)
            if len(batch) >= self.batch_size:
                embeddings.extend(self._embed_batch(batch))
                embedded_count += len(batch)
                batch_count += 1
                self._print_progress(progress_label, embedded_count, total, batch_count)
                batch = []

        if batch:
            embeddings.extend(self._embed_batch(batch))
            embedded_count += len(batch)
            batch_count += 1
            self._print_progress(progress_label, embedded_count, total, batch_count)

        return normalize_embeddings(embeddings)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps(
            {
                "model": self.model,
                "input": texts,
            }
        ).encode("utf-8")
        req = request.Request(
            f"{self.base_url}/embeddings" if self.provider == "openai" else f"{self.base_url}/api/embed",
            data=body,
            headers=self._headers(),
            method="POST",
        )

        try:
            with urlopen_with_provider_limits(
                    req,
                    provider=self.provider,
                    timeout=DEFAULT_API_TIMEOUT_SECONDS,
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"Could not connect to {self.provider}. Check the configured URL "
                f"({self.base_url}) and model ({self.model})."
            ) from exc

        if self.provider == "openai":
            try:
                data = payload["data"]
                if sorted(item["index"] for item in data) != list(range(len(texts))):
                    raise ValueError("Invalid embedding indices")
                embeddings = [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError("Invalid OpenAI-compatible embedding response.") from exc
        else:
            embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError(f"Unexpected Ollama embedding response: {payload}")

        return embeddings

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        return headers

    def _print_progress(
        self,
        progress_label: str | None,
        embedded_count: int,
        total: int | None,
        batch_count: int,
    ) -> None:
        if not progress_label:
            return

        if total:
            percent = embedded_count / total * 100
            print(
                f"[{progress_label}] embedded {embedded_count}/{total} texts "
                f"({percent:.1f}%), batches={batch_count}",
                flush=True,
            )
        else:
            print(
                f"[{progress_label}] embedded {embedded_count} texts, batches={batch_count}",
                flush=True,
            )

    def _default_base_url(self) -> str:
        if CONFIG.embedding_base_url:
            return CONFIG.embedding_base_url
        if self.provider == "ollama_cloud":
            return DEFAULT_OLLAMA_CLOUD_BASE_URL
        if self.provider == "ollama":
            return DEFAULT_OLLAMA_BASE_URL
        return ""

    def _default_api_key(self) -> str:
        return CONFIG.embedding_api_key


class LocalTorchEmbeddingClient:
    """Local PyTorch/Transformers embedding client with CUDA FP16 batching."""

    def __init__(
        self,
        model: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        fp16: bool | None = None,
        pooling: str | None = None,
        hf_home: str | None = None,
    ) -> None:
        configure_hf_cache(hf_home)
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "LocalTorchEmbeddingClient requires torch and transformers."
            ) from exc

        self._torch = torch
        self.provider = "local_torch"
        self.model = model or CONFIG.embedding_model
        requested_device = (device or DEFAULT_LOCAL_DEVICE).strip().lower()
        if requested_device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = requested_device

        self.batch_size = batch_size or DEFAULT_LOCAL_BATCH_SIZE
        # 编码器硬截断上限默认 4096；即使外部传入更长文本，也在 tokenizer 侧受此上限保护
        self.max_length = max_length or DEFAULT_LOCAL_MAX_LENGTH
        # CUDA 下默认开启 FP16 半精度推理，显存减半且显著提升吞吐
        self.fp16 = (DEFAULT_LOCAL_FP16 if fp16 is None else fp16) and self.device.startswith("cuda")
        self.pooling = pooling or self._default_pooling(self.model)

        # 加载与目标模型严格一致的官方 Tokenizer
        self.tokenizer = load_pretrained_local_first(AutoTokenizer, self.model)
        if self.pooling == "last_token":
            # Qwen3-Embedding 等 Decoder 架构模型取最后一个有效 token 作为句向量，
            # 因此必须设为左填充（left padding），确保批量推理时序列末位对齐
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        self.encoder = load_pretrained_local_first(AutoModel, self.model)
        self.encoder.eval()
        self.encoder.to(self.device)
        if self.fp16:
            self.encoder.half()

        self.embedding_dim = int(self.encoder.config.hidden_size)
        # 记录模型自身配置的最大位置长度，便于入库阶段双保险校验
        self.model_max_length = int(
            getattr(self.encoder.config, "max_position_embeddings", self.max_length)
            or self.max_length
        )

    def count_tokens(self, text: str, *, add_special_tokens: bool = False) -> int:
        """使用当前 Embedding 模型的官方 Tokenizer 统计精确 Token 数。"""
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))

    @staticmethod
    def _default_pooling(model_name: str) -> str:
        lower = model_name.lower()
        if "qwen3-embedding" in lower or "qwen3_embedding" in lower:
            return "last_token"
        if "bge" in lower:
            return "cls"
        return "mean"

    def format_query(self, query: str) -> str:
        lower_model = self.model.lower()
        if "qwen3-embedding" in lower_model or "qwen3_embedding" in lower_model:
            if query.startswith("Instruct:"):
                return query
            return (
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
                f"Query:{query}"
            )
        if "bge-" in lower_model and "v1.5" in lower_model and "m3" not in lower_model:
            return f"Represent this sentence for searching relevant passages: {query}"
        return query

    def embed_texts(
        self,
        texts: Iterable[str],
        progress_label: str | None = None,
        total: int | None = None,
    ) -> list[list[float]]:
        """
        以 Batch 方式批量生成稠密向量。
        优化说明：将本批文本按字符长度排序后再分 Batch 推理，最后按原索引还原顺序，
        可大幅减少同一 Batch 内长短不一导致的 Padding 算力与显存浪费。
        """
        text_list = list(texts)
        if not text_list:
            return []

        effective_total = total if total is not None else len(text_list)
        # 按文本长度升序排列，使同一 Batch 内的序列长度尽量接近，避免少量长块拖大整批显存
        sorted_indices = sorted(range(len(text_list)), key=lambda i: len(text_list[i]))
        embeddings: list[list[float] | None] = [None] * len(text_list)
        embedded_count = 0
        batch_count = 0
        started = time.perf_counter()

        for start in range(0, len(sorted_indices), self.batch_size):
            batch_indices = sorted_indices[start:start + self.batch_size]
            batch_texts = [text_list[i] for i in batch_indices]
            batch_vectors = self._embed_batch(batch_texts)
            for idx, vec in zip(batch_indices, batch_vectors):
                embeddings[idx] = vec
            embedded_count += len(batch_indices)
            batch_count += 1
            self._print_progress(progress_label, embedded_count, effective_total, batch_count, started)

        return [vec for vec in embeddings if vec is not None]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([self.format_query(query)])[0]

    def embed_queries(self, queries: Iterable[str]) -> list[list[float]]:
        formatted = [self.format_query(query) for query in queries]
        return self.embed_texts(formatted) if formatted else []

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """对单个 Batch 执行 Tokenizer 编码 -> 前向传播 -> 池化 -> L2 归一化。"""
        torch = self._torch
        # 动态 padding=True 仅填充到当前 Batch 最长序列；truncation=True 防止异常超长文本触发显存崩溃
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device, non_blocking=True) for key, value in encoded.items()}

        with torch.inference_mode():
            if self.fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.encoder(**encoded)
            else:
                outputs = self.encoder(**encoded)

            hidden = outputs.last_hidden_state
            if self.pooling == "last_token":
                # Qwen3-Embedding 专用：取每个样本最后一个有效非 pad token 的隐状态
                mask = encoded["attention_mask"]
                if bool((mask[:, -1].sum() == mask.shape[0]).item()):
                    pooled = hidden[:, -1]
                else:
                    seq_lens = mask.sum(dim=1) - 1
                    pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_lens]
            elif self.pooling == "cls":
                # BGE 系列专用：取序列首位的 [CLS] 向量
                pooled = hidden[:, 0]
            else:
                # 通用模型：对有效 token 做掩码平均池化（Mean Pooling）
                mask = encoded["attention_mask"].unsqueeze(-1).type_as(hidden)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            # L2 单位向量归一化：确保与 Qdrant Distance.COSINE 语义相似度计算一致
            normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            return normalized.cpu().tolist()

    def _print_progress(
        self,
        progress_label: str | None,
        embedded_count: int,
        total: int | None,
        batch_count: int,
        started: float,
    ) -> None:
        if not progress_label:
            return
        elapsed = max(time.perf_counter() - started, 1e-6)
        rate = embedded_count / elapsed
        if total:
            percent = embedded_count / total * 100
            print(
                f"[{progress_label}] embedded {embedded_count}/{total} texts "
                f"({percent:.1f}%), batches={batch_count}, {rate:.1f} texts/s ({self.device})",
                flush=True,
            )
        else:
            print(
                f"[{progress_label}] embedded {embedded_count} texts, "
                f"batches={batch_count}, {rate:.1f} texts/s ({self.device})",
                flush=True,
            )


class FastEmbedSparseClient:
    """
    基于 fastembed 的稀疏向量编码器（默认模型 Qdrant/bm25）。
    设计说明：
    - 文档侧输出 BM25 词项频率稀疏向量（indices=词项哈希ID, values=TF 权重）；
    - 入库 Qdrant 时配合 SparseVectorParams(modifier=Modifier.IDF)，由 Qdrant 自动维护全库 IDF；
    - 从而在同一个 Qdrant Collection 内同时支撑稠密向量检索与 BM25 关键词检索。
    """

    def __init__(
        self,
        model: str | None = None,
        cache_dir: str | None = None,
        batch_size: int = 256,
    ) -> None:
        configure_hf_cache()
        try:
            from fastembed import SparseTextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "FastEmbedSparseClient requires fastembed>=0.4.0. Run: pip install fastembed"
            ) from exc

        self.model = model or CONFIG.embedding_sparse_model
        self.batch_size = batch_size
        resolved_cache = cache_dir
        if resolved_cache is None:
            hf_root = (os.environ.get("HF_HOME") or CONFIG.hf_home or "").strip()
            if hf_root and Path(hf_root).exists():
                resolved_cache = str(Path(hf_root) / "fastembed")
        self._encoder = SparseTextEmbedding(model_name=self.model, cache_dir=resolved_cache)

    @staticmethod
    def _to_pair(sparse_vec) -> tuple[list[int], list[float]]:
        return (
            [int(i) for i in sparse_vec.indices.tolist()],
            [float(v) for v in sparse_vec.values.tolist()],
        )

    def embed_texts(
        self,
        texts: Iterable[str],
        batch_size: int | None = None,
    ) -> list[tuple[list[int], list[float]]]:
        text_list = list(texts)
        if not text_list:
            return []
        return [
            self._to_pair(vec)
            for vec in self._encoder.embed(text_list, batch_size=batch_size or self.batch_size)
        ]

    def embed_query(self, query: str) -> tuple[list[int], list[float]]:
        if not query.strip():
            return ([], [])
        return self._to_pair(next(iter(self._encoder.query_embed(query))))

    def embed_queries(self, queries: Iterable[str]) -> list[tuple[list[int], list[float]]]:
        query_list = list(queries)
        if not query_list:
            return []
        return [
            ([], []) if not q.strip() else vec
            for q, vec in zip(
                query_list,
                (self._to_pair(v) for v in self._encoder.query_embed(query_list)),
            )
        ]


def create_sparse_embedding_client(
    model: str | None = None,
    cache_dir: str | None = None,
    batch_size: int = 256,
) -> FastEmbedSparseClient:
    return FastEmbedSparseClient(model=model, cache_dir=cache_dir, batch_size=batch_size)


def create_embedding_client(
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
) -> OllamaEmbeddingClient | LocalTorchEmbeddingClient:
    """根据配置创建稠密向量编码客户端，默认走本地 PyTorch 推理（batch_size 来自 RagConfig）。"""
    selected_provider = normalize_model_provider(provider or CONFIG.embedding_provider)
    if selected_provider in LOCAL_TORCH_PROVIDERS:
        return LocalTorchEmbeddingClient(
            model=model,
            batch_size=batch_size or CONFIG.embedding_batch_size,
            max_length=max_length,
        )
    return OllamaEmbeddingClient(
        model=model,
        base_url=base_url,
        api_key=api_key,
        provider=selected_provider,
        batch_size=batch_size or DEFAULT_API_BATCH_SIZE,
    )


def normalize_embeddings(matrix: list[list[float]]) -> list[list[float]]:
    normalized: list[list[float]] = []
    for vector in matrix:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            normalized.append(vector)
        else:
            normalized.append([value / norm for value in vector])

    return normalized
