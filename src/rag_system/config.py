from dataclasses import dataclass
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def normalize_model_provider(value: str) -> str:
    return value.strip().lower().replace("-", "_")


@dataclass(frozen=True)
class RagConfig:
    # 1. LLM 对话与生成模型配置
    llm_provider: str = normalize_model_provider(os.getenv("LLM_PROVIDER", "openai"))
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "granite4.1:8b")
    llm_timeout_seconds: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))

    # 2. Embedding 向量化模型配置（稠密向量 + 稀疏 BM25 向量）
    #    - embedding_provider: 默认 local_torch 本地推理，避免外网延迟并可直接复用官方 Tokenizer
    #    - embedding_model: 默认 Qwen3-Embedding-0.6B，支持长上下文与高精度语义检索
    #    - embedding_sparse_model: 默认 Qdrant/bm25，与 Qdrant 服务端 IDF 配合实现原生 BM25 稀疏检索
    embedding_provider: str = normalize_model_provider(
        os.getenv("EMBEDDING_PROVIDER") or os.getenv("MODEL_PROVIDER", "local_torch")
    )
    embedding_model: str = (
        os.getenv("EMBEDDING_MODEL")
        or os.getenv("LOCAL_EMBED_MODEL")
        or "Qwen/Qwen3-Embedding-0.6B"
    )
    embedding_sparse_model: str = (
        os.getenv("EMBEDDING_SPARSE_MODEL")
        or os.getenv("SPARSE_EMBED_MODEL")
        or "Qdrant/bm25"
    )
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL", "")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "")
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
    # 入库校验允许的单块最大 Token 上限（默认 1024）：
    # 留出足够裕量容纳 800 Token 正文 + 标题/元数据前缀，同时防止极端长块拖慢显存或超模
    embedding_max_length: int = int(os.getenv("EMBEDDING_MAX_LENGTH", "1024"))
    hf_home: str = os.getenv("HF_HOME", "D:/HuggingFace_Cache")

    # 3. Rerank 重排模型配置
    rerank_enabled: bool = env_bool("RERANK_ENABLED", True)
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-large")
    rerank_base_url: str = os.getenv("RERANK_BASE_URL", "")
    rerank_api_key: str = os.getenv("RERANK_API_KEY", "")
    rerank_timeout_seconds: int = int(os.getenv("RERANK_TIMEOUT_SECONDS", "60"))

    # 4. 向量数据库配置（入库主链路默认且聚焦 Qdrant）
    vector_store: str = normalize_model_provider(
        os.getenv("VECTOR_STORE") or os.getenv("INDEX_BACKEND", "qdrant")
    )
    # QDRANT_URL 为空时使用本地磁盘嵌入式模式（qdrant_path）；配置 URL（如 http://127.0.0.1:6333）时连接远程服务
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    qdrant_path: Path = Path(os.getenv("QDRANT_PATH", str(PROJECT_ROOT / ".qdrant_data")))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "enterprise_rag_chunks")
    qdrant_batch_size: int = int(os.getenv("QDRANT_BATCH_SIZE", "256"))
    # 远程 Qdrant 服务模式下的企业级通信与 HNSW 索引参数：
    # - prefer_grpc=True：走 6334 端口 gRPC 提升批量 Upsert 与并发检索吞吐
    # - hnsw_m=16, hnsw_ef_construct=200：提高 HNSW 建图召回质量（对齐 Milvus 配置）
    # - hnsw_ef_search=128：检索时动态候选队列下限（实际取 max(hnsw_ef_search, top_k * 2)）
    qdrant_prefer_grpc: bool = env_bool("QDRANT_PREFER_GRPC", True)
    qdrant_timeout: float = float(os.getenv("QDRANT_TIMEOUT", "60"))
    qdrant_hnsw_m: int = int(os.getenv("QDRANT_HNSW_M", "16"))
    qdrant_hnsw_ef_construct: int = int(os.getenv("QDRANT_HNSW_EF_CONSTRUCT", "200"))
    qdrant_hnsw_ef_search: int = int(os.getenv("QDRANT_HNSW_EF_SEARCH", "128"))

    # 5. 数据目录、元数据映射文件与 Token 级切分参数
    raw_data_dir: Path = Path(os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "all_documents")))
    doc_metadata_file: Path = Path(
        os.getenv(
            "DOC_METADATA_FILE",
            r"D:\Python_Program\financebench\data\financebench_document_information.jsonl",
        )
    )
    # 以下切分参数均按目标 Embedding 模型的官方 Tokenizer 统计（单位：Token）：
    # - chunk_size=800：单块目标上限（含前缀预算），兼顾财报大表完整性与语义聚焦
    # - min_chunk_size=120：一级标题切分后的动态合并下限，避免短小节碎块过多
    # - chunk_overlap=100：二级递归切分相邻块的重叠 Token 数，减少跨块语义断裂
    # - min_chunk_tokens=20：入库前剔除无效碎片块的正文 Token 下限
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    min_chunk_size: int = int(os.getenv("MIN_CHUNK_SIZE", "120"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    min_chunk_tokens: int = int(os.getenv("MIN_CHUNK_TOKENS", "20"))
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "50"))
    vector_top_k: int = int(os.getenv("VECTOR_TOP_K", "50"))
    rrf_top_k: int = int(os.getenv("RRF_TOP_K", "30"))
    rrf_bm25_weight: float = float(os.getenv("RRF_BM25_WEIGHT", "0.25"))
    rrf_vector_weight: float = float(os.getenv("RRF_VECTOR_WEIGHT", "0.75"))
    context_top_k: int = int(os.getenv("CONTEXT_TOP_K", "10"))
    agent_search_top_k: int = int(os.getenv("AGENT_SEARCH_TOP_K", "5"))
    # Calibrated [0, 1] rerank relevance cutoffs for Agent searches:
    # - agent_rerank_min_score: absolute floor (0 disables)
    # - agent_rerank_cliff_ratio: relative cliff cutoff vs top-1 score (0 disables), applied after protect_top_k
    # - agent_rerank_protect_top_k: top-K results exempt from relative cliff_ratio cutoff
    agent_rerank_min_score: float = float(os.getenv("AGENT_RERANK_MIN_SCORE", "0.15"))
    agent_rerank_cliff_ratio: float = float(os.getenv("AGENT_RERANK_CLIFF_RATIO", "0.25"))
    agent_rerank_protect_top_k: int = int(os.getenv("AGENT_RERANK_PROTECT_TOP_K", "2"))
    # Four-stage Agentic RAG state-machine thresholds, budgets, and timeouts:
    agent_l1_fast_path_score: float = float(os.getenv("AGENT_L1_FAST_PATH_SCORE", "0.85"))
    agent_search_deadline_seconds: float = float(os.getenv("AGENT_SEARCH_DEADLINE_SECONDS", "50"))
    agent_total_deadline_seconds: float = float(os.getenv("AGENT_TOTAL_DEADLINE_SECONDS", "95"))
    agent_final_max_chunks: int = int(os.getenv("AGENT_FINAL_MAX_CHUNKS", "14"))
    agent_final_max_tokens: int = int(os.getenv("AGENT_FINAL_MAX_TOKENS", "12000"))
    agent_plan_timeout_seconds: int = int(os.getenv("AGENT_PLAN_TIMEOUT_SECONDS", "20"))
    agent_judge_timeout_seconds: int = int(os.getenv("AGENT_JUDGE_TIMEOUT_SECONDS", "25"))
    agent_final_timeout_seconds: int = int(os.getenv("AGENT_FINAL_TIMEOUT_SECONDS", "75"))
    agent_followup_top_k: int = int(os.getenv("AGENT_FOLLOWUP_TOP_K", "4"))
    # On-demand extractive sentence/block compression in Stage 4 (reuses retriever.embedder):
    agent_extractive_compression: bool = env_bool("AGENT_EXTRACTIVE_COMPRESSION", True)
    agent_compress_min_sim: float = float(os.getenv("AGENT_COMPRESS_MIN_SIM", "0.40"))
    agent_compress_window: int = int(os.getenv("AGENT_COMPRESS_WINDOW", "1"))
    agent_max_searches: int = int(os.getenv("AGENT_MAX_SEARCHES", "3"))
    agent_max_iterations: int = int(os.getenv("AGENT_MAX_ITERATIONS", "10"))
    agent_max_sub_queries: int = int(os.getenv("AGENT_MAX_SUB_QUERIES", "3"))
    agent_history_messages_to_keep: int = int(os.getenv("AGENT_HISTORY_MESSAGES_TO_KEEP", "4"))
    agent_base_token_threshold: int = int(os.getenv("AGENT_BASE_TOKEN_THRESHOLD", "6000"))
    agent_token_growth_factor: float = float(os.getenv("AGENT_TOKEN_GROWTH_FACTOR", "0.9"))
    agent_surrounding_max_span: int = int(os.getenv("AGENT_SURROUNDING_MAX_SPAN", "6"))

    # 6. PDF 转 Markdown 清洗与本地 OCR 配置
    pdf_markdown_dir: Path = Path(os.getenv("PDF_MARKDOWN_DIR", str(PROJECT_ROOT / "markdown_docs")))
    pdf_overwrite: bool = env_bool("PDF_OVERWRITE", False)
    pdf_header_footer: bool = env_bool("PDF_HEADER_FOOTER", False)
    pdf_page_separators: bool = env_bool("PDF_PAGE_SEPARATORS", True)
    pdf_ignore_images: bool = env_bool("PDF_IGNORE_IMAGES", True)
    pdf_merge_cross_page_paragraphs: bool = env_bool("PDF_MERGE_CROSS_PAGE_PARAGRAPHS", True)
    pdf_workers: int = max(1, int(os.getenv("PDF_WORKERS", "2")))

    ocr_enabled: bool = env_bool("OCR_ENABLED", True)
    ocr_engine: str = normalize_model_provider(os.getenv("OCR_ENGINE", "rapidocr"))
    ocr_dpi: int = int(os.getenv("OCR_DPI", "200"))
    ocr_lang: str = os.getenv("OCR_LANG", "ch")
    ocr_use_gpu: bool = env_bool("OCR_USE_GPU", False)
    ocr_min_chars: int = int(os.getenv("OCR_MIN_CHARS", "40"))
    ocr_min_image_area_ratio: float = float(os.getenv("OCR_MIN_IMAGE_AREA_RATIO", "0.70"))


CONFIG = RagConfig()
