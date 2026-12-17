# EnterpriseRAG-Bench

面向企业级长文档与金融财报（FinanceBench SEC 10-K / 10-Q / 8-K / Earnings Release 及多源企业知识库）的端到端 **Agentic RAG 系统与可观测评测基准（Evaluation Harness）**。

项目覆盖从 **PDF 解析清洗 → 结构感知 Token 级切分 → Qdrant/Milvus 混合向量索引 → 加权 RRF 融合与重排保护 → 4 阶段确定性 Agent 状态机 → 细粒度评测归因** 的完整工程闭环，并在 FinanceBench 全量 150 题（102,700 chunks）上完成了架构演进与量化验证。

---

## 核心特性

- **PDF 转 Markdown 与扫描页按需 OCR（`ingestion/`）**：基于 PyMuPDF 多进程批量解析，支持页眉页脚与页码去噪、跨页段落自动拼接、页码注释溯源（`<!-- page: N -->`），并通过“有效字符数 + 图像面积占比”双指标自动识别扫描件，按需延迟加载本地 RapidOCR / PaddleOCR。
- **五阶段结构化切分流水线（`chunking/`）**：专为长财报与技术文档设计——保护代码块、公式块、Markdown 表格与图文块不被撕裂；维护 6 级标题路径并剔除目录（TOC）；同级短节动态合并（绝不越级）；使用目标 Embedding 模型官方 Tokenizer 做二级递归切分，超大表格按行切分并自动复写表头；注入 `[Doc | Company | Period | Type | Section]` 上下文前缀与元数据。
- **双路混合向量存储与断点续传（`indexing/`）**：
  - 默认基于 **Qdrant**（支持本地磁盘嵌入式与 Docker gRPC Standalone 服务），单 Collection 内同时管理稠密语义向量（默认 `Qwen/Qwen3-Embedding-0.6B`）与稀疏 BM25 向量（`Qdrant/bm25` + 服务端原生 `Modifier.IDF`），支持元数据 Payload 过滤索引、UUID5 幂等覆盖及 SQLite 配置指纹断点续传。
  - 同时兼容 **Milvus Standalone** 与本地 **HNSW + Pickle** 后端。
- **加权 RRF + 重排保护 + 本地抽取式压缩（`retrieval/`）**：BM25 与稠密向量加权 RRF 融合（`0.25 / 0.75`），结合 `BGE Reranker`（本地 Cross-Encoder 或远程 HTTP API）校准分截断与头部保护（`protect_top_k=2`）；超上下文预算时使用本地向量模型进行毫秒级句/块级抽取式压缩，完整保留表格与代码块。
- **4 阶段确定性 Agentic RAG 状态机（`generation/`）**：将编排控制权从开放式 ReAct 循环收归确定性状态机，解决预算耗尽导致的 `<tool_call>` 协议泄漏与思考模型长尾延迟问题，支持单轮问答、多轮交互会话与歧义澄清。
- **可观测评测与诊断 Harness（`evaluation/`）**：支持 `retrieval_only` / `rag` / `agent` 三种模式；内置文档级与页级召回、MRR、Rerank Drop、原子事实与 FinanceBench 标准 LLM-as-a-Judge / Lexical 评分、语义+正则分层拒答检测、错误归因（Failure Taxonomy）、断点续跑（`--resume`）与双实验横向对比（`harness --compare`）。

---

## 系统架构

### 1. 离线入库与在线检索全链路

```mermaid
flowchart LR
    A["原始文档<br/>PDF / Markdown / 多源企业文档"] --> B["PDF 清洗与按需 OCR<br/>pdf_cleaner.py"]
    B --> C["五阶段结构化切分<br/>原子块保护 · 表头复写 · Tokenizer 递归"]
    C --> D["双路向量化<br/>Dense (Qwen3-Embedding)<br/>Sparse (Qdrant/bm25)"]
    D --> E[("Qdrant 混合向量库<br/>Cosine + Modifier.IDF<br/>Payload 过滤索引")]
    E --> F["加权 RRF 融合 + BGE 重排<br/>cliff_ratio=0.25 · protect_top_k=2"]
    F --> G["4 阶段 Agentic RAG 状态机"]
    G --> H["Evaluation Harness<br/>召回 · 准确度 · 忠实度 · 错误归因"]
```

### 2. 4 阶段确定性 Agent 状态机

```mermaid
flowchart LR
    S1["Stage 1: 难度分级与规划<br/>L1 / L2 / L3 + gics_sector<br/>(enable_thinking=False)"] --> S2["Stage 2: 并发多路检索<br/>ThreadPoolExecutor<br/>Quota-Reserved Merge"]
    S2 -->|"L1 且 Top-1 ≥ 0.85<br/>(Fast Path)"| S4["Stage 4: 证据策展与无工具合成<br/>本地抽取式压缩 + 同文档顺序重排<br/>(tools=None, enable_thinking=True)<br/>+ 3 级优雅降级"]
    S2 -->|"L2 / L3 或低置信"| S3["Stage 3: 充分性裁判与有界补搜<br/>补搜 / read_surrounding_chunks<br/>(enable_thinking=False)<br/>轮次上限 + 墙钟 Deadline"]
    S3 --> S4
```

- **Stage 1（规划）**：关闭深度思考，以严格 JSON 判定难度等级并映射至 `DifficultyProfile`（`L1` 单跳 / `L2` 对比 / `L3` 多维分析），提取可选 `gics_sector` 过滤条件。
- **Stage 2（检索）**：`ThreadPoolExecutor` 并发检索各子问题，按配额公平合并进全局证据池（Quota-Reserved Merge），避免单一子查询挤占上下文。
- **Stage 3（裁判）**：高置信 `L1` 直通 Stage 4；其余进入轻量裁判决定是否补充检索或读取同文档邻近页（`read_surrounding_chunks`），受最大补搜轮次与墙钟时间双重硬停止保护。
- **Stage 4（合成）**：按需本地向量抽取式压缩并按 `(doc_id, chunk_index)` 还原阅读顺序；以 `tools=None` 调用纯文本推理模型并仅在此阶段开启 `enable_thinking=True`，物理杜绝 `<tool_call>` 泄漏，内置 3 级超时/异常降级。

---

## FinanceBench 评测结果

基于 **FinanceBench 开源全量 150 题**（`metrics-generated` / `domain-relevant` / `novel-generated` 各 50 题）、Qdrant 向量库 **102,700 chunks** 的两轮全量评测对比（详细复盘见 [`doc/interview_rag_agent_and_judge_evolution.md`](doc/interview_rag_agent_and_judge_evolution.md)）：

| 指标 | 旧版 ReAct 循环 ([`12/13`](eval_results/20261213_213530_016d78c1.summary.json)) | 新版 4 阶段状态机 ([`12/16`](eval_results/20261216_181601_d14fd59e.summary.json)) | 变化 |
| :--- | ---: | ---: | ---: |
| **Accuracy（准确率）** | 86.00% (129/150) | **88.00%** (132/150) | **+2.00 pp** |
| **Pass Rate（综合通过率）** | 82.67% (124/150) | **88.00%** (132/150) | **+5.33 pp** *(含 +3 真实提升 + 5 误杀修复)* |
| **Faithfulness（忠实度）** | 55.00% *(旧版截断失真)* | **99.27%** | 还原完整证据评测 |
| **RRF Hit / Final Doc Hit** | 98.67% / 96.67% | **99.33% / 94.00%** | RRF +0.66 pp |
| **Final MRR (RRF → Final)** | 0.772 → 0.795 | **0.802 → 0.862** | **+0.066** |
| **Rerank Drop（重排误杀）** | 2 例 (1.35%) | **1 例 (0.67%)** | −50% |
| **预算耗尽率 / 平均搜索次数** | 22.67% / 2.45 次 | **2.67% / 1.28 次** | **−20.0 pp / −47.8%** |
| **Avg Prompt Tokens** | 11,811 | **8,885** | **−24.8%** |
| **Latency（Avg / P50 / P95）** | 58.7s / 35.9s / 182.9s | **51.5s / 39.0s / 128.7s** | **Avg −12.2% / P95 −29.6%** |

**新版分题型表现（150 题）**：

| 题型 | 题数 | RRF Hit | Final Doc Hit | Page Recall | Accuracy | Pass Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `metrics-generated` | 50 | 100.00% | 100.00% | 98.00% | **98.00%** | **98.00%** |
| `domain-relevant` | 50 | 100.00% | 98.00% | 82.00% | **88.00%** | **88.00%** |
| `novel-generated` | 50 | 98.00% | 84.00% | 61.00% | **78.00%** | **78.00%** |

---

## 快速开始

### 1. 环境准备与依赖安装

建议使用 Python 3.10+ 虚拟环境（如需本地 CUDA 推理，请先安装对应 CUDA 版本的 PyTorch）：

```powershell
python -m pip install -r requirements.txt
```

> 可选依赖：PDF 解析与扫描页 OCR 需安装 `pymupdf`、`pymupdf4llm`、`rapidocr-onnxruntime`（或 `paddleocr`）；本地重排支持 `FlagEmbedding` 或直接使用 `transformers` + `torch` 自动回退。

### 2. 配置 `.env`

复制 [`.env.example`](.env.example) 为 `.env` 并填写模型与存储连接信息（所有默认参数见 [`src/rag_system/config.py`](src/rag_system/config.py)）：

- **LLM 配置**：`LLM_PROVIDER` 支持 `openai`、`ollama`、`ollama_cloud`。使用 OpenAI 兼容接口时配置 `LLM_BASE_URL`（以 `/v1` 结尾）、`LLM_API_KEY`、`LLM_MODEL`。
- **Embedding 配置**：`EMBEDDING_PROVIDER` 支持 `local_torch`（默认，复用官方 Tokenizer 并走本地 CUDA/CPU）、`openai`、`ollama`、`ollama_cloud`；默认稠密模型 `Qwen/Qwen3-Embedding-0.6B`，稀疏模型 `Qdrant/bm25`。
- **Rerank 配置**：`RERANK_ENABLED=true`，默认 `BAAI/bge-reranker-large`（支持本地模型或配置 `RERANK_BASE_URL` / `RERANK_API_KEY` 走远程服务）。
- **Vector Store 配置**：默认 `VECTOR_STORE=qdrant`。留空 `QDRANT_URL` 时使用 `.qdrant_data` 本地磁盘嵌入式模式；填写 `http://127.0.0.1:6333` 则连接 Docker 独立服务。

### 3. 文档解析（可选：PDF → Markdown）

将原始 PDF 放入 `RAW_DATA_DIR`（默认 `all_documents/`），批量转换为清洗后的 Markdown（输出至 `PDF_MARKDOWN_DIR`，默认 `markdown_docs/`）：

```powershell
python -m src.rag_system.ingestion.pdf_cleaner
```

### 4. 构建混合向量索引

**方式 A（推荐）：Docker 启动 Qdrant Standalone + 流式入库（支持 gRPC 与 SQLite 断点续传）**

```powershell
# 1. 启动 Qdrant 服务（HTTP: 6333, gRPC: 6334, 数据持久化于 ./.qdrant_data/）
docker compose -f docker-compose.qdrant.yml up -d

# 2. 在 .env 中设置 QDRANT_URL=http://127.0.0.1:6333 后执行入库
python -m src.rag_system.indexing.indexer --markdown-dir markdown_docs --metadata-file path/to/financebench_document_information.jsonl

# 调试阶段可用 --limit-docs 抽样验证；重算全库可加 --drop-existing
python -m src.rag_system.indexing.indexer --limit-docs 20
```

**方式 B：Milvus Standalone（如需兼容多源企业语料实验）**

```powershell
docker compose -f docker-compose.milvus.yml up -d
python -m src.rag_system.evaluation.build_dev_corpus --target-docs 50000 --seed 42 --index-to-milvus --collection enterprise_dev_50k
```

### 5. 运行问答（Agent / 基准 RAG）

```powershell
# 单次 4 阶段 Agentic RAG 问答
python -m src.rag_system.generation.agent "What was 3M's FY2022 capital expenditure?"

# 交互式多轮对话（支持上下文记忆、歧义澄清，/clear 清空记忆，/exit 退出）
python -m src.rag_system.generation.agent --interactive

# 基准静态 RAG 流程（Query 改写 → 混合检索 → 重排 → 生成）
python -m src.rag_system.generation.app "What was 3M's FY2022 capital expenditure?"
```

---

## 评测与诊断（Evaluation Harness）

详细评测口径与参数说明参见 [`EVALUATION.md`](EVALUATION.md)。常用命令如下：

```powershell
# 1. 仅评测检索链路（BM25 / Vector / RRF 及可选重排）
python -m src.rag_system.evaluation.evaluator --retrieval-only --with-rerank --questions path/to/questions.jsonl --top-k 5

# 2. 评测 4 阶段 Agent 模式（LLM-as-a-Judge 评分，自动产出 .jsonl / .summary.json / .harness.md）
python -m src.rag_system.evaluation.evaluator --mode agent --backend qdrant --grader llm --questions path/to/financebench_open_source.jsonl

# 3. 评测静态 RAG 模式（零额外 Judge 成本的词法评分）
python -m src.rag_system.evaluation.evaluator --mode rag --backend qdrant --grader lexical --limit 20

# 4. 中断任务断点续跑
python -m src.rag_system.evaluation.evaluator --mode agent --grader llm --resume eval_results/<run>.jsonl

# 5. 离线重新评分或两轮实验横向对比
python -m src.rag_system.evaluation.harness --input eval_results/<run>.jsonl --grader lexical
python -m src.rag_system.evaluation.harness --compare eval_results/20261213_213530_016d78c1.summary.json eval_results/20261216_181601_d14fd59e.summary.json
```

每次评测会自动在 `eval_results/` 下生成带时间戳与 UUID 的逐题记录（`.jsonl`）、配置与指标摘要（`.summary.json`）以及 Markdown 诊断报告（`.harness.md`）。

---

## 项目结构

```text
EnterpriseRAG-Bench/
├── src/
│   ├── rag_system/
│   │   ├── config.py                 # 统一运行与环境变量配置（RagConfig）
│   │   ├── models.py                 # Document / Chunk 数据结构与元数据提取
│   │   ├── http_client.py            # HTTP 限流与重试客户端
│   │   ├── ingestion/
│   │   │   ├── pdf_cleaner.py        # 多进程 PDF→Markdown、跨页合并与本地按需 OCR
│   │   │   ├── cleaner.py            # 通用文本清洗、标题提取与邮件引用裁剪
│   │   │   └── loader.py             # 文档遍历与加载
│   │   ├── chunking/
│   │   │   ├── markdown_chunker.py   # 五阶段长财报结构化切分（原子块/表格表头复写/Tokenizer 递归）
│   │   │   ├── text_splitter.py      # 通用语义边界切分与代码围栏保护
│   │   │   ├── adapters.py           # 多源企业文档结构适配器（GitHub/Jira/Confluence 等）
│   │   │   └── splitter.py           # 切分统一入口
│   │   ├── embedding/
│   │   │   └── client.py             # 本地 PyTorch / OpenAI / Ollama 稠密与稀疏 BM25 向量客户端
│   │   ├── indexing/
│   │   │   ├── indexer.py            # Qdrant 混合入库主链路与 CLI
│   │   │   ├── qdrant_store.py       # Qdrant 双向量存储、Payload 索引与 SQLite 断点续传
│   │   │   ├── milvus_store.py       # Milvus Standalone 存储后端
│   │   │   ├── hnsw_index.py         # 本地 HNSW 向量索引缓存
│   │   │   └── chroma_store.py       # Chroma 存储适配
│   │   ├── retrieval/
│   │   │   ├── retriever.py          # BM25 + 稠密向量检索与加权 RRF 融合
│   │   │   ├── reranker.py           # BGE Cross-Encoder / HTTP 重排与校准分计算
│   │   │   ├── compressor.py         # 本地向量句/块级抽取式压缩（保留表格与代码块）
│   │   │   └── utils.py              # 分词与兼容索引加载工具
│   │   ├── generation/
│   │   │   ├── agent.py              # 4 阶段确定性 Agentic RAG 状态机与交互会话
│   │   │   ├── agent_prompts.py      # Stage 1 / 3 / 4 结构化提示词模板
│   │   │   ├── chat_client.py        # OpenAI / Ollama Chat Completions 封装（含思考开关控制）
│   │   │   ├── generator.py          # 问答生成、查询改写与 JSON 结构化输出
│   │   │   └── app.py                # 静态 RAG 基准命令行入口
│   │   └── evaluation/
│   │       ├── evaluator.py          # 多模式统一评测入口与断点续跑
│   │       ├── harness.py            # LLM Judge / Lexical 评分、拒答检测、错误归因与实验对比
│   │       ├── build_dev_corpus.py   # 9 源企业语料分层抽样与 Milvus 索引构建
│   │       └── prepare_lora_data.py  # Reranker LoRA 微调样本构建
│   └── lib/                          # 长度分布分析、漏检筛选与 Chunk 反查辅助脚本
├── tests/                            # 覆盖切分、索引、检索、Agent 状态机与评测 Harness 的单元测试
├── doc/
│   └── interview_rag_agent_and_judge_evolution.md  # Agent 架构重构与 LLM Judge 升级深度复盘
├── eval_results/                     # 核心基准评测摘要与报告（原始大体积 JSONL 已忽略）
├── docker-compose.qdrant.yml         # Qdrant Standalone 容器编排
├── docker-compose.milvus.yml         # Milvus Standalone 容器编排
├── EVALUATION.md                     # 评测口径与命令行详细指南
├── .env.example                      # 环境变量配置模板
└── requirements.txt                  # 核心 Python 依赖
```

---

## 运行测试

```powershell
python -m unittest discover -s tests -v
```
