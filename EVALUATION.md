# RAG Evaluation

## Retrieval-only evaluation

Evaluate only questions whose source is exactly GitHub, without LLM query
rewriting, reranking, or answer generation:

```powershell
python -m src.rag_system.evaluation.evaluator --retrieval-only --source-types github --top-k 3 --output eval_results/github_retrieval_top3.jsonl
```

Install dependencies with `python -m pip install -r requirements.txt`. On the
first search, HNSW is built from the existing embedding pickle and cached beside
it as `.hnsw` and `.hnsw.json`; no document embeddings are regenerated. A
changed source pickle causes a rebuild. HNSW is approximate: compare retrieval
quality and latency on your dataset before drawing performance conclusions.

The vector search still calls the configured embedding service for each query;
the service and the model recorded in the index must be available. Use
`--limit 5` for a quick smoke test. `--top-k` controls both the number of
chunks saved for each stage and the hit/rank cutoff (default 5). The first
expected document appearing in those chunks counts as a hit; this is a
document-level label measured at a chunk rank, not proof that the chunk
contains the answer. Results include a 500-character preview; add
`--include-context-text` for full text. `--format markdown` is also supported.

`--bm25-top-k` and `--vector-top-k` control how many candidates each retriever
fetches (default 100), independently of the output cutoff. Choose candidate
limits at least as large as `--top-k` when comparing those stages. The output
reports `bm25`, `vector`, and `rrf`; RRF combines the two rankings by rank.
The summary is printed to the console; JSONL contains one record per question.
This mode uses the raw question and is not directly comparable with the default
full evaluation. Full evaluation generates two distinct query variants, runs
BM25 and batched vector retrieval for the original query plus both variants in
parallel, and merges the rankings with RRF before optional reranking. Invalid
rewrites stop evaluation.

Run the evaluator against the question set:

```bash
python -m src.rag_system.evaluation.evaluator --source-types github --output eval_results/github_eval.jsonl
```

The evaluator uses the LLM selected by `LLM_PROVIDER`. For local Ollama:

```bash
LLM_PROVIDER=ollama
OLLAMA_LLM_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434
```

Set `OLLAMA_LLM_MODEL` to any local model you have pulled before running the evaluation.

To use an Ollama-compatible cloud endpoint instead:

```bash
LLM_PROVIDER=ollama_cloud
OLLAMA_CLOUD_BASE_URL=https://ollama.com
OLLAMA_CLOUD_API_KEY=your_api_key
OLLAMA_LLM_MODEL=gpt-oss:120b-cloud
OLLAMA_EMBED_MODEL=bge-large
```

Both local Ollama and Ollama Cloud use the same `/api/generate` and `/api/embed`
request shape. When `MODEL_PROVIDER=ollama_cloud`, requests include
`Authorization: Bearer <OLLAMA_CLOUD_API_KEY>`.
Cloud rate limits and retries are configured in `src/rag_system/config.py`, and HTTP
429 responses are retried with `Retry-After` when provided.
For `gpt-oss`, Ollama Cloud model tags include `gpt-oss:20b-cloud` and
`gpt-oss:120b-cloud`. The generator also maps local tags `gpt-oss:20b` and
`gpt-oss:120b` to their Cloud equivalents automatically.

For an OpenAI-compatible service, set `LLM_PROVIDER=openai` and configure
`LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`. Query rewriting
requires the endpoint to support JSON object responses. Embedding settings are
independent; see the README for `MODEL_PROVIDER` and `EMBEDDING_*`.

For a human-readable report:

```bash
python -m src.rag_system.evaluation.evaluator --source-types github --format markdown --output eval_results/github_eval.md
```

Useful filters:

```bash
python -m src.rag_system.evaluation.evaluator --source-types github,slack --source-match any
python -m src.rag_system.evaluation.evaluator --source-types github --question-types basic --limit 10
```

Retrieval top-k controls:

```bash
python -m src.rag_system.evaluation.evaluator \
  --source-types github \
  --bm25-top-k 100 \
  --vector-top-k 100 \
  --rrf-top-k 50
```

The retriever combines BM25 and HNSW vector rankings using RRF and applies
`--rrf-top-k` before optional reranking. Results produced by older versions
may call concatenated results `rrf` and must not be compared as RRF baselines.

Output fields include:

- `answer`: the LLM-generated answer based on the retrieved context.
- `gold_answer`: the golden answer from `all_documents/questions.jsonl`.
- `expected_doc_ids`: the document ids the dataset expects.
- `bm25_retrieved_doc_ids`, `bm25_retrieval_hit`, and `bm25_retrieval_rank`: whether an expected document appeared in BM25 top k, and the first BM25 rank where it appeared.
- `vector_retrieved_doc_ids`, `vector_retrieval_hit`, and `vector_retrieval_rank`: whether an expected document appeared in vector top k, and the first vector rank where it appeared.
- `rrf_retrieved_doc_ids`, `rrf_retrieval_hit`, and `rrf_retrieval_rank`: whether an expected document appeared in fused RRF top k, and the first RRF rank where it appeared.
- `retrieved_doc_ids`: unique retrieved `dsid_...` ids in rank order.
- `retrieval_hit` and `retrieval_rank`: whether an expected document appeared in the final context chunks passed to the generator, and the first rank where it appeared. By default the evaluator keeps 5 final contexts (`CONTEXT_TOP_K=5`).
- `exact_match` and `gold_answer_in_answer`: simple answer string checks. For semantic grading, use these reports as the input to a stricter judge or fact-level scorer.

The evaluator reads `all_documents/questions.jsonl` by default and supports source filtering with `--source-types`. By default, source filtering is exact: `--source-types github` only includes questions whose `source_types` is exactly `["github"]`, not mixed-source questions like `["github", "jira", "slack"]`. Use `--source-match any` when mixed-source questions should be included.

## Phase 1 Evaluation Harness & Agent Mode

Run unified evaluation across `rag`, `agent`, or `retrieval_only` modes on either `milvus` or `pickle` backends, with built-in atomic `answer_facts` grading (`lexical` or `llm`), multi-doc `all_doc_recall`, `MRR`, abstention precision/recall/F1, 10-type slicing, and failure taxonomy attribution:

```powershell
# Evaluate Static RAG on Milvus with lexical fact grading (zero extra judge cost)
.\.venv\Scripts\python.exe -m src.rag_system.evaluation.evaluator --mode rag --backend milvus --collection enterprise_dev_50k --grader lexical

# Evaluate Agent mode with LLM-as-a-Judge atomic fact grading and trajectory metrics
.\.venv\Scripts\python.exe -m src.rag_system.evaluation.evaluator --mode agent --backend milvus --collection enterprise_dev_50k --grader llm --max-searches 5

# Offline re-grade & failure attribution on any existing eval JSONL
.\.venv\Scripts\python.exe -m src.rag_system.evaluation.harness --input eval_results/<run>.jsonl --grader lexical

# Side-by-side comparison between two runs
.\.venv\Scripts\python.exe -m src.rag_system.evaluation.harness --compare eval_results/run_a.summary.json eval_results/run_b.summary.json

# Build reproducible stratified 9-source Dev-50K corpus manifest and index into Milvus
.\.venv\Scripts\python.exe -m src.rag_system.evaluation.build_dev_corpus --target-docs 50000 --seed 42 --index-to-milvus --collection enterprise_dev_50k
```
