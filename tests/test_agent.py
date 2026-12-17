import http.client
import io
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib import error

from src.rag_system.config import CONFIG
from src.rag_system.generation.agent import (
    AgenticRAGSession,
    ChunkRefRegistry,
    EvidenceChunk,
    GICS_SECTORS,
    answer_question,
    build_retriever_tools,
    format_chunk_for_agent,
    merge_evidence_quota_reserved,
    prepare_final_evidence,
    reorder_evidence_by_document,
    run_agent,
    run_agentic_rag,
)
from src.rag_system.generation.chat_client import (
    ChatHTTPError,
    ChatTimeoutError,
    ContextLengthExceededError,
    chat_completion,
)
from src.rag_system.models import Chunk
from src.rag_system.retrieval.reranker import BGEReranker
from src.rag_system.retrieval.retriever import RetrievalResults, Retriever


def _plan_msg(
    *,
    complexity: str = "L1",
    sub_questions: list[dict] | None = None,
    is_clear: bool = True,
    clarification_needed: str = "",
    usage: dict | None = None,
) -> dict:
    payload = {
        "is_clear": is_clear,
        "complexity": complexity,
        "sub_questions": sub_questions if sub_questions is not None else [{"query": "test query", "gics_sector": None}],
        "clarification_needed": clarification_needed,
    }
    msg: dict = {"role": "assistant", "content": json.dumps(payload)}
    if usage is not None:
        msg["_usage"] = usage
    return msg


def _judge_msg(
    *,
    sufficient: bool = True,
    action: str = "stop",
    missing_info: str = "",
    followup_queries: list[dict] | None = None,
    read_refs: list[dict] | None = None,
    usage: dict | None = None,
) -> dict:
    payload = {
        "sufficient": sufficient,
        "sub_coverage": [],
        "missing_info": missing_info,
        "action": action,
        "followup_queries": followup_queries or [],
        "read_refs": read_refs or [],
    }
    msg: dict = {"role": "assistant", "content": json.dumps(payload)}
    if usage is not None:
        msg["_usage"] = usage
    return msg


def _final_msg(content: str, usage: dict | None = None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if usage is not None:
        msg["_usage"] = usage
    return msg


class ChatClientTransportTest(unittest.TestCase):
    @patch.dict("os.environ", {
        "LLM_BASE_URL": "https://example.test/v1/",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "test-model",
    })
    @patch("src.rag_system.generation.chat_client.request.urlopen")
    def test_chat_request_uses_configured_endpoint_enable_thinking_and_omits_tools(self, urlopen):
        message = {"role": "assistant", "content": "answer"}
        urlopen.return_value = io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())
        res = chat_completion(
            [{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
            temperature=0.0,
            timeout=20,
            enable_thinking=False,
        )
        self.assertEqual(res, message)
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
        body = json.loads(req.data)
        self.assertEqual(body["model"], "test-model")
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertNotIn("tools", body)
        self.assertNotIn("tool_choice", body)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["temperature"], 0.0)
        self.assertFalse(body["enable_thinking"])
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 20)

    @patch.dict("os.environ", {
        "LLM_BASE_URL": "https://example.test/v1",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "test-model",
        "LLM_TIMEOUT_SECONDS": "240",
    })
    @patch("src.rag_system.generation.chat_client.request.urlopen")
    def test_chat_completion_parses_sse_content_and_usage(self, urlopen):
        sse_lines = [
            b'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"internal thought"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
            b"\n",
            b'data: {"choices":[{"delta":{"content":"lo"}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8}}\n',
            b"data: [DONE]\n",
        ]
        urlopen.return_value = io.BytesIO(b"".join(sse_lines))
        msg = chat_completion([{"role": "user", "content": "hi"}], enable_thinking=True)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 240)
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["content"], "Hello")
        self.assertEqual(msg["_usage"], {"prompt_tokens": 12, "completion_tokens": 8})

    @patch.dict("os.environ", {
        "LLM_BASE_URL": "https://example.test/v1",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "test-model",
    })
    @patch("src.rag_system.generation.chat_client.time.sleep")
    @patch("src.rag_system.generation.chat_client.request.urlopen")
    def test_retries_429_respects_retry_after_and_retries_timeout_and_incomplete_read(self, urlopen, sleep):
        err_429 = error.HTTPError(
            "https://example.test/v1/chat/completions",
            429,
            "Too Many Requests",
            hdrs={"Retry-After": "1.5"},
            fp=io.BytesIO(b"rate limited"),
        )
        ok_resp = io.BytesIO(json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode())
        urlopen.side_effect = [err_429, TimeoutError("read timeout"), ok_resp]

        msg = chat_completion([{"role": "user", "content": "hi"}], max_retries=2)
        self.assertEqual(msg["content"], "ok")
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(sleep.call_args_list[0].args[0], 1.5)
        # Second backoff: attempt=1 -> 2.0 + jitter in [0, 0.5]
        self.assertGreaterEqual(sleep.call_args_list[1].args[0], 2.0)
        self.assertLessEqual(sleep.call_args_list[1].args[0], 2.5)

        # Mid-stream IncompleteRead / RemoteDisconnected is also retried
        urlopen.reset_mock()
        sleep.reset_mock()
        ok_resp2 = io.BytesIO(json.dumps({"choices": [{"message": {"role": "assistant", "content": "recovered"}}]}).encode())
        urlopen.side_effect = [http.client.RemoteDisconnected("closed"), http.client.IncompleteRead(b"part"), ok_resp2]
        msg2 = chat_completion([{"role": "user", "content": "hi"}], max_retries=2)
        self.assertEqual(msg2["content"], "recovered")
        self.assertEqual(urlopen.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    @patch.dict("os.environ", {
        "LLM_BASE_URL": "https://example.test/v1",
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "test-model",
    })
    @patch("src.rag_system.generation.chat_client.time.sleep")
    @patch("src.rag_system.generation.chat_client.request.urlopen")
    def test_no_retry_on_4xx_or_context_length_exceeded(self, urlopen, sleep):
        err_ctx = error.HTTPError(
            "https://example.test/v1/chat/completions",
            400,
            "Bad Request",
            hdrs={},
            fp=io.BytesIO(b'{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded"}}'),
        )
        urlopen.side_effect = err_ctx
        with self.assertRaises(ContextLengthExceededError):
            chat_completion([{"role": "user", "content": "too long"}], max_retries=2)
        self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

        urlopen.reset_mock()
        err_401 = error.HTTPError(
            "https://example.test/v1/chat/completions",
            401,
            "Unauthorized",
            hdrs={},
            fp=io.BytesIO(b"invalid api key"),
        )
        urlopen.side_effect = err_401
        with self.assertRaises(ChatHTTPError) as ctx:
            chat_completion([{"role": "user", "content": "hi"}], max_retries=2)
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()

        urlopen.reset_mock()
        urlopen.side_effect = TimeoutError("timed out")
        with self.assertRaises(ChatTimeoutError):
            chat_completion([{"role": "user", "content": "hi"}], max_retries=1)
        self.assertEqual(urlopen.call_count, 2)


class AgentStateMachineTest(unittest.TestCase):
    @patch("src.rag_system.generation.agent.chat_completion")
    def test_l1_fast_path_skips_stage3_judge_and_enforces_single_subquery(self, chat):
        recorded_calls: list[dict] = []

        def fake_chat(messages, **kwargs):
            recorded_calls.append({"messages": messages, "kwargs": kwargs})
            if len(recorded_calls) == 1:
                # Even if planner outputs 2 sub-questions for L1, Python state machine enforces N=1.
                return _plan_msg(
                    complexity="L1",
                    sub_questions=[
                        {"query": "3M FY2022 capital expenditures 10-K", "gics_sector": "Industrials"},
                        {"query": "extra ignored query", "gics_sector": None},
                    ],
                    usage={"prompt_tokens": 50, "completion_tokens": 20},
                )
            return _final_msg(
                "3M FY2022 capital expenditures were $1,749 million (3M_2022_10K).",
                usage={"prompt_tokens": 120, "completion_tokens": 25},
            )

        chat.side_effect = fake_chat
        search_calls: list[tuple[str, dict]] = []

        def fake_search(query: str, *, top_k: int | None = None, **filters):
            search_calls.append((query, {"top_k": top_k, **filters}))
            return json.dumps([
                {"doc_id": "3M_2022_10K", "chunk_index": 12, "page": "52", "calibrated_score": 0.92, "text": "Purchases of PP&E: $1,749M"},
                {"doc_id": "3M_2022_10K", "chunk_index": 13, "page": "53", "calibrated_score": 0.60, "text": "Supplemental notes"},
            ])

        trace = run_agent("What was 3M's FY2022 CapEx?", fake_search)
        self.assertEqual(trace.complexity, "L1")
        self.assertTrue(trace.used_fast_path)
        self.assertEqual(trace.stop_reason, "l1_fast_path")
        self.assertEqual(trace.followup_rounds, 0)
        self.assertEqual(trace.num_searches, 1)
        self.assertEqual(len(search_calls), 1)
        self.assertEqual(search_calls[0][1]["top_k"], 8)  # L1 k_sub = 8
        self.assertEqual(search_calls[0][1]["gics_sector"], "Industrials")
        # Only Stage 1 + Stage 4 LLM calls (Stage 3 skipped!)
        self.assertEqual(len(recorded_calls), 2)
        self.assertFalse(recorded_calls[0]["kwargs"]["enable_thinking"])
        self.assertEqual(recorded_calls[0]["kwargs"]["response_format"], {"type": "json_object"})
        self.assertEqual(recorded_calls[0]["kwargs"]["timeout"], 20)
        self.assertNotIn("tools", recorded_calls[0]["kwargs"])
        self.assertTrue(recorded_calls[1]["kwargs"]["enable_thinking"])
        self.assertEqual(recorded_calls[1]["kwargs"]["timeout"], 75)
        self.assertNotIn("tools", recorded_calls[1]["kwargs"])
        self.assertEqual(trace.prompt_tokens, 170)
        self.assertEqual(trace.completion_tokens, 45)
        self.assertIn("$1,749 million", trace.answer)

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_l1_low_score_enters_stage3_judge_and_runs_followup(self, chat):
        search_calls: list[tuple[str, int | None]] = []

        def fake_search(query: str, *, top_k: int | None = None, **_filters):
            search_calls.append((query, top_k))
            if len(search_calls) == 1:
                return json.dumps([
                    {"doc_id": "3M_2022_10K", "chunk_index": 1, "calibrated_score": 0.45, "text": "Overview section"},
                ])
            return json.dumps([
                {"doc_id": "3M_2022_10K", "chunk_index": 52, "calibrated_score": 0.91, "text": "CapEx $1,749M"},
            ])

        chat.side_effect = [
            _plan_msg(complexity="L1", sub_questions=[{"query": "3M 2022 capex", "gics_sector": None}]),
            _judge_msg(
                sufficient=False,
                action="search",
                missing_info="Need cash flow statement CapEx figure",
                followup_queries=[{"query": "3M 2022 purchases of property plant equipment cash flows", "gics_sector": None}],
            ),
            _final_msg("3M FY2022 CapEx was $1,749M (3M_2022_10K)."),
        ]

        trace = run_agent("What was 3M's FY2022 CapEx?", fake_search)
        self.assertEqual(trace.complexity, "L1")
        self.assertFalse(trace.used_fast_path)
        self.assertEqual(trace.followup_rounds, 1)
        self.assertEqual(trace.stop_reason, "max_followup_rounds")
        self.assertTrue(trace.budget_exhausted)
        self.assertEqual(trace.num_searches, 2)
        self.assertEqual(search_calls[0][1], 8)  # L1 k_sub = 8
        self.assertEqual(search_calls[1][1], 4)  # L1 k_followup = 4
        # Stage 1 + Stage 3 (1 judge call) + Stage 4 = 3 LLM calls
        self.assertEqual(chat.call_count, 3)
        self.assertFalse(chat.call_args_list[1].kwargs["enable_thinking"])
        self.assertEqual(chat.call_args_list[1].kwargs["timeout"], 25)

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_l3_concurrent_retrieval_and_quota_reserved_merge_protects_exclusive_chunks(self, chat):
        barrier = threading.Barrier(2, timeout=3.0)
        observed_concurrent = {"both_entered": False}

        def fake_search(query: str, *, top_k: int | None = None, **_filters):
            # Both sub-questions must enter concurrently inside ThreadPoolExecutor.
            barrier.wait()
            observed_concurrent["both_entered"] = True
            if "3M" in query:
                return json.dumps([
                    {"doc_id": "3M_10K", "chunk_index": i, "calibrated_score": 0.99 - i * 0.01, "text": f"3M chunk {i}"}
                    for i in range(5)
                ])
            return json.dumps([
                {"doc_id": "AAPL_10K", "chunk_index": i, "calibrated_score": 0.40 - i * 0.03, "text": f"Apple chunk {i}"}
                for i in range(5)
            ])

        chat.side_effect = [
            _plan_msg(
                complexity="L3",
                sub_questions=[
                    {"query": "3M FY2022 revenue 10-K", "gics_sector": None},
                    {"query": "Apple FY2022 revenue 10-K", "gics_sector": None},
                ],
            ),
            _judge_msg(sufficient=True, action="stop"),
            _final_msg("3M and Apple revenue comparison."),
        ]

        trace = run_agent("Compare 3M and Apple FY2022 revenue", fake_search)
        self.assertTrue(observed_concurrent["both_entered"])
        self.assertEqual(trace.complexity, "L3")
        self.assertEqual(trace.num_searches, 2)
        self.assertEqual(trace.stop_reason, "judge_sufficient")
        doc_ids_in_final = {ev.doc_id for ev in trace.final_evidence}
        self.assertEqual(doc_ids_in_final, {"3M_10K", "AAPL_10K"})

        # Direct unit test of Quota-Reserved Merge with tight K_final=6 across 2 buckets:
        # sub_0 has scores 0.99..0.95, sub_1 has lower exclusive scores 0.35..0.23.
        # Quota = floor(6/2) = 3 -> sub_1 MUST keep 3 exclusive chunks instead of being crowded out!
        reg = ChunkRefRegistry()
        bucket_0 = [
            EvidenceChunk("", "DOC_A", i, f"A{i}", 0.99 - i * 0.01, "sub_0", i + 1)
            for i in range(5)
        ]
        bucket_1 = [
            EvidenceChunk("", "DOC_B", i, f"B{i}", 0.35 - i * 0.03, "sub_1", i + 1)
            for i in range(5)
        ]
        merged = merge_evidence_quota_reserved([bucket_0, bucket_1], k_final=6, registry=reg)
        self.assertEqual(len(merged), 6)
        b_chunks = [c for c in merged if c.doc_id == "DOC_B"]
        a_chunks = [c for c in merged if c.doc_id == "DOC_A"]
        self.assertEqual(len(b_chunks), 3)
        self.assertEqual(len(a_chunks), 3)
        self.assertEqual([c.ref for c in merged], ["C1", "C2", "C3", "C4", "C5", "C6"])

        # Test Phase 2 leftover fill when K_final=7 (quota=3 per bucket + 1 leftover filled by highest score)
        reg2 = ChunkRefRegistry()
        merged7 = merge_evidence_quota_reserved([bucket_0, bucket_1], k_final=7, registry=reg2)
        self.assertEqual(len(merged7), 7)
        self.assertEqual(merged7[-1].doc_id, "DOC_A")  # 0.96 > 0.26 fills the 7th leftover slot

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_stage2_gics_sector_empty_result_auto_retries_without_sector(self, chat):
        search_calls: list[tuple[str, dict]] = []

        def fake_search(query: str, **filters):
            search_calls.append((query, dict(filters)))
            if filters.get("gics_sector"):
                return "NO_RELEVANT_CHUNKS"
            return json.dumps([
                {"doc_id": "3M_2022_10K", "chunk_index": 5, "calibrated_score": 0.90, "text": "3M sales $34.2B"}
            ])

        chat.side_effect = [
            _plan_msg(complexity="L1", sub_questions=[{"query": "3M net sales", "gics_sector": "Information Technology"}]),
            _final_msg("3M net sales were $34.2B."),
        ]

        trace = run_agent("What were 3M net sales?", fake_search)
        self.assertEqual(search_calls, [
            ("3M net sales", {"gics_sector": "Information Technology"}),
            ("3M net sales", {}),
        ])
        self.assertTrue(trace.used_fast_path)
        self.assertEqual(trace.answer, "3M net sales were $34.2B.")

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_stage3_read_surrounding_chunks_merges_without_rerank_and_clamps_radius(self, chat):
        read_calls: list[tuple[str, int, int]] = []

        def fake_search(query: str, **_filters):
            return json.dumps([
                {"doc_id": "3M_2022_10K", "chunk_index": 5, "calibrated_score": 0.72, "text": "Table top (truncated)..."}
            ])

        def fake_read(doc_id: str, start_index: int, end_index: int):
            read_calls.append((doc_id, start_index, end_index))
            return json.dumps([
                {"doc_id": doc_id, "chunk_index": 4, "text": "Table header"},
                {"doc_id": doc_id, "chunk_index": 5, "text": "Table top (truncated)..."},
                {"doc_id": doc_id, "chunk_index": 6, "text": "Total revenue: $34.2B"},
            ])

        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "3M 2022 revenue", "gics_sector": None}]),
            _judge_msg(
                sufficient=False,
                action="read_surrounding",
                missing_info="Need bottom rows of table",
                read_refs=[{"chunk_ref": "C1", "radius": 50}],
            ),
            _judge_msg(sufficient=True, action="stop"),
            _final_msg("3M 2022 revenue was $34.2B."),
        ]

        trace = run_agent(
            "What was 3M revenue in 2022?",
            fake_search,
            read_chunks=fake_read,
            surrounding_max_span=6,
        )
        # radius=50 clamped to max_radius=2 -> [5-2, 5+2] = (3, 7)
        self.assertEqual(read_calls, [("3M_2022_10K", 3, 7)])
        self.assertEqual(trace.num_reads, 1)
        self.assertEqual(trace.stop_reason, "judge_sufficient")
        # Stage 4 reorders same doc_id strictly ascending by chunk_index: 4, 5, 6
        self.assertEqual([ev.chunk_index for ev in trace.final_evidence], [4, 5, 6])
        # Original Stage 2 calibrated_score preserved on chunk 5 (not overwritten by surrounding read)
        chunk5 = next(ev for ev in trace.final_evidence if ev.chunk_index == 5)
        self.assertAlmostEqual(chunk5.calibrated_score, 0.72)

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_stage3_zero_gain_circuit_breaker_on_duplicates_and_no_new_chunks(self, chat):
        # Case A: Judge suggests an exact duplicate query -> blocked -> zero_gain immediate break
        search = Mock(return_value=json.dumps([
            {"doc_id": "D1", "chunk_index": 1, "calibrated_score": 0.50, "text": "Chunk 1"}
        ]))
        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "3M CapEx", "gics_sector": None}]),
            _judge_msg(
                sufficient=False,
                action="search",
                missing_info="Need CapEx detail",
                followup_queries=[{"query": "  3m   capex ", "gics_sector": None}],
            ),
            _final_msg("Based on available data..."),
        ]
        trace = run_agent("3M CapEx?", search)
        self.assertEqual(trace.stop_reason, "zero_gain")
        self.assertEqual(trace.redundant_queries, 1)
        self.assertEqual(trace.num_searches, 1)
        self.assertEqual(trace.followup_rounds, 1)
        # Missing info note passed to Stage 4
        self.assertIn("Need CapEx detail", chat.call_args_list[-1].args[0][-1]["content"])

        # Case B: Judge runs a new query, but returned chunk has the same (doc_id, chunk_index) -> 0 new chunks -> zero_gain
        chat.reset_mock()
        search.reset_mock()
        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "3M CapEx", "gics_sector": None}]),
            _judge_msg(
                sufficient=False,
                action="search",
                missing_info="Need CapEx",
                followup_queries=[{"query": "3M capital expenditures cash flow", "gics_sector": None}],
            ),
            _final_msg("Answer from chunk 1."),
        ]
        trace_b = run_agent("3M CapEx?", search)
        self.assertEqual(trace_b.stop_reason, "zero_gain")
        self.assertEqual(trace_b.num_searches, 2)
        self.assertEqual(trace_b.followup_rounds, 1)

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_stage3_max_followup_rounds_circuit_breaker(self, chat):
        counter = {"n": 0}

        def fake_search(query: str, **_filters):
            counter["n"] += 1
            return json.dumps([
                {"doc_id": "D1", "chunk_index": counter["n"], "calibrated_score": 0.55, "text": f"Fact {counter['n']}"}
            ])

        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "q0", "gics_sector": None}]),
            _judge_msg(sufficient=False, action="search", missing_info="gap1", followup_queries=[{"query": "q1", "gics_sector": None}]),
            _judge_msg(sufficient=False, action="search", missing_info="gap2", followup_queries=[{"query": "q2", "gics_sector": None}]),
            # Should NOT call judge a 3rd time (L2 max_followup_rounds=2)! Goes straight to Stage 4.
            _final_msg("Synthesized after 2 follow-up rounds."),
        ]

        trace = run_agent("Complex L2 question?", fake_search)
        self.assertEqual(trace.complexity, "L2")
        self.assertEqual(trace.followup_rounds, 2)
        self.assertEqual(trace.stop_reason, "max_followup_rounds")
        self.assertTrue(trace.budget_exhausted)
        self.assertEqual(chat.call_count, 4)  # Stage 1 + 2 judges + Stage 4
        self.assertIn("gap2", chat.call_args_list[-1].args[0][-1]["content"])

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_stage3_wall_clock_search_deadline_circuit_breaker(self, chat):
        def slow_search(query: str, **_filters):
            time.sleep(0.05)
            return json.dumps([
                {"doc_id": "D1", "chunk_index": 0, "calibrated_score": 0.50, "text": "Slow chunk"}
            ])

        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "q0", "gics_sector": None}]),
            # Stage 3 judge must NOT be called because elapsed >= search_deadline_seconds (0.02s)
            _final_msg("Answered after deadline."),
        ]

        trace = run_agent("Deadline test?", slow_search, search_deadline_seconds=0.02)
        self.assertEqual(trace.stop_reason, "search_deadline")
        self.assertTrue(trace.budget_exhausted)
        self.assertEqual(trace.followup_rounds, 0)
        self.assertEqual(chat.call_count, 2)  # Only Stage 1 + Stage 4

    def test_stage4_reordering_pruning_and_on_demand_extractive_compression(self):
        # 1. Reorder: docs ordered by max calibrated_score desc; inside each doc strictly by chunk_index asc.
        unsorted = [
            EvidenceChunk("C1", "DOC_LOW", 10, "low 10", 0.60, "sub_0", 1),
            EvidenceChunk("C2", "DOC_HIGH", 8, "high 8", 0.95, "sub_0", 2),
            EvidenceChunk("C3", "DOC_LOW", 2, "low 2", 0.40, "sub_1", 1),
            EvidenceChunk("C4", "DOC_HIGH", 3, "high 3", 0.50, "surrounding", 1),
            EvidenceChunk("C5", "DOC_HIGH", 5, "high 5", 0.0, "surrounding", 2),
        ]
        reordered = reorder_evidence_by_document(unsorted)
        self.assertEqual(
            [(c.doc_id, c.chunk_index) for c in reordered],
            [("DOC_HIGH", 3), ("DOC_HIGH", 5), ("DOC_HIGH", 8), ("DOC_LOW", 2), ("DOC_LOW", 10)],
        )

        # 2. Over-limit pruning (> 14 chunks): keeps each sub_* Top-2 + each followup_* Top-2 + all surrounding,
        #    truncating optional chunks by calibrated_score desc to 14.
        pool: list[EvidenceChunk] = []
        # 6 chunks from sub_0 (ranks 1..6)
        for r in range(1, 7):
            pool.append(EvidenceChunk(f"C{r}", "D0", r, f"sub0 r{r}", 0.90 - r * 0.05, "sub_0", r))
        # 6 chunks from sub_1 (ranks 1..6)
        for r in range(1, 7):
            pool.append(EvidenceChunk(f"C{r+6}", "D1", r, f"sub1 r{r}", 0.50 - r * 0.05, "sub_1", r))
        # 4 chunks from followup_1 (ranks 1..4)
        for r in range(1, 5):
            pool.append(EvidenceChunk(f"C{r+12}", "D2", r, f"fu1 r{r}", 0.45 - r * 0.05, "followup_1", r))
        # 2 surrounding chunks (score 0.0, must ALWAYS be kept!)
        pool.append(EvidenceChunk("C17", "D0", 99, "surr 1", 0.0, "surrounding", 1))
        pool.append(EvidenceChunk("C18", "D1", 99, "surr 2", 0.0, "surrounding", 2))

        curated, comp_count = prepare_final_evidence("q", pool, max_chunks=14, max_tokens=12000)
        self.assertEqual(len(curated), 14)
        self.assertEqual(comp_count, 0)
        kept_locs = {(c.doc_id, c.chunk_index) for c in curated}
        # Mandatory: sub_0 top-2 (D0:1,2), sub_1 top-2 (D1:1,2), followup_1 top-2 (D2:1,2), surrounding (D0:99, D1:99)
        for must_have in {("D0", 1), ("D0", 2), ("D1", 1), ("D1", 2), ("D2", 1), ("D2", 2), ("D0", 99), ("D1", 99)}:
            self.assertIn(must_have, kept_locs)
        # Lowest-scoring optional chunks (e.g. D1:6 score 0.20, D2:4 score 0.25) dropped
        self.assertNotIn(("D1", 6), kept_locs)

        # 3. On-demand extractive compression triggers ONLY when selected tokens > max_tokens,
        #    and degrades cleanly to uncompressed text if embedder fails.
        long_chunk = EvidenceChunk(
            "C1",
            "D0",
            0,
            "Noise sentence zero. Lead sentence one. Target revenue is $42B. Tail sentence three. Extra sentence four.",
            0.95,
            "sub_0",
            1,
        )

        class FakeEmbedder:
            def embed_query(self, _q):
                return [1.0, 0.0]

            def embed_texts(self, texts):
                return [[1.0, 0.0] if "$42B" in t else [0.0, 1.0] for t in texts]

        compressed_out, comp_count = prepare_final_evidence(
            "target revenue",
            [long_chunk],
            max_chunks=14,
            max_tokens=5,  # force trigger
            enable_compression=True,
            embedder=FakeEmbedder(),
        )
        self.assertEqual(comp_count, 1)
        self.assertIn("Target revenue is $42B.", compressed_out[0].text)
        self.assertNotIn("Noise sentence zero.", compressed_out[0].text)

        class BrokenEmbedder:
            def embed_query(self, _q):
                raise RuntimeError("embedder OOM")

            def embed_texts(self, _texts):
                raise RuntimeError("embedder OOM")

        degraded_out, deg_count = prepare_final_evidence(
            "target revenue",
            [long_chunk],
            max_chunks=14,
            max_tokens=5,
            enable_compression=True,
            embedder=BrokenEmbedder(),
        )
        self.assertEqual(deg_count, 0)
        self.assertEqual(degraded_out[0].text, long_chunk.text)

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_degradation_paths_stage1_stage2_stage3_and_stage4_ladder(self, chat):
        # 1. Stage 1 invalid JSON -> degrades to L2 with original question;
        #    Stage 3 judge timeout with pool < 4 and top1 < 0.6 -> runs fallback search then Stage 4.
        seen_queries: list[str] = []

        def fake_search(query: str, **_filters):
            seen_queries.append(query)
            return json.dumps([
                {"doc_id": "D1", "chunk_index": 0, "calibrated_score": 0.40, "text": "Evidence A"}
            ])

        chat.side_effect = [
            {"role": "assistant", "content": "NOT JSON AT ALL"},  # Stage 1 invalid JSON -> degrade L2
            ChatTimeoutError("judge timed out"),                  # Stage 3 judge timeout -> fallback search (pool<4, top1<0.6)
            _final_msg("Final answer after Stage 1 & Stage 3 degradations."),
        ]
        trace = run_agent("Original financial question", fake_search)
        self.assertEqual(trace.complexity, "L2")
        self.assertEqual(trace.stop_reason, "judge_error_fallback_search")
        self.assertEqual(trace.answer, "Final answer after Stage 1 & Stage 3 degradations.")
        self.assertEqual(seen_queries[0], "Original financial question")

        # 2. Stage 3 judge timeout with pool >= 4 (or top1 >= 0.6) -> skips straight to Stage 4 without extra search
        chat.reset_mock()
        seen_queries.clear()

        def high_score_search(query: str, **_filters):
            seen_queries.append(query)
            return json.dumps([
                {"doc_id": "D1", "chunk_index": 0, "calibrated_score": 0.70, "text": "Good evidence"}
            ])

        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "q_l2", "gics_sector": None}]),
            ChatTimeoutError("judge timeout"),
            _final_msg("Direct Stage 4 answer."),
        ]
        trace2 = run_agent("L2 question", high_score_search)
        self.assertEqual(trace2.stop_reason, "judge_error_degraded")
        self.assertEqual(seen_queries, ["q_l2"])

        # 3. Stage 2 concurrent single-branch exception -> keeps remaining successful branch
        chat.reset_mock()

        def partial_fail_search(query: str, **_filters):
            if "FAIL" in query:
                raise RuntimeError("branch crashed")
            return json.dumps([
                {"doc_id": "OK_DOC", "chunk_index": 0, "calibrated_score": 0.80, "text": "Surviving branch evidence"}
            ])

        chat.side_effect = [
            _plan_msg(
                complexity="L3",
                sub_questions=[
                    {"query": "FAIL branch", "gics_sector": None},
                    {"query": "OK branch", "gics_sector": None},
                ],
            ),
            _judge_msg(sufficient=True, action="stop"),
            _final_msg("Recovered from partial branch failure."),
        ]
        trace3 = run_agent("Compare A and B", partial_fail_search)
        self.assertEqual(trace3.answer, "Recovered from partial branch failure.")
        self.assertEqual([ev.doc_id for ev in trace3.final_evidence], ["OK_DOC"])

        # 4. Stage 4 degradation ladder:
        #    Primary returns <tool_call> leak -> Level 1 fails with ContextLengthExceededError ->
        #    Level 2 retries with enable_thinking=False, timeout=30 and succeeds!
        chat.reset_mock()
        synth_calls: list[dict] = []

        def ladder_chat(messages, **kwargs):
            if "Stage 1" in messages[0]["content"]:
                return _plan_msg(complexity="L1", sub_questions=[{"query": "q", "gics_sector": None}])
            synth_calls.append(kwargs)
            if len(synth_calls) == 1:
                return _final_msg("<tool_call>search_documents</tool_call>")
            if len(synth_calls) == 2:
                raise ContextLengthExceededError("too long", status_code=400)
            return _final_msg("Clean answer from Level 2 degradation.")

        chat.side_effect = ladder_chat
        trace4 = run_agent(
            "Simple question",
            lambda _q: json.dumps([
                {"doc_id": "D1", "chunk_index": i, "calibrated_score": 0.95 - i * 0.01, "text": f"chunk {i}"}
                for i in range(10)
            ]),
        )
        self.assertTrue(trace4.used_fallback)
        self.assertEqual(trace4.answer, "Clean answer from Level 2 degradation.")
        self.assertNotIn("<tool_call>", trace4.answer)
        self.assertEqual(len(synth_calls), 3)
        self.assertTrue(synth_calls[0]["enable_thinking"])
        self.assertTrue(synth_calls[1]["enable_thinking"])
        self.assertFalse(synth_calls[2]["enable_thinking"])
        self.assertEqual(synth_calls[2]["timeout"], 30)

        # 5. Stage 4 Level 3 ultimate fallback: all 3 attempts fail -> returns explicit safe notice, no exception raised
        chat.reset_mock()
        chat.side_effect = [
            _plan_msg(complexity="L1", sub_questions=[{"query": "q", "gics_sector": None}]),
            ChatTimeoutError("timeout 1"),
            ChatTimeoutError("timeout 2"),
            ChatTimeoutError("timeout 3"),
        ]
        trace5 = run_agent(
            "Simple question",
            lambda _q: json.dumps([{"doc_id": "D1", "chunk_index": 0, "calibrated_score": 0.95, "text": "x"}]),
        )
        self.assertTrue(trace5.used_fallback)
        self.assertEqual(trace5.stop_reason, "synthesis_failed")
        self.assertTrue(trace5.error)
        self.assertTrue(trace5.answer.strip())
        self.assertNotIn("<tool_call>", trace5.answer)

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_session_hil_clarification_pause_resume_and_rolling_memory(self, chat):
        search = Mock(return_value=json.dumps([
            {"doc_id": "3M_2022_10K", "chunk_index": 0, "calibrated_score": 0.92, "text": "Operating income was $6.5B."}
        ]))
        summary_prompts: list[str] = []

        def completion(messages, **kwargs):
            sys_prompt = messages[0]["content"]
            user_text = messages[-1]["content"]
            if "compact memory manager" in sys_prompt:
                summary_prompts.append(user_text)
                return _final_msg("User asked about 3M operating income ($6.5B).")
            if "Stage 1" in sys_prompt:
                if user_text.strip() == "User Query:\nHow did it change?":
                    return _plan_msg(
                        is_clear=False,
                        complexity="L1",
                        sub_questions=[],
                        clarification_needed="Which company and financial metric are you asking about?",
                    )
                return _plan_msg(
                    is_clear=True,
                    complexity="L1",
                    sub_questions=[{"query": "3M 2022 operating income", "gics_sector": None}],
                )
            return _final_msg("3M 2022 operating income was $6.5B.")

        chat.side_effect = completion
        session = AgenticRAGSession(
            max_searches=2,
            history_messages_to_keep=4,
            allow_clarification=True,
            enable_compression=False,
        )

        # Turn 1 pauses for clarification
        t1 = session.ask("How did it change?", search)
        self.assertTrue(t1.needs_clarification)
        self.assertEqual(search.call_count, 0)
        self.assertEqual(session.pending_query, "How did it change?")

        # Turn 2 resumes with clarification
        t2 = session.ask("3M operating income in 2022", search)
        self.assertFalse(t2.needs_clarification)
        self.assertEqual(session.pending_query, "")
        self.assertEqual(t2.answer, "3M 2022 operating income was $6.5B.")
        self.assertEqual(len(session.history), 2)

        # Turn 3 fills history to 4; Turn 4 triggers rolling memory summarization
        session.ask("3M Q2 operating income?", search)
        self.assertEqual(len(summary_prompts), 0)
        session.ask("Compare with Q3?", search)
        self.assertEqual(len(summary_prompts), 1)
        self.assertIn("3M operating income in 2022", summary_prompts[0])
        self.assertEqual(len(session.history), 4)

    def test_build_retriever_tools_api_rerank_concurrency_and_rrf_degradation(self):
        c0 = Chunk(text="Chunk 0 full text", metadata={"chunk_id": "d1_0", "doc_id": "D1", "chunk_index": 0})
        c1 = Chunk(text="Chunk 1 full text", metadata={"chunk_id": "d1_1", "doc_id": "D1", "chunk_index": 1})

        class FakeRetriever:
            embedder = object()

            def search_with_stages(self, **_kwargs):
                return RetrievalResults([(c0, 0.9), (c1, 0.8)], [(c0, 0.9), (c1, 0.8)], [(c0, 0.9), (c1, 0.8)])

            def get_document_chunks(self, doc_id, start_index=None, end_index=None):
                return [c0, c1]

        # 1. Rerank API failure degrades cleanly to RRF top-k with calibrated_score < 0.85
        failing_reranker = object.__new__(BGEReranker)
        failing_reranker.backend = "api"
        failing_reranker.batch_size = 16
        failing_reranker.rerank_weight = 1.0
        failing_reranker.retrieval_weight = 0.0
        failing_reranker.reranker = Mock(compute_score=Mock(side_effect=RuntimeError("API 503 exhausted")))

        search_fn, read_fn = build_retriever_tools(FakeRetriever(), reranker=failing_reranker, context_top_k=5)
        self.assertIsNotNone(read_fn)
        out = json.loads(search_fn("revenue", top_k=2))
        self.assertEqual([item["chunk_index"] for item in out], [0, 1])
        self.assertLess(out[0]["calibrated_score"], 0.85)
        self.assertEqual(out[0]["text"], "Chunk 0 full text")

        # 2. Cloud API reranker runs concurrently across threads (does not hold retriever_lock)
        rerank_barrier = threading.Barrier(2, timeout=3.0)
        concurrent_reranker = object.__new__(BGEReranker)
        concurrent_reranker.backend = "api"
        concurrent_reranker.batch_size = 16
        concurrent_reranker.rerank_weight = 1.0
        concurrent_reranker.retrieval_weight = 0.0

        def parallel_score(pairs, batch_size=16):
            rerank_barrier.wait()
            return [0.92, 0.40][: len(pairs)]

        concurrent_reranker.reranker = Mock(compute_score=parallel_score)
        search_par, _ = build_retriever_tools(FakeRetriever(), reranker=concurrent_reranker, context_top_k=5)

        results_par = []
        errors_par = []

        def worker(q: str):
            try:
                results_par.append(json.loads(search_par(q, top_k=2)))
            except Exception as exc:
                errors_par.append(exc)

        t_a = threading.Thread(target=worker, args=("query A",))
        t_b = threading.Thread(target=worker, args=("query B",))
        t_a.start()
        t_b.start()
        t_a.join()
        t_b.join()
        self.assertEqual(errors_par, [])
        self.assertEqual(len(results_par), 2)
        self.assertAlmostEqual(results_par[0][0]["calibrated_score"], 0.92)

    def test_build_retriever_tools_forwards_filters_and_reads_surrounding_chunks(self):
        c1 = Chunk(
            text="Chunk 4 content",
            metadata={"chunk_id": "d1_4", "doc_id": "3M_2022_10K", "company": "3M", "gics_sector": "Industrials", "doc_type": "10k", "doc_period": 2022, "chunk_index": 4},
        )
        c2 = Chunk(
            text="Chunk 5 content",
            metadata={"chunk_id": "d1_5", "doc_id": "3M_2022_10K", "company": "3M", "gics_sector": "Industrials", "doc_type": "10k", "doc_period": 2022, "chunk_index": 5},
        )

        class FakeRetriever:
            def __init__(self):
                self.last_kwargs = None
                self.last_read = None

            def search_with_stages(self, **kwargs):
                self.last_kwargs = kwargs
                return RetrievalResults([(c1, 1.0)], [(c1, 1.0)], [(c1, 1.0)])

            def get_document_chunks(self, doc_id, start_index=None, end_index=None):
                self.last_read = (doc_id, start_index, end_index)
                return [c1, c2]

        fake_ret = FakeRetriever()
        reg = ChunkRefRegistry()
        search_fn, read_fn = build_retriever_tools(fake_ret, reranker=None, context_top_k=5, ref_registry=reg)
        self.assertIsNotNone(read_fn)

        search_out = json.loads(search_fn("revenue", gics_sector="Industrials", company="3M", doc_period=2022))
        self.assertEqual(fake_ret.last_kwargs["gics_sector"], "Industrials")
        self.assertNotIn("company", fake_ret.last_kwargs)
        self.assertNotIn("doc_period", fake_ret.last_kwargs)
        self.assertEqual(search_out[0]["ref"], "C1")
        self.assertEqual(search_out[0]["doc_id"], "3M_2022_10K")
        self.assertEqual(search_out[0]["chunk_index"], 4)
        self.assertEqual(reg.resolve("C1"), ("3M_2022_10K", 4))

        read_out = json.loads(read_fn("3M_2022_10K", 4, 5))
        self.assertEqual(fake_ret.last_read, ("3M_2022_10K", 4, 5))
        self.assertEqual([item["ref"] for item in read_out], ["C1", "C2"])
        self.assertEqual([item["chunk_index"] for item in read_out], [4, 5])
        self.assertEqual(format_chunk_for_agent(c2, ref_registry=reg)["ref"], "C2")

    def test_reranker_top2_cliff_protection_and_calibrated_scores(self):
        chunks = [
            (Chunk(text=f"Chunk {i}", metadata={"chunk_id": f"c{i}", "doc_id": "d1", "chunk_index": i}), 1.0 - i * 0.1)
            for i in range(6)
        ]

        def _make_reranker(backend: str, scores: list[float]) -> BGEReranker:
            r = object.__new__(BGEReranker)
            r.backend = backend
            r.batch_size = 16
            r.rerank_weight = 1.0
            r.retrieval_weight = 0.0
            r.reranker = Mock(compute_score=Mock(return_value=scores))
            return r

        # Top-2 protected from cliff_ratio: rank 2 has 0.20 (< 0.95*0.25=0.2375) but is in Top-2 -> KEPT!
        # Rank 3 has 0.18 (< 0.2375) and is rank 3 -> CUT!
        protected_reranker = _make_reranker("api", [0.95, 0.20, 0.18, 0.16, 0.10, 0.05])
        details = protected_reranker.rerank_with_details(
            "q",
            chunks,
            top_k=5,
            min_score=0.15,
            cliff_ratio=0.25,
            protect_top_k=2,
        )
        self.assertEqual([d.chunk.metadata["chunk_id"] for d in details], ["c0", "c1"])
        self.assertAlmostEqual(details[0].calibrated_score, 0.95)
        self.assertAlmostEqual(details[1].calibrated_score, 0.20)

        # Standard multi-evidence above floor & cliff
        api_reranker = _make_reranker("api", [0.95, 0.46, 0.40, 0.017, 0.016, 0.01])
        kept = api_reranker.rerank("q", chunks, top_k=5, min_score=0.15, cliff_ratio=0.25)
        self.assertEqual([c.metadata["chunk_id"] for c, _ in kept], ["c0", "c1", "c2"])
        self.assertAlmostEqual(kept[0][1], 0.95)

        # All below min_score -> empty list (allows gics_sector retry)
        noise_reranker = _make_reranker("api", [0.12, 0.09, 0.05, 0.02, 0.01, 0.005])
        self.assertEqual(noise_reranker.rerank("q", chunks, top_k=5, min_score=0.15, cliff_ratio=0.25), [])

        # Local logits are sigmoid-calibrated before thresholding & exposed in calibrated_score
        local_reranker = _make_reranker("transformers", [3.0, 0.5, -2.5, -4.0, -5.0, -6.0])
        local_details = local_reranker.rerank_with_details("q", chunks, top_k=5, min_score=0.15, cliff_ratio=0.25)
        self.assertEqual([d.chunk.metadata["chunk_id"] for d in local_details], ["c0", "c1"])
        self.assertGreater(local_details[0].calibrated_score, 0.95)
        self.assertGreater(local_details[1].calibrated_score, 0.60)

        # Without cutoff args, preserves full top_k
        self.assertEqual(len(noise_reranker.rerank("q", chunks, top_k=5)), 5)

    def test_retriever_pickle_metadata_filter_matching(self):
        chunk_3m = Chunk(
            text="3M revenue",
            metadata={"chunk_id": "c1", "company": "3M", "doc_type": "10k", "doc_period": 2022, "source_type": "finance", "folder_path": "sec/3m"},
        )
        chunk_aapl = Chunk(
            text="Apple revenue",
            metadata={"chunk_id": "c2", "company": "Apple", "doc_type": "10q", "doc_period": 2023, "source_type": "finance", "folder_path": "sec/aapl"},
        )
        self.assertTrue(Retriever._matches_metadata_filters(chunk_3m, company="3m", doc_type="10K", doc_period=2022))
        self.assertFalse(Retriever._matches_metadata_filters(chunk_aapl, company="3M"))
        self.assertTrue(Retriever._matches_metadata_filters(chunk_aapl, doc_period_after=2023, folder_prefix="sec"))
        self.assertFalse(Retriever._matches_metadata_filters(chunk_3m, doc_period_after=2023))

    @patch("src.rag_system.generation.agent.chat_completion")
    def test_evaluate_agent_question_supports_4_stage_workflow_and_surrounding_reads(self, chat):
        from src.rag_system.evaluation.evaluator import QuestionRecord, evaluate_agent_question

        c0 = Chunk(text="Intro chunk", metadata={"chunk_id": "d1_0", "doc_id": "dsid_1", "chunk_index": 0, "page": "1"})
        c1 = Chunk(text="Detail: limit is 50 MiB", metadata={"chunk_id": "d1_1", "doc_id": "dsid_1", "chunk_index": 1, "page": "2"})

        class FakeRetriever:
            def __init__(self):
                self.last_read = None
                self.last_search_kwargs = None

            def search_with_stages(self, query, **kwargs):
                self.last_search_kwargs = kwargs
                return RetrievalResults([(c0, 1.0)], [(c0, 1.0)], [(c0, 1.0)])

            def get_document_chunks(self, doc_id, start_index=None, end_index=None):
                self.last_read = (doc_id, start_index, end_index)
                return [c1]

        chat.side_effect = [
            _plan_msg(complexity="L2", sub_questions=[{"query": "limit", "gics_sector": "Industrials"}]),
            _judge_msg(sufficient=False, action="read_surrounding", read_refs=[{"chunk_ref": "C1", "radius": 2}]),
            _judge_msg(sufficient=True, action="stop"),
            _final_msg("The limit is 50 MiB."),
        ]

        fake_ret = FakeRetriever()
        record = QuestionRecord(
            question_id="q_wf",
            question_type="basic",
            source_types=["github"],
            question="What is the limit?",
            gold_answer="50 MiB",
            expected_doc_ids=["dsid_1"],
            answer_facts=["limit is 50 MiB"],
            raw={},
        )
        res = evaluate_agent_question(
            record=record,
            retriever=fake_ret,
            reranker=None,
            generator=None,
            bm25_top_k=5,
            vector_top_k=5,
            rrf_top_k=5,
            context_top_k=5,
            max_searches=3,
            include_context_text=True,
            agent_workflow=True,
        )
        self.assertEqual(res.answer, "The limit is 50 MiB.")
        self.assertEqual(fake_ret.last_search_kwargs.get("gics_sector"), "Industrials")
        self.assertEqual(fake_ret.last_read, ("dsid_1", 0, 2))
        self.assertEqual(res.agent_trace["num_searches"], 1)
        self.assertEqual(res.agent_trace["num_reads"], 1)
        self.assertEqual(res.agent_trace["complexity"], "L2")
        self.assertEqual(len(res.contexts), 2)

    def test_split_chunk_units_and_extractive_compression(self):
        from src.rag_system.retrieval.compressor import compress_chunks, split_chunk_units

        text = (
            "[Doc: 3M_2018_10K | Company: 3M | Period: 2018]\n"
            "### Supplemental Cash Flow\n"
            "|**(Millions)**|**2018**|**2017**|\n"
            "|---|---|---|\n"
            "|Cash interest|**328**|214|\n\n"
            "In 2018, U.S. sales at 3M Inc. reached $6.4 billion (see Fig. 2). "
            "Operating cash flow rose $199 million! 第三句中文说明。第四句补充。"
        )
        header, units = split_chunk_units(text)
        self.assertEqual(header, "[Doc: 3M_2018_10K | Company: 3M | Period: 2018]")
        unit_texts = [u for u, _ in units]
        self.assertEqual(unit_texts[0], "### Supplemental Cash Flow")
        self.assertIn("|Cash interest|**328**|214|", unit_texts[1])

        raw_text = (
            "[Doc: 3M_2018_10K | Period: 2018]\n"
            "Boilerplate intro sentence zero. "
            "Context before target sentence one. "
            "CapEx was $1,577 million in 2018. "
            "Context after target sentence three. "
            "Unrelated legal disclaimer four. "
            "Unrelated risk factor five."
        )
        chunk = Chunk(text=raw_text, metadata={"chunk_id": "c1", "doc_id": "3M_2018_10K", "chunk_index": 1})

        class FakeEmbedder:
            def embed_query(self, query: str) -> list[float]:
                return [1.0, 0.0]

            def embed_texts(self, texts) -> list[list[float]]:
                return [[0.9, 0.435] if "CapEx" in t else [0.1, 0.995] for t in texts]

        out = compress_chunks("3M 2018 CapEx", [(chunk, 0.95)], FakeEmbedder(), min_sim=0.40, window=1)
        self.assertIn("CapEx was $1,577 million in 2018.", out[0][0].text)
        self.assertNotIn("Unrelated risk factor five.", out[0][0].text)

    def test_config_defaults_match_spec(self):
        self.assertEqual(CONFIG.agent_rerank_min_score, 0.15)
        self.assertEqual(CONFIG.agent_rerank_cliff_ratio, 0.25)
        self.assertEqual(CONFIG.agent_rerank_protect_top_k, 2)
        self.assertEqual(CONFIG.agent_l1_fast_path_score, 0.85)
        self.assertEqual(CONFIG.agent_search_deadline_seconds, 50)
        self.assertEqual(CONFIG.agent_total_deadline_seconds, 95)
        self.assertEqual(CONFIG.agent_final_max_chunks, 14)
        self.assertEqual(CONFIG.agent_final_max_tokens, 12000)

    def test_answer_question_convenience_wrapper(self):
        with patch("src.rag_system.generation.agent.chat_completion") as chat:
            chat.side_effect = [
                _plan_msg(complexity="L1", sub_questions=[{"query": "q", "gics_sector": None}]),
                _final_msg("Grounded answer"),
            ]
            search = Mock(return_value=json.dumps([
                {"doc_id": "D1", "chunk_index": 0, "calibrated_score": 0.95, "text": "evidence"}
            ]))
            self.assertEqual(answer_question("Question?", search, 2), "Grounded answer")


if __name__ == "__main__":
    unittest.main()
