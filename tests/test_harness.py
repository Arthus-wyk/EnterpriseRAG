import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag_system.evaluation.build_dev_corpus import build_stratified_manifest
from src.rag_system.evaluation.evaluator import (
    QuestionRecord,
    evaluate_agent_question,
    evaluate_question,
    summarize_results,
)
from src.rag_system.evaluation.harness import (
    FactGrader,
    classify_failure,
    compare_summaries,
    compute_doc_recall,
    detect_abstention,
    format_harness_report_markdown,
    regrade_jsonl_file,
    summarize_harness_results,
)
from src.rag_system.generation.agent import run_agent
from src.rag_system.models import Chunk
from src.rag_system.retrieval.retriever import RetrievalResults


class HarnessCoreTest(unittest.TestCase):
    def test_detect_abstention_en_and_zh(self):
        self.assertTrue(detect_abstention("The answer is not available in the retrieved context."))
        self.assertTrue(detect_abstention("Retrieved documents do not contain enough evidence to confirm."))
        self.assertTrue(detect_abstention("检索结果中未提及该配置值，信息不足。"))
        self.assertFalse(detect_abstention("The default limit is 10 MiB per file and 50 MiB total."))
        # Regression: tightened regexes must NOT false-positive on summary/financial phrases
        self.assertFalse(detect_abstention("3M FY2022 CapEx was $1,749 million. No data gaps."))
        self.assertFalse(detect_abstention("There are no data gaps in the consolidated financial statements."))
        self.assertFalse(detect_abstention("Restricted cash of $120M is not available to fund general corporate operations."))
        self.assertFalse(detect_abstention("These marketable securities are not available for sale."))

    def test_compute_doc_recall_multi_doc_and_unanswerable(self):
        self.assertEqual((None, None), compute_doc_recall(["dsid_1"], []))
        self.assertEqual((0.5, False), compute_doc_recall(["dsid_1", "dsid_x"], ["dsid_1", "dsid_2"]))
        self.assertEqual((1.0, True), compute_doc_recall(["dsid_2", "dsid_1"], ["dsid_1", "dsid_2"]))

    def test_lexical_fact_grader_scores_atomic_facts_and_abstention(self):
        grader = FactGrader(mode="lexical")
        res = grader.grade(
            question="What are the upload limits?",
            question_type="basic",
            answer="The default limit is 10 MiB per file (max_file_size) and 50 MiB total (max_total_request_size).",
            gold_answer="10 MiB per file and 50 MiB total.",
            answer_facts=[
                "Default per-file upload limit max_file_size is 10 MiB.",
                "Default total request size limit max_total_request_size is 50 MiB.",
            ],
            expected_doc_ids=["dsid_1"],
            contexts=[{"text_preview": "max_file_size default 10 MiB, max_total_request_size 50 MiB"}],
        )
        self.assertEqual(1.0, res["fact_recall"])
        self.assertFalse(res["abstained"])
        self.assertGreater(res["faithfulness_score"], 0.5)

        unans = grader.grade(
            question="Which accounts were on the allowlist?",
            question_type="info_not_found",
            answer="The retrieved context does not contain enough evidence to identify the allowlist.",
            gold_answer="Must state not answerable.",
            answer_facts=["State not answerable"],
            expected_doc_ids=[],
        )
        self.assertTrue(unans["abstained"])
        self.assertTrue(unans["abstention_correct"])
        self.assertEqual(1.0, unans["fact_recall"])

    def test_llm_grader_parses_structured_verdicts(self):
        class FakeGen:
            def _generate_with_ollama(self, prompt, system_prompt="", response_format=None):
                return json.dumps({
                    "fact_verdicts": [True, False],
                    "faithfulness_score": 0.9,
                    "conflict_resolved": True,
                    "abstention_correct": None,
                    "brief_rationale": "Adopted 30% updated target.",
                })

        grader = FactGrader(mode="llm", generator=FakeGen())
        res = grader.grade(
            question="What % burst credits?",
            question_type="conflicting_info",
            answer="Reserve 30% for priority=high.",
            gold_answer="30%",
            answer_facts=["Reserve 30%", "Earlier was 20%"],
            expected_doc_ids=["dsid_1", "dsid_2"],
            contexts=[{"doc_id": "dsid_1", "text": "Updated target 30%"}],
        )
        self.assertEqual("llm", res["grader"])
        self.assertEqual(0.5, res["fact_recall"])
        self.assertTrue(res["conflict_resolved"])
        self.assertAlmostEqual(0.9, res["faithfulness_score"])

    def test_classify_failure_taxonomy_covers_all_root_causes(self):
        self.assertEqual(
            "rerank_drop",
            classify_failure({
                "question_type": "basic",
                "expected_doc_ids": ["d1"],
                "retrieved_doc_ids": ["d2"],
                "retrieval_hit": False,
                "rrf_retrieval_hit": True,
                "fact_recall": 0.0,
            }),
        )
        self.assertEqual(
            "retrieval_miss",
            classify_failure({
                "question_type": "basic",
                "expected_doc_ids": ["d1"],
                "retrieved_doc_ids": ["d2"],
                "retrieval_hit": False,
                "rrf_retrieval_hit": False,
                "fact_recall": 0.0,
            }),
        )
        self.assertEqual(
            "partial_multi_doc_miss",
            classify_failure({
                "question_type": "project_related",
                "expected_doc_ids": ["d1", "d2"],
                "retrieved_doc_ids": ["d1"],
                "retrieval_hit": True,
                "rrf_retrieval_hit": True,
                "all_doc_recall": 0.5,
                "fact_recall": 0.3,
            }),
        )
        self.assertEqual(
            "hallucination_on_unanswerable",
            classify_failure({
                "question_type": "info_not_found",
                "expected_doc_ids": [],
                "answer": "The accounts are Acme and Beta.",
                "abstained": False,
                "abstention_correct": False,
            }),
        )
        self.assertEqual(
            "pass",
            classify_failure({
                "question_type": "basic",
                "expected_doc_ids": ["d1"],
                "retrieved_doc_ids": ["d1"],
                "retrieval_hit": True,
                "fact_recall": 0.85,
                "abstained": False,
            }),
        )
        # When LLM Judge explicitly marks answer_correct=True, regex abstained=True must NOT veto to false_abstention
        self.assertEqual(
            "pass",
            classify_failure({
                "question_type": "domain-relevant",
                "expected_doc_ids": ["3M_2022_10K"],
                "retrieved_doc_ids": ["3M_2022_10K"],
                "retrieval_hit": True,
                "answer": "Yes, net sales were $34.2B; segment breakdown was not mentioned.",
                "grader": "llm",
                "answer_correct": True,
                "abstained": True,
                "fact_recall": 1.0,
            }),
        )

    def test_agent_evaluation_and_harness_summary_and_regrade(self):
        chunk = Chunk(
            text="The new metric is stream.timebox_finalized with labels route and model.",
            metadata={"chunk_id": "c1", "doc_id": "dsid_1", "source_type": "github", "chunk_index": 0},
        )

        class FakeRetriever:
            def search_with_stages(self, query, **_kwargs):
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        def fake_chat(messages, **kwargs):
            sys_prompt = messages[0]["content"]
            if "Stage 1" in sys_prompt:
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "is_clear": True,
                        "complexity": "L1",
                        "sub_questions": [{"query": "stream.timebox_finalized", "gics_sector": None}],
                        "clarification_needed": "",
                    }),
                    "_usage": {"prompt_tokens": 120, "completion_tokens": 25},
                }
            if "Stage 3" in sys_prompt:
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "sufficient": True,
                        "sub_coverage": [],
                        "missing_info": "",
                        "action": "stop",
                        "followup_queries": [],
                        "read_refs": [],
                    }),
                    "_usage": {"prompt_tokens": 80, "completion_tokens": 15},
                }
            return {
                "role": "assistant",
                "content": "The metric is stream.timebox_finalized with labels route and model.",
                "_usage": {"prompt_tokens": 200, "completion_tokens": 30},
            }

        record = QuestionRecord(
            question_id="qst_1",
            question_type="basic",
            source_types=["github"],
            question="What is the new metric?",
            gold_answer="stream.timebox_finalized",
            expected_doc_ids=["dsid_1"],
            answer_facts=[
                "The new metric is named stream.timebox_finalized.",
                "It includes labels for route and model.",
            ],
            raw={},
        )

        with patch("src.rag_system.generation.agent.chat_completion", side_effect=fake_chat):
            eval_res = evaluate_agent_question(
                record=record,
                retriever=FakeRetriever(),
                reranker=None,
                generator=None,
                bm25_top_k=5,
                vector_top_k=5,
                rrf_top_k=5,
                context_top_k=5,
                max_searches=3,
                include_context_text=True,
                grader=FactGrader(mode="lexical"),
            )

        self.assertEqual("agent", eval_res.mode)
        self.assertEqual("pass", eval_res.failure_mode)
        self.assertEqual(1.0, eval_res.fact_recall)
        self.assertEqual(1, eval_res.agent_trace["num_searches"])
        self.assertEqual(400, eval_res.agent_trace["prompt_tokens"])

        summary = summarize_results([eval_res])
        self.assertEqual(1.0, summary["pass_rate"])
        md = format_harness_report_markdown(summary["harness"])
        self.assertIn("Failure Taxonomy", md)
        self.assertIn("basic", md)
        cmp_md = compare_summaries(summary["harness"], summary["harness"], "A", "B")
        self.assertIn("Pass Rate", cmp_md)

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "run.jsonl"
            p.write_text(json.dumps(eval_res.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8")
            enriched, regraded_summary = regrade_jsonl_file(p, grader_mode="lexical")
            self.assertEqual(1, len(enriched))
            self.assertEqual(1.0, regraded_summary["pass_rate"])


class StratifiedDevCorpusTest(unittest.TestCase):
    def test_build_stratified_manifest_guarantees_all_gold_docs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "all_documents"
            for src in ("github", "jira", "slack"):
                for i in range(5):
                    p = root / src / f"dsid_{src}{i}__doc_{i}.txt"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(f"{src} doc {i}", encoding="utf-8")
            qpath = root / "questions.jsonl"
            qpath.write_text(
                json.dumps({
                    "question_id": "q1",
                    "expected_doc_ids": ["dsid_github0", "dsid_jira2"],
                }) + "\n",
                encoding="utf-8",
            )
            manifest = Path(directory) / "manifest.jsonl"
            summary = build_stratified_manifest(
                raw_data_dir=root,
                questions_path=qpath,
                target_docs=6,
                seed=42,
                manifest_path=manifest,
            )
            self.assertEqual(2, summary["found_gold_docs"])
            self.assertEqual([], summary["missing_gold_docs"])
            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            gold_in_manifest = {r["doc_id"] for r in rows if r["is_gold"]}
            self.assertEqual({"dsid_github0", "dsid_jira2"}, gold_in_manifest)


class FinanceBenchEvaluationTest(unittest.TestCase):
    def test_load_financebench_jsonl_and_compute_page_recall_with_rerank(self):
        from src.rag_system.evaluation.evaluator import (
            evaluate_retrieval_question,
            load_questions,
            summarize_retrieval_results,
        )
        from src.rag_system.evaluation.harness import compute_page_recall

        sample = {
            "financebench_id": "financebench_id_00499",
            "company": "3M",
            "doc_name": "3M_2022_10K",
            "question_type": "domain-relevant",
            "question_reasoning": "Logical reasoning",
            "question": "Is 3M a capital-intensive business based on FY2022 data?",
            "answer": "No, CAPEX/Revenue Ratio: 5.1%",
            "justification": "CAPEX/Revenue and ROA",
            "evidence": [
                {"doc_name": "3M_2022_10K", "evidence_page_num": 47, "evidence_text": "Income statement"},
                {"doc_name": "3M_2022_10K", "evidence_page_num": 49, "evidence_text": "Balance sheet"},
                {"doc_name": "3M_2022_10K", "evidence_page_num": 51, "evidence_text": "Cash flows"},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            qfile = Path(directory) / "fb.jsonl"
            qfile.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            records = load_questions(qfile)

        self.assertEqual(1, len(records))
        rec = records[0]
        self.assertEqual("financebench_id_00499", rec.question_id)
        self.assertEqual(["3M_2022_10K"], rec.expected_doc_ids)
        # 0-indexed [47, 49, 51] -> 1-indexed [48, 50, 52]
        self.assertEqual([48, 50, 52], [p["page"] for p in rec.expected_evidence_pages])

        c_miss = Chunk(text="Other page", metadata={"chunk_id": "c0", "doc_id": "3M_2022_10K", "page": "10", "page_start": 10, "page_end": 10, "chunk_index": 0})
        c_hit1 = Chunk(text="Income + BS", metadata={"chunk_id": "c1", "doc_id": "3M_2022_10K", "page": "48-50", "page_start": 48, "page_end": 50, "chunk_index": 1})
        c_hit2 = Chunk(text="Cash flow", metadata={"chunk_id": "c2", "doc_id": "3M_2022_10K", "page": "52", "page_start": 52, "page_end": 52, "chunk_index": 2})

        class FakeRetriever:
            def search_with_stages(self, query, **_kwargs):
                return RetrievalResults(
                    bm25_results=[(c_miss, 1.0), (c_hit1, 0.8)],
                    vector_results=[(c_hit1, 0.9), (c_miss, 0.7)],
                    candidates=[(c_miss, 0.9), (c_hit1, 0.8), (c_hit2, 0.7)],
                )

        class FakeReranker:
            def rerank(self, query, candidates, top_k=5):
                return [(c_hit1, 0.99), (c_hit2, 0.95)][:top_k]

        res = evaluate_retrieval_question(rec, FakeRetriever(), 10, 10, 2, False, reranker=FakeReranker(), rrf_top_k=5)
        self.assertAlmostEqual(2 / 3, res["bm25_page_recall"])
        self.assertAlmostEqual(2 / 3, res["rrf_page_recall"])
        self.assertAlmostEqual(1.0, res["final_page_recall"])
        self.assertTrue(res["final_page_all_hit"])
        self.assertEqual(1, res["final_page_rank"])

        summary = summarize_retrieval_results([res])
        self.assertAlmostEqual(1.0, summary["final_page_recall"])
        self.assertAlmostEqual(1.0, summary["final_all_doc_recall"])
        self.assertEqual((1.0, True, 1), compute_page_recall(res["final"], rec.expected_evidence_pages))

    def test_financebench_accuracy_grading_lexical_and_llm(self):
        lex_grader = FactGrader(mode="lexical")
        ok1 = lex_grader.grade(
            question="What is the FY2018 CapEx (in USD millions) for 3M?",
            question_type="metrics-generated",
            answer="3M's FY2018 capital expenditure was $1,577 million.",
            gold_answer="$1577.00",
            answer_facts=[],
            expected_doc_ids=["3M_2018_10K"],
            contexts=[{"text": "Purchases of property, plant and equipment (PP&E) (1,577)"}],
        )
        self.assertTrue(ok1["answer_correct"])
        self.assertEqual(1.0, ok1["fact_recall"])

        ok2 = lex_grader.grade(
            question="What is FY2018 net PP&E in USD billions?",
            question_type="metrics-generated",
            answer="Year-end FY2018 net PP&E was $8.74 billion ($8,738 million).",
            gold_answer="$8.70",
            answer_facts=[],
            expected_doc_ids=["3M_2018_10K"],
        )
        self.assertTrue(ok2["answer_correct"])

        wrong_yn = lex_grader.grade(
            question="Does 3M have a healthy liquidity profile?",
            question_type="domain-relevant",
            answer="Yes, 3M has a healthy liquidity profile with a quick ratio of 0.96.",
            gold_answer="No. The quick ratio for 3M was 0.96, below 1x.",
            answer_facts=[],
            expected_doc_ids=["3M_2023Q2_10Q"],
        )
        self.assertFalse(wrong_yn["answer_correct"])

        class FakeJudgeGen:
            def _generate_with_ollama(self, prompt, system_prompt="", response_format=None):
                assert "CAPEX/Revenue" in prompt
                return json.dumps({
                    "answer_correct": True,
                    "faithfulness_score": 0.95,
                    "brief_rationale": "Matches conclusion and key ratios.",
                })

        llm_grader = FactGrader(mode="llm", generator=FakeJudgeGen())
        llm_res = llm_grader.grade(
            question="Is 3M capital-intensive?",
            question_type="domain-relevant",
            answer="No, 3M's CapEx/Revenue is 5.1% and ROA is 12.4%.",
            gold_answer="No, CAPEX/Revenue Ratio: 5.1%, ROA: 12.4%",
            answer_facts=[],
            expected_doc_ids=["3M_2022_10K"],
            contexts=[{"doc_id": "3M_2022_10K", "page": "48", "text": "Net sales 34,229"}],
            justification="CAPEX/Revenue and ROA",
        )
        self.assertEqual("llm", llm_res["grader"])
        self.assertTrue(llm_res["answer_correct"])
        self.assertEqual(1.0, llm_res["fact_recall"])

        summary = summarize_harness_results([{
            "question_type": "domain-relevant",
            "expected_doc_ids": ["3M_2022_10K"],
            "retrieved_doc_ids": ["3M_2022_10K"],
            "retrieval_hit": True,
            "rrf_retrieval_hit": True,
            "retrieval_rank": 1,
            "rrf_retrieval_rank": 1,
            "page_recall": 1.0,
            "page_hit": True,
            "page_all_hit": True,
            "page_mrr": 1.0,
            "bm25_page_recall": 0.5,
            "vector_page_recall": 1.0,
            "rrf_page_recall": 1.0,
            "answer": "No",
            **llm_res,
        }])
        self.assertEqual(1.0, summary["accuracy"])
        self.assertEqual(1.0, summary["page_recall"])
        md = format_harness_report_markdown(summary)
        self.assertIn("Accuracy", md)
        self.assertIn("Page Recall", md)

    def test_evaluator_passes_full_untruncated_chunk_text_to_llm_faithfulness_judge(self):
        # Verify both >500-char text_preview truncation and >800-char judge truncation are eliminated,
        # and LLM Judge answer_correct=True clears false regex abstention.
        long_table_tail = "FINAL_TABLE_VALUE_USD_1577_MILLION"
        long_text = ("A" * 950) + " " + long_table_tail
        chunk = Chunk(
            text=long_text,
            metadata={"chunk_id": "c_long", "doc_id": "3M_2018_10K", "page": "52", "page_start": 52, "page_end": 52, "chunk_index": 0},
        )

        class FakeRetriever:
            def search_with_stages(self, query, **_kwargs):
                return RetrievalResults([(chunk, 1.0)], [(chunk, 1.0)], [(chunk, 1.0)])

        captured_judge_prompts: list[str] = []

        class CapturingJudgeGen:
            def _generate_with_ollama(self, prompt, system_prompt="", response_format=None):
                captured_judge_prompts.append(prompt)
                return json.dumps({
                    "answer_correct": True,
                    "faithfulness_score": 1.0,
                    "brief_rationale": "Exact match found in full table text.",
                })

        def fake_chat(messages, **_kwargs):
            sys_prompt = messages[0]["content"]
            if "Stage 1" in sys_prompt:
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "is_clear": True,
                        "complexity": "L1",
                        "sub_questions": [{"query": "3M FY2018 CapEx", "gics_sector": None}],
                        "clarification_needed": "",
                    }),
                }
            if "Stage 3" in sys_prompt:
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "sufficient": True,
                        "sub_coverage": [],
                        "missing_info": "",
                        "action": "stop",
                        "followup_queries": [],
                        "read_refs": [],
                    }),
                }
            return {
                "role": "assistant",
                "content": "3M FY2018 CapEx was $1,577 million. Note: subsidiary breakdown was not specified. No data gaps.",
            }

        record = QuestionRecord(
            question_id="fb_full_ctx",
            question_type="metrics-generated",
            source_types=["finance"],
            question="What is 3M FY2018 CapEx?",
            gold_answer="$1577.00",
            expected_doc_ids=["3M_2018_10K"],
            answer_facts=[],
            raw={},
            expected_evidence_pages=[{"doc_id": "3M_2018_10K", "page": 52}],
        )

        with patch("src.rag_system.generation.agent.chat_completion", side_effect=fake_chat):
            eval_res = evaluate_agent_question(
                record=record,
                retriever=FakeRetriever(),
                reranker=None,
                generator=None,
                bm25_top_k=5,
                vector_top_k=5,
                rrf_top_k=5,
                context_top_k=5,
                max_searches=3,
                include_context_text=False,  # output uses preview, but judge MUST receive full text!
                grader=FactGrader(mode="llm", generator=CapturingJudgeGen()),
            )

        self.assertEqual(len(captured_judge_prompts), 1)
        self.assertIn(long_table_tail, captured_judge_prompts[0])
        # Serialized output still respects include_context_text=False
        self.assertIn("text_preview", eval_res.contexts[0])
        self.assertNotIn("text", eval_res.contexts[0])
        # LLM Judge answer_correct=True -> abstained=False and failure_mode="pass" (not false_abstention!)
        self.assertTrue(eval_res.answer_correct)
        self.assertFalse(eval_res.abstained)
        self.assertEqual(eval_res.failure_mode, "pass")
        self.assertEqual(eval_res.page_recall, 1.0)

    def test_llm_judge_semantic_abstained_overrides_regex_in_both_branches(self):
        # 1) answer_facts branch: answer contains regex phrase "not available in the retrieved context"
        # as a secondary caveat, but LLM judge explicitly sets abstained=False.
        class FactsJudgeGen:
            def _generate_with_ollama(self, prompt, system_prompt="", response_format=None):
                return json.dumps({
                    "fact_verdicts": [True, True],
                    "faithfulness_score": 0.95,
                    "conflict_resolved": None,
                    "abstention_correct": None,
                    "abstained": False,
                    "brief_rationale": "Core facts answered; trailing note is only a secondary caveat.",
                })

        grader_facts = FactGrader(mode="llm", generator=FactsJudgeGen())
        res_facts = grader_facts.grade(
            question="What production rate changes is Boeing forecasting?",
            question_type="novel-generated",
            answer="Boeing plans to increase 737, 787, and 777X rates. Not available in the retrieved context: exact 737 milestone.",
            gold_answer="Increase in 737, 787, 777X rates.",
            answer_facts=["Increase 737 and 787 rates", "Resume/increase 777X"],
            expected_doc_ids=["BOEING_2022_10K"],
            contexts=[{"doc_id": "BOEING_2022_10K", "text": "Boeing forecasts higher rates for 737, 787, 777X."}],
        )
        self.assertFalse(res_facts["abstained"])
        self.assertTrue(res_facts["answer_correct"])

        # 2) gold_answer branch: answer is wrong AND has regex phrase, but LLM judge says abstained=False ->
        # should NOT be misclassified as false_abstention.
        class GoldJudgeGen:
            def _generate_with_ollama(self, prompt, system_prompt="", response_format=None):
                return json.dumps({
                    "answer_correct": False,
                    "faithfulness_score": 0.8,
                    "abstained": False,
                    "brief_rationale": "Wrong figure (0.71 vs 0.54); did not abstain.",
                })

        grader_gold = FactGrader(mode="llm", generator=GoldJudgeGen())
        res_gold = grader_gold.grade(
            question="Does Verizon have healthy liquidity?",
            question_type="domain-relevant",
            answer="Quick ratio is 0.71. Note: prior period breakdown is not available in the retrieved context.",
            gold_answer="No. Quick ratio was 0.54.",
            answer_facts=[],
            expected_doc_ids=["VERIZON_2022_10K"],
            contexts=[{"doc_id": "VERIZON_2022_10K", "text": "Balance sheet data..."}],
        )
        self.assertFalse(res_gold["answer_correct"])
        self.assertFalse(res_gold["abstained"])
        self.assertEqual(
            "synthesis_or_conflict_error",
            classify_failure({
                "question_type": "domain-relevant",
                "expected_doc_ids": ["VERIZON_2022_10K"],
                "retrieved_doc_ids": ["VERIZON_2022_10K"],
                "retrieval_hit": True,
                **res_gold,
            }),
        )

    def test_llm_judge_context_budget_keeps_whole_chunks_and_caps_total(self):
        captured: list[str] = []

        class BudgetJudgeGen:
            def _generate_with_ollama(self, prompt, system_prompt="", response_format=None):
                captured.append(prompt)
                return json.dumps({
                    "answer_correct": True,
                    "faithfulness_score": 1.0,
                    "abstained": False,
                    "brief_rationale": "ok",
                })

        # 4 chunks x 15,000 chars = 60,000 chars (> MAX_JUDGE_CONTEXT_CHARS=40,000)
        # First 2 chunks (30,000 chars) should be included completely; 3rd & 4th skipped.
        chunks = [
            {"doc_id": f"DOC_{i}", "text": f"HEAD_{i}_" + ("x" * 14980) + f"_TAIL_{i}"}
            for i in range(4)
        ]
        grader = FactGrader(mode="llm", generator=BudgetJudgeGen())
        grader.grade(
            question="Test budget?",
            question_type="metrics-generated",
            answer="$100",
            gold_answer="$100",
            answer_facts=[],
            expected_doc_ids=["DOC_0"],
            contexts=chunks,
        )
        self.assertEqual(len(captured), 1)
        prompt = captured[0]
        self.assertIn("_TAIL_0", prompt)
        self.assertIn("_TAIL_1", prompt)
        self.assertNotIn("HEAD_2_", prompt)
        self.assertNotIn("HEAD_3_", prompt)


if __name__ == "__main__":
    unittest.main()
