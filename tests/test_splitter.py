import unittest

from src.rag_system.chunking.splitter import split_documents
from src.rag_system.chunking.text_splitter import find_cut_position, find_overlap
from src.rag_system.ingestion.cleaner import extract_title_from_source, preprocess_text
from src.rag_system.models import Document


class PreprocessTextTest(unittest.TestCase):
    def test_unescapes_serialized_long_line_but_preserves_legitimate_escapes(self) -> None:
        """验证长压平行能正确还原字面量 \\n，且不误伤短模板字符串和代码围栏。"""
        raw = (
            "Doc Title\n\n"
            'Context: intro line.\\n\\nQuery:\\n  SELECT a, b\\n  FROM infra.gpu_utilization_daily\\n'
            'Note: \\"quoted\\" value and literal \\\\n stays intact.\n'
            '  input_template: "<SYSTEM> \\nUser: {q} \\nAssistant:"\n'
            "```bash\n"
            'curl -w "%{http_code}\\n%{time_total}\\n%{size}\\n" https://example.com\n'
            "```\n"
        )
        cleaned = preprocess_text(raw)
        self.assertIn("Query:\n  SELECT a, b\n  FROM infra.gpu_utilization_daily", cleaned)
        self.assertIn('Note: "quoted" value and literal \\\\n stays intact.', cleaned)
        # 少于 3 个字面量 \n 的短行应保持原样
        self.assertIn('  input_template: "<SYSTEM> \\nUser: {q} \\nAssistant:"', cleaned)
        # 代码围栏内部绝不解码转义字符
        self.assertIn('curl -w "%{http_code}\\n%{time_total}\\n%{size}\\n"', cleaned)

    def test_preserves_indentation_and_collapses_extra_blank_lines(self) -> None:
        """验证保留行首缩进，并将多余连续空行折叠为单个空行。"""
        raw = "Title\r\n\r\n\r\n  indented line   \r\n\r\n\r\n    deeper indent\t\r\n"
        cleaned = preprocess_text(raw)
        self.assertEqual("Title\n\n  indented line\n\n    deeper indent", cleaned)

    def test_json_serialized_line_keeps_escaped_quotes(self) -> None:
        """验证以 { 开头的 JSON 压平行在还原换行时保留字符串内部的 \\\"。"""
        raw = (
            '{\\n  "msg": "hello \\"world\\"",\\n  "a": 1,\\n  "b": 2,'
            '\\n  "c": 3,\\n  "long_field": "' + "x" * 90 + '"\\n}'
        )
        cleaned = preprocess_text(raw)
        self.assertIn('\n  "msg": "hello \\"world\\""', cleaned)


class SafeSentenceSplitTest(unittest.TestCase):
    def test_does_not_split_inside_identifiers_versions_domains_or_abbreviations(self) -> None:
        """验证不会在表名、版本号、域名、文件名等标识符内部按句号断开。"""
        line = (
            "Query FROM infra.gpu_utilization_daily using v2.8 on grafana.redwood.ai "
            "and e.g. smoke_report.json with 1,800 rows at 09:12:00 cleanly finishes."
        )
        # 预算恰好落在 "infra." 之后，应回退到空格处切分而非在点号后断开
        cut = find_cut_position(line, chunk_size=26)
        self.assertNotEqual(line[:cut], "Query FROM infra.")
        self.assertEqual(line[:cut], "Query FROM")

    def test_prefers_real_sentence_end_over_abbreviations_and_numbers(self) -> None:
        """验证忽略序号 1. 与缩写 e.g.，准确命中真正句末。"""
        line = "1. Check e.g. v2.8 config on host.internal. Then restart the worker service now."
        cut = find_cut_position(line, chunk_size=55)
        self.assertEqual(line[:cut], "1. Check e.g. v2.8 config on host.internal.")

    def test_handles_chinese_sentence_boundaries(self) -> None:
        """验证中英混排时忽略标识符点号、按中文句号切分。"""
        line = "第一句话包含版本v2.8和字段infra.daily。第二句话继续说明后续步骤和监控要求。"
        cut = find_cut_position(line, chunk_size=30)
        self.assertEqual(line[:cut], "第一句话包含版本v2.8和字段infra.daily。")


class CodeFenceAndFallbackTest(unittest.TestCase):
    def test_single_line_document_still_produces_chunk(self) -> None:
        """验证单行文档兜底保留正文，不再丢失。"""
        doc = Document(source="all_documents/slack/one_line.txt", text="Only a single line of text.")
        chunks = split_documents([doc], chunk_size=600, chunk_overlap=80)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].title, "Only a single line of text.")
        self.assertEqual(chunks[0].text, "Only a single line of text.")

    def test_document_starting_with_code_fence_keeps_fence_intact(self) -> None:
        """验证首行就是代码围栏时不吞掉开围栏，改用文件名作为标题。"""
        doc = Document(
            source="all_documents/confluence/snippet.md",
            text="```python\ndef foo():\n    return 1\n```",
        )
        chunks = split_documents([doc], chunk_size=600, chunk_overlap=80)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].title, "snippet")
        self.assertIn("    return 1", chunks[0].text)
        self.assertTrue(chunks[0].text.startswith("```python\n"))
        self.assertTrue(chunks[0].text.endswith("\n```"))

    def test_preserves_yaml_indentation_and_splits_oversized_fence_on_lines(self) -> None:
        """验证超长 YAML 代码块按完整行切分、保留缩进且每块围栏成对闭合。"""
        yaml_lines = [f"      - name: step_{i:02d}\n        run: ./scripts/run_{i:02d}.sh --flag" for i in range(12)]
        body = "eng-ml\n\nmaya: draft:\n\n```yaml\njobs:\n  smoke:\n    steps:\n" + "\n".join(yaml_lines) + "\n```"
        doc = Document(source="all_documents/slack/yaml.txt", text=body)
        chunks = split_documents([doc], chunk_size=300, chunk_overlap=60)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 300)
            # 包含围栏的块必须成对闭合
            fence_lines = [l for l in chunk.text.splitlines() if l.strip().startswith("```")]
            self.assertEqual(len(fence_lines) % 2, 0, f"Unbalanced fence in:\n{chunk.text}")
        joined = "\n".join(c.text for c in chunks)
        self.assertIn("      - name: step_00", joined)
        self.assertIn("        run: ./scripts/run_11.sh --flag", joined)


class OverlapStabilityTest(unittest.TestCase):
    def test_find_overlap_never_inserts_ellipsis_and_is_verbatim(self) -> None:
        """验证 overlap 不插入 '...'，且必须是上一块的精确原文后缀。"""
        text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi."
        ov = find_overlap(text, chunk_overlap=35)
        self.assertTrue(ov)
        self.assertFalse(ov.startswith("..."))
        self.assertTrue(text.endswith(ov))
        self.assertLessEqual(len(ov), 35)
        self.assertGreaterEqual(len(ov), 17)

    def test_overlap_preserved_even_when_next_line_is_near_chunk_size(self) -> None:
        """验证下一行接近 chunk_size 上限时仍稳定保留可用重叠，不再直接舍弃。"""
        line_a = "Sentence A " + ("alpha " * 80).strip() + "."
        line_b = "Sentence B " + ("beta " * 110).strip() + "."
        # line_b 约 562 字符，接近 chunk_size=600，旧实现会直接丢弃全部 overlap
        doc = Document(source="all_documents/confluence/test.txt", text=f"Title\n\n{line_a}\n{line_b}")
        chunks = split_documents([doc], chunk_size=600, chunk_overlap=80)

        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 600)
            self.assertNotIn("...", chunk.text)

        for prev, nxt in zip(chunks, chunks[1:]):
            # 相邻块之间应保留至少 20 个连续原文字符的重叠
            prev_tail = prev.text[-100:]
            first_line = nxt.text.splitlines()[0]
            self.assertGreaterEqual(len(first_line), 20)
            self.assertIn(first_line[:20], prev_tail)

    def test_does_not_prepend_tiny_mid_word_fragment_before_large_code_block(self) -> None:
        """验证大代码块前剩余空间过小时不强行拼接残缺碎词。"""
        intro = "Intro paragraph with human-readable example:"
        code = "```yaml\n" + "\n".join(f"key_{i:02d}: value_{i:02d}" for i in range(16)) + "\n```"
        # chunk_size 仅比代码块略大，剩余空间不足最小有效重叠长度
        chunk_size = len(code) + 10
        doc = Document(source="all_documents/github/code.txt", text=f"Title\n\n{intro}\n{code}")
        chunks = split_documents([doc], chunk_size=chunk_size, chunk_overlap=60)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[1].text.startswith("```yaml\n"))


class SourceAdaptersTest(unittest.TestCase):
    def test_gmail_splits_per_email_strips_quotes_and_prefixes_continuations(self) -> None:
        """验证 Gmail 适配器按 From 拆封、裁剪历史引用，并为超长单封续块补发件人/日期前缀。"""
        long_body = " ".join(f"Detail sentence number {i} about rollout gating." for i in range(20))
        raw = (
            "Private upgrades beta plan\n\n"
            "From: Vivek Kulkarni <vivek@redwood.ai>\n"
            "Date: Wed, May 14, 2025\n"
            "Subject: Private upgrades beta plan\n\n"
            f"{long_body}\n\n"
            "From: Connor O'Brien <connor@redwood.ai>\n"
            "Date: Wed, May 14, 2025 11:03 AM\n"
            "Subject: Re: Private upgrades beta plan\n\n"
            "Supportive on beta gating with strict version pinning.\n\n"
            "On Wed, May 14, 2025 Vivek Kulkarni <vivek@redwood.ai> wrote:\n"
            "> Detail sentence number 0 about rollout gating.\n"
            "> Quoted older context that should be stripped.\n"
        )
        doc = Document(source="all_documents/gmail/thread.txt", text=raw)
        chunks = split_documents([doc], chunk_size=450, chunk_overlap=60)

        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 450)
            # 绝不跨邮件混块：单个 chunk 中原始 From: 邮件头行最多出现 1 次
            raw_from_lines = [l for l in chunk.text.splitlines() if l.startswith("From: ")]
            self.assertLessEqual(len(raw_from_lines), 1)
            # 引用的历史内容与引导行已被裁剪
            self.assertNotIn("Quoted older context", chunk.text)
            self.assertNotIn("wrote:", chunk.text)

        # 第一封超长邮件的续块应带紧凑 [From: ... | Date: ...] 前缀
        self.assertTrue(
            any(c.text.startswith("[From: Vivek Kulkarni | Date: Wed, May 14, 2025]") for c in chunks)
        )
        # 第二封邮件应独立成块，正文完整保留
        self.assertTrue(any("Supportive on beta gating" in c.text for c in chunks))

    def test_slack_groups_speaker_with_code_block_and_uses_turn_overlap(self) -> None:
        """验证 Slack 适配器将发言人与紧随代码块绑定，并在块间按完整发言重叠。"""
        raw = (
            "eng-ml\n\n"
            "maya: first short update about flaky runners.\n"
            "sam: second short update confirming local pass.\n"
            "jt: third update pointing to cache timeout.\n"
            "maya: draft workflow snippet:\n\n"
            "```yaml\n"
            "name: eval-smoke\n"
            "jobs:\n"
            "  smoke:\n"
            "    runs-on: ubuntu-latest\n"
            "```\n"
            "lina: looks clean, let us add a 20m timeout.\n"
        )
        doc = Document(source="all_documents/slack/thread.txt", text=raw)
        chunks = split_documents([doc], chunk_size=260, chunk_overlap=80)

        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 260)
        # maya 的引导语与 YAML 代码块必须绑定在同一 chunk
        yaml_chunks = [c for c in chunks if "runs-on: ubuntu-latest" in c.text]
        self.assertEqual(len(yaml_chunks), 1)
        self.assertIn("maya: draft workflow snippet:", yaml_chunks[0].text)

    def test_fireflies_separates_summary_and_transcript_with_date_prefix(self) -> None:
        """验证 Fireflies 适配器将摘要/会议头与逐字稿分离，逐字稿块附带日期前缀。"""
        raw = (
            "Security review (Cascade)\n\n"
            "Summary: Reviewed audit logging and KMS encryption.\n"
            "Action: Naomi to send audit event schema.\n"
            "Meeting header\n"
            "Date: 2025-06-12\n"
            "Attendees: Markus, Naomi, Priya\n\n"
            "---\n\n"
            "[00:00] Markus Klein: Thanks everyone for joining the security review.\n"
            "[00:15] Priya Nair: We want to go deep on audit logging and evidence.\n"
            "[00:35] Naomi Feldman: We emit deterministic upgrade lifecycle events.\n"
            "[00:55] Daniel Cho: Logs need to stay inside our VPC account.\n"
        )
        doc = Document(source="all_documents/fireflies/review.txt", text=raw)
        chunks = split_documents([doc], chunk_size=260, chunk_overlap=70)

        self.assertGreaterEqual(len(chunks), 3)
        # 摘要区不应混入 [00:00] 逐字稿，逐字稿区均带 [Transcript | Date: 2025-06-12] 前缀
        self.assertIn("Summary: Reviewed audit logging", chunks[0].text)
        self.assertNotIn("[00:00]", chunks[0].text)
        transcript_chunks = [c for c in chunks if "[00:" in c.text]
        self.assertGreaterEqual(len(transcript_chunks), 2)
        for chunk in transcript_chunks:
            self.assertLessEqual(len(chunk.text), 260)
            self.assertTrue(chunk.text.startswith("[Transcript | Date: 2025-06-12]\n"))

    def test_confluence_binds_headings_to_body_and_prefixes_long_section_continuations(self) -> None:
        """验证 Confluence 适配器不将标题孤立在上一块末尾，且超长小节续块带层级路径前缀。"""
        long_option = " ".join(f"Centralized evaluation benefit {i} avoids rule drift." for i in range(15))
        raw = (
            "ADR-017: Retention policy\n\n"
            "## Status\n"
            "Published (ADR-017)\n\n"
            "## Decision summary\n"
            "Policies are evaluated in control plane and cached as snapshots.\n\n"
            "## Context\n"
            "Customer retention policies must be enforced consistently across storage tiers and regions.\n\n"
            "## Considered options\n"
            "### Option B: Control plane\n"
            f"{long_option}\n"
        )
        doc = Document(source="all_documents/confluence/adr.txt", text=raw)
        chunks = split_documents([doc], chunk_size=320, chunk_overlap=50)

        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 320)
            # 任意 chunk 末尾绝不能出现孤立的 Markdown 标题行
            last_line = chunk.text.splitlines()[-1].strip()
            self.assertFalse(last_line.startswith("#"), f"Stranded heading in:\n{chunk.text}")

        # ## Context 必须和其正文在同一块中
        ctx_chunks = [c for c in chunks if "## Context" in c.text]
        self.assertEqual(len(ctx_chunks), 1)
        self.assertIn("Customer retention policies", ctx_chunks[0].text)
        # 超长子节续块应携带层级路径前缀
        self.assertTrue(
            any(c.text.startswith("[Considered options > Option B: Control plane]\n") for c in chunks)
        )

    def test_google_drive_binds_tab_and_colon_headings(self) -> None:
        """验证 Google Drive 适配器识别 TAB 与独立冒号标题，不误伤小节内普通正文。"""
        body_a = " ".join(f"Metric row {i} tracks fleet GPU utilization." for i in range(12))
        raw = (
            "Utilization mosaic\n\n"
            "TAB: Summary\n"
            "Last updated: 2026-10-12\n\n"
            "Executive summary:\n"
            f"{body_a}\n\n"
            "Observations and anomalies:\n"
            "Cluster cl-apac-sg-1 showed a coordinated batch microburst.\n"
        )
        doc = Document(source="all_documents/google_drive/mosaic.txt", text=raw)
        chunks = split_documents([doc], chunk_size=320, chunk_overlap=50)

        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 320)
            self.assertFalse(chunk.text.splitlines()[-1].strip().endswith("anomalies:"))
        obs_chunks = [c for c in chunks if "Observations and anomalies:" in c.text]
        self.assertEqual(len(obs_chunks), 1)
        self.assertIn("cl-apac-sg-1", obs_chunks[0].text)


class FilenameTitleExtractionTest(unittest.TestCase):
    def test_extract_title_from_source_strips_id_and_timestamp_but_keeps_keys(self) -> None:
        """验证文件名标题清洗会剥离 dsid 前缀和 Unix 时间戳，保留工单/PR 编号与日期。"""
        self.assertEqual(
            extract_title_from_source(
                "all_documents/slack/dsid_0447408b8e874f2b977d2c9238f32664__2151234567-gha-eval-smoke-runner-flapping.txt"
            ),
            "gha eval smoke runner flapping",
        )
        self.assertEqual(
            extract_title_from_source(
                "all_documents/jira/dsid_000ddeea5e2c4186a731a7e79179e1c0__SUP-359481-unexpected-5xx-elevation.txt"
            ),
            "SUP-359481 unexpected 5xx elevation",
        )
        self.assertEqual(
            extract_title_from_source(
                "all_documents/github/dsid_00674f76a6984894add59475bbeef442__pr-29012-cost-pilot-suggester.txt"
            ),
            "pr-29012 cost pilot suggester",
        )
        self.assertEqual(
            extract_title_from_source(
                "all_documents/fireflies/dsid_05faa1ab6427403888a06d7083c7f0a9__2025-06-12-security-review.txt"
            ),
            "2025-06-12 security review",
        )

    def test_low_info_first_line_combines_or_falls_back_to_filename_title(self) -> None:
        """验证首行仅频道名、占位词或直接是邮件头时，能用文件名补足或替代标题。"""
        # 1. Slack 首行仅频道名：合并频道名与文件名主题
        slack_doc = Document(
            source="all_documents/slack/dsid_0447408b8e874f2b977d2c9238f32664__2151234567-gha-eval-smoke-runner-flapping.txt",
            text="eng-ml\n\nmaya: runner is flapping this morning.",
        )
        slack_chunks = split_documents([slack_doc], chunk_size=600, chunk_overlap=80)
        self.assertEqual(slack_chunks[0].title, "eng-ml | gha eval smoke runner flapping")

        # 2. 首行是占位词：整个替换为文件名标题
        placeholder_doc = Document(
            source="all_documents/google_drive/dsid_116246b67365495cb19fa54eac81b90f__runtime-operator-cheatsheet.txt",
            text="Notes\n\nDetailed runtime operator guidance for TRT and Triton.",
        )
        placeholder_chunks = split_documents([placeholder_doc], chunk_size=600, chunk_overlap=80)
        self.assertEqual(placeholder_chunks[0].title, "runtime operator cheatsheet")

        # 3. 首行直接是 From: 邮件头：不吞掉首行，整个使用文件名作为标题
        headless_gmail = Document(
            source="all_documents/gmail/dsid_1b3840b2c6804e22bd5017390fdc36c2__20250514-private-upgrade-beta.txt",
            text="From: Alice <alice@redwood.ai>\nDate: Wed, May 14, 2025\n\nPlease review the beta plan.",
        )
        gmail_chunks = split_documents([headless_gmail], chunk_size=600, chunk_overlap=80)
        self.assertEqual(gmail_chunks[0].title, "20250514 private upgrade beta")
        self.assertIn("From: Alice <alice@redwood.ai>", gmail_chunks[0].text)

        # 4. 首行已是完整标题，但文件名带工单号：前置补齐工单号
        jira_doc = Document(
            source="all_documents/jira/dsid_000ddeea5e2c4186a731a7e79179e1c0__SUP-359481-unexpected-5xx-elevation.txt",
            text="Unexpected 5xx elevation from ingress priority debounce\n\nIssue summary: elevated 5xx.",
        )
        jira_chunks = split_documents([jira_doc], chunk_size=600, chunk_overlap=80)
        self.assertEqual(
            jira_chunks[0].title,
            "SUP-359481 | Unexpected 5xx elevation from ingress priority debounce",
        )


if __name__ == "__main__":
    unittest.main()
