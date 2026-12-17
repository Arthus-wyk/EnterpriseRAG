import json
import re
import tempfile
import unittest
from pathlib import Path

from src.rag_system.chunking.markdown_chunker import (
    DocumentMetadataRecord,
    TokenCounter,
    chunk_markdown_document,
    clean_and_parse_atomic_blocks,
    format_page_range,
    load_financebench_metadata,
    lookup_document_metadata,
    split_blocks_into_sections,
)


class FakeWhitespaceTokenizer:
    """轻量确定性词级 Tokenizer，用于单元测试快速精确校验 Token 计数与截断行为。"""

    _TOKEN_RE = re.compile(r"\S+")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = self._TOKEN_RE.findall(text)
        ids = [i + 1 for i in range(len(tokens))]
        if add_special_tokens and ids:
            return [0, *ids, 999999]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        # 仅在 slice_by_tokens/truncate 中使用；通过映射表还原真实词
        raise NotImplementedError("Use ReversibleFakeTokenizer for decode tests")


class ReversibleFakeTokenizer:
    """支持无损 encode/decode 的轻量 Tokenizer，模拟 HuggingFace Tokenizer 接口。"""

    _TOKEN_RE = re.compile(r"\S+")

    def __init__(self) -> None:
        self._id_to_tok: dict[int, str] = {}
        self._tok_to_id: dict[str, int] = {}
        self._next_id = 10

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        for tok in self._TOKEN_RE.findall(text):
            tid = self._tok_to_id.get(tok)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tok_to_id[tok] = tid
                self._id_to_tok[tid] = tok
            ids.append(tid)
        if add_special_tokens and ids:
            return [1, *ids, 2]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        words = []
        for tid in token_ids:
            if skip_special_tokens and tid in (1, 2):
                continue
            words.append(self._id_to_tok.get(tid, f"tok{tid}"))
        return " ".join(words)


class MarkdownChunkerPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = TokenCounter(ReversibleFakeTokenizer())
        self.meta = DocumentMetadataRecord(
            doc_name="3M_2015_10K",
            company="3M",
            gics_sector="Industrials",
            doc_type="10k",
            doc_period=2015,
        )

    def test_step1_secondary_cleaning_page_tracking_and_atomic_blocks(self) -> None:
        raw = (
            "<!-- page: 1 -->\n\n"
            "## **Item 1. Busines** **<u>s.</u>**\n\n"
            "First paragraph spans across page boundary without punctuation\n\n"
            "<!-- page: 1->2 -->\n\n"
            "|Metric|**201<br>5**|**201<br>4**|\n"
            "|---|---|---|\n"
            "|Net sales|**$**<br>**30,274**|$ 31,821|\n\n"
            "```python\n"
            "# not a heading inside code\n"
            "| not | a | table |\n"
            "x = 1\n"
            "```\n\n"
            "$$\n"
            "\\text{ROA} = \\frac{\\text{Net Income}}{\\text{Total Assets}}\n"
            "$$\n\n"
            "<!-- page: 3 -->\n\n"
            "![Revenue Chart](images/rev_chart.png)\n"
            "> VLM Description: Bar chart showing 3M net sales from 2013 to 2015.\n"
            "> Revenue peaked at 31.8 billion in 2014.\n\n"
            "<!-- [PAGE 4: SCANNED_OR_IMAGE_PAGE_NO_OCR] -->\n"
        )
        blocks = clean_and_parse_atomic_blocks(raw)
        kinds = [b.kind for b in blocks]
        self.assertEqual(["heading", "text", "table", "code", "formula", "image"], kinds)

        # 标题清洗修复加粗断字与 <u> 标签
        self.assertEqual("Item 1. Business.", blocks[0].heading_title)
        # 跨页注释 1->2 回填到前一个段落
        self.assertEqual((1, 2), (blocks[1].page_start, blocks[1].page_end))
        self.assertEqual("1-2", format_page_range(blocks[1].page_start, blocks[1].page_end))
        # 表格单元格 <br> 断字修复（201<br>5 -> 2015、**$**<br>**30,274** -> **$30,274**）
        self.assertIn("**2015**", blocks[2].text)
        self.assertIn("**$30,274**", blocks[2].text)
        self.assertNotIn("<br>", blocks[2].text)
        # 代码块内井号和管道符不被误切
        self.assertIn("# not a heading inside code", blocks[3].text)
        # 图片与 VLM 描述绑定为一个原子块
        self.assertIn("![Revenue Chart](images/rev_chart.png)", blocks[5].text)
        self.assertIn("Revenue peaked at 31.8 billion", blocks[5].text)
        self.assertEqual(3, blocks[5].page_start)

    def test_step2_toc_removal_covers_explicit_anchor_and_implicit_table_toc(self) -> None:
        raw = (
            "<!-- page: 1 -->\n"
            "### <u>Table of Contents</u>\n\n"
            "# **3M COMPANY**\n\n"
            "3M Company annual report cover page disclosure paragraph with plenty of real text "
            "to ensure the cover content is never mistakenly dropped by the anchor heading.\n\n"
            "<!-- page: 2 -->\n"
            "## **TABLE OF CONTENTS**\n\n"
            "|||**Beginning Page**|\n"
            "|---|---|---|\n"
            "|PART I|||\n"
            "|ITEM 1|Business|3|\n"
            "|ITEM 1A|Risk Factors|9|\n"
            "|ITEM 2|Properties|12|\n"
            "|ITEM 7|MD&A|16|\n\n"
            "<!-- page: 3 -->\n"
            "##### **3M COMPANY FORM 10-K SUMMARY**\n\n"
            "|||**Beginning Page**|\n"
            "|---|---|---|\n"
            "|PART I|||\n"
            "|ITEM 1|Business|4|\n"
            "|ITEM 1A|Risk Factors|10|\n"
            "|ITEM 3|Legal Proceedings|13|\n"
            "|ITEM 8|Financial Statements|54|\n\n"
            "<!-- page: 50 -->\n"
            "###### **Consolidated Statement of Income**\n\n"
            "||2015|2014|\n"
            "|---|---|---|\n"
            "|Net sales|$30,274|$31,821|\n"
            "|Operating income|$6,946|$7,135|\n"
            "|Net income|$4,833|$4,956|\n"
            "|EPS|$7.58|$7.49|\n"
        )
        blocks = clean_and_parse_atomic_blocks(raw)
        sections = split_blocks_into_sections(blocks)
        titles = [s.merged_title for s in sections]
        # 锚点型 TOC、显式 TOC、无标题表格型 TOC 均被剔除；封面与真实财务报表均完整保留
        self.assertIn("3M COMPANY", titles)
        self.assertIn("Consolidated Statement of Income", titles)
        self.assertFalse(any("table of contents" in t.lower() for t in titles))
        self.assertFalse(any("summary" in t.lower() for t in titles))

    def test_step2_hierarchical_merge_respects_min_max_and_never_crosses_parent(self) -> None:
        def words(n: int, prefix: str = "word") -> str:
            return " ".join(f"{prefix}{i}" for i in range(n))

        raw = (
            "<!-- page: 1 -->\n"
            "# Part One\n\n"  # 空父标题 -> 应并入首个子块 Item A
            "## Item A\n\n"
            f"<!-- page: 2 -->\n{words(35, 'alpha')}.\n\n"
            "## Item B\n\n"
            f"<!-- page: 3 -->\n{words(35, 'beta')}.\n\n"
            "## Item C\n\n"
            f"<!-- page: 4 -->\n{words(90, 'gamma')}.\n\n"
            "# Part Two\n\n"  # 新高级别标题 -> 绝不能与 Part One 下的 Item C 合并
            "## Item D\n\n"
            f"<!-- page: 5 -->\n{words(35, 'delta')}.\n"
        )
        # chunk_size=140，min_chunk_size=60：
        # - Item A (35) + Item B (35) 合并后达到 >= 60 且 <= 140；
        # - Item C (90) 已 >= 60，且与 Item A+B 合并会超过 140，因此独立成块；
        # - Item D (35) 属于 Part Two，绝不跨高级别标题并入 Item C。
        chunks, _stats = chunk_markdown_document(
            raw,
            source_path="markdown/3M_2015_10K.md",
            doc_meta=self.meta,
            token_counter=self.counter,
            chunk_size=140,
            min_chunk_size=60,
            chunk_overlap=20,
            min_chunk_tokens=20,
            max_seq_length=256,
        )
        self.assertEqual(3, len(chunks))

        # 第 1 块：Item A 与 Item B 同级合并，分号记录多标题，页码范围 1-3（含空父标题 page 1 到 Item B page 3）
        self.assertEqual("Item A; Item B", chunks[0].metadata["title"])
        self.assertEqual("Part One > Item A; Part One > Item B", chunks[0].metadata["heading_path"])
        self.assertEqual("1-3", chunks[0].metadata["page"])
        self.assertLessEqual(chunks[0].metadata["token_count"], 140)

        # 第 2 块：Item C 独立，单页表示为 "4"
        self.assertEqual("Item C", chunks[1].metadata["title"])
        self.assertEqual("Part One > Item C", chunks[1].metadata["heading_path"])
        self.assertEqual("4", chunks[1].metadata["page"])

        # 第 3 块：Item D 在 Part Two 下，绝不跨父标题合并
        self.assertEqual("Item D", chunks[2].metadata["title"])
        self.assertEqual("Part Two > Item D", chunks[2].metadata["heading_path"])
        self.assertEqual("5", chunks[2].metadata["page"])

    def test_step3_oversized_section_inherits_heading_path_and_splits_giant_table_with_header(self) -> None:
        # 构造空父标题 + 超大正文 + 超大表格
        para_sentences = " ".join(
            f"Revenue in fiscal segment {i} increased to $1.{i}5 billion due to strong demand in U.S. Inc. markets."
            for i in range(1, 25)
        )
        table_rows = "\n".join(
            f"|Segment Operating Unit {i} | Revenue $1,{100 + i} million | Profit $1,{200 + i} million | Growth {i}.5% |"
            for i in range(1, 25)
        )
        raw = (
            "<!-- page: 10 -->\n"
            "# Financial Performance\n\n"
            "## Segment Breakdown\n\n"
            f"{para_sentences}\n\n"
            "<!-- page: 11 -->\n"
            "|Segment|2015|2014|2013|\n"
            "|---|---|---|---|\n"
            f"{table_rows}\n"
        )
        chunks, stats = chunk_markdown_document(
            raw,
            source_path="markdown/3M_2015_10K.md",
            doc_meta=self.meta,
            token_counter=self.counter,
            chunk_size=120,
            min_chunk_size=40,
            chunk_overlap=20,
            min_chunk_tokens=20,
            max_seq_length=160,
        )
        self.assertGreater(len(chunks), 3)
        self.assertGreaterEqual(stats.giant_tables_split, 1)

        expected_prefix = (
            "[Doc: 3M_2015_10K | Company: 3M | Period: 2015 | Type: 10k "
            "| Section: Financial Performance > Segment Breakdown]"
        )
        table_chunks = [c for c in chunks if c.metadata["chunk_type"] == "table"]
        self.assertGreaterEqual(len(table_chunks), 2)

        for idx, chunk in enumerate(chunks):
            # 无论拆出多少个 chunk，每一个都必须携带完整前缀与标题路径
            self.assertTrue(chunk.text.startswith(expected_prefix), chunk.text[:160])
            self.assertEqual("Financial Performance > Segment Breakdown", chunk.metadata["heading_path"])
            self.assertEqual(idx, chunk.metadata["chunk_index"])
            self.assertEqual(f"3M_2015_10K_chunk_{idx:04d}", chunk.metadata["chunk_id"])
            self.assertLessEqual(chunk.metadata["token_count"], 160)

        # 每个拆分出的表格子块顶部都必须重新拼接表头行和分隔行
        for tchunk in table_chunks:
            self.assertIn("|Segment|2015|2014|2013|\n|---|---|---|---|", tchunk.text)

    def test_step5_filters_short_chunks_by_pure_body_tokens_not_prefix(self) -> None:
        raw = (
            "<!-- page: 1 -->\n"
            "# Part One\n\n"
            "## Very Short Note\n\n"
            "Only five short words here.\n\n"  # 独立父标题下无法同级合并，正文仅 5 tokens（即使加上前缀超过 20 tokens 也必须被过滤）
            "# Part Two\n\n"
            "## Substantive Section\n\n"
            "This section contains enough substantive financial commentary across multiple sentences "
            "explaining 3M operating income margin expansion and capital allocation strategy for fiscal year 2015.\n"
        )
        chunks, stats = chunk_markdown_document(
            raw,
            source_path="markdown/3M_2015_10K.md",
            doc_meta=self.meta,
            token_counter=self.counter,
            chunk_size=800,
            min_chunk_size=20,
            chunk_overlap=20,
            min_chunk_tokens=20,
            max_seq_length=1024,
        )
        self.assertEqual(1, len(chunks))
        self.assertEqual(1, stats.filtered_short_chunks)
        self.assertEqual(0, chunks[0].metadata["chunk_index"])
        self.assertEqual("Substantive Section", chunks[0].metadata["title"])

    def test_load_financebench_metadata_disambiguates_duplicate_doc_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta_file = Path(tmp) / "meta.jsonl"
            meta_file.write_text(
                "\n".join(
                    [
                        json.dumps({
                            "doc_name": "FOOTLOCKER_2023_annualreport",
                            "company": "Foot Locker",
                            "gics_sector": "Consumer Discretionary",
                            "doc_type": "10k_annualreport",
                            "doc_period": 2022,
                        }),
                        json.dumps({
                            "doc_name": "FOOTLOCKER_2023_annualreport",
                            "company": "Foot Locker",
                            "gics_sector": "Consumer Discretionary",
                            "doc_type": "10k_annualreport",
                            "doc_period": 2023,
                        }),
                    ]
                ),
                encoding="utf-8",
            )
            mapping = load_financebench_metadata(meta_file)
            rec = lookup_document_metadata("FOOTLOCKER_2023_annualreport", mapping)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(2023, rec.doc_period)
            self.assertIsNone(lookup_document_metadata("NON_EXISTENT_DOC", mapping))


if __name__ == "__main__":
    unittest.main()
