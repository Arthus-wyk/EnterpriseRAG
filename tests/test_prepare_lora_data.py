import json
import tempfile
import unittest
from pathlib import Path

from src.rag_system.evaluation.prepare_lora_data import build_reranker_lora_dataset, load_test_gold_doc_ids


class PrepareLoraDataTest(unittest.TestCase):
    def test_build_reranker_dataset_excludes_test_gold_and_splits_by_doc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "all_documents"
            out_dir = Path(directory) / "lora_out"

            # Create 1 gold doc (must be excluded) + 6 non-test docs across 3 sources
            gold_doc = root / "jira" / "dsid_gold001__SUP-999-secret-test.txt"
            gold_doc.parent.mkdir(parents=True, exist_ok=True)
            gold_doc.write_text(
                "SUP-999 secret test\n\nThis document belongs to the held-out test set and must never appear in LoRA training data.",
                encoding="utf-8",
            )

            for src in ("github", "jira", "confluence"):
                for i in range(2):
                    p = root / src / f"dsid_{src}{i}__2025-05-0{i+1}-service-config.txt"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(
                        f"{src.upper()} Config {i}\n\n"
                        f"Service gateway_timeout_ms is configured for Tenant_{i} using route_policy_v{i}. "
                        f"Operational runbook details for priority_tier_{i} and error budget monitoring across clusters.",
                        encoding="utf-8",
                    )

            qpath = root / "questions.jsonl"
            qpath.write_text(
                json.dumps({"question_id": "q1", "expected_doc_ids": ["dsid_gold001"]}) + "\n",
                encoding="utf-8",
            )

            self.assertEqual({"dsid_gold001"}, load_test_gold_doc_ids(qpath))

            summary = build_reranker_lora_dataset(
                raw_data_dir=root,
                questions_path=qpath,
                output_dir=out_dir,
                sample_docs=10,
                target_pairs=6,
                negatives_per_query=2,
                val_ratio=0.2,
                seed=42,
            )

            self.assertEqual(0, summary["test_gold_overlap"])
            self.assertEqual(0, summary["train_val_doc_overlap"])
            self.assertGreater(summary["train_count"], 0)

            train_rows = [json.loads(l) for l in (out_dir / "reranker_train.jsonl").read_text(encoding="utf-8").splitlines()]
            val_rows = [json.loads(l) for l in (out_dir / "reranker_val.jsonl").read_text(encoding="utf-8").splitlines()]
            all_rows = train_rows + val_rows
            self.assertTrue(all("dsid_gold001" not in json.dumps(r) for r in all_rows))
            self.assertTrue(all(r["pos"].startswith("Title:") and len(r["neg"]) >= 1 for r in all_rows))


if __name__ == "__main__":
    unittest.main()
