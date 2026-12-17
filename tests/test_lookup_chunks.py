import pickle
import tempfile
import unittest
from pathlib import Path

from src.lib.lookup_chunks import load_doc_ids_from_csv, lookup_chunks_by_doc_ids, write_output
from src.rag_system.models import Chunk


class LookupChunksTest(unittest.TestCase):
    def test_lookup_returns_chunks_sorted_by_index_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index_path = root / "index.pkl"
            chunks = [
                Chunk(text="second", metadata={"doc_id": "dsid_aaa", "chunk_index": 2, "chunk_id": "c2", "title": "T1"}),
                Chunk(text="other", metadata={"doc_id": "dsid_zzz", "chunk_index": 0, "chunk_id": "c9", "title": "T2"}),
                Chunk(text="first", metadata={"doc_id": "dsid_aaa", "chunk_index": 0, "chunk_id": "c0", "title": "T1"}),
            ]
            with index_path.open("wb") as file:
                pickle.dump({"chunks": chunks}, file)

            grouped, missing = lookup_chunks_by_doc_ids(["dsid_aaa", "dsid_missing"], index_path=index_path)
            self.assertEqual(["dsid_missing"], missing)
            self.assertEqual([0, 2], [c["chunk_index"] for c in grouped["dsid_aaa"]])
            self.assertEqual(["first", "second"], [c["text"] for c in grouped["dsid_aaa"]])

            csv_out = root / "chunks.csv"
            write_output(csv_out, grouped["dsid_aaa"])
            self.assertIn("first", csv_out.read_text(encoding="utf-8-sig"))

            src_csv = root / "missed.csv"
            src_csv.write_text("expected_doc_ids\ndsid_aaa; dsid_bbb\ndsid_aaa\n", encoding="utf-8-sig")
            self.assertEqual(["dsid_aaa", "dsid_bbb"], load_doc_ids_from_csv(src_csv))

    def test_lookup_loads_legacy_splitter_chunk_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "legacy_index.pkl"
            chunk = Chunk(
                text="legacy text",
                metadata={"doc_id": "dsid_legacy", "chunk_index": 0, "chunk_id": "c0", "title": "Legacy"},
            )
            raw_bytes = pickle.dumps({"chunks": [chunk]}, protocol=0)
            legacy_bytes = raw_bytes.replace(b"src.rag_system.models", b"src.rag_system.splitter")
            index_path.write_bytes(legacy_bytes)

            grouped, missing = lookup_chunks_by_doc_ids(["dsid_legacy"], index_path=index_path)
            self.assertEqual([], missing)
            self.assertEqual(["legacy text"], [c["text"] for c in grouped["dsid_legacy"]])


if __name__ == "__main__":
    unittest.main()
