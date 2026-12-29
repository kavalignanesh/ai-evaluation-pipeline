import json
import tempfile
import unittest
from pathlib import Path
from ai_eval.dataset import load_cases, load_documents, validate_sources


class DatasetTests(unittest.TestCase):
    def test_bundled_dataset(self):
        cases, docs = load_cases(), load_documents()
        self.assertEqual(len(cases), 50)
        validate_sources(cases, docs)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cases.jsonl"
            row = {"id": "x", "question": "Q", "expected_answer": "A", "source_id": "s"}
            path.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_cases(path)
