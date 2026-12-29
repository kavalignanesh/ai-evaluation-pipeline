import tempfile
import unittest
from pathlib import Path
from ai_eval.cli import main
from ai_eval.dataset import load_cases, load_documents
from ai_eval.evaluator import evaluate
from ai_eval.gate import check_gate
from ai_eval.rag import ExtractiveRAG
from ai_eval.retrieval import Retriever


class IntegrationTests(unittest.TestCase):
    def test_v2_passes_and_baseline_fails(self):
        cases = load_cases()
        retriever = Retriever(load_documents())
        before = evaluate(cases, ExtractiveRAG(retriever, "v1"))
        after = evaluate(cases, ExtractiveRAG(retriever, "v2"))
        self.assertFalse(check_gate(before, 0.85))
        self.assertTrue(check_gate(after, 0.85))

    def test_cli_exports_both_versions(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(main(["--compare", "--output", d]), 0)
            self.assertTrue((Path(d) / "v1.json").exists())
            self.assertTrue((Path(d) / "v2.md").exists())
