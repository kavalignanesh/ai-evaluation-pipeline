import json
import tempfile
import unittest
from pathlib import Path
from ai_eval.models import Result
from ai_eval.report import summarize, write_report


def sample():
    return Result("1", "Question", "Expected", "Actual", "doc", ("doc",),
                  1, 0.5, 1, True, 2, 0, True, "All checks passed")


class ReportTests(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            write_report([sample()], "v1", Path(d))
            payload = json.loads((Path(d) / "v1.json").read_text())
            self.assertEqual(payload["summary"]["pass_rate"], 1)
            self.assertTrue((Path(d) / "v1.md").exists())

    def test_empty(self):
        with self.assertRaises(ValueError):
            summarize([])
