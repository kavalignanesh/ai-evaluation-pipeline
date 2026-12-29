import unittest
from ai_eval.evaluator import evaluate
from ai_eval.models import Answer, Case


class Stub:
    def __init__(self, answer):
        self.value = answer

    def answer(self, question):
        return self.value


class EvaluatorTests(unittest.TestCase):
    def test_pass_and_fail(self):
        case = Case("1", "Loan period?", "Loans last 21 days", "library")
        good = Answer("Loans last 21 days", ("library",), ("Loans last 21 days",), 1)
        self.assertTrue(evaluate([case], Stub(good))[0].passed)
        bad = Answer("Loans last 99 days", ("other",), ("Loans last 21 days",), 1)
        result = evaluate([case], Stub(bad))[0]
        self.assertFalse(result.passed)
        self.assertIn("expected source missing", result.reason)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            evaluate([], Stub(None), min_accuracy=2)
