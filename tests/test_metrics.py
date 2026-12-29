import unittest
from ai_eval.metrics.accuracy import accuracy
from ai_eval.metrics.relevance import relevance
from ai_eval.metrics.faithfulness import faithfulness


class MetricTests(unittest.TestCase):
    def test_accuracy(self):
        self.assertEqual(accuracy("Loan lasts 21 days", "Loan lasts 21 days"), 1)
        self.assertEqual(accuracy("", "Loan lasts 21 days"), 0)
        self.assertLess(accuracy("Loan lasts 10 days", "Loan lasts 21 days"), 1)

    def test_relevance(self):
        self.assertGreater(relevance("library loan", "library loan period"), 0)
        self.assertEqual(relevance("library", "shuttle"), 0)

    def test_faithfulness(self):
        self.assertEqual(faithfulness("loan 21 days", ("loan 21 days",)), 1)
        self.assertLess(faithfulness("loan 99 days", ("loan 21 days",)), 1)
        self.assertEqual(faithfulness("answer", ()), 0)

    def test_plural_normalization(self):
        from ai_eval.text import cosine
        self.assertEqual(cosine("library books", "library book"), 1)
