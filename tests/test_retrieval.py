import unittest
from ai_eval.models import Document
from ai_eval.retrieval import Retriever


class RetrievalTests(unittest.TestCase):
    def test_ranks_matching_document(self):
        retriever = Retriever([Document("a", "Library loans last 21 days."), Document("b", "Exams start Monday.")])
        self.assertEqual(retriever.search("library loans", 1)[0].id, "a")

    def test_empty_query_and_invalid_limit(self):
        retriever = Retriever([Document("a", "Library loans.")])
        self.assertEqual(retriever.search(""), [])
        with self.assertRaises(ValueError):
            retriever.search("library", 0)
