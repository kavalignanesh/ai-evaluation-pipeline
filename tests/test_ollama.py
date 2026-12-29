import io
import json
import unittest
from unittest.mock import patch
from ai_eval.models import Document
from ai_eval.ollama import OllamaRAG
from ai_eval.retrieval import Retriever


class OllamaTests(unittest.TestCase):
    @patch("ai_eval.ollama.urlopen")
    def test_only_known_sources_are_accepted(self, open_url):
        response = {"response": json.dumps({"answer": "Loans last 21 days", "sources": ["lib", "fake"]})}
        open_url.return_value = io.BytesIO(json.dumps(response).encode())
        app = OllamaRAG(Retriever([Document("lib", "Loans last 21 days.")]), "local")
        answer = app.answer("How long do loans last?")
        self.assertEqual(answer.source_ids, ("lib",))
        self.assertEqual(answer.cost_usd, 0)
