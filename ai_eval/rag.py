"""A reproducible local RAG application with two answer strategies."""
from time import perf_counter
from .models import Answer
from .retrieval import Retriever
from .text import cosine


class ExtractiveRAG:
    def __init__(self, retriever: Retriever, version: str = "v2"):
        if version not in {"v1", "v2"}:
            raise ValueError("version must be v1 or v2.")
        self.retriever = retriever
        self.version = version

    def answer(self, question: str) -> Answer:
        start = perf_counter()
        docs = self.retriever.search(question)
        if not docs:
            return Answer("I do not have enough information.", (), (), (perf_counter() - start) * 1000)
        if self.version == "v1":
            doc = docs[0]
            text = doc.text.splitlines()[0]
        else:
            candidates = [(cosine(question, line), d.id, line, d)
                          for d in docs for line in d.text.splitlines()]
            _, _, text, doc = max(candidates, key=lambda x: (x[0], x[1], x[2]))
        return Answer(text, (doc.id,), tuple(d.text for d in docs), (perf_counter() - start) * 1000)
