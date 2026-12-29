"""Rank documents and their evidence sentences using lexical similarity."""
from .models import Document
from .text import cosine


class Retriever:
    def __init__(self, documents: list[Document]):
        self.documents = documents

    def search(self, question: str, top_k: int = 3) -> list[Document]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        scored = [(max((cosine(question, line) for line in d.text.splitlines()), default=0.0), d)
                  for d in self.documents]
        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [doc for score, doc in scored[:top_k] if score > 0]
