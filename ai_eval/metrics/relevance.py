from ai_eval.text import cosine


def relevance(question: str, answer: str) -> float:
    """Lexical similarity proxy for answer relevance."""
    return cosine(question, answer)
