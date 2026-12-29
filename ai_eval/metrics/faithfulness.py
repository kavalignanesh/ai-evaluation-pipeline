from ai_eval.text import tokens


def faithfulness(answer: str, context: tuple[str, ...]) -> float:
    """Fraction of answer tokens supported by the best evidence document."""
    words = set(tokens(answer))
    if not words or not context:
        return 0.0
    return max(len(words.intersection(tokens(doc))) / len(words) for doc in context)
