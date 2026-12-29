from ai_eval.text import token_f1


def accuracy(actual: str, expected: str) -> float:
    """Token F1 against the reference answer, in the range 0 to 1."""
    return token_f1(actual, expected)
