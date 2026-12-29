"""Lightweight, deterministic text features for offline evaluation."""
from collections import Counter
import math
import re

STOP_WORDS = frozenset("a an the is are was were be been being to of in on for and or with by at from what when where which who how does do can may must it its this that".split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word
            for word in words if word not in STOP_WORDS]


def cosine(left: str, right: str) -> float:
    a, b = Counter(tokens(left)), Counter(tokens(right))
    denominator = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(v * b.get(k, 0) for k, v in a.items()) / denominator if denominator else 0.0


def token_f1(actual: str, expected: str) -> float:
    a, b = Counter(tokens(actual)), Counter(tokens(expected))
    overlap = sum((a & b).values())
    return 2 * overlap / (sum(a.values()) + sum(b.values())) if a and b else 0.0
