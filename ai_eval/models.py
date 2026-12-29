"""Data contracts shared by the application and evaluator."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Document:
    id: str
    text: str


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected_answer: str
    source_id: str


@dataclass(frozen=True)
class Answer:
    text: str
    source_ids: tuple[str, ...]
    context: tuple[str, ...]
    latency_ms: float
    cost_usd: float = 0.0


@dataclass(frozen=True)
class Result:
    case_id: str
    question: str
    expected_answer: str
    actual_answer: str
    expected_source: str
    source_ids: tuple[str, ...]
    accuracy: float
    relevance: float
    faithfulness: float
    source_match: bool
    latency_ms: float
    cost_usd: float
    passed: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)
