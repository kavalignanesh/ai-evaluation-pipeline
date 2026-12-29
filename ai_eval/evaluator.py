"""Run an answerer over a labeled dataset."""
from typing import Protocol
from .models import Answer, Case, Result
from .metrics.accuracy import accuracy
from .metrics.relevance import relevance
from .metrics.faithfulness import faithfulness


class Answerer(Protocol):
    def answer(self, question: str) -> Answer: ...


def evaluate(cases: list[Case], app: Answerer, min_accuracy: float = 0.8,
             min_faithfulness: float = 0.8) -> list[Result]:
    if not 0 <= min_accuracy <= 1 or not 0 <= min_faithfulness <= 1:
        raise ValueError("Metric thresholds must be between zero and one.")
    results = []
    for case in cases:
        answer = app.answer(case.question)
        acc = accuracy(answer.text, case.expected_answer)
        rel = relevance(case.question, answer.text)
        faith = faithfulness(answer.text, answer.context)
        source_match = case.source_id in answer.source_ids
        failures = []
        if acc < min_accuracy:
            failures.append("reference accuracy below threshold")
        if faith < min_faithfulness:
            failures.append("evidence support below threshold")
        if not source_match:
            failures.append("expected source missing")
        results.append(Result(case.id, case.question, case.expected_answer, answer.text,
                              case.source_id, answer.source_ids, acc, rel, faith,
                              source_match, answer.latency_ms, answer.cost_usd,
                              not failures, "; ".join(failures) or "All checks passed"))
    return results
