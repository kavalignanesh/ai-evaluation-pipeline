"""Serialize results and summarize the worst cases."""
import json
from pathlib import Path
from statistics import mean
from .models import Result


def summarize(results: list[Result]) -> dict:
    if not results:
        raise ValueError("Cannot summarize an empty experiment.")
    return {
        "cases": len(results),
        "passed": sum(r.passed for r in results),
        "pass_rate": mean(r.passed for r in results),
        **{f"mean_{name}": mean(getattr(r, name) for r in results)
           for name in ("accuracy", "relevance", "faithfulness", "latency_ms", "cost_usd")},
    }


def markdown(results: list[Result], version: str) -> str:
    s = summarize(results)
    lines = [f"# Evaluation {version}", "", f"Cases: {s['cases']}",
             f"Pass rate: {s['pass_rate']:.1%}", "", "| Metric | Mean |", "|---|---:|"]
    for key in ("accuracy", "relevance", "faithfulness", "latency_ms", "cost_usd"):
        lines.append(f"| {key} | {s['mean_' + key]:.4f} |")
    lines += ["", "## Five lowest-scoring cases", ""]
    for r in sorted(results, key=lambda r: (r.accuracy, r.faithfulness, r.case_id))[:5]:
        lines += [f"### {r.case_id}", r.question, f"- Expected: {r.expected_answer}",
                  f"- Actual: {r.actual_answer}", f"- Reason: {r.reason}", ""]
    return "\n".join(lines)


def write_report(results: list[Result], version: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = {"version": version, "summary": summarize(results),
               "results": [r.to_dict() for r in results]}
    (output / f"{version}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output / f"{version}.md").write_text(markdown(results, version), encoding="utf-8")
