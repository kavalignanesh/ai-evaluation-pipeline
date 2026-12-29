from .models import Result
from .report import summarize


def comparison(before: list[Result], after: list[Result]) -> str:
    if {r.case_id for r in before} != {r.case_id for r in after}:
        raise ValueError("Experiments must use the same case IDs.")
    a, b = summarize(before), summarize(after)
    lines = ["| Metric | Before | After | Change |", "|---|---:|---:|---:|"]
    for key in ("pass_rate", "mean_accuracy", "mean_relevance", "mean_faithfulness"):
        lines.append(f"| {key} | {a[key]:.3f} | {b[key]:.3f} | {b[key]-a[key]:+.3f} |")
    return "\n".join(lines)
