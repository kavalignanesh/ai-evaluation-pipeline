from .report import summarize
from .models import Result


def check_gate(results: list[Result], min_pass_rate: float) -> bool:
    if not 0 <= min_pass_rate <= 1:
        raise ValueError("Minimum pass rate must be between zero and one.")
    return summarize(results)["pass_rate"] >= min_pass_rate
