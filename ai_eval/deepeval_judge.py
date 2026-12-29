"""Optional G-Eval judge using an explicitly selected local Ollama model."""
import argparse
from .dataset import load_cases, load_documents
from .rag import ExtractiveRAG
from .retrieval import Retriever


def main():
    parser = argparse.ArgumentParser(description="Run DeepEval G-Eval with a local judge.")
    parser.add_argument("--model", required=True, help="installed Ollama judge model")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    from deepeval.metrics import GEval
    from deepeval.models import OllamaModel
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    model = OllamaModel(model=args.model, base_url="http://127.0.0.1:11434", temperature=0)
    metric = GEval(name="Correctness", model=model, threshold=0.8,
                   criteria="Compare factual correctness with the expected answer. Penalize contradictions and omissions.",
                   evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                                      SingleTurnParams.EXPECTED_OUTPUT])
    app = ExtractiveRAG(Retriever(load_documents()))
    for case in load_cases()[:args.limit]:
        answer = app.answer(case.question)
        test = LLMTestCase(input=case.question, actual_output=answer.text, expected_output=case.expected_answer)
        metric.measure(test)
        print(f"{case.id}: {metric.score:.3f} — {metric.reason}")


if __name__ == "__main__":
    main()
