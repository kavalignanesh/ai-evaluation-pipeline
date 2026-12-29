"""Send a synthetic local experiment to an explicitly configured Langfuse instance."""
import os
from .dataset import load_cases, load_documents
from .metrics.accuracy import accuracy
from .rag import ExtractiveRAG
from .retrieval import Retriever


def main():
    required = ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
    if not all(os.environ.get(key) for key in required):
        raise SystemExit("Set LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY explicitly.")
    from langfuse import Evaluation, get_client

    client = get_client()
    cases = load_cases()
    app = ExtractiveRAG(Retriever(load_documents()))
    data = [{"input": c.question, "expected_output": c.expected_answer} for c in cases]

    def task(*, item, **kwargs):
        question = item["input"] if isinstance(item, dict) else item.input
        return app.answer(question).text

    def score(*, output, expected_output, **kwargs):
        return Evaluation(name="accuracy", value=accuracy(output, expected_output))

    result = client.run_experiment(name="Campus RAG v2", data=data, task=task, evaluators=[score])
    client.flush()
    print(result.format())


if __name__ == "__main__":
    main()
