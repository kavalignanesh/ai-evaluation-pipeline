"""Run reproducible evaluation experiments from the terminal."""
import argparse
from pathlib import Path
from .dataset import DATA_DIR, load_cases, load_documents, validate_sources
from .evaluator import evaluate
from .gate import check_gate
from .rag import ExtractiveRAG
from .report import summarize, write_report
from .retrieval import Retriever


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a local RAG application.")
    parser.add_argument("--cases", type=Path, default=DATA_DIR / "cases.jsonl")
    parser.add_argument("--corpus", type=Path, default=DATA_DIR / "corpus.json")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--compare", action="store_true", help="evaluate both versions")
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--min-pass-rate", type=float, default=0.85)
    parser.add_argument("--backend", choices=["extractive", "ollama"], default="extractive")
    parser.add_argument("--model", default="llama3.2:3b", help="installed Ollama model")
    args = parser.parse_args(argv)
    try:
        cases, docs = load_cases(args.cases), load_documents(args.corpus)
        validate_sources(cases, docs)
        retriever = Retriever(docs)
        results = {}
        for version in (["v1", "v2"] if args.compare else [args.version]):
            if args.backend == "ollama":
                from .ollama import OllamaRAG
                app = OllamaRAG(retriever, args.model, version)
            else:
                app = ExtractiveRAG(retriever, version)
            results[version] = evaluate(cases, app)
            write_report(results[version], version, args.output)
            s = summarize(results[version])
            print(f"{version}: {s['passed']}/{s['cases']} passed ({s['pass_rate']:.1%})")
        if args.compare:
            from .compare import comparison
            print(comparison(results["v1"], results["v2"]))
        return 0 if check_gate(results[args.version], args.min_pass_rate) else 1
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
