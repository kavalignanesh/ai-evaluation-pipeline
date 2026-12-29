# AI Evaluation Pipeline

A local-first RAG regression project with 50 labeled campus-policy questions, two answer strategies, quality gates, and an interactive report viewer.

## Quick start

Requires Python 3.11 or newer. The core runs with the standard library and needs no account, API key, subscription or model download.

```powershell
python -m unittest discover -s tests -v
python -m ai_eval.cli --compare --version v2
python -m ai_eval.cli --version v1 --min-pass-rate 0.85
```

The last command intentionally exits with status 1 because the first-sentence baseline misses answers. Reports are written to `reports/v1.json`, `reports/v2.json` and matching Markdown files. The comparison uses the same questions and corpus. A measured example is in [examples/benchmark.md](examples/benchmark.md).

## Dashboard

```powershell
python -m pip install -e ".[ui]"
python -m streamlit run ai_eval/dashboard.py
```

## How it works

The retriever ranks documents by the best sentence's token cosine similarity after basic plural normalization. Version v1 returns the first sentence of the top document. Version v2 selects the highest-scoring sentence across retrieved documents. The dataset contains synthetic facts and references, so these are reproducible extractive baselines.

Accuracy is token F1 against the reference. Relevance is lexical cosine similarity with the question. Faithfulness measures the fraction of answer tokens found in the best retrieved document. These are inexpensive proxies and can miss contradictions or paraphrases. A case passes when accuracy and faithfulness are at least 0.8 and the expected source is cited. The CI gate defaults to an 85% case pass rate. Latency is measured locally. Cost is zero for the offline and local-model backends.

## Optional local LLM

Install Ollama separately and download a model you have chosen. Model downloads need disk space and network access. The adapter connects only to the local Ollama server.

```powershell
ollama pull llama3.2:3b
python -m ai_eval.cli --backend ollama --model llama3.2:3b --compare
```

## Optional DeepEval judge

With the local Ollama server and judge model installed, run:

```powershell
python -m pip install -e ".[deepeval]"
python -m ai_eval.deepeval_judge --model llama3.2:3b --limit 5
```

The judge uses a fixed correctness rubric. Its scores are separate from the deterministic CI gate.

## Optional Langfuse tracking

Install `.[langfuse]` and configure `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_SECRET_KEY` for your own Langfuse instance. Run `python -m ai_eval.langfuse_experiment`. This explicitly sends the synthetic questions and answers to that instance. A self-hosted instance can be used. Hosted services may have separate pricing. Never commit keys.

## Custom data

Pass `--corpus path/to/corpus.json` and `--cases path/to/cases.jsonl`. See `ai_eval/data` for the schemas. Each case references a document ID. The GitHub Actions workflow runs unit tests, evaluates v2 and verifies that the v1 negative control fails the gate.

## Project layout

- `ai_eval/` contains data loading, retrieval, answer generation, scoring, reports and integrations.
- `tests/` contains offline unit and integration tests.
- `scripts/demo.py` runs the reproducible comparison.
- `.github/workflows/evaluation.yml` runs the CI gate.
