# Offline benchmark

Measured on the bundled 50-case synthetic dataset using `python -m ai_eval.cli --compare`.

| Metric | v1 | v2 | Change |
|---|---:|---:|---:|
| Pass rate | 20.0% | 94.0% | +74.0 percentage points |
| Mean accuracy | 0.376 | 0.955 | +0.579 |
| Mean relevance | 0.368 | 0.682 | +0.314 |
| Mean faithfulness | 1.000 | 1.000 | 0.000 |

The v1 negative control fails the 85% gate. The v2 extractive baseline passes 47 of 50 cases. These lexical metrics do not establish real-world LLM quality. Latency varies by machine.
