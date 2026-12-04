# Product Search Benchmark

## Final report source

Use the archived JSONL evaluation with RRF `c=10` and shortlist size `K=20`
for the final report's tables, figures, and error analysis. The development
summary and per-query records show how the settings were selected on 250 queries.
The held-out run applies those settings to 1,000 ESCI queries and all 19,815
judged query–product pairs. Each of the five systems ranks the same candidates
for a query.

| Report material | Source |
|---|---|
| Development selection and measurements | [Development summary](reports/development-tuning/summary.json) and [per-query records](reports/development-tuning/queries.jsonl) |
| Held-out tables and paired confidence intervals | [Held-out summary](reports/held-out-evaluation/summary.json) |
| Held-out rankings, metric values, and timings | [Held-out per-query records](reports/held-out-evaluation/queries.jsonl) |
| Report figures | [Ranking quality and latency](reports/held-out-evaluation/quality_latency.pdf) and [paired differences](reports/held-out-evaluation/paired_differences.pdf) |
| Error analysis | [Case analysis](reports/held-out-evaluation/error_analysis.md) and [Exact product ranks](reports/held-out-evaluation/exact_product_ranks.csv) |

The earlier `c=1` CSV benchmark and its associated analyses and figures are
preserved under [`results/`](results/). Keep its measurements separate when
preparing the report.

## Reproduce the held-out run

Run from the repository root in a macOS or Linux terminal. The archived run used
Python 3.14.6 on Apple Silicon, on CPU with four PyTorch threads. The first run
needs internet access for the ESCI dataset and two pinned model checkpoints.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-benchmark.txt
python scripts/download_esci.py
python scripts/validate_esci.py
python scripts/verify_prepared.py
```

With the environment active, run the evaluator and generate the figures and Exact
product analysis from its output. The parent directory is unique on every
invocation, and the evaluator creates the `held-out` subdirectory.

```bash
benchmark_run=$(mktemp -d data/benchmark.XXXXXXXX)
python -m product_search.evaluate --output "$benchmark_run/held-out"
python scripts/plot_evaluation.py --run-dir "$benchmark_run/held-out"
python scripts/analyze_errors.py --run-dir "$benchmark_run/held-out"
```

The evaluator always reads the committed settings from
`reports/development-tuning/summary.json`. It warms up each ranker on one
development query and then measures all five systems on each held-out query.
It writes 5,000 ranking records to `queries.jsonl` and aggregate metrics and
bootstrap intervals to `summary.json`. The summary covers the full test sample
and the 179 queries with more than 20 candidates. The plotting script writes
PNG and PDF files beside the summary. The error analysis joins the rankings to
the prepared judgments and writes `exact_product_ranks.csv` there too.

Query latency covers each system's ranking work within the judged candidate pool.
Index construction, model loading, offline embedding work, and metric calculation
are outside the timer. A new run measures latency on the machine running it, and
neural rankings can vary slightly across environments. Use the archived
measurements for the report.

Run the tests with `python -m unittest discover -s tests -v`. The dense-model
smoke test uses the prepared development data and the cached dense checkpoint,
which the evaluator downloads on its first run.

## Archived held-out results

| Method | nDCG@10 | Exact Precision@5 | First-stage Exact Recall@10 | First-stage Exact Recall@20 | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.7004 | 0.5454 | 0.6760 | 0.9325 | 0.057 | 0.114 |
| Dense | 0.7102 | 0.5586 | 0.6813 | 0.9342 | 7.834 | 9.829 |
| Hybrid | 0.7184 | 0.5644 | 0.6921 | 0.9338 | 7.894 | 9.964 |
| BM25 + reranking | 0.7339 | 0.5872 | 0.6760 | 0.9325 | 149.058 | 229.750 |
| Hybrid + reranking | 0.7349 | 0.5882 | 0.6921 | 0.9338 | 157.504 | 231.835 |

Hybrid plus reranking had the highest mean nDCG@10. Its mean gain over BM25 plus
reranking was 0.00099, with a paired 95% bootstrap interval from −0.00045 to
+0.00249. That interval includes zero. The evaluator uses 10,000 paired
resamples of query IDs with seed 42 and reports an unadjusted interval for each
comparison.

## Benchmark contribution

Girishya Guillaume contributed the evaluation metrics, benchmark implementation,
experimental evaluation, statistical analysis, error analysis, and visualization.
