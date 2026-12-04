# Product Search Benchmark

## Primary report source

The final report uses the archived `c=1`, `K=20` CSV benchmark for its main
tables, figures, and ranking metrics. The broader development sweep selected
`c=1` on 250 development queries, then compared shortlists of 10 and 20.
All five methods ranked the same candidate pool for each of the 1,000 held-out
queries, covering 19,815 judged query–product pairs.

| Report material | Archived source |
|---|---|
| Frozen settings | [Primary configuration](results/primary-settings.json) |
| Development tuning | [RRF constants](results/fusion_tuning.csv) and [shortlist sizes](results/shortlist_tuning.csv) |
| Held-out metrics and intervals | [All queries](results/final/full_summary.csv), [179 larger pools](results/final/subset_summary.csv), and [paired intervals](results/final/bootstrap_results.csv) |
| Per-query rankings | [Held-out CSV records](results/final/) |
| Figures | [Archived figures](results/figures/) |
| Error analysis | [Shortlist and per-query analysis](results/error_analysis/) |
| Offline setup timing | [Separate cold-cache encoding measurement](reports/held-out-evaluation/cold-embedding-summary.json) |

The archived run used Python 3.12.16 on an Apple Silicon MacBook Air with CPU
inference. It warmed up each method with the first five held-out queries
before timing the full split for that method. It used nearest-rank p95. Exact
Recall@10 was calculated on the final ranking. Exact Recall@20 also measures
shortlist coverage because reranking preserves the set in the top 20. The
[archived CSV benchmark implementation](https://github.com/soyRex-codes/Product_Search_Engine_Project1/blob/ab4c69302b762690ec28a266b55860ce0c1f6a5f/product_search/benchmark.py)
defines the protocol that produced the saved timings.

## Run the primary evaluation

From the repository root with the environment and prepared data described in
[README.md](README.md):

```bash
python -m product_search.evaluate_primary --output data/primary-run
python -m product_search.visualize_results --run-dir data/primary-run --output-dir data/primary-run/figures
```

The packaged runner uses the same settings, query pools, pinned models, ranking
functions, warm-up sequence, and metric definitions. It shares setup before
timing the methods. The archived run also timed query ranking separately from
setup. The command saves the measured environment in `run.json`. Timing
and some neural rank orders can vary across environments. Use the archived
CSV records for the report's measurements. Choose a new output directory
for each repeat.

The runner writes five per-query CSVs, two aggregate tables, and 95% paired
bootstrap confidence intervals. It uses 10,000 resamples with seed 42. Each
confidence interval is unadjusted for multiple comparisons.

## Additional examples from the c=10 run

The report appendix uses the separate `c=10`, `K=20` JSONL experiment on the
same judged pools. Its [development settings](reports/development-tuning/summary.json),
[held-out results](reports/held-out-evaluation/summary.json), and
[Exact product ranks](reports/held-out-evaluation/exact_product_ranks.csv)
are included for reference. That run warmed up on one development query,
used linear interpolation for p95, and computed Exact Recall@10 from the
first-stage ranking.

```bash
python -m product_search.evaluate --output data/c10-examples-run
```
