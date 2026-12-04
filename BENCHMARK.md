# Product Search Benchmark

## Overview

This benchmark evaluates five product search configurations using the Amazon ESCI dataset:

- BM25
- Dense retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- BM25 with cross-encoder reranking
- Hybrid retrieval with cross-encoder reranking

## Experimental Setup

- Development queries: 250
- Held-out evaluation queries: 1,000
- Random seed for dataset preparation: 42
- Selected RRF constant: 1
- Selected reranking shortlist size: 20
- Dense model: all-MiniLM-L6-v2
- Cross-encoder: ms-marco-MiniLM-L6-v2
- Device: CPU
- Hardware: Apple Silicon MacBook Air
- Python version: 3.12.16
- Warm-up queries: 5

## Installation

After setting up the Python virtual environment, install the benchmark dependencies:

```bash
python -m pip install -r requirements-benchmark.txt
```

The prepared ESCI dataset must be available in `data/prepared/`.

## Running the Benchmark

```bash
python -m product_search.benchmark
```

The final benchmark evaluates all five ranking methods using the same held-out query candidate pools.

## Statistical Analysis

```bash
python -m product_search.statistics
```

The statistical analysis uses paired bootstrap resampling with 10,000 iterations, random seed 42, and individual 95% confidence intervals for differences in mean nDCG\@10. No multiple-comparison correction is applied.

## Error Analysis

```bash
python -m product_search.error_analysis
```

The error analysis examines changes in per-query ranking quality, shortlist coverage, and selected product ranking examples.

## Generating Figures

```bash
python -m product_search.visualize_results
```

Figures are saved in PNG and PDF formats.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

All 37 tests passed in the experimental environment.

## Final Results

| Method             | nDCG\@10 | Precision\@5 | Recall\@10 | Recall\@20 | Median latency (ms) | P95 latency (ms) |
| ------------------ | -------: | -----------: | ---------: | ---------: | ------------------: | ---------------: |
| BM25               |   0.7004 |       0.5454 |     0.6760 |     0.9325 |              0.0164 |           0.0420 |
| Dense              |   0.7102 |       0.5586 |     0.6813 |     0.9342 |              2.4419 |           3.0130 |
| Hybrid             |   0.7189 |       0.5648 |     0.6926 |     0.9340 |              2.2539 |           2.5005 |
| BM25 + Reranking   |   0.7339 |       0.5872 |     0.7016 |     0.9325 |             86.7491 |         144.1241 |
| Hybrid + Reranking |   0.7350 |       0.5882 |     0.7028 |     0.9340 |             88.9544 |         144.7648 |

## Main Findings

The Hybrid retrieval improved ranking quality compared with BM25 and dense retrieval. Cross-encoder reranking further improved relevance but introduced additional computational costs.

Hybrid with reranking achieved the highest average nDCG\@10. However, its improvement over BM25 with reranking was not statistically significant.

The experiments also included a separate analysis of 179 queries with more than 20 candidates to investigate the importance of first-stage shortlist selection.

The reported latency measures ranking operations over supplied candidate pools, excluding the offline model and index preparation. These measurements do not represent full production search engine response times.

## Results Directory

- `results/final/`: Final per-query results, comparison tables, and bootstrap confidence intervals.
- `results/tuning/`: Development parameter tuning results.
- `results/error_analysis/`: Query comparisons and shortlist analysis.
- `results/figures/`: Generated research figures.

## Benchmark Contribution

Girishya Guillaume — evaluation metrics, benchmark implementation, experimental evaluation, statistical analysis, error analysis, and visualization.
