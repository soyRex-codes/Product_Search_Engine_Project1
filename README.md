# Product Search Engine Project

## Start here

The project compares five product rankers on the same judged products for each query.
To inspect the completed experiment immediately, open
[quality and latency](reports/held-out-evaluation/quality_latency.png),
[paired comparisons](reports/held-out-evaluation/paired_differences.png), or
[the numeric summary](reports/held-out-evaluation/summary.json). The final
report uses this archived `c=10`, `K=20` run. The
[benchmark guide](BENCHMARK.md) links its settings, rankings, and report figures.

To run the code, open a terminal in the repository or extracted submission folder
containing this README. These commands use macOS/Linux and Python 3.14.6
(the version used for the reported results). On Windows, activate the environment
with `.venv\Scripts\activate` in Command Prompt.

**1. Set up Python and prepare the data.** The initial run needs internet access
for the ESCI files and the two Hugging Face models.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-benchmark.txt
python scripts/download_esci.py
python scripts/validate_esci.py
python scripts/verify_prepared.py
```

**2. Choose what to run.** Each command starts in the same project folder.

| Goal | Command | What to look for |
|---|---|---|
| Try the five-mode catalog demo | `python -m product_search demo` | Open http://127.0.0.1:8000/ and choose a ranking method. Stop the demo with Ctrl+C. |
| Check the benchmark setup | `python -m product_search.tune --limit 2 --output data/setup-check` | A two-query summary after the models load and product vectors are prepared. |
| Repeat development tuning | `python -m product_search.tune --output data/dev-run` | Settings and timings for 250 development queries. |
| Reproduce the final comparison | `python -m product_search.evaluate --output data/test-run` | Five rankings per test query in `queries.jsonl`, plus `summary.json`. |

Use a new output folder for each run. The final comparison reads the submitted
development settings (`c=10`, `K=20`). The demo searches a catalog freely.
The reported relevance metrics use each query’s supplied judged candidates.

**3. Generate figures from your held-out rerun (optional).** The plotting script
reads the saved summary and writes PDF and PNG figures to the specified folder.

```bash
python scripts/plot_evaluation.py --run-dir data/test-run
```

## Repository guide

| File | Responsibility |
|---|---|
| `scripts/download_esci.py` | Downloads and verifies the pinned raw dataset. |
| `scripts/validate_esci.py` | Checks the raw data and writes the fixed development and evaluation samples. |
| `scripts/verify_prepared.py` | Independently checks the exported rows against the raw data. |
| `scripts/plot_evaluation.py`, `scripts/analyze_errors.py` | Generate figures and trace Exact matches from a saved held-out run. |
| `scripts/inspect_search.py` | Walks through the ASUS charger query in Spyder, from judged product text to full-catalog rankings. |
| `product_search/esci.py` | Reads prepared product text and candidate pools for the rankers. |
| `product_search/bm25.py` | Tokenizes text, builds the shared inverted index, and scores and orders products. |
| `product_search/dense.py` | Caches product embeddings and ranks supplied candidates or the full catalog by cosine similarity. |
| `product_search/hybrid.py` | Combines BM25 and dense rankings with reciprocal rank fusion, either for a shared candidate pool or for independently retrieved lists. |
| `product_search/catalog.py` | Runs all three catalog searches and exports ranked product IDs, setup times, and query timings. |
| `product_search/__main__.py` | Runs the development baseline, exports rankings, or starts the demo. |
| `product_search/demo.py`, `product_search/static/` | Serve the demo's form, ranked products, and ranking time. |
| `product_search/demo_rankers.py` | Runs the five ranking modes on the shared demo catalog and initializes the pretrained models. |
| `product_search/tune.py`, `product_search/evaluate.py` | Compare settings on development queries and measure the five rankers on held-out queries. |
| `tests/test_benchmark.py` | Checks judgment loading, per-query records, metric summaries, and paired comparisons. |
| `tests/test_bm25.py`, `tests/test_integration.py` | Check scoring, prepared-data loading, and the demo. |
| `tests/test_dense_cache.py` | Checks cache reuse, rebuilding after catalog or model changes, and recovery from damaged files. |
| `tests/test_dense_smoke.py` | Checks candidate ranking and top-five retrieval on the 16-product ASUS charger sample. |
| `tests/test_catalog_fusion.py` | Checks how fusion handles overlapping rankings, ties, empty lists, and the final cutoff. |
| `reports/bm25_demo_plan.md` | Records the scope, decisions, and verification for Part A. |

## Prepare the data

Python 3.11+ recommended (tested with Python 3.14.4 on macOS ARM64).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-data.txt
python scripts/download_esci.py
python scripts/validate_esci.py
python scripts/verify_prepared.py
```

The download needs about 1.16 GB for raw files, plus temporary download and analysis space. It is pinned to upstream commit `7916cdf6ab75a462e77f20ab40428a10923998d5`. The downloader handles Git LFS and verifies file sizes and SHA-256 checksums. Existing verified files are reused. Raw data, prepared data, and the virtual environment are excluded from Git.

Outputs:

- `data/raw/`: complete examples/products Parquet files, sources CSV, provenance manifest.
- `data/prepared/development.parquet`: 250 training queries, all 4,929 candidates.
- `data/prepared/evaluation.parquet`: 1,000 test queries, all 19,815 candidates.
- `reports/prepush_verification.json`: independent row-by-row multiset comparison of prepared data against upstream joins, plus source coverage and key checks.
- `reports/data_validation.json`: measured checks and reproducibility details.
- `reports/data_validation.md`: findings and project recommendations.

Query selection uses a deterministic seeded hash ordering (seed 42). Product text combines the title with the first 1,000 bullet-point characters. Missing bullet points become empty strings. All original candidate labels are retained for evaluation; only `query` and `product_text` should enter model scoring. Keep evaluation queries out of tuning. The validation script uses development queries only for its BM25 smoke check.

## Run the BM25 baseline and five-mode search demo

With the virtual environment activated and the prepared Parquet files in `data/prepared/`:

```bash
python -m unittest discover -s tests -v
python -m product_search baseline
python -m product_search demo
```

Open [the local search demo](http://127.0.0.1:8000/). It searches the distinct development products and shows up to 20 ranked results with server-side ranking time. Choose BM25, dense cosine, hybrid RRF, BM25 with cross-encoder reranking, or hybrid with cross-encoder reranking. Try `brother tn850 toner`, `asus x55c charger`, or `iphone 11 pro leather case`. The form retains the query when you switch modes and search again.

Install the model dependencies with `python -m pip install -r requirements-benchmark.txt`. The first startup downloads the pinned models, caches development product embeddings, and warms up the rankers before opening the server. Later runs reuse compatible embeddings. The demo reads the frozen RRF constant and shortlist size from `reports/development-tuning/summary.json`. Its hybrid mode fuses up to 100 products from each retrieval method. The two reranked modes show rank positions because shortlist scores and first-stage scores use different scales.

Use `demo --bm25-only` to run with just DuckDB. Use `--data-dir` before the subcommand to point to another prepared-data folder or `demo --port 8001` to change the port. The demo timing is for catalog ranking on the local machine. The held-out benchmark times ranking within supplied judged candidate pools.

The baseline command builds one index from the distinct products in both prepared samples and ranks all supplied candidates for the 250 development queries. The command measures query preprocessing, scoring, sorting, and ranked-list construction. Index load and build time are reported separately. The development command reads no judgments and runs no held-out queries. To export rankings, run `python -m product_search baseline --output data/development-rankings.jsonl` with a new output path. Each JSONL record contains a query ID, query text, ranking time, and ordered product IDs and scores.

### Integrate BM25 into the benchmark

```python
from pathlib import Path

from product_search.esci import build_benchmark_index, load_query_pools

prepared = Path("data/prepared")
index = build_benchmark_index(prepared)
for pool in load_query_pools(prepared / "development.parquet"):
    ranking = index.rank_candidates(pool.query, pool.candidate_ids)
    # Each result has product_id and score. The list is already ranked.
```

The shared index uses positive Okapi IDF, `k1=1.5`, and `b=0.75`. It tokenizes query and product text consistently, retaining model codes such as `HP67` and `SM-G991B`, and numeric specifications such as `2.5mm`. Candidate ranking includes products with score zero and breaks ties by product ID. The demo builds its own development-catalog index, and its BM25 mode returns lexical matches.

### Read a BM25 baseline export

Each line in the baseline JSONL file represents one query. In the example below,
`example-a` ranked first. To look up its human relevance label, match both
`query_id` and `product_id` in the prepared data.

```json
{"query_id":42,"query":"hp67 cartridge","elapsed_ms":0.023,"ranking":[{"product_id":"example-a","score":4.2},{"product_id":"example-b","score":0.0}]}
```

See the [Part A implementation plan](reports/bm25_demo_plan.md).

## Load prepared data

```python
import duckdb

con = duckdb.connect()
data = con.read_parquet('data/prepared/development.parquet')
print(data.project('query_id, query, product_id, product_text, esci_label').limit(5))
```

The original smoke check in `validate_esci.py` uses per-query candidate statistics. Use `python -m product_search baseline` to run the shared-index baseline described in Report 1.

Upstream dataset: https://github.com/amazon-science/esci-data. Retain upstream attribution and consult its LICENSE and NOTICE when redistributing data.

## Search the full project catalog

Run from the repository root with the project environment active:

```bash
python -m pip install sentence-transformers==6.3.0
python -m product_search.catalog "asus x55c charger" "brother tn850 toner" "iphone 11 pro leather case" --output data/catalog-smoke.jsonl
```

Use a new output filename for each run. The catalog contains distinct US products
from the prepared development and evaluation files. Both indexes receive the same
products. Searches receive only query text. BM25 returns up to 100 matching
products. Dense search ranks the catalog by cosine similarity using normalized
all-MiniLM-L6-v2 vectors. Hybrid takes the union of the two top-100 lists and
returns up to 100 products by reciprocal rank fusion. A missing rank contributes
zero. Product ID breaks score ties. Use `--k` to change the input and output
depth together and `--c` to change the fusion constant (smoke-test default 60).

Each JSONL line contains the query, ordered product ID lists under
`rankings.bm25`, `rankings.dense`, and `rankings.hybrid` (first ID is rank 1),
and independent per-system `latency_ms`. Hybrid time includes both searches and
fusion. The repeated `run` metadata records the model revision, CPU, batch size,
settings, and one-time setup durations in seconds. Do not sum repeated setup times.
Each invocation builds the indexes once, warms up, and then processes the queries
one at a time. The first run saves product embeddings under `data/embedding-cache/`. Later runs
reuse them when the model revision, ordered product IDs, and product text match.
The JSONL run metadata records `embedding_cache_hit`, product encoding time
(zero on a hit), and cache overhead separately from query timings.
Catalog products outside a query's judged pool have unknown relevance.

## Inspect one query in Spyder

Run the catalog search above once to prepare the model and product embeddings.
In Spyder, select the project interpreter, set the working directory to the
repository root, and open `scripts/inspect_search.py`. Run its five cells in
order. In Variable Explorer, open `candidate_table` for the 16 judged products,
`ranking_table` to compare BM25, dense, and hybrid ranks, and `catalog_table`
to see the full-catalog hybrid results for the same query. To print the
walkthrough in Terminal, run `python scripts/inspect_search.py`.

## Tune the rankers on development queries

From the repository root, activate the project environment, prepare the two
Parquet files, and install `requirements-benchmark.txt`.
Start with a two-query check. Each command needs a new output directory.

```bash
python -m product_search.tune --limit 2 --output data/tuning-smoke
python -m product_search.tune --output data/development-repeat
```

The full run evaluates all 250 development queries against their supplied
candidates. Both splits supply product text for the shared catalog. Only the
development file supplies queries and judgments. The runner uses Girishya's
metric functions and judgment loader from benchmark commit `921b2b0`.

First, it compares BM25, dense, and hybrid with fusion constants 10, 30, and
60. It picks the constant with the highest mean hybrid nDCG@10, breaking a
tie by median latency. Then it uses the same cross-encoder to rerank BM25 and
hybrid with K=10 and K=20. To choose one common K, it averages mean nDCG@10
over the two reranked systems at each depth. Among depths within 0.005 of the
best average, it chooses the lower average median latency. This tolerance is
a tuning choice. It does not measure statistical significance.

Open `summary.json` for the settings, mean relevance metrics, median and p95
query times, and separate results for pools larger than 10 and 20. Each line
of `queries.jsonl` contains one query and configuration, with the full ranking,
initial ranking, latency, and metrics. Shortlist recall uses the initial ranking.
Queries with zero Exact judgments are excluded from recall and counted separately.

The runner warms up each configuration, then times one query at a time on CPU.
The timer includes all ranking stages. Model loading, index construction, reading
the embedding cache, evaluation, and writing files happen outside the timer.
Product encoding time is zero on a cache hit. The two-query check uses the same
code, but only the full development run should be used to select settings.

## Run the held-out comparison

From the project root in a macOS or Linux terminal with the project environment
active, run:

```bash
benchmark_run=$(mktemp -d data/benchmark.XXXXXXXX)
python -m product_search.evaluate --output "$benchmark_run/held-out"
```

The command creates a fresh output directory for each run. The runner reads the
frozen settings from `reports/development-tuning/summary.json`, warms up on a
development query, and measures five systems on all 1,000 evaluation queries. It prints
progress every 25 queries. The final `summary.json` includes results for all
queries and for pools larger than K. The paired 95% intervals use 10,000
bootstrap samples of query IDs. A positive difference favors the named system
over its baseline. The 5,000 lines in `queries.jsonl` contain the rankings,
metrics, and response times behind those summaries. See the
[benchmark guide](BENCHMARK.md) for the figure and error-analysis commands and
the archived results used in the final report.
