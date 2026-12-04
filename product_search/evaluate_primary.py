# CSC734 team: Rajkumar Kushwaha, Girishya Guillaume, and Waqar Shahbano
"""Run the primary held-out CSV benchmark and save a fresh set of results."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .benchmark import ROOT, load_judgments, load_primary_settings
from .esci import load_query_pools
from .metrics import ndcg, precision_at_k, recall_at_k
from .statistics import run_statistical_analysis
from .tune import prepare_indexes, rank


# Keep the same method order and CSV names as the archived primary run.
SYSTEMS = (
    ("bm25", "BM25", "bm25.csv"),
    ("dense", "Dense", "dense.csv"),
    ("hybrid", "Hybrid", "hybrid.csv"),
    ("bm25_reranked", "BM25 + Reranking", "bm25_reranking.csv"),
    ("hybrid_reranked", "Hybrid + Reranking", "hybrid_reranking.csv"),
)


def measure_system(pools, judgments, indexes, system, method, *, c, k):
    """Warm up once per method and time ranking before calculating metrics."""
    for pool in pools[:5]:
        rank(pool, system, c, k, *indexes)

    records = []
    for i, pool in enumerate(pools, 1):
        start = perf_counter()
        ranked, _ = rank(pool, system, c, k, *indexes)
        elapsed_ms = (perf_counter() - start) * 1000

        ids = [product.product_id for product in ranked]
        truth = judgments[pool.query_id]
        if len(ids) != len(truth) or set(ids) != truth.keys():
            raise ValueError(f"Ranking does not match the candidate pool for query {pool.query_id}")
        labels = [truth[pid] for pid in ids]
        # The CSV protocol measures recall in the final list. Reranking
        # preserves the first K products as a set, so Recall@K measures coverage.
        records.append({
            "method": method, "query_id": pool.query_id, "query": pool.query,
            "candidate_count": len(ids), "total_exact": labels.count("E"),
            "shortlist_k": k, "ndcg_at_10": ndcg(labels),
            "precision_at_5": precision_at_k(labels),
            "recall_at_10": recall_at_k(labels), "recall_at_k": recall_at_k(labels, k),
            "latency_ms": elapsed_ms, "ranked_product_ids": json.dumps(ids),
            "ranked_labels": json.dumps(labels),
        })
        if i % 100 == 0:
            print(f"{method}: {i}/{len(pools)} queries", flush=True)
    return records


def summarize(records, method):
    """Average relevance by query and compute nearest-rank p95 latency."""
    with_exact = [row for row in records if row["total_exact"] > 0]
    times = sorted(row["latency_ms"] for row in records)
    return {
        "queries": len(records),
        "mean_ndcg_at_10": mean(row["ndcg_at_10"] for row in records),
        "mean_precision_at_5": mean(row["precision_at_5"] for row in records),
        "mean_recall_at_10": mean(row["recall_at_10"] for row in with_exact) if with_exact else None,
        "mean_recall_at_k": mean(row["recall_at_k"] for row in with_exact) if with_exact else None,
        "median_latency_ms": median(times),
        "p95_latency_ms": times[ceil(0.95 * len(times)) - 1],
        "method": method,
    }


def write_csv(path, records):
    """Write a new CSV with the same field names as the archived run."""
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    """Evaluate the full held-out split using the archived primary settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()

    prepared = ROOT / "data/prepared"
    test = prepared / "evaluation.parquet"
    pools = load_query_pools(test)
    if len(pools) != 1000 or sum(len(pool.candidate_ids) for pool in pools) != 19815:
        raise ValueError("Expected 1,000 held-out queries and 19,815 judged pairs.")
    settings = load_primary_settings()
    c, k = settings["selected_c"], settings["selected_k"]
    judgments = load_judgments(test)
    args.output.mkdir(parents=True, exist_ok=False)
    # The original runner set up its indexes separately for each method. This
    # runner shares setup outside the query timers and uses the same rankers.
    indexes, metadata = prepare_indexes(prepared)
    full, subset = [], []
    for system, method, filename in SYSTEMS:
        records = measure_system(pools, judgments, indexes, system, method, c=c, k=k)
        write_csv(args.output / filename, records)
        full.append(summarize(records, method))
        subset.append(summarize([row for row in records if row["candidate_count"] > k], method))
    write_csv(args.output / "full_summary.csv", full)
    write_csv(args.output / "subset_summary.csv", subset)
    run_statistical_analysis(args.output)
    metadata.pop("order_seed")  # The primary protocol measures one method at a time.
    (args.output / "run.json").write_text(json.dumps({
        **settings, **metadata, "warmup_queries": 5, "p95_method": "nearest rank",
        "measurement_order": "one method at a time", "shared_index_setup": True,
    }, indent=2) + "\n")
    print(f"Saved the primary benchmark to {args.output}")


if __name__ == "__main__":
    main()
