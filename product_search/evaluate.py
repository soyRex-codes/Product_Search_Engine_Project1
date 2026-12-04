# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Evaluate all five rankers using the settings selected on development queries."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .benchmark import load_judgments
from .esci import load_query_pools
from .tune import ROOT, measure, prepare_indexes, rank, summarize


def paired_intervals(scores):
    """Resample query IDs so each difference compares two systems on the same queries."""
    comparisons = [
        ("hybrid", "bm25"), ("hybrid", "dense"),
        ("bm25_reranked", "bm25"), ("hybrid_reranked", "hybrid"),
        ("hybrid_reranked", "bm25_reranked"),
    ]
    ids = sorted(scores["bm25"])
    if not ids:
        return []
    if any(set(values) != set(ids) for values in scores.values()):
        raise ValueError("Systems must cover the same queries for paired comparisons.")
    rng = np.random.default_rng(42)
    differences = np.array([[scores[a][qid] - scores[b][qid] for a, b in comparisons]
                            for qid in ids])
    # Draw in batches so the bootstrap also runs on machines with limited memory.
    means = []
    for _ in range(100):
        draws = rng.integers(len(ids), size=(100, len(ids)))
        means.append(differences[draws].mean(axis=1))
    lower, upper = np.percentile(np.concatenate(means), [2.5, 97.5], axis=0)
    return [dict(system=a, baseline=b, queries=len(ids), mean_difference=float(delta),
                 lower95=float(lo), upper95=float(hi))
            for (a, b), delta, lo, hi in zip(comparisons, differences.mean(axis=0), lower, upper)]


def main():
    """Warm up on a development query, run the test split once, then summarize it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    frozen = ROOT / "reports/development-tuning/summary.json"
    settings = json.loads(frozen.read_text())
    c, k = settings["selected_c"], settings["selected_k"]
    prepared = ROOT / "data/prepared"
    test = prepared / "evaluation.parquet"
    pools = load_query_pools(test)
    judgments = load_judgments(test)
    if len(pools) != 1000 or sum(len(p.candidate_ids) for p in pools) != 19815:
        raise ValueError("Expected 1,000 test queries and 19,815 judged candidates.")
    args.output.mkdir(parents=True, exist_ok=False)
    configs = [("bm25", None, None), ("dense", None, None), ("hybrid", c, None),
               ("bm25_reranked", None, k), ("hybrid_reranked", c, k)]
    torch.set_num_threads(4)
    indexes, metadata = prepare_indexes(prepared)
    warmup = load_query_pools(prepared / "development.parquet")[0]
    for config in configs:
        rank(warmup, *config, *indexes)
    with (args.output / "queries.jsonl").open("x") as stream:
        groups = measure(pools, configs, indexes, judgments, stream, random.Random(42))

    summaries = []
    intervals = {}
    for scope in ("all", f"pool_gt_{k}"):
        scores = {}
        for key, rows in groups.items():
            selected = rows if scope == "all" else [r for r in rows if r["candidate_count"] > k]
            summaries.append(summarize(key, selected, scope))
            scores[key[0]] = {r["query_id"]: r["ndcg10"] for r in selected}
        intervals[scope] = paired_intervals(scores)
    result = dict(split="evaluation", queries=len(pools), selected_c=c, selected_k=k,
                  summaries=summaries, paired_ndcg10=intervals, bootstrap_draws=10000,
                  bootstrap_seed=42, **metadata)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {len(pools)} queries across five systems to {args.output}")


if __name__ == "__main__":
    main()
