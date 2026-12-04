# CSC734 team: Rajkumar Kushwaha, Girishya Guillaume, and Waqar Shahbano
"""Compare primary CSV rankings with paired bootstrap intervals."""

import csv
from pathlib import Path

import numpy as np


def load_results(path):
    """Load the saved results using query IDs."""

    results = {}

    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            query_id = row["query_id"]

            if query_id in results:
                raise ValueError("Duplicate query ID")

            results[query_id] = {
                "ndcg": float(row["ndcg_at_10"]),
                "candidate_count": int(row["candidate_count"])
            }

    return results


def paired_bootstrap(results_a, results_b,
                     samples=10000, seed=42, subset=False):
    """Calculate a paired 95% bootstrap confidence interval."""

    if set(results_a) != set(results_b):
        raise ValueError("Query IDs do not match")

    query_ids = sorted(results_a)

    for q in query_ids:
        if results_a[q]["candidate_count"] != results_b[q]["candidate_count"]:
            raise ValueError("Candidate counts do not match")

    # Select queries with more than 20 candidates if requested
    if subset:
        query_ids = [
            q for q in query_ids
            if results_a[q]["candidate_count"] > 20
        ]

    if not query_ids:
        raise ValueError("No queries available")

    # Calculate the difference for each query
    differences = np.array([
        results_b[q]["ndcg"] - results_a[q]["ndcg"]
        for q in query_ids
    ])

    rng = np.random.default_rng(seed)

    bootstrap_means = []

    # Sample paired differences with replacement
    for _ in range(samples):

        sample = rng.choice(
            differences,
            size=len(differences),
            replace=True
        )

        bootstrap_means.append(sample.mean())

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    return {
        "queries": len(query_ids),
        "mean_difference": float(differences.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "significant": bool(lower > 0 or upper < 0)
    }


def run_statistical_analysis(directory=Path("results/final")):
    """Write paired intervals for the given set of benchmark CSVs."""
    methods = {
        "BM25": "bm25.csv",
        "Dense": "dense.csv",
        "Hybrid": "hybrid.csv",
        "BM25 + Reranking": "bm25_reranking.csv",
        "Hybrid + Reranking": "hybrid_reranking.csv"
    }

    results = {
        method: load_results(directory / filename)
        for method, filename in methods.items()
    }

    comparisons = [
        ("BM25", "Dense"),
        ("BM25", "Hybrid"),
        ("Dense", "Hybrid"),
        ("BM25", "BM25 + Reranking"),
        ("Hybrid", "Hybrid + Reranking"),
        ("BM25", "Hybrid + Reranking"),
        ("BM25 + Reranking", "Hybrid + Reranking")
    ]

    summaries = []

    for subset in [False, True]:

        dataset = "Subset" if subset else "Full"

        print(f"\n{dataset} Dataset")
        print("-" * 60)

        for method_a, method_b in comparisons:

            summary = paired_bootstrap(
                results[method_a],
                results[method_b],
                subset=subset
            )

            summary["dataset"] = dataset
            summary["baseline"] = method_a
            summary["comparison"] = method_b

            summaries.append(summary)

            print(f"\n{method_a} vs. {method_b}")

            print("Queries:", summary["queries"])

            print(
                "Mean difference:",
                round(summary["mean_difference"], 6)
            )

            print(
                "95% CI:",
                round(summary["ci_lower"], 6),
                "to",
                round(summary["ci_upper"], 6)
            )

            print(
                "Significant:",
                summary["significant"]
            )

    output_path = directory / "bootstrap_results.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summaries[0].keys()
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    run_statistical_analysis()
