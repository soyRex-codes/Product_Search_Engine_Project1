#  we use this script to analyze the results of our ranking methods and compare their performance.
import csv
import json
from pathlib import Path


def load_rankings(path):
    """ here we are loading the saved rankings for each query."""

    results = {}

    with open(path, newline="", encoding="utf-8") as file:

        for row in csv.DictReader(file):

            query_id = row["query_id"]

            if query_id in results:
                raise ValueError("Duplicate query ID")

            results[query_id] = {
                "query": row["query"],
                "candidate_count": int(row["candidate_count"]),
                "ndcg": float(row["ndcg_at_10"]),
                "product_ids": json.loads(row["ranked_product_ids"]),
                "labels": json.loads(row["ranked_labels"])
            }

    return results


def compare_rankings(results_a, results_b, subset=False):
    """Compare the relevance scores for individual queries."""

    if set(results_a) != set(results_b):
        raise ValueError("Query IDs do not match")

    comparisons = []

    for query_id in results_a:

        a = results_a[query_id]
        b = results_b[query_id]

        if a["candidate_count"] != b["candidate_count"]:
            raise ValueError("Candidate counts do not match")

        if subset and a["candidate_count"] <= 20:
            continue

        difference = b["ndcg"] - a["ndcg"]

        comparisons.append({
            "query_id": query_id,
            "query": a["query"],
            "candidate_count": a["candidate_count"],
            "baseline_ndcg": a["ndcg"],
            "comparison_ndcg": b["ndcg"],
            "difference": difference,
            "baseline_top10": json.dumps(a["product_ids"][:10]),
            "comparison_top10": json.dumps(b["product_ids"][:10]),
            "baseline_labels": " ".join(a["labels"][:10]),
            "comparison_labels": " ".join(b["labels"][:10])
        })

    return comparisons


def print_examples(comparisons, limit=5):
    """Display the largest improvements and declines."""

    ordered = sorted(
        comparisons,
        key=lambda row: row["difference"],
        reverse=True
    )

    improved = [
        row for row in ordered
        if row["difference"] > 1e-9
    ]

    worse = [
        row for row in reversed(ordered)
        if row["difference"] < -1e-9
    ]

    unchanged = len(ordered) - len(improved) - len(worse)

    print("Queries improved:", len(improved))
    print("Queries worsened:", len(worse))
    print("Queries unchanged:", unchanged)

    print("\nLargest Improvements")

    for row in improved[:limit]:
        print(
            row["query_id"],
            "|", row["query"],
            "| Difference:", round(row["difference"], 6)
        )

    print("\nLargest Declines")

    for row in worse[:limit]:
        print(
            row["query_id"],
            "|", row["query"],
            "| Difference:", round(row["difference"], 6)
        )


def save_comparisons(results, path):

    if not results:
        raise ValueError("No comparison results")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", path)


def run_error_analysis():

    directory = Path("results/final")

    bm25 = load_rankings(directory / "bm25.csv")
    dense = load_rankings(directory / "dense.csv")
    hybrid = load_rankings(directory / "hybrid.csv")

    bm25_rerank = load_rankings(
        directory / "bm25_reranking.csv"
    )

    hybrid_rerank = load_rankings(
        directory / "hybrid_reranking.csv"
    )

    experiments = [
        ("bm25_vs_dense", bm25, dense),
        ("bm25_vs_hybrid", bm25, hybrid),
        ("bm25_vs_bm25_rerank", bm25, bm25_rerank),
        ("hybrid_vs_hybrid_rerank", hybrid, hybrid_rerank),
        ("bm25_rerank_vs_hybrid_rerank",
         bm25_rerank, hybrid_rerank)
    ]

    for name, baseline, comparison in experiments:

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        results = compare_rankings(
            baseline,
            comparison
        )

        print_examples(results)

        save_comparisons(
            results,
            f"results/error_analysis/{name}.csv"
        )


if __name__ == "__main__":
    run_error_analysis()
