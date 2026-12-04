#  we use this script to analyze the results of our ranking methods and compare their performance.
import csv
import json
from pathlib import Path
from .esci import build_benchmark_index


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



def inspect_query(query_id):
    """Display the top products returned by each ranking method."""

    query_id = str(query_id)

    directory = Path("results/final")

    index = build_benchmark_index(Path("data/prepared"))

    methods = {
        "BM25": "bm25.csv",
        "Dense": "dense.csv",
        "Hybrid": "hybrid.csv",
        "BM25 + Reranking": "bm25_reranking.csv",
        "Hybrid + Reranking": "hybrid_reranking.csv"
    }

    for method, filename in methods.items():

        results = load_rankings(directory / filename)

        result = results[query_id]

        print("\n" + "=" * 70)
        print("Method:", method)
        print("Query:", result["query"])
        print("Candidates:", result["candidate_count"])
        print("nDCG@10:", round(result["ndcg"], 6))
        print("=" * 70)

        for rank, (product_id, label) in enumerate(
            zip(
                result["product_ids"][:10],
                result["labels"][:10]
            ),
            start=1
        ):

            product = index.product(product_id)

            print(
                rank,
                "|", label,
                "|", product_id,
                "|", product.title
            )



def analyze_shortlist(first_stage, reranked, k=20):
    """Identify exact products missed by retrieval or reranking."""

    if set(first_stage) != set(reranked):
        raise ValueError("Query IDs do not match")

    results = []

    for query_id in first_stage:

        before = first_stage[query_id]
        after = reranked[query_id]

        # All exact products in the judged candidate pool
        all_exact = {
            product_id
            for product_id, label in zip(
                before["product_ids"],
                before["labels"]
            )
            if label == "E"
        }

        shortlist = set(before["product_ids"][:k])
        reranked_shortlist = set(after["product_ids"][:k])
        final_top10 = set(after["product_ids"][:10])

        if shortlist != reranked_shortlist:
            raise ValueError("Reranking changed shortlist membership")

        # Exact products excluded by first-stage ranking
        missed_by_retrieval = all_exact - shortlist

        # Exact products shortlisted but outside the final top 10
        missed_by_reranking = (
            all_exact & shortlist
        ) - final_top10

        results.append({
            "query_id": query_id,
            "query": before["query"],
            "candidate_count": before["candidate_count"],
            "total_exact": len(all_exact),
            "exact_in_shortlist": len(all_exact & shortlist),
            "exact_in_top10": len(all_exact & final_top10),
            "missed_by_retrieval": len(missed_by_retrieval),
            "shortlisted_outside_top10": len(missed_by_reranking),
            "missed_product_ids": json.dumps(
                sorted(missed_by_retrieval)
            ),
            "low_ranked_product_ids": json.dumps(
                sorted(missed_by_reranking)
            )
        })

    return results


def run_shortlist_analysis():

    directory = Path("results/final")

    for method in ["bm25", "hybrid"]:

        before = load_rankings(
            directory / f"{method}.csv"
        )

        after = load_rankings(
            directory / f"{method}_reranking.csv"
        )

        results = analyze_shortlist(before, after)

        save_comparisons(
            results,
            f"results/error_analysis/{method}_shortlist.csv"
        )

        subset = [
            row for row in results
            if row["candidate_count"] > 20
        ]

        for name, rows in [
            ("Full", results),
            ("Subset", subset)
        ]:

            print("\n", method.upper(), "-", name)
            print("-" * 40)

            print("Queries:", len(rows))

            print("Total exact products:", sum(
                row["total_exact"] for row in rows
            ))

            print("Exact products missed by retrieval:", sum(
                row["missed_by_retrieval"] for row in rows
            ))

            print("Shortlisted exact products outside top 10:", sum(
                row["shortlisted_outside_top10"] for row in rows
            ))

            print("Queries with shortlist misses:", sum(
                row["missed_by_retrieval"] > 0
                for row in rows
            ))

if __name__ == "__main__":
    
    run_shortlist_analysis()

    inspect_query("17554")
    inspect_query("10125")
    inspect_query("47907")
    inspect_query("75759")