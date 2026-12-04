import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import duckdb
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, CrossEncoder

from .bm25 import BM25Index
from .dense import DenseIndex
from .hybrid import reciprocal_rank_fusion
from .reranker import rerank_shortlist
from .catalog import MODEL, REVISION
from .esci import build_benchmark_index, load_query_pools, load_products
from .metrics import ndcg, precision_at_k, recall_at_k

def load_judgments(path):
    """I am loading relevance labels for each query and product. at this point there is no need for any additional processing or filtering of the data.
    I am simply loading the data as is and returning it as a dictionary of dictionaries, where the outer dictionary is keyed by query_id and
    the inner dictionary is keyed by product_id. The values are the relevance labels for each query-product pair.
    This will allow us to easily access the relevance labels for any given query and product combination. also i am not needing any description 
    of the data or any additional information about the dataset, as we are only interested in the relevance labels for our evaluation purposes."""

    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT query_id, product_id, esci_label
            FROM read_parquet(?)
            WHERE product_locale = 'us'
            """,
            [str(path)]
        ).fetchall()

    judgments = {}

    for query_id, product_id, label in rows:
        if query_id not in judgments:
            judgments[query_id] = {}

        judgments[query_id][product_id] = label

    return judgments

def evaluate_ranking(ranking, judgments, k=10):
    
    product_ids = [
        product.product_id for product in ranking
    ]

    if len(product_ids) != len(judgments) or set(product_ids) != set(judgments):
        raise ValueError("Ranking does not match the candidate pool")

    labels = [
        judgments[product_id] for product_id in product_ids
    ]

    return {
        "ndcg_at_10": ndcg(labels, k=10),
        "precision_at_5": precision_at_k(labels, k=5),
        "recall_at_10": recall_at_k(labels, k=10),
        "recall_at_k": recall_at_k(labels, k=k)
    }

def run_benchmark(ranker, method, queries, judgments, k=10):

    results = []

    # Warm up the ranking method
    for query in queries[:5]:
        ranker(query.query, query.candidate_ids)

    for query in queries:

        # Measure ranking latency
        start = perf_counter()

        ranking = ranker(
            query.query,
            query.candidate_ids
        )

        elapsed_ms = (perf_counter() - start) * 1000

        query_judgments = judgments[query.query_id]

        metrics = evaluate_ranking(
            ranking,
            query_judgments,
            k
        )

        total_exact = list(
            query_judgments.values()
        ).count("E")
        
        # Preserve the final ranking for error analysis
        ranked_ids = [
            product.product_id for product in ranking
        ]

        ranked_labels = [
        query_judgments[product_id]
            for product_id in ranked_ids
        ]

        
        results.append({
             "method": method,
            "query_id": query.query_id,
            "query": query.query,
            "candidate_count": len(query.candidate_ids),
            "total_exact": total_exact,
            "shortlist_k": k,
            "ndcg_at_10": metrics["ndcg_at_10"],
            "precision_at_5": metrics["precision_at_5"],
            "recall_at_10": metrics["recall_at_10"],
            "recall_at_k": metrics["recall_at_k"],
            "latency_ms": elapsed_ms,
            "ranked_product_ids": json.dumps(ranked_ids),
           "ranked_labels": json.dumps(ranked_labels)
        })

    return results



def run_bm25_benchmark(data_dir, split="development", k=10):
    """this will prepare BM25 and run the benchmark."""

    data_dir = Path(data_dir)
    dataset_path = data_dir / f"{split}.parquet"

    start = perf_counter()

    index = build_benchmark_index(data_dir)

    index_ms = (perf_counter() - start) * 1000

    queries = load_query_pools(dataset_path)
    judgments = load_judgments(dataset_path)

    print("Index preparation time:", round(index_ms, 3), "ms")

    return run_benchmark(
        index.rank_candidates,
        "BM25",
        queries,
        judgments,
        k
    )


def run_dense_benchmark(data_dir, split="development", k=10):
    """here we will prepare dense ranking and run the benchmark."""

    data_dir = Path(data_dir)
    dataset_path = data_dir / f"{split}.parquet"

    products = load_products(
        data_dir / "development.parquet",
        data_dir / "evaluation.parquet"
    )

    # Load the pretrained sentence transformer
    start = perf_counter()

    checkpoint = snapshot_download(
        MODEL,
        revision=REVISION
    )

    model = SentenceTransformer(checkpoint, device="cpu")

    model_ms = (perf_counter() - start) * 1000

    # Build or load cached product embeddings
    start = perf_counter()

    index = DenseIndex(
        model,
        products,
        batch_size=16,
        cache_dir=data_dir.parent / "embedding-cache",
        model_key=f"{MODEL}@{REVISION}"
    )

    index_ms = (perf_counter() - start) * 1000

    queries = load_query_pools(dataset_path)
    judgments = load_judgments(dataset_path)

    print("Model preparation time:", round(model_ms, 3), "ms")
    print("Embedding preparation time:", round(index_ms, 3), "ms")
    print("Embedding cache hit:", index.cache_hit)
    print("Product encoding time:", index.encoding_seconds, "seconds")

    return run_benchmark(
        index.rank_candidates,
        "Dense",
        queries,
        judgments,
        k
    )



def run_hybrid_benchmark(data_dir, split="development", k=10, c=60):
    """Prepare BM25 and dense ranking for hybrid evaluation."""

    data_dir = Path(data_dir)
    dataset_path = data_dir / f"{split}.parquet"

    products = load_products(
        data_dir / "development.parquet",
        data_dir / "evaluation.parquet"
    )

    # Build the BM25 index
    bm25_index = BM25Index(products)

    # Load the dense ranking model
    checkpoint = snapshot_download(
        MODEL,
        revision=REVISION
    )

    model = SentenceTransformer(checkpoint, device="cpu")

    dense_index = DenseIndex(
        model,
        products,
        batch_size=16,
        cache_dir=data_dir.parent / "embedding-cache",
        model_key=f"{MODEL}@{REVISION}"
    )

    print("Embedding cache hit:", dense_index.cache_hit)
    print("RRF constant:", c)

    queries = load_query_pools(dataset_path)
    judgments = load_judgments(dataset_path)

    # Combine both rankings using RRF
    def hybrid_ranker(query, candidate_ids):
        bm25_ranking = bm25_index.rank_candidates(
            query, candidate_ids
        )

        dense_ranking = dense_index.rank_candidates(
            query, candidate_ids
        )

        return reciprocal_rank_fusion(
            bm25_ranking, dense_ranking, c
        )

    return run_benchmark(
        hybrid_ranker,
        "Hybrid",
        queries,
        judgments,
        k
    )


def run_bm25_rerank_benchmark(data_dir, split="development", k=10):
    """Evaluate BM25 with cross-encoder reranking."""

    data_dir = Path(data_dir)
    dataset_path = data_dir / f"{split}.parquet"

    index = build_benchmark_index(data_dir)

    # Load the cross-encoder model
    start = perf_counter()

    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        device="cpu",
        cache_folder=str(data_dir.parent / "model-cache"),
        model_kwargs={"disable_mmap": True}
    )

    model_ms = (perf_counter() - start) * 1000

    print("Cross-encoder preparation:", round(model_ms, 3), "ms")
    print("Shortlist size:", k)

    queries = load_query_pools(dataset_path)
    judgments = load_judgments(dataset_path)

    # Rank candidates with BM25, then rerank the shortlist
    def bm25_rerank(query, candidate_ids):
        ranking = index.rank_candidates(query, candidate_ids)

        return rerank_shortlist(
            query,
            ranking,
            index.product,
            model,
            k=k,
            batch_size=3
        )

    return run_benchmark(
        bm25_rerank,
        "BM25 + Reranking",
        queries,
        judgments,
        k
    )



def run_hybrid_rerank_benchmark(data_dir, split="development", k=10, c=60):
    """this will calculate hybrid ranking with cross-encoder reranking."""

    data_dir = Path(data_dir)
    dataset_path = data_dir / f"{split}.parquet"

    products = load_products(
        data_dir / "development.parquet",
        data_dir / "evaluation.parquet"
    )

    # Build the BM25 index
    bm25_index = BM25Index(products)

    # Load the dense ranking model
    checkpoint = snapshot_download(
        MODEL,
        revision=REVISION
    )

    encoder = SentenceTransformer(checkpoint, device="cpu")

    dense_index = DenseIndex(
        encoder,
        products,
        batch_size=16,
        cache_dir=data_dir.parent / "embedding-cache",
        model_key=f"{MODEL}@{REVISION}"
    )

    # Load the same cross-encoder used for BM25 reranking
    start = perf_counter()

    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        device="cpu",
        cache_folder=str(data_dir.parent / "model-cache"),
        model_kwargs={"disable_mmap": True}
    )

    model_ms = (perf_counter() - start) * 1000

    print("Embedding cache hit:", dense_index.cache_hit)
    print("Cross-encoder preparation:", round(model_ms, 3), "ms")
    print("RRF constant:", c)
    print("Shortlist size:", k)

    queries = load_query_pools(dataset_path)
    judgments = load_judgments(dataset_path)

    # Combine BM25 and dense rankings, then rerank
    def hybrid_rerank(query, candidate_ids):

        bm25_ranking = bm25_index.rank_candidates(
            query, candidate_ids
        )

        dense_ranking = dense_index.rank_candidates(
            query, candidate_ids
        )

        hybrid_ranking = reciprocal_rank_fusion(
            bm25_ranking, dense_ranking, c
        )

        return rerank_shortlist(
            query,
            hybrid_ranking,
            bm25_index.product,
            model,
            k=k,
            batch_size=3
        )

    return run_benchmark(
        hybrid_rerank,
        "Hybrid + Reranking",
        queries,
        judgments,
        k
    )


def summarize_results(results):
    if not results:
        raise ValueError("No benchmark results available")

    latencies = sorted(
        result["latency_ms"] for result in results
    )

    # Exclude queries with no exact products from recall
    recall_10 = [
        result["recall_at_10"]
        for result in results
        if result["total_exact"] > 0
    ]

    recall_k = [
        result["recall_at_k"]
        for result in results
        if result["total_exact"] > 0
    ]

    return {
        "queries": len(results),

        "mean_ndcg_at_10": mean(
            result["ndcg_at_10"] for result in results
        ),

        "mean_precision_at_5": mean(
            result["precision_at_5"] for result in results
        ),

        "mean_recall_at_10": mean(recall_10) if recall_10 else None,

        "mean_recall_at_k": mean(recall_k) if recall_k else None,

        "median_latency_ms": median(latencies),

        "p95_latency_ms": latencies[
            ceil(len(latencies) * 0.95) - 1
        ]
    }


def summarize_subset(results, k=20):
    """Evaluate queries with more than k candidates."""

    subset = [
        result for result in results
        if result["candidate_count"] > k
    ]

    if not subset:
        return None

    return summarize_results(subset)


def save_results(results, output_path):
    """here i will be able to save individual query results to a CSV file."""

    if not results:
        raise ValueError("No results to save")

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("Results saved to:", output_path)

# mainly for debugging purposes, this function evaluates 
# BM25 on the first development query and prints the results to the console.
def test_single_query():
    """this function evaluates BM25 on the first development query."""

    data_dir = Path("data/prepared")
    development_path = data_dir / "development.parquet"

    index = build_benchmark_index(data_dir)
    queries = load_query_pools(development_path)
    judgments = load_judgments(development_path)

    query = queries[0]

    ranking = index.rank_candidates(
        query.query, query.candidate_ids
    )

    query_judgments = judgments[query.query_id]

    results = evaluate_ranking(ranking, query_judgments)

    print("Query ID:", query.query_id)
    print("Query:", query.query)
    print("Total candidates:", len(ranking))

    print("\nTop 10 ranked products:")

    for i, product in enumerate(ranking[:10], start=1):
        label = query_judgments[product.product_id]

        print(i, product.product_id, round(product.score, 4), label)

    print("\nEvaluation results:")

    for metric, value in results.items():
        print(metric, ":", round(value, 4))



def tune_fusion_constant(data_dir):
    """Compare RRF constants on the development dataset."""

    constants = [1, 10, 20, 40, 60, 100]
    tuning_results = []

    for c in constants:
        print(f"\nTesting fusion constant: {c}")

        results = run_hybrid_benchmark(
            data_dir,
            split="development",
            k=10,
            c=c
        )

        summary = summarize_results(results)

        summary["fusion_constant"] = c

        tuning_results.append(summary)

        print("nDCG@10:", round(summary["mean_ndcg_at_10"], 6))
        print("Precision@5:", round(summary["mean_precision_at_5"], 6))
        print("Recall@10:", round(summary["mean_recall_at_k"], 6))

        save_results(
            results,
            f"results/tuning/hybrid_c{c}.csv"
        )

    # Select the constant with the highest nDCG
    best = max(
        tuning_results,
        key=lambda result: result["mean_ndcg_at_10"]
    )

    print("\nFusion Constant Comparison")
    print("-" * 40)

    for result in tuning_results:
        print(
            "c =", result["fusion_constant"],
            "| nDCG@10 =", round(result["mean_ndcg_at_10"], 6)
        )

    print("\nBest fusion constant:", best["fusion_constant"])
    print("Best nDCG@10:", round(best["mean_ndcg_at_10"], 6))

    save_results(
        tuning_results,
        "results/fusion_tuning.csv"
    )

    return best["fusion_constant"]



def tune_shortlist_size(data_dir, c=1):
    """Compare reranking shortlist sizes on development queries."""

    tuning_results = []

    for method in ["BM25", "Hybrid"]:

        for k in [10, 20]:

            print(f"\nTesting {method} + Reranking, K = {k}")

            if method == "BM25":

                results = run_bm25_rerank_benchmark(
                    data_dir,
                    split="development",
                    k=k
                )

            else:

                results = run_hybrid_rerank_benchmark(
                    data_dir,
                    split="development",
                    k=k,
                    c=c
                )

            summary = summarize_results(results)

            summary["method"] = method
            summary["shortlist_k"] = k
            summary["fusion_constant"] = (
                c if method == "Hybrid" else None
            )

            tuning_results.append(summary)

            for metric, value in summary.items():
                if isinstance(value, float):
                    print(metric, ":", round(value, 6))
                else:
                    print(metric, ":", value)

            save_results(
                results,
                f"results/tuning/{method.lower()}_rerank_k{k}.csv"
            )

    print("\nShortlist Size Comparison")
    print("-" * 50)

    for result in tuning_results:

        print(
            result["method"],
            "| K =", result["shortlist_k"],
            "| nDCG@10 =", round(result["mean_ndcg_at_10"], 6),
            "| P50 =", round(result["median_latency_ms"], 3),
            "ms"
        )

    save_results(
        tuning_results,
        "results/shortlist_tuning.csv"
    )

    return tuning_results


def run_final_evaluation(data_dir):
    """ very very important, this is important for evaluating all our five ranking methods on held-out queries.
    This will run the final evaluation on the held-out evaluation queries, using the best hyperparameters found during development.
    The results will be saved to CSV files for further analysis and comparison."""

    k = 20
    c = 1

    experiments = [
        ("BM25", run_bm25_benchmark, {}),
        ("Dense", run_dense_benchmark, {}),
        ("Hybrid", run_hybrid_benchmark, {"c": c}),
        ("BM25 + Reranking", run_bm25_rerank_benchmark, {}),
        ("Hybrid + Reranking", run_hybrid_rerank_benchmark, {"c": c})
    ]

    full_summaries = []
    subset_summaries = []

    for method, benchmark, settings in experiments:

        print(f"\nEvaluating: {method}")
        print("-" * 50)

        results = benchmark(
            data_dir,
            split="evaluation",
            k=k,
            **settings
        )

        if len(results) != 1000:
            raise ValueError("Expected 1000 evaluation queries")

        # Summarize all evaluation queries
        summary = summarize_results(results)
        summary["method"] = method

        full_summaries.append(summary)

        for metric, value in summary.items():
            if isinstance(value, float):
                print(metric, ":", round(value, 6))
            else:
                print(metric, ":", value)

        # Summarize queries with more than 20 candidates
        subset = summarize_subset(results, k=k)

        if subset:
            subset["method"] = method
            subset_summaries.append(subset)

        # Save individual query results
        filename = method.lower().replace(" + ", "_")
        filename = filename.replace(" ", "_")

        save_results(
            results,
            f"results/final/{filename}.csv"
        )

    # Save the comparison tables
    save_results(
        full_summaries,
        "results/final/full_summary.csv"
    )

    if subset_summaries:
        save_results(
            subset_summaries,
            "results/final/subset_summary.csv"
        )

    print("\nFinal evaluation completed.")

    return full_summaries, subset_summaries


if __name__ == "__main__":
    run_final_evaluation("data/prepared")