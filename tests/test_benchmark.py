
import unittest

from product_search.bm25 import RankedProduct
from product_search.esci import QueryPool
from product_search.benchmark import (
    evaluate_ranking,
    summarize_results,
    run_benchmark
)


class BenchmarkTests(unittest.TestCase):

    def setUp(self):
        self.judgments = {
            "A": "E",
            "B": "S",
            "C": "C",
            "D": "I",
            "E": "E"
        }

        self.ranking = [
            RankedProduct("A", 5.0),
            RankedProduct("E", 4.0),
            RankedProduct("B", 3.0),
            RankedProduct("C", 2.0),
            RankedProduct("D", 1.0)
        ]

    # Check evaluation of a perfect ranking
    def test_evaluate_ranking(self):
        results = evaluate_ranking(
            self.ranking, self.judgments
        )

        self.assertEqual(results["ndcg_at_10"], 1.0)
        self.assertEqual(results["precision_at_5"], 0.4)
        self.assertEqual(results["recall_at_k"], 1.0)

    # Check that incomplete rankings are rejected
    def test_missing_product(self):
        with self.assertRaises(ValueError):
            evaluate_ranking(
                self.ranking[:-1], self.judgments
            )

    # Check that duplicate products are rejected
    def test_duplicate_product(self):
        ranking = self.ranking[:-1] + [self.ranking[0]]

        with self.assertRaises(ValueError):
            evaluate_ranking(ranking, self.judgments)

    # Check that unknown products are rejected
    def test_unknown_product(self):
        ranking = self.ranking[:-1] + [
            RankedProduct("X", 1.0)
        ]

        with self.assertRaises(ValueError):
            evaluate_ranking(ranking, self.judgments)

    # Check average metrics and latency
    def test_summary(self):
        results = [
            {
                "ndcg_at_10": 0.8,
                "precision_at_5": 0.6,
                "recall_at_10": 0.5,
                "recall_at_k": 0.5,
                "total_exact": 4,
                "latency_ms": 10.0
            },
            {
                "ndcg_at_10": 0.4,
                "precision_at_5": 0.0,
                "recall_at_10": 0.0,
                "recall_at_k": 0.0,
                "total_exact": 0,
                "latency_ms": 20.0
            }
        ]

        summary = summarize_results(results)

        self.assertEqual(summary["queries"], 2)
        self.assertAlmostEqual(
            summary["mean_ndcg_at_10"], 0.6
        )
        self.assertAlmostEqual(
            summary["mean_precision_at_5"], 0.3
        )
        self.assertEqual(summary["mean_recall_at_k"], 0.5)
        self.assertEqual(summary["mean_recall_at_10"], 0.5)
        self.assertEqual(summary["median_latency_ms"], 15.0)
        self.assertEqual(summary["p95_latency_ms"], 20.0)

    def test_empty_results(self):
        with self.assertRaises(ValueError):
            summarize_results([])

    # Check that the runner accepts a ranking function
    def test_run_benchmark(self):
        queries = [
            QueryPool(1, "test query", ("A", "B", "C", "D", "E"))
        ]

        judgments = {1: self.judgments}

        def sample_ranker(query, candidate_ids):
            return self.ranking

        results = run_benchmark(
            sample_ranker, "Test", queries, judgments, k=10
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["method"], "Test")
        self.assertEqual(results[0]["query_id"], 1)
        self.assertEqual(results[0]["ndcg_at_10"], 1.0)
        self.assertEqual(results[0]["candidate_count"], 5)
        self.assertGreaterEqual(results[0]["latency_ms"], 0)


if __name__ == "__main__":
    unittest.main()
