# CSC734 team: Rajkumar Kushwaha, Girishya Guillaume, and Waqar Shahbano
"""Check benchmark judgment loading, ranking records, and held-out summaries.

The tests use small fixtures and stand-in rankers so they need no ESCI download
or pretrained model weights.
"""

import importlib.util
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

from product_search.benchmark import load_judgments
from product_search.bm25 import RankedProduct
from product_search.esci import QueryPool


class JudgmentLoadingTests(unittest.TestCase):
    def test_uses_us_judgments_and_keys_products_by_query(self):
        with tempfile.TemporaryDirectory() as directory, duckdb.connect() as connection:
            path = Path(directory) / "judgments.parquet"
            connection.execute("""
                COPY (
                    SELECT * FROM (VALUES (1, 'a', 'us', 'E'), (2, 'a', 'us', 'S'),
                                          (1, 'a', 'es', 'I'), (1, 'b', 'us', 'C'))
                    AS rows(query_id, product_id, product_locale, esci_label)
                ) TO ? (FORMAT PARQUET)
            """, [str(path)])

            self.assertEqual(load_judgments(path), {1: {"a": "E", "b": "C"}, 2: {"a": "S"}})


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(importlib.util.find_spec(name) is None for name in
               ("numpy", "torch", "sentence_transformers")):
            raise unittest.SkipTest("Install requirements-benchmark.txt to test the evaluation runner.")
        from product_search import evaluate, evaluate_primary, tune

        cls.evaluate = evaluate
        cls.evaluate_primary = evaluate_primary
        cls.tune = tune

    def setUp(self):
        # One Exact match starts at rank 11 and reaches rank 1 after reranking.
        self.first_ids = tuple(f"product-{i}" for i in range(11))
        self.final_ids = self.first_ids[-1:] + self.first_ids[:-1]
        self.pool = QueryPool(1, "hp67 cartridge", self.first_ids)
        self.judgments = {1: dict.fromkeys(self.first_ids, "I")}
        self.judgments[1][self.final_ids[0]] = "E"
        self.config = ("bm25_reranked", None, 20)

    def measure(self, final_ids):
        final = [RankedProduct(pid, 1.0) for pid in final_ids]
        first = [RankedProduct(pid, 1.0) for pid in self.first_ids]
        stream = io.StringIO()
        with patch.object(self.tune, "rank", return_value=(final, first)):
            groups = self.tune.measure(
                [self.pool], [self.config], (), self.judgments, stream, random.Random(42)
            )
        return groups[self.config][0], json.loads(stream.getvalue())

    def test_records_final_quality_and_first_stage_recall_in_jsonl(self):
        row, saved = self.measure(self.final_ids)

        self.assertEqual(row, saved)
        self.assertEqual(row["query_id"], 1)
        self.assertEqual(row["system"], "bm25_reranked")
        self.assertEqual(row["k"], 20)
        self.assertEqual(row["candidate_count"], 11)
        self.assertEqual(row["product_ids"], list(self.final_ids))
        self.assertEqual(row["first_stage_ids"], list(self.first_ids))
        self.assertEqual(row["ndcg10"], 1.0)
        self.assertEqual(row["precision5"], 0.2)
        self.assertEqual(row["recall10"], 0.0)
        self.assertEqual(row["recall20"], 1.0)
        self.assertGreaterEqual(row["latency_ms"], 0.0)

    def test_primary_csv_warms_up_five_queries_and_uses_final_recall(self):
        pools = [QueryPool(i, self.pool.query, self.first_ids) for i in range(1, 7)]
        judgments = {pool.query_id: self.judgments[1] for pool in pools}
        final = [RankedProduct(pid, 1.0) for pid in self.final_ids]
        first = [RankedProduct(pid, 1.0) for pid in self.first_ids]

        with patch.object(self.evaluate_primary, "rank", return_value=(final, first)) as rank:
            rows = self.evaluate_primary.measure_system(
                pools, judgments, (), "hybrid_reranked", "Hybrid + Reranking", c=1, k=20
            )

        self.assertEqual([call.args[0] for call in rank.call_args_list], pools[:5] + pools)
        self.assertTrue(all(call.args[1:] == ("hybrid_reranked", 1, 20) for call in rank.call_args_list))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["recall_at_10"], 1.0)
        self.assertEqual(rows[0]["recall_at_k"], 1.0)

    def test_primary_csv_summary_uses_nearest_rank_for_p95(self):
        exact = dict(ndcg_at_10=1.0, precision_at_5=0.2, recall_at_10=1.0,
                     recall_at_k=1.0, total_exact=1, latency_ms=10.0)
        substitute = dict(exact, total_exact=0, recall_at_10=0.0, recall_at_k=0.0, latency_ms=20.0)
        summary = self.evaluate_primary.summarize([exact, substitute], "Hybrid")
        self.assertEqual(summary["median_latency_ms"], 15.0)
        self.assertEqual(summary["p95_latency_ms"], 20.0)
        self.assertEqual(summary["mean_recall_at_10"], 1.0)

    def test_rejects_missing_duplicate_and_unknown_products(self):
        for ids in (
            self.final_ids[:-1],
            self.final_ids[:-1] + self.final_ids[:1],
            self.final_ids[:-1] + ("unknown",),
        ):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "Incomplete ranking for query 1"):
                self.measure(ids)

    def test_averages_recall_over_queries_with_an_exact_judgment(self):
        exact, _ = self.measure(self.final_ids)
        self.judgments[1][self.final_ids[0]] = "S"
        substitute, _ = self.measure(self.final_ids)
        self.assertIsNone(substitute["recall10"])
        self.assertIsNone(substitute["recall20"])
        rows = [dict(exact, latency_ms=10.0), dict(substitute, latency_ms=20.0)]
        summary = self.tune.summarize(self.config, rows, "all")

        self.assertEqual(summary["queries"], 2)
        self.assertEqual(summary["no_exact_excluded"], 1)
        self.assertEqual(summary["precision5"], 0.1)
        self.assertEqual(summary["recall10"], 0.0)
        self.assertEqual(summary["recall20"], 1.0)
        self.assertEqual(summary["median_ms"], 15.0)
        self.assertAlmostEqual(summary["p95_ms"], 19.5)

    def test_empty_subset_reports_a_query_count_without_metrics(self):
        summary = self.tune.summarize(self.config, [], "pool_gt_20")
        self.assertEqual(summary["queries"], 0)
        self.assertNotIn("ndcg10", summary)

    def test_bootstrap_pairs_scores_by_query_id(self):
        scores = {
            "bm25": {1: 0.25, 2: 0.5},
            "dense": {1: 0.25, 2: 0.5},
            "hybrid": {2: 0.75, 1: 0.5},
            "bm25_reranked": {1: 0.5, 2: 0.75},
            "hybrid_reranked": {2: 0.75, 1: 0.5},
        }
        intervals = self.evaluate.paired_intervals(scores)

        self.assertEqual(len(intervals), 5)
        hybrid_vs_bm25 = next(
            row for row in intervals if (row["system"], row["baseline"]) == ("hybrid", "bm25")
        )
        self.assertEqual(hybrid_vs_bm25["queries"], 2)
        for key in ("mean_difference", "lower95", "upper95"):
            self.assertEqual(hybrid_vs_bm25[key], 0.25)

    def test_bootstrap_rejects_mismatched_query_ids(self):
        with self.assertRaisesRegex(ValueError, "Systems must cover the same queries"):
            self.evaluate.paired_intervals({"bm25": {1: 0.5}, "hybrid": {2: 0.75}})


if __name__ == "__main__":
    unittest.main()
