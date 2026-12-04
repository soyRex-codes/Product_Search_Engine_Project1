"""test_demo_rankers.py checks five-mode routing and reranking cutoffs.

Small catalog fixtures keep these checks independent of model downloads.
"""

import unittest

from product_search.bm25 import BM25Index, Product, RankedProduct
from product_search.demo_rankers import build_demo_rankers


class DemoRankerTests(unittest.TestCase):
    def test_all_modes_and_shared_reranker(self):
        products = [
            Product("a", "Charger", "charger"),
            Product("b", "Adapter", "power adapter"),
            Product("c", "Charger set", "charger set"),
        ]
        lexical = BM25Index(products)
        calls = []

        class Dense:
            def search(self, query, *, limit=20):
                return [RankedProduct("b", 0.9), RankedProduct("c", 0.8), RankedProduct("a", 0.7)][:limit]

        class CrossEncoder:
            def predict(self, pairs, **kwargs):
                calls.append(pairs)
                return list(range(len(pairs)))

        def ids(ranking):
            return [product.product_id for product in ranking]

        rankers = build_demo_rankers(lexical, Dense(), CrossEncoder(), c=10, shortlist_size=2)
        self.assertEqual(ids(rankers["bm25"]("charger")), ["a", "c"])
        self.assertEqual(ids(rankers["dense"]("charger")), ["b", "c", "a"])
        self.assertEqual(ids(rankers["hybrid"]("charger")), ["a", "c", "b"])
        self.assertEqual(ids(rankers["bm25_reranked"]("charger")), ["c", "a"])
        self.assertEqual(ids(rankers["hybrid_reranked"]("charger")), ["c", "a", "b"])
        self.assertEqual(calls, [[("charger", "charger"), ("charger", "charger set")]] * 2)
        self.assertEqual(rankers["bm25_reranked"]("no-match"), [])
        self.assertEqual(len(calls), 2)
