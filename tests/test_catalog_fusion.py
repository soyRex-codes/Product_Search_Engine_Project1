# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Check reciprocal rank fusion when searches return different products."""

import unittest

from product_search.bm25 import RankedProduct
from product_search.hybrid import fuse_retrieved, reciprocal_rank_fusion


class CatalogFusionTests(unittest.TestCase):
    def setUp(self):
        self.lexical = [RankedProduct("A", 8), RankedProduct("B", 4)]
        self.dense = [RankedProduct("B", 0.8), RankedProduct("C", 0.5)]

    def test_shared_product_receives_both_contributions(self):
        ranking = fuse_retrieved(self.lexical, self.dense, c=1, limit=100)
        self.assertEqual(ranking, [RankedProduct("B", 1/3 + 1/2),
                                   RankedProduct("A", 1/2), RankedProduct("C", 1/3)])
        self.assertEqual(fuse_retrieved(self.lexical, self.dense, c=1, limit=1), ranking[:1])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(self.lexical, self.dense, c=1)

    def test_ties_and_empty_inputs(self):
        tied = fuse_retrieved(self.dense[:1], self.lexical[:1], c=1, limit=2)
        self.assertEqual([p.product_id for p in tied], ["A", "B"])
        self.assertEqual(fuse_retrieved([], [], c=1, limit=5), [])
        self.assertEqual(fuse_retrieved([], self.dense, c=1, limit=1), [RankedProduct("B", 0.5)])
        self.assertEqual(fuse_retrieved(self.lexical, self.dense, c=1, limit=0), [])
