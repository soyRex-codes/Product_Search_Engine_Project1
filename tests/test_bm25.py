# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""test_bm25.py checks tokenization and scoring on small hand-built catalogs.

The tests cover model identifiers, the BM25 formula, candidate filtering,
zero-score products, and deterministic ordering.
"""

from math import log
import unittest

from product_search.bm25 import BM25Index, Product, RankedProduct, tokenize


class TokenizationTests(unittest.TestCase):
    def test_preserves_model_numbers_and_measurements(self):
        self.assertEqual(
            tokenize("HP67 SM‑G991B １２ 2.5mm"),
            ["hp67", "sm-g991b", "sm", "g991b", "12", "2.5mm"],
        )

    def test_splits_ordinary_punctuation(self):
        self.assertEqual(
            tokenize("Trail-running / WATERPROOF! size_10"),
            ["trail", "running", "waterproof", "size", "10"],
        )


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index([
            Product("a", "HP67 cartridge", "hp67 cartridge"),
            Product("b", "HP65 cartridge", "hp65 color cartridge"),
            Product("c", "HP67 ink", "hp67 hp67 black ink"),
        ])

    def test_scores_against_global_document_frequency_and_length(self):
        ranking = self.index.rank_candidates("HP67", ["b", "a"])
        self.assertEqual([item.product_id for item in ranking], ["a", "b"])
        # Two of three catalog products contain HP67. Their lengths are 2, 3, and 4.
        self.assertAlmostEqual(ranking[0].score, log(1.6) * 2.5 / 2.125)
        self.assertEqual(ranking[1].score, 0)

    def test_matches_model_number_and_preserves_ties(self):
        self.assertEqual(self.index.search("HP65", limit=1)[0].product_id, "b")
        before = self.index.rank_candidates("unknown", ["c", "b", "a"])
        after = self.index.rank_candidates("", ["a", "b", "c"])
        self.assertEqual(before, after)
        self.assertEqual(after, [RankedProduct(key, 0.0) for key in "abc"])
        self.assertEqual(self.index.search("unknown"), [])
        self.assertEqual(self.index.rank_candidates("hp67", []), [])

    def test_catalog_and_candidate_ranking_share_scoring(self):
        unrestricted = self.index.search("HP67 cartridge", limit=3)
        restricted = self.index.rank_candidates("HP67 cartridge", ["c", "a", "b"])
        self.assertEqual(unrestricted, restricted)
        self.assertEqual(self.index.search("hp67 hp67"), self.index.search("hp67"))

    def test_rejects_unknown_and_duplicate_candidate_ids(self):
        with self.assertRaisesRegex(ValueError, "Unknown candidate"):
            self.index.rank_candidates("hp67", ["missing"])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.index.rank_candidates("hp67", ["a", "a"])

    def test_handles_an_empty_document(self):
        index = BM25Index([Product("empty", "", "")])
        self.assertEqual(index.search("test"), [])
        self.assertEqual(index.rank_candidates("test", ["empty"]), [RankedProduct("empty", 0.0)])

    def test_rejects_duplicate_documents_and_invalid_parameters(self):
        product = Product("duplicate", "Title", "Title")
        with self.assertRaisesRegex(ValueError, "duplicate product"):
            BM25Index([product, product])
        with self.assertRaisesRegex(ValueError, "at least one"):
            BM25Index([])
        with self.assertRaisesRegex(ValueError, "k1"):
            BM25Index([product], k1=float("nan"))
        with self.assertRaisesRegex(ValueError, "between zero and one"):
            BM25Index([product], b=1.5)
