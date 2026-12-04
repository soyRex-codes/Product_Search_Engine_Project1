# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
# instead of pytest, we use unittest to run the tests in this file. 
# This is because pytest does not support running tests in parallel with multiprocessing, which is required for some of the metrics tests we are using.
# I decided to use unittest because it is a built-in module in Python and does not require any additional installation. 
import unittest

from product_search.metrics import (
    dcg,
    ndcg,
    precision_at_k,
    recall_at_k
)


class MetricsTests(unittest.TestCase):

    # Testing discounted cumulative gain
    def test_dcg(self):
        self.assertAlmostEqual(
            dcg(["E", "S", "C", "I"]), 1.068092975
        )

    def test_dcg_poor_ranking(self):
        self.assertAlmostEqual(
            dcg(["I", "C", "S", "E"]), 0.486985856
        )

    # Testing the normalized discounted cumulative gain
    def test_ndcg_perfect(self):
        self.assertEqual(ndcg(["E", "S", "C", "I"]), 1.0)

    def test_ndcg_poor_ranking(self):
        self.assertAlmostEqual(
            ndcg(["I", "C", "S", "E"]), 0.455939573
        )

    def test_ndcg_no_relevance(self):
        self.assertEqual(ndcg(["I", "I", "I"]), 0.0)

    # Test exact precision
    def test_precision(self):
        self.assertEqual(
            precision_at_k(["E", "S", "E", "C", "E"]), 0.6
        )

    def test_precision_perfect(self):
        self.assertEqual(precision_at_k(["E"] * 5), 1.0)

    def test_precision_outside_cutoff(self):
        self.assertEqual(
            precision_at_k(["S", "C", "I", "S", "C", "E"]), 0.0
        )

    # Testing exact recall
    def test_recall(self):
        self.assertEqual(
            recall_at_k(["E", "S", "E", "I", "E", "E"], k=3),
            0.5
        )

    def test_recall_perfect(self):
        self.assertEqual(
            recall_at_k(["E", "E", "E", "S", "I"], k=3), 1.0
        )

    def test_recall_no_exact(self):
        self.assertEqual(recall_at_k(["S", "C", "I"]), 0.0)

    def test_recall_outside_cutoff(self):
        self.assertEqual(
            recall_at_k(["S", "C", "I", "E", "E"], k=3), 0.0
        )

    def test_empty_ranking(self):
        self.assertEqual(dcg([]), 0.0)
        self.assertEqual(ndcg([]), 0.0)
        self.assertEqual(precision_at_k([]), 0.0)
        self.assertEqual(recall_at_k([]), 0.0)


if __name__ == "__main__":
    unittest.main()
