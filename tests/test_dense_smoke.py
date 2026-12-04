# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Check the ASUS development pool with the locally prepared data and model."""

import unittest
from pathlib import Path

from product_search.bm25 import BM25Index
from product_search.dense import DenseIndex
from product_search.esci import load_products, load_query_pools


class DenseSmokeTest(unittest.TestCase):
    def test_asus_candidate_pool_and_catalog_search(self):
        try:
            from product_search.catalog import MODEL, REVISION, SentenceTransformer, snapshot_download
        except ImportError:
            self.skipTest("Install the catalog search dependencies to run this smoke test.")
        dev = Path(__file__).resolve().parents[1] / "data/prepared/development.parquet"
        if not dev.exists():
            self.skipTest("Prepare the development sample to run this smoke test.")
        try:
            checkpoint = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        except FileNotFoundError:
            self.skipTest("Run catalog search once to download the model.")

        pool = next(p for p in load_query_pools(dev) if p.query == "asus x55c charger")
        ids = set(pool.candidate_ids)
        self.assertEqual(len(ids), 16)
        products = [product for product in load_products(dev) if product.product_id in ids]
        model = SentenceTransformer(checkpoint, device="cpu")
        for index in (BM25Index(products), DenseIndex(model, products)):
            judged = index.rank_candidates(pool.query, pool.candidate_ids)
            self.assertEqual(len(judged), 16)
            self.assertEqual({item.product_id for item in judged}, ids)
            retrieved = index.search(pool.query, limit=5)
            self.assertEqual(len(retrieved), len({item.product_id for item in retrieved}))
            self.assertEqual(len(retrieved), 5)
            self.assertEqual(retrieved, sorted(retrieved, key=lambda item: (-item.score, item.product_id)))
