# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Check that catalog changes trigger encoding and repeated runs reuse the cache."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from product_search.bm25 import Product
from product_search.dense import DenseIndex


class DenseCacheTests(unittest.TestCase):
    def test_cache_tracks_inputs_and_recovers_from_damage(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Install the dense search dependencies to test caching.")
        model = Mock()
        model.get_embedding_dimension.return_value = 2
        model.encode.return_value = np.eye(2, dtype=np.float32)
        products = [Product("A", "charger", "charger"), Product("B", "ink", "ink")]
        with TemporaryDirectory() as directory:
            def build(items, revision):
                return DenseIndex(model, items, cache_dir=directory, model_key=revision)

            self.assertFalse(build(products, "model@1").cache_hit)
            cached = build(products, "model@1")
            self.assertTrue(cached.cache_hit)
            np.testing.assert_equal(cached.embeddings, model.encode.return_value)
            model.encode.assert_called_once()
            path = next(Path(directory).glob("*.npz"))
            path.write_bytes(b"incomplete")
            self.assertFalse(build(products, "model@1").cache_hit)
            self.assertFalse(build(products, "model@2").cache_hit)
            self.assertFalse(build(products[::-1], "model@1").cache_hit)
            products[0] = Product("A", "charger", "USB charger")
            self.assertFalse(build(products, "model@1").cache_hit)
