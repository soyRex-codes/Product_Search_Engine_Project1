# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Rank supplied candidates or search the project catalog using text embeddings.

Build the index once from the products you want to search. Each query then
can reuse the product vectors already in memory.
"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

from .bm25 import RankedProduct


class DenseIndex:
    def __init__(self, model, products, batch_size=16, *, cache_dir=None, model_key=None):
        self.model = model
        self.product_rows = {}
        texts = []
        for product in products:
            if product.product_id in self.product_rows:
                raise ValueError(f"Duplicate product ID: {product.product_id}")
            self.product_rows[product.product_id] = len(texts)
            texts.append(product.text)
        if not texts:
            raise ValueError("At least one product is required.")

        self.cache_hit = False
        self.encoding_seconds = 0.0
        if cache_dir is not None:
            import numpy as np

            if not model_key:
                raise ValueError("Supply the model name and revision when caching embeddings.")
            # Include row order so a saved vector always maps to the right product.
            fingerprint = hashlib.sha256()
            header = json.dumps(("normalized-v1", model_key), ensure_ascii=False)
            fingerprint.update((header + "\n").encode("utf-8"))
            for record in zip(self.product_rows, texts):
                fingerprint.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
                fingerprint.update(b"\n")
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            path = cache_dir / (fingerprint.hexdigest() + ".npz")
            try:
                with np.load(path, allow_pickle=False) as saved:
                    vectors = saved["embeddings"]
                if vectors.shape == (len(texts), model.get_embedding_dimension()):
                    self.embeddings = vectors
                    self.cache_hit = True
                    return
            except (FileNotFoundError, ValueError, EOFError, KeyError, BadZipFile):
                pass  # A missing or damaged cache can be rebuilt from the catalog.

        start = perf_counter()
        # Row i holds the vector for the product whose text was at position i.
        self.embeddings = model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

        self.encoding_seconds = perf_counter() - start
        if cache_dir is not None:
            # Publish the complete file in one rename so other runs can read it safely.
            with NamedTemporaryFile(dir=cache_dir, delete=False) as temp:
                temporary = Path(temp.name)
            try:
                with temporary.open("wb") as stream:
                    np.savez(stream, embeddings=self.embeddings)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def rank_candidates(self, query, candidate_ids):
        """Return all supplied products, ordered by cosine similarity."""
        ids = list(candidate_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Candidate product IDs must be unique.")
        if not ids:
            return []

        rows = [self.product_rows[product_id] for product_id in ids]
        query_vector = self.model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        # Both sides have unit length, so their dot product is cosine similarity.
        scores = self.embeddings[rows] @ query_vector
        ranking = [RankedProduct(pid, float(score)) for pid, score in zip(ids, scores)]
        return sorted(ranking, key=lambda item: (-item.score, item.product_id))

    def search(self, query, *, limit=20):
        """Find the top products by cosine similarity across the whole catalog."""
        if limit < 1:
            raise ValueError("Search limit must be positive.")
        query_vector = self.model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        scores = self.embeddings @ query_vector

        # Look up each product's score by its row. Product ID breaks equal scores.
        ordered = sorted(self.product_rows, key=lambda pid: (-scores[self.product_rows[pid]], pid))
        return [RankedProduct(pid, float(scores[self.product_rows[pid]])) for pid in ordered[:limit]]
