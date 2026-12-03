"""Rank supplied candidates or search the project catalog using text embeddings.

Build the index once from the products you want to search. Each query then
can reuse the product vectors already in memory.
"""

from .bm25 import RankedProduct


class DenseIndex:
    def __init__(self, model, products, batch_size=16):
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

        # Row i holds the vector for the product whose text was at position i.
        self.embeddings = model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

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
