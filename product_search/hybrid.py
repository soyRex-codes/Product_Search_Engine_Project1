"""Combine the BM25 and dense rankings for one query using reciprocal rank fusion.

Both lists should contain the same products, ordered from best to worst.
The result gives each product a new score based on its position in both lists.
"""

from math import isfinite

from .bm25 import RankedProduct


def reciprocal_rank_fusion(
    bm25_ranking: list[RankedProduct], dense_ranking: list[RankedProduct], c: float
) -> list[RankedProduct]:
    """Return the combined ranking using the supplied fusion constant c."""
    if not isfinite(c) or c < 0:
        raise ValueError("The fusion constant must be finite and nonnegative.")

    scores = {}
    for ranking in (bm25_ranking, dense_ranking):
        seen = set()
        for rank, item in enumerate(ranking, start=1):
            product_id = item.product_id
            # A repeated ID would give this product an extra contribution.
            if product_id in seen:
                raise ValueError(f"Duplicate product ID in ranking: {product_id}")
            seen.add(product_id)

            # Rank 1 contributes the most. Add the contribution from each list.
            scores[product_id] = scores.get(product_id, 0.0) + 1 / (c + rank)

    # Each list has unique IDs, so both must cover every ID in the combined set.
    if len(bm25_ranking) != len(scores) or len(dense_ranking) != len(scores):
        raise ValueError("Both rankings must contain the same products.")

    combined = [RankedProduct(product_id, score) for product_id, score in scores.items()]
    # Sort by highest score first, then by product ID when scores tie.
    return sorted(combined, key=lambda item: (-item.score, item.product_id))
