# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Use a cross-encoder to reorder the first k products of a search ranking."""

from math import isfinite

from .bm25 import RankedProduct


def rerank_shortlist(query, ranking, get_product, model, *, k, batch_size=3):
    """Return shortlist scores followed by the untouched first-stage results.

    get_product looks up a Product by ID. Load the model once and reuse it.
    The returned list is in final rank order. The two stages use different scales.
    """
    if k < 1 or batch_size < 1:
        raise ValueError("Shortlist size and batch size must both be positive.")
    shortlist = ranking[:k]
    if not shortlist:
        return []

    # Give the model the query and the text of each shortlisted product together.
    pairs = [(query, get_product(item.product_id).text) for item in shortlist]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    if len(scores) != len(pairs) or not all(isfinite(float(s)) for s in scores):
        raise ValueError("Expected one finite score per shortlisted product.")

    rescored = [RankedProduct(item.product_id, float(score))
                for item, score in zip(shortlist, scores)]
    rescored.sort(key=lambda item: (-item.score, item.product_id))
    # Only the shortlist received a new score. Keep the original order below it.
    return rescored + ranking[k:]
