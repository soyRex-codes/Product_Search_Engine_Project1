# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""bm25.py builds the inverted index and ranks products with Okapi BM25.

It contains the shared tokenizer, the product and ranking records, and
BM25Index. The benchmark ranks a supplied candidate pool, while the demo
searches its catalog for matching products.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from math import isfinite, log1p


# Match decimal measurements before general words and hyphenated identifiers.
_TOKENS = re.compile(r"\d+(?:\.\d+)+(?:[^\W\d_][^\W_]*)?|[^\W_]+(?:-[^\W_]+)*")
_DASHES = str.maketrans({"‐": "-", "‑": "-", "–": "-", "−": "-"})


def tokenize(text: str) -> list[str]:
    """Keep alphanumeric terms and preserve numeric compounds and decimals."""
    normalized = unicodedata.normalize("NFKC", text).lower().translate(_DASHES)
    terms = []
    for token in _TOKENS.findall(normalized):
        if "-" in token:
            # Keep the full code plus its components for partial model searches.
            if any(char.isdigit() for char in token):
                terms.append(token)
            terms.extend(token.split("-"))
        else:
            terms.append(token)
    return terms


@dataclass(frozen=True, slots=True)
class Product:
    """Display title and the prepared text used for indexing."""

    product_id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class RankedProduct:
    """Product identifier and score in an ordered ranking."""

    product_id: str
    score: float


class BM25Index:
    """Build once and reuse the same collection statistics for every query."""

    def __init__(self, products: Iterable[Product], *, k1: float = 1.5, b: float = 0.75):
        if not isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite and positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        self._products: dict[str, Product] = {}
        lengths: dict[str, int] = {}
        postings: dict[str, dict[str, int]] = defaultdict(dict)
        for product in products:
            product_id = product.product_id
            if not product_id or product_id in self._products:
                raise ValueError(f"Missing or duplicate product ID: {product_id!r}")
            self._products[product_id] = product
            tokens = tokenize(product.text)
            lengths[product_id] = len(tokens)
            for term, frequency in Counter(tokens).items():
                postings[term][product_id] = frequency

        if not self._products:
            raise ValueError("BM25 requires at least one product")
        count = len(self._products)
        average_length = sum(lengths.values()) / count or 1.0
        # Precompute the BM25 length penalty and IDF over the entire collection.
        # Those values stay fixed when a query is restricted to supplied candidates.
        self._length_norm = {
            product_id: k1 * (1 - b + b * length / average_length)
            for product_id, length in lengths.items()
        }
        self._postings = dict(postings)
        self._term_weights = {
            term: (k1 + 1) * log1p((count - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in postings.items()
        }

    def __len__(self) -> int:
        return len(self._products)

    def product(self, product_id: str) -> Product:
        return self._products[product_id]

    def _score(self, query: str, candidates: set[str] | None = None) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        # Score each distinct query term once and visit only its postings.
        for term in dict.fromkeys(tokenize(query)):
            posting = self._postings.get(term)
            if posting is None:
                continue
            ids = posting if candidates is None else posting.keys() & candidates
            weight = self._term_weights[term]
            for product_id in ids:
                frequency = posting[product_id]
                scores[product_id] += weight * frequency / (
                    frequency + self._length_norm[product_id]
                )
        return scores

    def rank_candidates(self, query: str, candidate_ids: Iterable[str]) -> list[RankedProduct]:
        """Rank exactly the requested products, including candidates with score zero."""
        ids = tuple(candidate_ids)
        candidates = set(ids)
        if len(candidates) != len(ids):
            raise ValueError("Candidate product IDs must be unique")
        missing = candidates.difference(self._products)
        if missing:
            raise ValueError(f"Unknown candidate product ID: {min(missing)!r}")

        # The benchmark needs every candidate, including products without any term hits.
        scores = self._score(query, candidates)
        ordered = sorted(ids, key=lambda product_id: (-scores.get(product_id, 0.0), product_id))
        return [RankedProduct(product_id, scores.get(product_id, 0.0)) for product_id in ordered]

    def search(self, query: str, *, limit: int = 20) -> list[RankedProduct]:
        """Find the strongest lexical matches across the catalog."""
        if limit < 1:
            raise ValueError("Search limit must be positive")
        scores = self._score(query)
        ordered = nsmallest(limit, scores, key=lambda product_id: (-scores[product_id], product_id))
        return [RankedProduct(product_id, scores[product_id]) for product_id in ordered]
