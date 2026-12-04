# CSC734 team: Rajkumar Kushwaha, Girishya Guillaume, and Waqar Shahbano
"""demo_rankers.py connects the five search modes to a shared demo catalog.

The browser uses the existing BM25, dense, fusion, and reranking functions.
Model setup happens once, before the HTTP server measures any searches.
"""

from collections.abc import Callable
from pathlib import Path

from .benchmark import load_primary_settings
from .bm25 import BM25Index, Product, RankedProduct
from .hybrid import fuse_retrieved
from .reranker import rerank_shortlist


CatalogRanker = Callable[[str], list[RankedProduct]]
RESULT_LIMIT = 20
RETRIEVAL_DEPTH = 100


def build_demo_rankers(
    bm25: BM25Index, dense, cross_encoder, *, c: float, shortlist_size: int
) -> dict[str, CatalogRanker]:
    """Build the five catalog pipelines using one set of products and settings."""
    if shortlist_size < 1:
        raise ValueError("The reranking shortlist must contain at least one product.")

    first_stage_limit = max(RESULT_LIMIT, shortlist_size)
    depth = max(RETRIEVAL_DEPTH, first_stage_limit)

    def hybrid(query: str, limit: int = RESULT_LIMIT) -> list[RankedProduct]:
        # Catalog search fuses two separately retrieved lists, which can differ in membership.
        """Retrieve lexical and dense matches and fuse their rankings."""
        lexical = bm25.search(query, limit=depth)
        semantic = dense.search(query, limit=depth)
        return fuse_retrieved(lexical, semantic, c=c, limit=limit)

    def rerank(query: str, initial: list[RankedProduct]) -> list[RankedProduct]:
        """Score the first K results with the cross-encoder and return the requested depth."""
        return rerank_shortlist(
            query, initial, bm25.product, cross_encoder, k=shortlist_size
        )[:RESULT_LIMIT]

    return {
        "bm25": lambda query: bm25.search(query, limit=RESULT_LIMIT),
        "dense": lambda query: dense.search(query, limit=RESULT_LIMIT),
        "hybrid": hybrid,
        "bm25_reranked": lambda query: rerank(query, bm25.search(query, limit=first_stage_limit)),
        "hybrid_reranked": lambda query: rerank(query, hybrid(query, first_stage_limit)),
    }


def load_demo_rankers(
    bm25: BM25Index, products: list[Product], cache_dir: Path
) -> dict[str, CatalogRanker]:
    """Load the pinned models and archived primary settings."""
    # Keep these imports local so the lexical demo can run with just DuckDB.
    import torch
    from sentence_transformers import CrossEncoder

    from .catalog import MODEL, REVISION, SentenceTransformer, snapshot_download
    from .dense import DenseIndex
    from .tune import CROSS_MODEL, CROSS_REV

    config = load_primary_settings()
    torch.set_num_threads(4)
    try:
        checkpoint = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    except FileNotFoundError:
        checkpoint = snapshot_download(MODEL, revision=REVISION, allow_patterns=[
            "*.json", "*.txt", "pytorch_model.bin",
        ])
    dense = DenseIndex(
        SentenceTransformer(checkpoint, device="cpu"),
        products,
        batch_size=16,
        cache_dir=cache_dir / "demo-embedding-cache",
        model_key=f"{MODEL}@{REVISION}",
    )
    cross_encoder = CrossEncoder(
        CROSS_MODEL, revision=CROSS_REV, device="cpu",
        cache_folder=str(cache_dir / "model-cache"), model_kwargs={"disable_mmap": True},
    )
    rankers = build_demo_rankers(
        bm25, dense, cross_encoder, c=config["selected_c"], shortlist_size=config["selected_k"],
    )
    # Warm up each mode before the first browser request is timed.
    for rank in rankers.values():
        rank("asus x55c charger")
    return rankers
