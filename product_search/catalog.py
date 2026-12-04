# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Search the project catalog and export ranked product IDs for each query."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

from .bm25 import BM25Index
from .dense import DenseIndex
from .esci import load_products
from .hybrid import fuse_retrieved


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "44eb4044493a3c34bc6d7faae1a71ec76665ebc6"


def search_catalog(query, bm25, dense, k, c):
    """Time each system independently so hybrid includes both searches."""
    results = {}
    timings = {}
    for name, index in (("bm25", bm25), ("dense", dense)):
        start = perf_counter()
        ranking = index.search(query, limit=k)
        timings[name] = (perf_counter() - start) * 1000
        results[name] = [item.product_id for item in ranking]

    start = perf_counter()
    lexical = bm25.search(query, limit=k)
    semantic = dense.search(query, limit=k)
    hybrid = fuse_retrieved(lexical, semantic, c=c, limit=k)
    timings["hybrid"] = (perf_counter() - start) * 1000
    results["hybrid"] = [item.product_id for item in hybrid]
    return {"query": query, "rankings": results, "latency_ms": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", help="Quote each search query.")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--c", type=int, default=60)
    args = parser.parse_args()
    if args.k < 1 or args.c < 0:
        parser.error("k must be positive and c must be nonnegative")
    if args.output.exists():
        parser.error("Choose a new output file.")

    prepared = Path(__file__).resolve().parents[1] / "data" / "prepared"
    start = perf_counter()
    products = load_products(prepared / "development.parquet", prepared / "evaluation.parquet")
    loaded = perf_counter()
    bm25 = BM25Index(products)
    indexed = perf_counter()
    # Reuse the pinned checkpoint if it is already on this machine.
    try:
        checkpoint = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    except FileNotFoundError:
        checkpoint = snapshot_download(MODEL, revision=REVISION, allow_patterns=[
            "*.json", "*.txt", "pytorch_model.bin",
        ])
    model = SentenceTransformer(checkpoint, device="cpu")
    model_ready = perf_counter()
    dense = DenseIndex(model, products, batch_size=16, cache_dir=prepared.parent / "embedding-cache",
                       model_key=f"{MODEL}@{REVISION}")
    ready = perf_counter()

    setup = {
        "catalog_size": len(products), "model": MODEL, "revision": REVISION,
        "device": "cpu", "platform": platform.platform(), "batch_size": 16,
        "k": args.k, "c": args.c, "embedding_cache_hit": dense.cache_hit,
        "setup_seconds": {"catalog_load": loaded - start, "bm25_index": indexed - loaded,
                          "model_load": model_ready - indexed, "product_encoding": dense.encoding_seconds,
                          "embedding_cache_overhead": ready - model_ready - dense.encoding_seconds},
    }
    # Warm up both retrieval methods before recording response times.
    search_catalog("laptop charger", bm25, dense, args.k, args.c)
    records = [search_catalog(q, bm25, dense, args.k, args.c) for q in args.queries]
    with args.output.open("x", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps({**record, "run": setup}), file=stream)
    print(f"Wrote {len(records)} queries to {args.output}")


if __name__ == "__main__":
    main()
