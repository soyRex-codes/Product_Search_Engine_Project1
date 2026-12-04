# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Compare fusion constants and reranking depths on the development queries."""

import argparse
import json
import platform
import random
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import CrossEncoder

from .benchmark import load_judgments
from .bm25 import BM25Index
from .catalog import MODEL, REVISION, SentenceTransformer, snapshot_download
from .dense import DenseIndex
from .esci import load_products, load_query_pools
from .hybrid import reciprocal_rank_fusion
from .metrics import ndcg, precision_at_k, recall_at_k
from .reranker import rerank_shortlist

ROOT = Path(__file__).resolve().parents[1]
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CROSS_REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def rank(pool, system, c, k, bm25, dense, model):
    """Run all stages needed by one system and return its final and first-stage lists."""
    if system == "dense":
        first = dense.rank_candidates(pool.query, pool.candidate_ids)
    else:
        first = bm25.rank_candidates(pool.query, pool.candidate_ids)
        if system.startswith("hybrid"):
            semantic = dense.rank_candidates(pool.query, pool.candidate_ids)
            first = reciprocal_rank_fusion(first, semantic, c)
    if system.endswith("reranked"):
        return rerank_shortlist(pool.query, first, bm25.product, model, k=k), first
    return first, first


def measure(pools, configs, indexes, judgments, stream, rng):
    """Time each query on its own, then look up its labels after the timer stops."""
    groups = defaultdict(list)
    for i, pool in enumerate(pools, 1):
        order = configs.copy()
        rng.shuffle(order)
        for system, c, k in order:
            start = perf_counter()
            final, first = rank(pool, system, c, k, *indexes)
            ms = (perf_counter() - start) * 1000
            ids = [item.product_id for item in final]
            truth = judgments[pool.query_id]
            if len(ids) != len(truth) or set(ids) != truth.keys():
                raise ValueError(f"Incomplete ranking for query {pool.query_id}")
            labels = [truth[pid] for pid in ids]
            first_ids = [item.product_id for item in first]
            first_labels = [truth[pid] for pid in first_ids]
            row = dict(query_id=pool.query_id, query=pool.query, system=system, c=c, k=k,
                       candidate_count=len(ids), product_ids=ids, first_stage_ids=first_ids,
                       ndcg10=ndcg(labels), precision5=precision_at_k(labels), latency_ms=ms)
            for depth in (10, 20):
                row[f"recall{depth}"] = recall_at_k(first_labels, depth) if "E" in labels else None
            print(json.dumps(row), file=stream)
            groups[system, c, k].append(row)
        if i % 25 == 0:
            stream.flush()
            print(f"Completed {i}/{len(pools)} queries in this phase", flush=True)
    return groups


def summarize(key, rows, scope):
    """Average query metrics and report the middle and 95th percentile response times."""
    system, c, k = key
    report = dict(system=system, c=c, k=k, scope=scope, queries=len(rows))
    if rows:
        times = [r["latency_ms"] for r in rows]
        report.update(ndcg10=mean(r["ndcg10"] for r in rows),
                      precision5=mean(r["precision5"] for r in rows),
                      median_ms=median(times), p95_ms=float(np.percentile(times, 95)))
        report["no_exact_excluded"] = sum(r["recall10"] is None for r in rows)
        for depth in (10, 20):
            values = [r[f"recall{depth}"] for r in rows if r[f"recall{depth}"] is not None]
            report[f"recall{depth}"] = mean(values) if values else None
    return report


def prepare_indexes(prepared):
    """Build the shared catalog indexes, load both models, and record offline costs."""
    start = perf_counter()
    products = load_products(prepared / "development.parquet", prepared / "evaluation.parquet")
    loaded = perf_counter()
    bm25 = BM25Index(products)
    indexed = perf_counter()
    encoder = SentenceTransformer(snapshot_download(MODEL, revision=REVISION), device="cpu")
    dense = DenseIndex(encoder, products, batch_size=16, cache_dir=ROOT / "data/embedding-cache",
                       model_key=f"{MODEL}@{REVISION}")
    dense_ready = perf_counter()
    model = CrossEncoder(CROSS_MODEL, revision=CROSS_REV, device="cpu",
                         cache_folder=str(ROOT / "data/model-cache"), model_kwargs={"disable_mmap": True})
    indexes = bm25, dense, model
    setup = dict(catalog_load=loaded-start, bm25_build=indexed-loaded,
                 dense_setup=dense_ready-indexed, product_encoding=dense.encoding_seconds,
                 cross_encoder_load=perf_counter()-dense_ready)
    metadata = dict(offline_seconds=setup,
                  product_count=len(products), embedding_cache_hit=dense.cache_hit,
                  device="cpu", torch_threads=torch.get_num_threads(), platform=platform.platform(),
                  hardware=platform.machine(), python=platform.python_version(),
                  versions={p:version(p) for p in ("torch","sentence-transformers","duckdb","numpy")},
                  dense_model=MODEL, dense_revision=REVISION, dense_batch_size=16,
                  cross_model=CROSS_MODEL, cross_revision=CROSS_REV, cross_batch_size=3,
                  bm25_k1=1.5, bm25_b=0.75, order_seed=42)
    return indexes, metadata


def main():
    """Prepare the catalog once, tune fusion first, then compare both shortlist sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results folder")
    parser.add_argument("--limit", type=int, help="Only run the first N development queries")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    rng = random.Random(42)
    prepared = ROOT / "data/prepared"
    dev = prepared / "development.parquet"
    pools = load_query_pools(dev)[:args.limit]
    judgments = load_judgments(dev)
    indexes, metadata = prepare_indexes(prepared)
    base = [("bm25", None, None), ("dense", None, None)]
    base += [("hybrid", c, None) for c in (10, 30, 60)]
    with (args.output / "queries.jsonl").open("x") as stream:
        for config in base:
            rank(pools[0], *config, *indexes)
        groups = measure(pools, base, indexes, judgments, stream, rng)
        summaries = [summarize(key, rows, "all") for key, rows in groups.items()]
        best = min((s for s in summaries if s["system"] == "hybrid"),
                   key=lambda s: (-s["ndcg10"], s["median_ms"], s["c"]))
        c = best["c"]
        second = [(system, c if system.startswith("hybrid") else None, k)
                  for k in (10, 20) for system in ("bm25_reranked", "hybrid_reranked")]
        for config in second:
            rank(pools[0], *config, *indexes)
        reranked = measure(pools, second, indexes, judgments, stream, rng)
    groups.update(reranked)
    summaries += [summarize(key, rows, "all") for key, rows in reranked.items()]
    # Pick one common K for both systems. Within 0.005 of the best average
    # nDCG, prefer the lower average median latency. This is a project choice.
    choices = []
    for depth in (10, 20):
        pair = [s for s in summaries if s["k"] == depth]
        choices.append(dict(k=depth, ndcg10=mean(s["ndcg10"] for s in pair),
                            median_ms=mean(s["median_ms"] for s in pair)))
    best_gain = max(s["ndcg10"] for s in choices)
    k = min((s for s in choices if best_gain-s["ndcg10"] <= 0.005),
            key=lambda s: (s["median_ms"], s["k"]))["k"]
    for key, rows in groups.items():
        for depth in (10, 20):
            summaries.append(summarize(key, [r for r in rows if r["candidate_count"] > depth],
                                       f"pool_gt_{depth}"))
    result = dict(split="development", queries=len(pools), selected_c=c, selected_k=k,
                  depth_comparison=choices, summaries=summaries, **metadata)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f"Development selection: c={c}, K={k}. Results in {args.output}")


if __name__ == "__main__":
    main()
