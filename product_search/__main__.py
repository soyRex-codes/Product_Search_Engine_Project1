# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""__main__.py handles the python -m product_search commands.

The baseline builds the shared index, measures development rankings, and
optionally exports JSONL. The demo builds the development catalog and
loads the ranking modes used by demo.py.
"""

import argparse
import json
from dataclasses import asdict
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import duckdb

from .bm25 import BM25Index
from .esci import build_benchmark_index, load_products, load_query_pools


def run_baseline(data_dir: Path, output: Path | None) -> None:
    """Rank the development pools and report timing separately from index setup."""
    started = perf_counter()
    index = build_benchmark_index(data_dir)
    build_ms = (perf_counter() - started) * 1_000
    queries = load_query_pools(data_dir / "development.parquet")
    if not queries:
        raise ValueError("The development sample does not contain any U.S. ESCI queries")

    latencies = []
    records = []
    for query in queries:
        # Time query processing and ranking. Serialization happens afterward.
        started = perf_counter()
        ranked = index.rank_candidates(query.query, query.candidate_ids)
        elapsed_ms = (perf_counter() - started) * 1_000
        latencies.append(elapsed_ms)
        if output is not None:
            record = {
                "query_id": query.query_id,
                "query": query.query,
                "elapsed_ms": elapsed_ms,
                "ranking": [asdict(result) for result in ranked],
            }
            records.append(json.dumps(record) + "\n")

    if output is not None:
        # Export only after all rankings succeed and preserve any existing output.
        with output.open("x", encoding="utf-8") as stream:
            stream.writelines(records)

    print(json.dumps({
        "indexed_products": len(index),
        "development_queries": len(queries),
        "ranked_candidates": sum(len(query.candidate_ids) for query in queries),
        "load_and_index_ms": round(build_ms, 3),
        "median_ranking_ms": round(median(latencies), 3),
        "p95_ranking_ms": round(sorted(latencies)[ceil(len(latencies) * 0.95) - 1], 3),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BM25 baseline or serve the catalog demo.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="Rank all development candidate pools")
    baseline.add_argument("--output", type=Path, help="Write rankings to a new JSONL file")
    demo = commands.add_parser("demo", help="Start the local catalog search")
    demo.add_argument("--port", type=int, default=8000)
    demo.add_argument("--bm25-only", action="store_true", help="Start without the pretrained models")
    args = parser.parse_args()

    try:
        if args.command == "baseline":
            run_baseline(args.data_dir, args.output)
        else:
            from .demo import serve

            products = load_products(args.data_dir / "development.parquet")
            index = BM25Index(products)
            rankers = None
            if not args.bm25_only:
                from .demo_rankers import load_demo_rankers

                print("Preparing the dense encoder and reranker. First startup may take a few minutes.",
                      flush=True)
                try:
                    rankers = load_demo_rankers(index, products, args.data_dir.parent)
                except ModuleNotFoundError as error:
                    parser.exit(1, f"{error}. Install requirements-benchmark.txt or use --bm25-only.\n")
            serve(index, args.port, rankers=rankers)
    except (OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
