# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""esci.py adapts the prepared ESCI Parquet files for the rankers.

It loads distinct product records for the index and groups candidate IDs by
query for the benchmark. The queries project only IDs and scoring inputs,
leaving judgments in the prepared files for the evaluator.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb

from .bm25 import BM25Index, Product


@dataclass(frozen=True, slots=True)
class QueryPool:
    """One benchmark query and the product IDs all rankers must order."""

    query_id: int
    query: str
    candidate_ids: tuple[str, ...]


def _prepared_path(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Prepare the ESCI data as described in the README.")
    return str(path)


def load_products(*paths: Path) -> list[Product]:
    """Deduplicate identical U.S. products while retaining conflicts for validation."""
    filenames = [_prepared_path(path) for path in paths]
    # DISTINCT collapses identical rows. BM25Index rejects conflicting product IDs.
    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT DISTINCT product_id, product_title, product_text
            FROM read_parquet(?)
            WHERE product_locale = 'us'
            ORDER BY product_id
            """,
            [filenames],
        ).fetchall()
    return [Product(*row) for row in rows]


def build_benchmark_index(data_dir: Path) -> BM25Index:
    """Use the union of product text from the development and evaluation catalogs."""
    return BM25Index(load_products(
        data_dir / "development.parquet",
        data_dir / "evaluation.parquet",
    ))


def load_query_pools(path: Path) -> list[QueryPool]:
    """Read supplied product IDs grouped by U.S. ESCI query."""
    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT query_id, query, list(product_id ORDER BY product_id)
            FROM read_parquet(?)
            WHERE product_locale = 'us'
            GROUP BY query_id, query
            ORDER BY query_id
            """,
            [_prepared_path(path)],
        ).fetchall()
    pools = []
    seen_query_ids = set()
    for query_id, query, ids in rows:
        # An export must identify a single query and candidate pool per query ID.
        if query_id in seen_query_ids:
            raise ValueError(f"Conflicting query text for query ID {query_id} in {path}")
        seen_query_ids.add(query_id)
        pools.append(QueryPool(query_id, query, tuple(ids)))
    return pools
