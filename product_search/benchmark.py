# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Load U.S. relevance judgments for the development and held-out runners."""

import duckdb


def load_judgments(path):
    """Return ESCI labels keyed first by query ID and then by product ID."""
    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT query_id, product_id, esci_label
            FROM read_parquet(?)
            WHERE product_locale = 'us'
            """,
            [str(path)]
        ).fetchall()

    judgments = {}

    for query_id, product_id, label in rows:
        if query_id not in judgments:
            judgments[query_id] = {}

        judgments[query_id][product_id] = label

    return judgments
