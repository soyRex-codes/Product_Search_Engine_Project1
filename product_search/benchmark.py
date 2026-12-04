# CSC734 team: Rajkumar Kushwaha, Girishya Guillaume, and Waqar Shahbano
"""Read frozen primary settings and ESCI labels for the benchmark runners."""

import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]


def load_primary_settings():
    """Read the archived development selection for the primary run and demo."""
    return json.loads((ROOT / "results/primary-settings.json").read_text())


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
