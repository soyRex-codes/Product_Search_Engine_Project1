# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume

from pathlib import Path

import duckdb


def load_judgments(path):
    """I am loading relevance labels for each query and product. at this point there is no need for any additional processing or filtering of the data.
    I am simply loading the data as is and returning it as a dictionary of dictionaries, where the outer dictionary is keyed by query_id and
    the inner dictionary is keyed by product_id. The values are the relevance labels for each query-product pair.
    This will allow us to easily access the relevance labels for any given query and product combination. also i am not needing any description 
    of the data or any additional information about the dataset, as we are only interested in the relevance labels for our evaluation purposes."""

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
