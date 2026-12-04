# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Trace each Exact product through retrieval and reranking for pools larger than K."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import duckdb


def main():
    """Join saved ranks to human judgments and export one row per Exact pair and system."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=root / "reports/held-out-evaluation",
                        help="Directory containing summary.json and queries.jsonl (default: archived report run)")
    folder = parser.parse_args().run_dir
    k = json.loads((folder / "summary.json").read_text())["selected_k"]
    with duckdb.connect() as db:
        exact = db.execute("""
            SELECT query_id, product_id, product_title FROM read_parquet(?)
            WHERE esci_label = 'E' AND product_locale = 'us'
        """, [str(root / "data/prepared/evaluation.parquet")]).fetchall()
    titles = {(qid, pid): title for qid, pid, title in exact}
    counts = Counter()
    with (folder / "queries.jsonl").open() as source, (folder / "exact_product_ranks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["query_id", "query", "pool_size", "system", "product_id", "title",
                         "first_rank", "final_rank", "outcome"])
        for line in source:
            row = json.loads(line)
            if row["k"] != k or row["candidate_count"] <= k:
                continue
            final = {pid: rank for rank, pid in enumerate(row["product_ids"], 1)}
            for rank, pid in enumerate(row["first_stage_ids"], 1):
                key = row["query_id"], pid
                if key not in titles:
                    continue
                if rank > k:
                    outcome = "missed shortlist"
                elif final[pid] > 10:
                    outcome = "shortlisted, outside top 10"
                else:
                    outcome = "in final top 10"
                counts[row["system"], outcome] += 1
                writer.writerow([row["query_id"], row["query"], row["candidate_count"],
                                 row["system"], pid, titles[key], rank, final[pid], outcome])
    for key, count in sorted(counts.items()):
        print(*key, count, sep=" | ")


if __name__ == "__main__":
    main()
