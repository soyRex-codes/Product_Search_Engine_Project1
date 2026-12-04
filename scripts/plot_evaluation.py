# CSC734 team: Rajkumar Kushwaha, Shahbano Waqar, Girishya Guillaume
"""Draw report figures from the saved held-out summary without running the models."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(fig, folder, name):
    """Save a vector PDF for the report and a PNG for presentation slides."""
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    """Read a held-out summary and write the two figures beside it."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=root / "reports/held-out-evaluation",
                        help="Directory containing summary.json (default: archived report run)")
    folder = parser.parse_args().run_dir
    summary = json.loads((folder / "summary.json").read_text())
    names = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid",
             "bm25_reranked": "BM25 + reranker", "hybrid_reranked": "Hybrid + reranker"}
    rows = {r["system"]: r for r in summary["summaries"] if r["scope"] == "all"}

    # Read across each row to compare ranking quality and time for the same system.
    fig, (quality, timing) = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True,
                                          layout="constrained")
    for y, system in enumerate(names):
        row = rows[system]
        score = row["ndcg10"]
        quality.plot(score, y, "o", color="#196a70")
        quality.annotate(f"{score:.4f}", (score, y), xytext=(6, 0),
                         textcoords="offset points", va="center")
        low, high = row["median_ms"], row["p95_ms"]
        timing.plot([low, high], [y, y], color="#677785")
        timing.scatter(low, y, color="#196a70", label="Median" if y == 0 else None)
        timing.scatter(high, y, color="#a34415", marker="D", label="95th percentile" if y == 0 else None)
    quality.set_yticks(range(len(names)), list(names.values()))
    quality.set_ylim(len(names)-0.5, -0.5)
    quality.set_xlim(min(r["ndcg10"] for r in rows.values())-.006, max(r["ndcg10"] for r in rows.values())+.015)
    quality.set_xlabel("Mean nDCG@10")
    timing.set_xscale("log")
    timing.set_xlabel("Query latency (ms, logarithmic scale)")
    timing.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Ranking quality and response time across {summary['queries']:,} held-out queries")
    save(fig, folder, "quality_latency")

    # A confidence interval crossing zero allows either system to have the higher mean.
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    comparisons = summary["paired_ndcg10"]["all"]
    labels = []
    for y, row in enumerate(comparisons):
        labels.append(names[row["system"]] + " vs. " + names[row["baseline"]])
        ax.hlines(y, row["lower95"], row["upper95"], color="#196a70", linewidth=2)
        ax.plot(row["mean_difference"], y, "o", color="#196a70")
    ax.axvline(0, color="0.45", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean difference in nDCG@10 (first system minus second)")
    ax.set_title("Paired differences with 95% bootstrap intervals")
    save(fig, folder, "paired_differences")


if __name__ == "__main__":
    main()
