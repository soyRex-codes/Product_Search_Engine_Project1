# CSC734 team: Rajkumar Kushwaha, Girishya Guillaume, and Waqar Shahbano
"""Generate plots from primary benchmark and tuning CSVs."""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


OUTPUT_DIR = Path("results/figures")

METHODS = [
    "BM25",
    "Dense",
    "Hybrid",
    "BM25 + Rerank",
    "Hybrid + Rerank"
]

COLORS = [
    "#6689B5",
    "#36A49A",
    "#D9A044",
    "#9774C5",
    "#D27685"
]


def load_csv(path):
    """Read a CSV file."""
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_figure(fig, name):
    """Save a figure for the report and presentation."""
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", name)


def plot_ndcg(full, subset):
    """Compare ranking quality on both datasets."""

    x = np.arange(len(METHODS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        x - width / 2,
        [float(r["mean_ndcg_at_10"]) for r in full],
        width,
        label="Full dataset (1000 queries)"
    )

    ax.bar(
        x + width / 2,
        [float(r["mean_ndcg_at_10"]) for r in subset],
        width,
        label="Subset (179 queries)"
    )

    ax.set_ylabel("Mean nDCG@10")
    ax.set_title("Ranking Quality Comparison")
    ax.set_xticks(x, METHODS, rotation=15)
    ax.set_ylim(0, 1)
    ax.legend()

    save_figure(fig, "01_ndcg_comparison")


def plot_latency(full):
    """Compare median and P95 ranking latency."""

    x = np.arange(len(METHODS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        x - width / 2,
        [float(r["median_latency_ms"]) for r in full],
        width,
        label="Median"
    )

    ax.bar(
        x + width / 2,
        [float(r["p95_latency_ms"]) for r in full],
        width,
        label="P95"
    )

    ax.set_yscale("log")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("Ranking Latency Comparison")
    ax.set_xticks(x, METHODS, rotation=15)
    ax.legend()

    save_figure(fig, "02_latency_comparison")


def plot_tradeoff(full):
    """Show the relevance and latency trade-off."""

    fig, ax = plt.subplots(figsize=(10, 5))

    offsets = [
        (5, 8),
        (5, -15),
        (5, 8),
        (-115, -18),
        (-115, 12)
    ]

    for i, row in enumerate(full):

        latency = float(row["median_latency_ms"])
        ndcg = float(row["mean_ndcg_at_10"])

        ax.scatter(
            latency, ndcg,
            color=COLORS[i],
            s=100
        )

        ax.annotate(
            METHODS[i],
            (latency, ndcg),
            xytext=offsets[i],
            textcoords="offset points"
        )

    ax.set_xscale("log")
    ax.set_xlabel("Median latency (ms, log scale)")
    ax.set_ylabel("Mean nDCG@10")
    ax.set_title("Relevance-Latency Trade-off")
    ax.grid(alpha=0.3)

    save_figure(fig, "03_relevance_latency_tradeoff")


def plot_fusion():
    """Show the development fusion tuning results."""

    rows = load_csv("results/fusion_tuning.csv")

    constants = [
        int(r["fusion_constant"]) for r in rows
    ]

    scores = [
        float(r["mean_ndcg_at_10"]) for r in rows
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(constants, scores, marker="o")

    ax.set_xlabel("RRF fusion constant")
    ax.set_ylabel("Mean nDCG@10")
    ax.set_title("Fusion Constant Tuning")
    ax.set_xticks(constants)
    ax.grid(alpha=0.3)

    save_figure(fig, "04_fusion_tuning")


def plot_shortlist():
    """Show the effect of shortlist size."""

    rows = load_csv("results/shortlist_tuning.csv")

    fig, ax = plt.subplots(figsize=(8, 5))

    for method in ["BM25", "Hybrid"]:

        selected = sorted(
            [r for r in rows if r["method"] == method],
            key=lambda r: int(r["shortlist_k"])
        )

        k = [
            int(r["shortlist_k"]) for r in selected
        ]

        scores = [
            float(r["mean_ndcg_at_10"])
            for r in selected
        ]

        ax.plot(
            k, scores,
            marker="o",
            label=method + " + Reranking"
        )

    ax.set_xticks([10, 20])
    ax.set_xlabel("Shortlist size (K)")
    ax.set_ylabel("Mean nDCG@10")
    ax.set_title("Reranking Shortlist Size Tuning")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(fig, "05_shortlist_tuning")


def plot_bootstrap(path=Path("results/final/bootstrap_results.csv")):
    """Plot paired bootstrap confidence intervals."""

    rows = load_csv(path)

    for dataset in ["Full", "Subset"]:

        selected = [
            r for r in rows if r["dataset"] == dataset
        ]

        fig, ax = plt.subplots(figsize=(11, 6))

        for i, row in enumerate(selected):

            mean = float(row["mean_difference"])
            lower = float(row["ci_lower"])
            upper = float(row["ci_upper"])

            color = (
                "tab:green"
                if lower > 0 or upper < 0
                else "gray"
            )

            ax.errorbar(
                mean,
                i,
                xerr=[[mean - lower], [upper - mean]],
                fmt="o",
                color=color,
                capsize=4
            )

        labels = [
            r["baseline"] + " -> " + r["comparison"]
            for r in selected
        ]

        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linestyle="--")

        ax.set_xlabel("Difference in mean nDCG@10")
        ax.set_title(
            f"95% Bootstrap Confidence Intervals ({dataset})"
        )

        save_figure(
            fig,
            f"06_bootstrap_{dataset.lower()}"
        )


def main():
    """Read benchmark and tuning CSVs and write the report figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/final"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    full = load_csv(args.run_dir / "full_summary.csv")
    subset = load_csv(args.run_dir / "subset_summary.csv")

    plot_ndcg(full, subset)
    plot_latency(full)
    plot_tradeoff(full)
    plot_fusion()
    plot_shortlist()
    plot_bootstrap(args.run_dir / "bootstrap_results.csv")

    print("\nAll figures generated successfully.")


if __name__ == "__main__":
    main()
