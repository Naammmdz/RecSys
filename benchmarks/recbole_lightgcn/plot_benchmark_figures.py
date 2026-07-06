from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results" / "lightgcn_applied_benchmark_results.json"
FIGURE_DIR = ROOT.parent.parent / "reports" / "paper" / "figures"


def load_summary() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def dataset_label(name: str) -> str:
    labels = {
        "ml-100k-positive": "ML-100K",
        "ml-1m": "ML-1M",
        "amazon-beauty": "Amazon\nBeauty",
    }
    return labels.get(name, name)


def plot_ranking_quality(summary: dict) -> None:
    names = list(summary["datasets"])
    labels = [dataset_label(name) for name in names]
    recall20 = [
        summary["datasets"][name]["result"]["test_result"]["recall@20"]
        for name in names
    ]
    ndcg20 = [
        summary["datasets"][name]["result"]["test_result"]["ndcg@20"]
        for name in names
    ]

    x = np.arange(len(names))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    ax.bar(x - width / 2, recall20, width, label="Recall@20", color="#2f6f9f")
    ax.bar(x + width / 2, ndcg20, width, label="NDCG@20", color="#c46a32")
    ax.set_ylabel("Test score")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(recall20) * 1.22)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    for values, offset in [(recall20, -width / 2), (ndcg20, width / 2)]:
        for idx, value in enumerate(values):
            ax.text(
                idx + offset,
                value + 0.003,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ranking_quality.pdf")
    fig.savefig(FIGURE_DIR / "ranking_quality.png", dpi=220)
    plt.close(fig)


def plot_graph_statistics(summary: dict) -> None:
    names = list(summary["datasets"])
    labels = [dataset_label(name) for name in names]
    interactions = [
        summary["datasets"][name]["stats"]["interactions"] for name in names
    ]
    sparsity_percent = [
        summary["datasets"][name]["stats"]["sparsity_percent"] for name in names
    ]

    x = np.arange(len(names))

    fig, ax1 = plt.subplots(figsize=(6.8, 3.1))
    bars = ax1.bar(x, interactions, width=0.46, color="#4f7f52", label="Interactions")
    ax1.set_ylabel("Interactions")
    ax1.set_yscale("log")
    ax1.set_ylim(min(interactions) * 0.75, max(interactions) * 1.55)
    ax1.set_xticks(x, labels)
    ax1.grid(axis="y", color="#d0d0d0", linewidth=0.6, alpha=0.8)
    ax1.set_axisbelow(True)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        sparsity_percent,
        marker="o",
        linewidth=2.0,
        color="#8a4f9f",
        label="Sparsity",
    )
    ax2.set_ylabel("Sparsity (%)")
    ax2.set_ylim(95.0, 100.6)

    for idx, value in enumerate(sparsity_percent):
        ax2.text(
            idx,
            value + 0.12,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#6d3d7f",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.0},
        )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "graph_statistics.pdf")
    fig.savefig(FIGURE_DIR / "graph_statistics.png", dpi=220)
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    plot_ranking_quality(summary)
    plot_graph_statistics(summary)
    print(f"wrote figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
