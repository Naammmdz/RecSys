"""Plot and summarize multi-seed LightGCN hybrid ablation (+ MMR, diversity)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "lightgcn_hybrid_ablation.json"
SUMMARY = ROOT / "results" / "lightgcn_hybrid_ablation.md"
FIGURES = ROOT.parents[1] / "reports" / "paper" / "figures"

VARIANTS = [
    ("lightgcn_original", "Original"),
    ("pure_mmr", "Pure MMR"),
    ("genre_evidence", "+ Evidence"),
    ("genre_diversity", "+ Diversity"),
    ("full_hybrid", "+ Both"),
]


def dataset_label(name: str) -> str:
    return {
        "ml-100k-positive": "ML-100K",
        "ml-1m": "ML-1M",
        "amazon-beauty": "Amazon Beauty",
        "amazon-digital-music": "Amazon Dig. Music",
    }.get(name, name)


def variant_stats(dataset: dict) -> dict[str, dict[str, float]]:
    """Prefer aggregate mean±std; fall back to single-seed variants."""
    if dataset.get("aggregate"):
        return dataset["aggregate"]
    variants = dataset.get("variants", {})
    out: dict[str, dict[str, float]] = {}
    for key, result in variants.items():
        test = result["test"]
        out[key] = {
            "ndcg@20_mean": float(test["ndcg@20"]),
            "ndcg@20_std": 0.0,
            "recall@20_mean": float(test["recall@20"]),
            "recall@20_std": 0.0,
            "ild@20_mean": float(test.get("ild@20", 0.0)),
            "ild@20_std": 0.0,
            "coverage@20_mean": float(test.get("coverage@20", 0.0)),
            "coverage@20_std": 0.0,
            "ndcg20_gain_pct_mean": float(result.get("ndcg20_gain_pct", 0.0)),
            "ndcg20_gain_pct_std": 0.0,
            "ild20_gain_pct_mean": float(result.get("ild20_gain_pct", 0.0)),
            "ild20_gain_pct_std": 0.0,
        }
    return out


def fmt_mean_std(mean: float, std: float, digits: int = 4) -> str:
    if std <= 0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    datasets = data["datasets"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    n = len(datasets)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6.2), squeeze=False)

    lines = [
        "# Focused LightGCN hybrid ablation (multi-seed)",
        "",
        f"Generated: `{data.get('generated_at', '')}`",
        "",
        "## Aggregate (mean ± std)",
        "",
        "| Dataset | Seeds | Variant | Recall@20 | NDCG@20 | Δ NDCG@20 | ILD@20 | Coverage@20 |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]

    for col, (dataset_name, dataset) in enumerate(datasets.items()):
        stats = variant_stats(dataset)
        seeds = dataset.get("seeds") or (
            [dataset.get("seed")] if dataset.get("seed") is not None else []
        )
        seed_count = len(seeds) if seeds else 1

        ndcg_vals = []
        ild_vals = []
        ndcg_errs = []
        ild_errs = []
        labels = []
        for key, label in VARIANTS:
            if key not in stats:
                continue
            s = stats[key]
            labels.append(label)
            ndcg_vals.append(s["ndcg@20_mean"])
            ndcg_errs.append(s.get("ndcg@20_std", 0.0))
            ild_vals.append(s["ild@20_mean"])
            ild_errs.append(s.get("ild@20_std", 0.0))
            lines.append(
                f"| {dataset_label(dataset_name)} | {seed_count} | {label} | "
                f"{fmt_mean_std(s['recall@20_mean'], s.get('recall@20_std', 0.0), 4)} | "
                f"{fmt_mean_std(s['ndcg@20_mean'], s.get('ndcg@20_std', 0.0), 4)} | "
                f"{s['ndcg20_gain_pct_mean']:+.2f}±{s.get('ndcg20_gain_pct_std', 0.0):.2f}% | "
                f"{fmt_mean_std(s['ild@20_mean'], s.get('ild@20_std', 0.0), 4)} | "
                f"{fmt_mean_std(s['coverage@20_mean'], s.get('coverage@20_std', 0.0), 2)} |"
            )

        x = np.arange(len(labels))
        colors = ["#4C78A8", "#E45756", "#F58518", "#54A24B", "#B279A2"][: len(labels)]

        ax_n = axes[0, col]
        ax_n.bar(x, ndcg_vals, yerr=ndcg_errs, color=colors, capsize=3)
        ax_n.set_xticks(x, labels, rotation=30, ha="right")
        ax_n.set_ylabel("NDCG@20")
        ax_n.set_title(dataset_label(dataset_name))
        ax_n.grid(axis="y", alpha=0.25)
        ax_n.set_axisbelow(True)

        ax_i = axes[1, col]
        ax_i.bar(x, ild_vals, yerr=ild_errs, color=colors, capsize=3)
        ax_i.set_xticks(x, labels, rotation=30, ha="right")
        ax_i.set_ylabel("ILD@20")
        ax_i.grid(axis="y", alpha=0.25)
        ax_i.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig_lightgcn_hybrid_ablation.png", dpi=220)
    fig.savefig(FIGURES / "fig_lightgcn_hybrid_ablation.pdf")
    plt.close(fig)

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY}")
    print(f"wrote {FIGURES / 'fig_lightgcn_hybrid_ablation.png'}")


if __name__ == "__main__":
    main()
