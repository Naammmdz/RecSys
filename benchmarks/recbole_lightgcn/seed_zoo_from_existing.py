"""Seed model_zoo_benchmark_results.json from earlier LightGCN-only runs.

This lets the zoo runner skip completed LightGCN×dataset×seed42 pairs when
resuming the full comparative study.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "model_zoo_benchmark_results.json"
LEGACY = ROOT / "results" / "lightgcn_applied_benchmark_results.json"


def main() -> None:
    legacy = json.loads(LEGACY.read_text(encoding="utf-8"))
    if OUTPUT.exists():
        summary = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        summary = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "protocol": {
                "split": "RS 80/10/10 group_by=user order=TO mode=full",
                "primary_metrics": ["recall@20", "ndcg@20"],
            },
            "runs": {},
            "dataset_stats": {},
        }

    for dataset_name, entry in legacy.get("datasets", {}).items():
        if "stats" in entry:
            summary["dataset_stats"][dataset_name] = entry["stats"]
        if "result" not in entry:
            continue
        key = f"LightGCN::{dataset_name}::seed42"
        if key in summary["runs"] and "result" in summary["runs"][key]:
            continue
        summary["runs"][key] = {
            "model": "LightGCN",
            "dataset": dataset_name,
            "seed": 42,
            "finished_at": legacy.get("generated_at"),
            "source": "lightgcn_applied_benchmark_results.json",
            "result": entry["result"],
        }

    # Gowalla stats placeholder until first RecBole load (approx from HuggingFace card).
    summary["dataset_stats"].setdefault(
        "gowalla",
        {
            "dataset": "gowalla",
            "domain": "check-in",
            "users": 29858,
            "items": 40981,
            "interactions": 1027370,
            "sparsity": 0.99916,
            "sparsity_percent": 99.916,
            "positive_threshold": "implicit (LightGCN-processed 10-core Gowalla)",
        },
    )

    summary["generated_at"] = datetime.now().isoformat(timespec="seconds")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT} with {len(summary['runs'])} runs")


if __name__ == "__main__":
    main()
