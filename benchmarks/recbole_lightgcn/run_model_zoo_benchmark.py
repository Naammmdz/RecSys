"""Multi-model RecBole zoo benchmark for the comparative LightGCN paper.

Runs baselines + LightGCN + graph variants (NGCF, SGL, NCL) across datasets
and seeds. Supports resume: skips model×dataset×seed pairs already present
in the results JSON.

Usage examples:
  python run_model_zoo_benchmark.py --datasets ml-100k-positive --seeds 42 43 44
  python run_model_zoo_benchmark.py --datasets ml-1m amazon-beauty gowalla --seeds 42
  python run_model_zoo_benchmark.py --models Pop BPR LightGCN --stats-only
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

# Avoid OpenMP / BLAS thread storms that segfault RecBole data prep on CPU.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

# Faiss-cpu 1.14 can expose GPU symbols without GpuResourcesVector; RecBole NCL
# calls faiss.Kmeans(..., gpu=False) which still trips that missing name.
try:
    import faiss

    if not hasattr(faiss, "GpuResourcesVector"):
        faiss.GpuResourcesVector = list  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

from recbole.config import Config
from recbole.data import create_dataset
from recbole.quick_start import run_recbole

from prepare_datasets import (
    prepare_amazon_beauty,
    prepare_amazon_digital_music,
    prepare_gowalla,
    prepare_ml1m,
)


ROOT = Path(__file__).resolve().parent
COMMON_CONFIG = ROOT / "lightgcn_common.yaml"
DATA_PATH = ROOT / "data" / "recbole"
OUTPUT_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "saved"
RESULTS_JSON = OUTPUT_DIR / "model_zoo_benchmark_results.json"
RESULTS_MD = OUTPUT_DIR / "model_zoo_benchmark_results.md"

# RecBole models used in the comparative study. Hybrid metadata-graph rerank
# is a post-hoc stage (see run_hybrid_rerank.py), not a RecBole model.
DEFAULT_MODELS = ["Pop", "BPR", "ItemKNN", "LightGCN", "NGCF", "SGL", "NCL"]

DATASETS: dict[str, dict[str, Any]] = {
    "ml-100k-positive": {
        "domain": "movie",
        "positive_threshold": "rating >= 4.0, pre-filtered",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        },
    },
    "ml-1m": {
        "domain": "movie",
        "positive_threshold": "rating >= 4.0, pre-filtered by prepare_datasets.py",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        },
    },
    "amazon-beauty": {
        "domain": "e-commerce",
        "positive_threshold": "rating >= 4.0; users/items filtered to >= 5 interactions",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
            "user_inter_num_interval": "[5,inf)",
            "item_inter_num_interval": "[5,inf)",
        },
    },
    "amazon-digital-music": {
        "domain": "music",
        "positive_threshold": "rating >= 4.0; users/items filtered to >= 5 interactions",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
            "user_inter_num_interval": "[5,inf)",
            "item_inter_num_interval": "[5,inf)",
        },
    },
    "gowalla": {
        "domain": "check-in",
        "positive_threshold": "implicit (LightGCN-processed 10-core Gowalla)",
        "config": {
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "RATING_FIELD": "rating",
            "TIME_FIELD": "timestamp",
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
        },
    },
}

# Per-model overrides on top of lightgcn_common.yaml. Keep defaults close to
# RecBole / paper recommendations; document in the experimental log.
MODEL_OVERRIDES: dict[str, dict[str, Any]] = {
    "Pop": {},
    "BPR": {
        "embedding_size": 64,
        "learning_rate": 0.001,
        "reg_weight": 0.0001,
    },
    "ItemKNN": {
        "k": 100,
        "shrink": 0.0,
    },
    "LightGCN": {
        "embedding_size": 64,
        "n_layers": 2,
        "reg_weight": 0.0001,
        "learning_rate": 0.001,
    },
    "NGCF": {
        "embedding_size": 64,
        "n_layers": 3,
        "hidden_size_list": [64, 64, 64],
        "node_dropout": 0.0,
        "message_dropout": 0.1,
        "reg_weight": 0.0001,
        "learning_rate": 0.0001,
    },
    "SGL": {
        "embedding_size": 64,
        "n_layers": 3,
        "ssl_tau": 0.2,
        "ssl_weight": 0.1,
        "drop_ratio": 0.1,
        "type": "ED",
        "reg_weight": 0.0001,
        "learning_rate": 0.001,
    },
    "NCL": {
        "embedding_size": 64,
        "n_layers": 3,
        "ssl_temp": 0.1,
        "ssl_reg": 0.1,
        "hyper_layers": 1,
        "alpha": 1.0,
        "proto_reg": 0.0001,
        "num_clusters": 1000,
        "reg_weight": 0.0001,
        "learning_rate": 0.001,
    },
}

# Smaller graphs need fewer NCL prototypes.
DATASET_MODEL_OVERRIDES: dict[str, dict[str, dict]] = {
    "ml-100k-positive": {
        "NCL": {"num_clusters": 100},
        "SGL": {"n_layers": 2},
    },
    "ml-1m": {
        "NCL": {"num_clusters": 500},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RecBole multi-model zoo benchmark.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=sorted(MODEL_OVERRIDES),
        help="Models to train.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS),
        choices=sorted(DATASETS),
        help="Datasets to benchmark.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds (mean±std reported when >1).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument(
        "--stopping-step",
        type=int,
        default=None,
        help="Override validation early-stopping patience.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Load datasets and write statistics without training.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if a model×dataset×seed result already exists.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_JSON,
        help="Path to results JSON (also writes sibling .md).",
    )
    return parser.parse_args()


def ensure_dataset(dataset_name: str) -> None:
    if dataset_name == "ml-1m":
        prepare_ml1m()
    elif dataset_name == "amazon-beauty":
        prepare_amazon_beauty()
    elif dataset_name == "amazon-digital-music":
        prepare_amazon_digital_music()
    elif dataset_name == "gowalla":
        prepare_gowalla()
    elif dataset_name == "ml-100k-positive":
        inter = DATA_PATH / "ml-100k-positive" / "ml-100k-positive.inter"
        if not inter.exists():
            from convert_ml100k_to_recbole import main as convert_ml100k

            convert_ml100k()


def result_key(model: str, dataset: str, seed: int) -> str:
    return f"{model}::{dataset}::seed{seed}"


def load_existing(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "protocol": {
                "split": "RS 80/10/10 group_by=user order=TO mode=full",
                "primary_metrics": ["recall@20", "ndcg@20"],
                "config_file": str(COMMON_CONFIG),
            },
            "runs": {},
            "dataset_stats": {},
        }
    return json.loads(path.read_text(encoding="utf-8"))


def build_config_dict(
    model: str,
    dataset_name: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    config_dict: dict[str, Any] = {
        "data_path": str(DATA_PATH),
        "checkpoint_dir": str(CHECKPOINT_DIR / f"{model}_{dataset_name}_seed{seed}"),
        "seed": seed,
        "reproducibility": True,
    }
    config_dict.update(DATASETS[dataset_name]["config"])
    config_dict.update(MODEL_OVERRIDES.get(model, {}))
    config_dict.update(DATASET_MODEL_OVERRIDES.get(dataset_name, {}).get(model, {}))
    if args.epochs is not None:
        config_dict["epochs"] = args.epochs
    if args.stopping_step is not None:
        config_dict["stopping_step"] = args.stopping_step
    # Non-trainable models don't need many epochs.
    if model in {"Pop", "ItemKNN"} and args.epochs is None:
        config_dict["epochs"] = 1
        config_dict["stopping_step"] = 1
    return config_dict


def dataset_stats(dataset_name: str, config_dict: dict[str, Any]) -> dict[str, Any]:
    # Use LightGCN as a neutral model for dataset creation (field loading only).
    config = Config(
        model="LightGCN",
        dataset=dataset_name,
        config_file_list=[str(COMMON_CONFIG)],
        config_dict={k: v for k, v in config_dict.items() if k != "checkpoint_dir"},
    )
    dataset = create_dataset(config)
    user_num = int(dataset.user_num)
    item_num = int(dataset.item_num)
    interactions = int(len(dataset.inter_feat))
    sparsity = 1.0 - interactions / (user_num * item_num)
    return {
        "dataset": dataset_name,
        "domain": DATASETS[dataset_name]["domain"],
        "users": user_num,
        "items": item_num,
        "interactions": interactions,
        "sparsity": round(sparsity, 8),
        "sparsity_percent": round(sparsity * 100.0, 6),
        "positive_threshold": DATASETS[dataset_name]["positive_threshold"],
    }


def normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    test_result = result.get("test_result", {})
    return {
        "best_valid_score": result.get("best_valid_score"),
        "best_valid_result": result.get("best_valid_result"),
        "test_result": test_result,
        "primary": {
            "recall@20": test_result.get("recall@20"),
            "ndcg@20": test_result.get("ndcg@20"),
        },
        "secondary": {
            "recall@10": test_result.get("recall@10"),
            "ndcg@10": test_result.get("ndcg@10"),
            "hit@10": test_result.get("hit@10"),
            "hit@20": test_result.get("hit@20"),
            "precision@10": test_result.get("precision@10"),
            "precision@20": test_result.get("precision@20"),
            "mrr@10": test_result.get("mrr@10"),
            "mrr@20": test_result.get("mrr@20"),
        },
    }


def aggregate_seeds(runs: dict[str, Any], model: str, dataset: str) -> dict[str, Any] | None:
    matching = [
        entry
        for key, entry in runs.items()
        if entry.get("model") == model and entry.get("dataset") == dataset and "result" in entry
    ]
    if not matching:
        return None
    metrics = ["recall@20", "ndcg@20", "recall@10", "ndcg@10"]
    aggregated: dict[str, Any] = {"n_seeds": len(matching), "seeds": [e["seed"] for e in matching]}
    for metric in metrics:
        values = []
        for entry in matching:
            value = entry["result"]["test_result"].get(metric)
            if value is not None:
                values.append(float(value))
        if not values:
            continue
        mean = sum(values) / len(values)
        if len(values) == 1:
            aggregated[metric] = {"mean": mean, "std": 0.0, "values": values}
        else:
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            aggregated[metric] = {"mean": mean, "std": variance**0.5, "values": values}
    return aggregated


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Multi-Model RecBole Zoo Benchmark",
        "",
        f"Generated: {summary.get('generated_at', '')}",
        "",
        "Protocol: RS 80/10/10, group_by=user, order=TO, mode=full, emb≈64, early-stop on NDCG@20.",
        "",
        "## Dataset statistics",
        "",
        "| Dataset | Domain | Users | Items | Interactions | Sparsity |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in summary.get("dataset_stats", {}).items():
        lines.append(
            f"| {name} | {stats['domain']} | {stats['users']} | {stats['items']} | "
            f"{stats['interactions']} | {stats['sparsity']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Primary results (test)",
            "",
            "| Model | Dataset | Seed | Recall@20 | NDCG@20 | Recall@10 | NDCG@10 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in sorted(summary.get("runs", {})):
        entry = summary["runs"][key]
        if "result" not in entry:
            continue
        test = entry["result"]["test_result"]
        lines.append(
            "| {model} | {dataset} | {seed} | {r20} | {n20} | {r10} | {n10} |".format(
                model=entry["model"],
                dataset=entry["dataset"],
                seed=entry["seed"],
                r20=test.get("recall@20", ""),
                n20=test.get("ndcg@20", ""),
                r10=test.get("recall@10", ""),
                n10=test.get("ndcg@10", ""),
            )
        )

    lines.extend(["", "## Mean ± std (multi-seed)", ""])
    models = sorted({e["model"] for e in summary.get("runs", {}).values()})
    datasets = sorted({e["dataset"] for e in summary.get("runs", {}).values()})
    lines.append("| Model | Dataset | n | Recall@20 | NDCG@20 |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for model in models:
        for dataset in datasets:
            agg = aggregate_seeds(summary.get("runs", {}), model, dataset)
            if not agg or "recall@20" not in agg:
                continue
            r = agg["recall@20"]
            n = agg["ndcg@20"]
            lines.append(
                f"| {model} | {dataset} | {agg['n_seeds']} | "
                f"{r['mean']:.6f}±{r['std']:.6f} | {n['mean']:.6f}±{n['std']:.6f} |"
            )

    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_summary(summary: dict[str, Any], json_path: Path) -> None:
    summary["generated_at"] = datetime.now().isoformat(timespec="seconds")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    md_path = json_path.with_suffix(".md")
    write_markdown(summary, md_path)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    summary = load_existing(args.output)

    for dataset_name in args.datasets:
        print(f"=== dataset={dataset_name}: ensure + stats ===")
        ensure_dataset(dataset_name)
        if dataset_name not in summary["dataset_stats"]:
            config_dict = build_config_dict("LightGCN", dataset_name, args.seeds[0], args)
            summary["dataset_stats"][dataset_name] = dataset_stats(dataset_name, config_dict)
            save_summary(summary, args.output)

        if args.stats_only:
            continue

        for model in args.models:
            for seed in args.seeds:
                key = result_key(model, dataset_name, seed)
                if key in summary["runs"] and "result" in summary["runs"][key] and not args.force:
                    print(f"skip existing {key}")
                    continue
                print(f"=== train model={model} dataset={dataset_name} seed={seed} ===")
                config_dict = build_config_dict(model, dataset_name, seed, args)
                try:
                    result = run_recbole(
                        model=model,
                        dataset=dataset_name,
                        config_file_list=[str(COMMON_CONFIG)],
                        config_dict=config_dict,
                    )
                    summary["runs"][key] = {
                        "model": model,
                        "dataset": dataset_name,
                        "seed": seed,
                        "finished_at": datetime.now().isoformat(timespec="seconds"),
                        "result": normalize_result(result),
                    }
                except Exception as exc:  # noqa: BLE001 — keep going on one failure
                    print(f"FAILED {key}: {exc}")
                    summary["runs"][key] = {
                        "model": model,
                        "dataset": dataset_name,
                        "seed": seed,
                        "error": str(exc),
                        "finished_at": datetime.now().isoformat(timespec="seconds"),
                    }
                save_summary(summary, args.output)

    save_summary(summary, args.output)


if __name__ == "__main__":
    main()
