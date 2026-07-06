from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for path in (SCRIPTS, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_ml32m_scale import build_attribute_cache, evidence_components  # noqa: E402
from hybrid_movie_rec.data import build_seen_items, load_dataset  # noqa: E402
from tune_ml32m_reranker import (  # noqa: E402
    better,
    evaluate_best_on_rows,
    evaluate_config,
    fixed_sample,
    popularity_scores,
    precompute_candidates,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--tune-users", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--candidate-pools", type=int, nargs="+", default=[1000, 2000, 5000])
    parser.add_argument("--diversity-refine-top", type=int, default=20)
    parser.add_argument("--test-users", default="0", help="0 disables test eval; use all or an integer when validation improves.")
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "experiments" / "lightgcn_ml32m_earlystop")
    parser.add_argument("--checkpoint", default="experiments/lightgcn_ml32m_earlystop/checkpoints/best_model.pt")
    parser.add_argument("--checkpoint-epoch", type=int, default=70)
    parser.add_argument("--output-json", type=Path, default=ROOT / "outputs" / "rerank_candidate_pool_audit.json")
    parser.add_argument("--output-report", type=Path, default=ROOT / "report" / "rerank_candidate_pool_audit.md")
    parser.add_argument("--metrics-output", type=Path, default=None)
    parser.add_argument("--model-name", default="lightgcn_candidate_pool_metadata_reranker")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    dataset = load_dataset(config)
    k = int(config["evaluation"]["k"])
    seed = int(config["evaluation"].get("seed", 42))
    max_pool = max(args.candidate_pools)

    user_embeddings = np.load(args.experiment_dir / "best_user_embeddings.npy").astype(np.float32)
    item_embeddings = np.load(args.experiment_dir / "best_movie_embeddings.npy").astype(np.float32)
    popularity = popularity_scores(dataset.train, len(dataset.item_ids))
    attributes = build_attribute_cache(dataset.train, dataset.item_features, len(dataset.user_ids), len(dataset.item_ids))

    validation_rows = fixed_sample(dataset.val, args.tune_users, seed)
    validation_seen = build_seen_items(dataset.train)
    print(f"precomputing validation candidates for {len(validation_rows)} users; max_pool={max_pool}", flush=True)
    val_candidates, val_base_scores, val_targets, val_users = precompute_candidates(
        validation_rows,
        validation_seen,
        user_embeddings,
        item_embeddings,
        max_pool,
        args.batch_size,
    )
    val_genre, val_tag, val_year = evidence_components(val_candidates, val_users, attributes)

    current_payload = json.loads((ROOT / "outputs" / "rerank_tuning_summary.json").read_text())
    current_best = current_payload["best"]
    current_best_ndcg = float(current_best["metrics"][f"ndcg@{k}"])
    current_params = current_best["params"]

    start = time.perf_counter()
    results: list[dict] = []
    best: dict | None = None

    # First isolate the candidate-pool effect using the verified incumbent weights.
    pool_diagnostics = []
    for pool in args.candidate_pools:
        params = {**current_params, "candidate_pool": pool}
        metrics = evaluate_config(
            val_candidates,
            val_base_scores,
            val_genre,
            val_tag,
            val_year,
            val_targets,
            params,
            attributes,
            popularity,
            k,
        )
        row = {"params": params, "metrics": metrics, "diagnostic": "incumbent_weights_pool_sweep"}
        pool_diagnostics.append(row)
        results.append(row)
        best = row if best is None or better(metrics, best["metrics"], k) else best
        print(f"pool diagnostic pool={pool} ndcg={metrics[f'ndcg@{k}']:.6f} hr={metrics[f'hr@{k}']:.6f}", flush=True)

    base_configs = []
    for alpha in [0.5, 0.6, 0.7]:
        for beta_tag in [0.2, 0.3, 0.4]:
            for beta_genre in [0.0, 0.05, 0.1]:
                for beta_year in [0.0, 0.05]:
                    for candidate_pool in args.candidate_pools:
                        base_configs.append(
                            {
                                "alpha": alpha,
                                "beta_tag": beta_tag,
                                "beta_genre": beta_genre,
                                "beta_year": beta_year,
                                "gamma_diversity": 0.0,
                                "candidate_pool": candidate_pool,
                            }
                        )

    for index, params in enumerate(base_configs, start=1):
        metrics = evaluate_config(
            val_candidates,
            val_base_scores,
            val_genre,
            val_tag,
            val_year,
            val_targets,
            params,
            attributes,
            popularity,
            k,
        )
        row = {"params": params, "metrics": metrics, "diagnostic": "base_grid_gamma_0"}
        results.append(row)
        best = row if best is None or better(metrics, best["metrics"], k) else best
        if index % 30 == 0 or index == len(base_configs):
            print(f"base grid {index}/{len(base_configs)} best_ndcg={best['metrics'][f'ndcg@{k}']:.6f}", flush=True)

    refine_sources = sorted(
        results,
        key=lambda row: (row["metrics"][f"ndcg@{k}"], row["metrics"][f"hr@{k}"]),
        reverse=True,
    )[: args.diversity_refine_top]
    diversity_configs = []
    seen = set()
    for row in refine_sources:
        for gamma_diversity in [0.05, 0.1, 0.15]:
            params = {**row["params"], "gamma_diversity": gamma_diversity}
            key = tuple(sorted(params.items()))
            if key not in seen:
                seen.add(key)
                diversity_configs.append(params)

    for index, params in enumerate(diversity_configs, start=1):
        metrics = evaluate_config(
            val_candidates,
            val_base_scores,
            val_genre,
            val_tag,
            val_year,
            val_targets,
            params,
            attributes,
            popularity,
            k,
        )
        row = {"params": params, "metrics": metrics, "diagnostic": "diversity_refinement"}
        results.append(row)
        best = row if best is None or better(metrics, best["metrics"], k) else best
        if index % 10 == 0 or index == len(diversity_configs):
            print(f"diversity grid {index}/{len(diversity_configs)} best_ndcg={best['metrics'][f'ndcg@{k}']:.6f}", flush=True)

    assert best is not None
    improved_validation = float(best["metrics"][f"ndcg@{k}"]) > current_best_ndcg
    test_metrics = None
    test_users_rendered = args.test_users
    if improved_validation and args.test_users != "0":
        test_seen = build_seen_items(__import__("pandas").concat([dataset.train, dataset.val], ignore_index=True))
        test_size = len(dataset.test) if args.test_users == "all" else int(args.test_users)
        test_rows = fixed_sample(dataset.test, test_size, seed)
        print(f"validation improved; evaluating best config on {len(test_rows)} test users", flush=True)
        test_metrics = evaluate_best_on_rows(
            test_rows,
            test_seen,
            user_embeddings,
            item_embeddings,
            attributes,
            popularity,
            best["params"],
            k,
            args.batch_size,
        )
        test_users_rendered = str(len(test_rows))

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": args.checkpoint_epoch,
        "experiment_dir": str(args.experiment_dir),
        "validation_metric": f"ndcg@{k}",
        "validation_users": int(len(validation_rows)),
        "candidate_pools": args.candidate_pools,
        "current_best_validation_ndcg": current_best_ndcg,
        "current_best_params": current_params,
        "grid_size": len(results),
        "base_grid_size": len(base_configs),
        "diversity_refinement_size": len(diversity_configs),
        "diversity_refine_top": args.diversity_refine_top,
        "seconds": time.perf_counter() - start,
        "pool_diagnostics": pool_diagnostics,
        "best": best,
        "validation_improved_over_current": improved_validation,
        "test_users": test_users_rendered,
        "test_metrics_from_best_config": test_metrics,
        "top_20": sorted(
            results,
            key=lambda row: (row["metrics"][f"ndcg@{k}"], row["metrics"][f"hr@{k}"]),
            reverse=True,
        )[:20],
        "notes": [
            "This audit does not retrain LightGCN and does not overwrite the verified main result.",
            "Candidate-pool expansion and reranker weights are selected by validation NDCG@10.",
            "Diversity weights are evaluated only on the top validation configurations to keep the pass tractable.",
            "A configuration is not promoted unless validation and all-user test promotion rules are satisfied.",
        ],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2))
    args.output_report.write_text(render_report(payload, k))
    if args.metrics_output is not None and test_metrics is not None:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(
            json.dumps(
                {
                    "model": args.model_name,
                    "checkpoint": args.checkpoint,
                    "checkpoint_epoch": args.checkpoint_epoch,
                    "experiment_dir": str(args.experiment_dir),
                    "num_users": int(test_users_rendered),
                    "params": best["params"],
                    "validation_metrics": best["metrics"],
                    "metrics": test_metrics,
                },
                indent=2,
            )
        )
    print(json.dumps({"best": best, "validation_improved": improved_validation, "test_metrics": test_metrics}, indent=2), flush=True)


def render_report(payload: dict, k: int) -> str:
    best = payload["best"]
    lines = [
        "# Reranker Candidate Pool Audit",
        "",
        f"- Created at: {payload['created_at']}",
        f"- Checkpoint: `{payload['checkpoint']}`",
        f"- Checkpoint epoch: {payload['checkpoint_epoch']}",
        f"- Validation users: {payload['validation_users']}",
        f"- Selection metric: {payload['validation_metric']}",
        f"- Current best validation NDCG@10: {payload['current_best_validation_ndcg']:.6f}",
        f"- Validation improved over current: {payload['validation_improved_over_current']}",
        f"- Grid size: {payload['grid_size']}",
        f"- Runtime seconds: {payload['seconds']:.1f}",
        "",
        "## Incumbent Weight Pool Sweep",
        "",
        "| Candidate pool | HR@10 | NDCG@10 | Coverage@10 | ILD@10 | Novelty@10 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["pool_diagnostics"]:
        params = row["params"]
        metrics = row["metrics"]
        lines.append(
            f"| {params['candidate_pool']} | {metrics[f'hr@{k}']:.4f} | {metrics[f'ndcg@{k}']:.6f} | "
            f"{metrics[f'coverage@{k}']:.6f} | {metrics[f'intra_list_diversity@{k}']:.4f} | "
            f"{metrics[f'novelty@{k}']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Best Validation Config",
            "",
            "| Parameter | Value |",
            "|---|---:|",
        ]
    )
    lines.extend(f"| {name} | {value} |" for name, value in best["params"].items())
    lines.extend(
        [
            "",
            "## Best Validation Metrics",
            "",
            metric_table(best["metrics"], k),
        ]
    )
    if payload["test_metrics_from_best_config"] is not None:
        lines.extend(["", "## Test Metrics From Best Config", "", metric_table(payload["test_metrics_from_best_config"], k)])
    lines.extend(
        [
            "",
            "## Top Validation Configs",
            "",
            "| Rank | NDCG@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Params |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for index, row in enumerate(payload["top_20"][:10], start=1):
        metrics = row["metrics"]
        lines.append(
            f"| {index} | {metrics[f'ndcg@{k}']:.6f} | {metrics[f'hr@{k}']:.4f} | "
            f"{metrics[f'coverage@{k}']:.6f} | {metrics[f'intra_list_diversity@{k}']:.4f} | "
            f"{metrics[f'novelty@{k}']:.4f} | `{row['params']}` |"
        )
    lines.extend(["", "## Notes", ""])
    lines.extend(f"- {note}" for note in payload["notes"])
    return "\n".join(lines) + "\n"


def metric_table(metrics: dict, k: int) -> str:
    names = [
        f"hr@{k}",
        f"ndcg@{k}",
        f"precision@{k}",
        f"recall@{k}",
        f"map@{k}",
        f"coverage@{k}",
        f"intra_list_diversity@{k}",
        f"novelty@{k}",
        "unique_recommended",
    ]
    lines = ["| Metric | Value |", "|---|---:|"]
    for name in names:
        value = metrics[name]
        lines.append(f"| {name} | {value if isinstance(value, int) else f'{value:.6f}'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
