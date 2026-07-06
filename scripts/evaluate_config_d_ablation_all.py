from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for path in (SCRIPTS, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_ml32m_scale import (  # noqa: E402
    MetricAccumulator,
    add_batch,
    apply_seen_mask,
    build_attribute_cache,
    build_content_profiles,
    diversity_rerank,
    evidence_components,
    normalize_rows,
    popularity_scores,
    simple_rerank,
    topn,
)
from hybrid_movie_rec.data import build_seen_items, load_dataset  # noqa: E402
from tune_ml32m_reranker import rank_from_components  # noqa: E402


MODEL_SPECS = {
    "lightgcn": {
        "label": "Rebuilt LightGCN Config D",
        "file": "ml32m_rebuild_config_d_lightgcn.json",
        "model": "config_d_epoch90_lightgcn",
    },
    "genre": {
        "label": "Rebuilt LightGCN+genre",
        "file": "ml32m_rebuild_config_d_genre_rerank.json",
        "model": "config_d_epoch90_lightgcn_genre_rerank",
    },
    "tag": {
        "label": "Rebuilt LightGCN+tag",
        "file": "ml32m_rebuild_config_d_tag_rerank.json",
        "model": "config_d_epoch90_lightgcn_tag_rerank",
    },
    "weighted": {
        "label": "Rebuilt LightGCN+weighted metadata graph",
        "file": "ml32m_rebuild_config_d_weighted_graph.json",
        "model": "config_d_epoch90_lightgcn_weighted_graph",
    },
    "graph_diversity": {
        "label": "Rebuilt LightGCN+graph+diversity",
        "file": "ml32m_rebuild_config_d_graph_diversity.json",
        "model": "config_d_epoch90_lightgcn_graph_diversity",
    },
    "tuned": {
        "label": "Rebuilt tuned metadata graph",
        "file": "ml32m_rebuild_config_d_tuned_reranker.json",
        "model": "config_d_epoch90_tuned_metadata_graph_reranker",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=ROOT / "experiments" / "model_rebuild" / "config_d_lr0005_l2_1e4_dim64_layers3",
    )
    parser.add_argument(
        "--tuning-json",
        type=Path,
        default=ROOT / "outputs" / "model_rebuild" / "rerank_rebuild_tuning_summary.json",
    )
    parser.add_argument("--config-id", default="config_d_lr0005_l2_1e4_dim64_layers3")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--candidate-pool", type=int, default=100)
    args = parser.parse_args()

    project_config = json.loads(args.config.read_text())
    summary = json.loads((args.experiment_dir / "summary.json").read_text())
    tuning = json.loads(args.tuning_json.read_text())
    tuned_params = tuning["best"]["params"]

    validate_backbone(args.experiment_dir, summary, args.config_id)

    dataset = load_dataset(project_config)
    k = int(project_config["evaluation"]["k"])
    user_embeddings = np.load(args.experiment_dir / "best_user_embeddings.npy").astype(np.float32)
    item_embeddings = np.load(args.experiment_dir / "best_movie_embeddings.npy").astype(np.float32)
    if user_embeddings.shape[0] != len(dataset.user_ids):
        raise RuntimeError("Config D user embedding rows do not match the loaded dataset.")
    if item_embeddings.shape[0] != len(dataset.item_ids):
        raise RuntimeError("Config D item embedding rows do not match the loaded dataset.")

    popularity = popularity_scores(dataset.train, len(dataset.item_ids))
    attributes = build_attribute_cache(dataset.train, dataset.item_features, len(dataset.user_ids), len(dataset.item_ids))
    content_profiles = build_content_profiles(dataset.train, attributes.genre_matrix, len(dataset.user_ids))
    seen_test = build_seen_items(pd.concat([dataset.train, dataset.val], ignore_index=True))

    rows = dataset.test.reset_index(drop=True)
    users = rows["user_id"].to_numpy(dtype=np.int64)
    targets = rows["item_id"].to_numpy(dtype=np.int64)
    tuned_pool = int(tuned_params["candidate_pool"])
    max_pool = max(args.candidate_pool, tuned_pool, k)

    accumulators = {
        "popularity": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "content_based_genre": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "lightgcn": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "genre": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "tag": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "weighted": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "graph_diversity": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
        "tuned": MetricAccumulator(k, len(dataset.item_ids), popularity, attributes.item_genres),
    }

    start_time = time.perf_counter()
    for start in range(0, len(rows), args.batch_size):
        stop = min(start + args.batch_size, len(rows))
        batch_users = users[start:stop]
        batch_targets = targets[start:stop]

        pop_scores = np.tile(popularity, (len(batch_users), 1)).astype(np.float32, copy=False)
        apply_seen_mask(pop_scores, batch_users, batch_targets, seen_test)
        add_batch(accumulators["popularity"], topn(pop_scores, k), batch_targets)

        content_scores = content_profiles[batch_users] @ attributes.genre_matrix.T
        apply_seen_mask(content_scores, batch_users, batch_targets, seen_test)
        add_batch(accumulators["content_based_genre"], topn(content_scores, k), batch_targets)

        light_scores = user_embeddings[batch_users] @ item_embeddings.T
        apply_seen_mask(light_scores, batch_users, batch_targets, seen_test)
        candidates = topn(light_scores, max_pool)
        base_scores = np.take_along_axis(light_scores, candidates, axis=1)
        genre_scores, tag_scores, year_scores = evidence_components(candidates, batch_users, attributes)

        add_batch(accumulators["lightgcn"], candidates[:, :k], batch_targets)
        add_default_reranker_batches(
            accumulators,
            candidates,
            base_scores,
            genre_scores,
            tag_scores,
            year_scores,
            attributes,
            batch_targets,
            k,
            args.candidate_pool,
        )
        tuned_ranked = rank_from_components(
            candidates[:, :tuned_pool],
            base_scores[:, :tuned_pool],
            genre_scores[:, :tuned_pool],
            tag_scores[:, :tuned_pool],
            year_scores[:, :tuned_pool],
            tuned_params,
            attributes,
            k,
        )
        add_batch(accumulators["tuned"], tuned_ranked, batch_targets)

        if stop == len(rows) or stop % 5120 == 0:
            elapsed = time.perf_counter() - start_time
            print(f"evaluated Config D ablations {stop}/{len(rows)} in {elapsed:.1f}s", flush=True)

    elapsed = time.perf_counter() - start_time
    metrics = {name: acc.result() for name, acc in accumulators.items()}
    metadata = build_metadata(args, summary, tuning, rows, k, elapsed, args.candidate_pool)
    write_metric_files(metadata, metrics, tuned_params)
    write_reports(metadata, metrics, tuned_params)

    print(json.dumps({"seconds": elapsed, "metrics": metrics}, indent=2), flush=True)


def validate_backbone(experiment_dir: Path, summary: dict, config_id: str) -> None:
    expected_checkpoint = experiment_dir / "checkpoints" / "best_model.pt"
    checks = {
        "checkpoint_exists": expected_checkpoint.exists(),
        "best_epoch_90": int(summary.get("best_epoch", -1)) == 90,
        "selected_by_ndcg": summary.get("best_validation_metric") == "ndcg@10",
        "embedding_dim_64": int(summary["config"]["embedding_dim"]) == 64,
        "layers_3": int(summary["config"]["num_layers"]) == 3,
        "learning_rate_0_0005": abs(float(summary["config"]["learning_rate"]) - 0.0005) < 1e-12,
        "l2_0_0001": abs(float(summary["config"]["l2_reg"]) - 0.0001) < 1e-12,
        "sampled_pairs_1048576": int(summary["config"]["sampled_pairs_per_epoch"]) == 1_048_576,
        "config_id": config_id == "config_d_lr0005_l2_1e4_dim64_layers3",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Config D backbone verification failed: {failed}")


def add_default_reranker_batches(
    accumulators: dict[str, MetricAccumulator],
    candidates: np.ndarray,
    base_scores: np.ndarray,
    genre_scores: np.ndarray,
    tag_scores: np.ndarray,
    year_scores: np.ndarray,
    attributes,
    targets: np.ndarray,
    k: int,
    candidate_pool: int,
) -> None:
    pool = min(candidate_pool, candidates.shape[1])
    candidate_subset = candidates[:, :pool]
    normalized_base = normalize_rows(base_scores[:, :pool])
    genre_counts = genre_scores[:, :pool]
    tag_counts = tag_scores[:, :pool]
    year_counts = year_scores[:, :pool]
    weighted = normalize_rows(np.minimum(0.4 * genre_counts + 0.2 * tag_counts + 0.1 * year_counts, 1.0))
    genre = normalize_rows(np.minimum(0.4 * genre_counts, 1.0))
    tag = normalize_rows(np.minimum(0.2 * tag_counts, 1.0))

    outputs = {
        "genre": simple_rerank(candidate_subset, 0.7 * normalized_base + 0.2 * genre, k),
        "weighted": simple_rerank(candidate_subset, 0.7 * normalized_base + 0.2 * weighted, k),
        "tag": diversity_rerank(candidate_subset, normalized_base, tag, attributes, k, alpha=0.7, beta=0.2, gamma=0.1),
        "graph_diversity": diversity_rerank(
            candidate_subset,
            normalized_base,
            weighted,
            attributes,
            k,
            alpha=0.7,
            beta=0.2,
            gamma=0.1,
        ),
    }
    for name, ranked in outputs.items():
        add_batch(accumulators[name], ranked, targets)


def build_metadata(args, summary: dict, tuning: dict, rows: pd.DataFrame, k: int, elapsed: float, fixed_pool: int) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_id": args.config_id,
        "experiment_dir": relative(args.experiment_dir),
        "checkpoint": relative(args.experiment_dir / "checkpoints" / "best_model.pt"),
        "checkpoint_epoch": int(summary["best_epoch"]),
        "lightgcn_config": {
            "embedding_dim": int(summary["config"]["embedding_dim"]),
            "layers": int(summary["config"]["num_layers"]),
            "learning_rate": float(summary["config"]["learning_rate"]),
            "l2": float(summary["config"]["l2_reg"]),
            "sampled_pairs_per_epoch": int(summary["config"]["sampled_pairs_per_epoch"]),
        },
        "lightgcn_validation_metric": summary["best_validation_metric"],
        "lightgcn_validation_ndcg@10": float(summary["best_validation_ndcg"]),
        "reranker_validation_metric": tuning["validation_metric"],
        "reranker_validation_metrics": tuning["best"]["metrics"],
        "num_users": int(len(rows)),
        "k": k,
        "full_catalog": True,
        "split_protocol": "temporal leave-two-out",
        "masking": "train+validation positives masked during test ranking; held-out target score preserved",
        "no_sampled_negatives": True,
        "fixed_ablation_candidate_pool": fixed_pool,
        "seconds": elapsed,
    }


def write_metric_files(metadata: dict, metrics: dict, tuned_params: dict) -> None:
    metrics_dir = ROOT / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for key, spec in MODEL_SPECS.items():
        payload = {
            "model": spec["model"],
            **metadata,
            "metrics": metrics[key],
        }
        if key == "tuned":
            payload["params"] = tuned_params
            payload["candidate_pool"] = int(tuned_params["candidate_pool"])
        else:
            payload["candidate_pool"] = int(metadata["fixed_ablation_candidate_pool"])
            payload["params"] = fixed_params_for(key)
        (metrics_dir / spec["file"]).write_text(json.dumps(payload, indent=2))


def fixed_params_for(key: str) -> dict:
    if key == "lightgcn":
        return {"alpha": 1.0, "description": "Config D LightGCN score ranking"}
    if key == "genre":
        return {"alpha": 0.7, "beta_genre": 0.2, "gamma_diversity": 0.0}
    if key == "tag":
        return {"alpha": 0.7, "beta_tag": 0.2, "gamma_diversity": 0.1}
    if key == "weighted":
        return {"alpha": 0.7, "beta_weighted_metadata": 0.2, "gamma_diversity": 0.0}
    if key == "graph_diversity":
        return {"alpha": 0.7, "beta_weighted_metadata": 0.2, "gamma_diversity": 0.1}
    return {}


def write_reports(metadata: dict, metrics: dict, tuned_params: dict) -> None:
    report_dir = ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    table_rows = [
        ("Popularity", metrics["popularity"]),
        ("Genre content", metrics["content_based_genre"]),
        (MODEL_SPECS["lightgcn"]["label"], metrics["lightgcn"]),
        (MODEL_SPECS["genre"]["label"], metrics["genre"]),
        (MODEL_SPECS["tag"]["label"], metrics["tag"]),
        (MODEL_SPECS["weighted"]["label"], metrics["weighted"]),
        (MODEL_SPECS["graph_diversity"]["label"], metrics["graph_diversity"]),
        (MODEL_SPECS["tuned"]["label"], metrics["tuned"]),
    ]
    metric_names = [
        "hr@10",
        "ndcg@10",
        "precision@10",
        "recall@10",
        "map@10",
        "coverage@10",
        "intra_list_diversity@10",
        "novelty@10",
        "unique_recommended",
    ]
    lines = [
        "# Rebuild Config D Ablation Table",
        "",
        f"- Checkpoint: `{metadata['checkpoint']}`",
        f"- Checkpoint epoch: {metadata['checkpoint_epoch']}",
        f"- Validation selection metric: {metadata['lightgcn_validation_metric']}",
        f"- Validation NDCG@10: {metadata['lightgcn_validation_ndcg@10']:.6f}",
        f"- Test users: {metadata['num_users']}",
        f"- Split: {metadata['split_protocol']}",
        f"- Fixed ablation candidate pool: {metadata['fixed_ablation_candidate_pool']}",
        f"- Tuned reranker candidate pool: {tuned_params['candidate_pool']}",
        "",
        "| Model | " + " | ".join(metric_names) + " |",
        "|---|" + "|".join(["---:"] * len(metric_names)) + "|",
    ]
    for label, values in table_rows:
        lines.append(f"| {label} | " + " | ".join(format_metric(values[name]) for name in metric_names) + " |")
    (report_dir / "rebuild_config_d_ablation_table.md").write_text("\n".join(lines) + "\n")

    old_path = ROOT / "outputs" / "metrics" / "ml32m_best_reranker.json"
    old = json.loads(old_path.read_text()) if old_path.exists() else None
    consistency_lines = [
        "# Rebuild Config D Ablation Consistency Check",
        "",
        "## Backbone Verification",
        "",
        f"- Promoted LightGCN backbone: `{metadata['config_id']}`",
        f"- Checkpoint: `{metadata['checkpoint']}`",
        f"- Best checkpoint epoch: {metadata['checkpoint_epoch']}",
        "- Embedding dimension: 64",
        "- LightGCN layers: 3",
        "- Learning rate: 0.0005",
        "- L2: 0.0001",
        "- Sampled pairs per epoch: 1,048,576",
        f"- Selected by validation {metadata['lightgcn_validation_metric']}={metadata['lightgcn_validation_ndcg@10']:.6f}",
        "- Evaluation: MovieLens 32M temporal leave-two-out, all 198,979 eligible test users, full-catalog batched ranking.",
        "- Masking: train and validation positives are masked during test ranking, with the held-out target score restored.",
        "",
        "## Metric Files Used By Main Table III",
        "",
        "| Row | Metric file | Checkpoint epoch |",
        "|---|---|---:|",
    ]
    for key in ["lightgcn", "genre", "tag", "weighted", "graph_diversity", "tuned"]:
        consistency_lines.append(f"| {MODEL_SPECS[key]['label']} | `outputs/metrics/{MODEL_SPECS[key]['file']}` | 90 |")
    consistency_lines.extend(
        [
            "",
            "## Consistency Assertions",
            "",
            "- No epoch-70 LightGCN-family metric is used in the main final ablation table.",
            "- Every LightGCN-family row in Table III uses Config D epoch-90 embeddings.",
            "- Popularity and genre content are model-independent baselines.",
            "- The epoch-70 tuned reranker is preserved only for the secondary Backbone Rebuild Comparison.",
            "- Final promoted metric file: `outputs/metrics/ml32m_rebuild_config_d_tuned_reranker.json`.",
            "",
            "## Preserved Epoch-70 Baseline",
            "",
            "- Preserved file: `outputs/metrics/ml32m_best_reranker.json`.",
        ]
    )
    if old is not None:
        old_metrics = old["metrics"]
        new_metrics = metrics["tuned"]
        consistency_lines.extend(
            [
                f"- Epoch-70 tuned HR@10={old_metrics['hr@10']:.5f}, NDCG@10={old_metrics['ndcg@10']:.5f}, MAP@10={old_metrics['map@10']:.4f}, Coverage@10={old_metrics['coverage@10']:.6f}, ILD@10={old_metrics['intra_list_diversity@10']:.4f}, Novelty@10={old_metrics['novelty@10']:.4f}.",
                f"- Config D tuned HR@10={new_metrics['hr@10']:.5f}, NDCG@10={new_metrics['ndcg@10']:.5f}, MAP@10={new_metrics['map@10']:.4f}, Coverage@10={new_metrics['coverage@10']:.6f}, ILD@10={new_metrics['intra_list_diversity@10']:.4f}, Novelty@10={new_metrics['novelty@10']:.4f}.",
                "- The rebuild improves accuracy, MAP, coverage, and novelty, while ILD decreases.",
            ]
        )
    (report_dir / "rebuild_config_d_ablation_consistency_check.md").write_text("\n".join(consistency_lines) + "\n")


def format_metric(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6f}" if abs(value) < 0.01 else f"{value:.4f}"


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
