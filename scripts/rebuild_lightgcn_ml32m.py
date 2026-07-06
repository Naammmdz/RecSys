from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hybrid_movie_rec.data import build_seen_items, load_dataset  # noqa: E402
from hybrid_movie_rec.kg_rerank import genre_sets_by_item  # noqa: E402
from hybrid_movie_rec.models import (  # noqa: E402
    LightGCN,
    bpr_loss,
    build_normalized_adjacency,
    positive_items_by_user,
)
from continue_lightgcn_ml32m import evaluate_embeddings  # noqa: E402


@dataclass(frozen=True)
class RebuildConfig:
    config_id: str
    embedding_dim: int
    num_layers: int
    learning_rate: float
    l2_reg: float
    sampled_pairs_per_epoch: int
    max_epochs: int = 200
    eval_every: int = 5
    patience: int = 10
    sampler: str = "uniform"
    seed: int = 42


CONFIGS = [
    RebuildConfig("config_a_lr0005_l2_1e4_dim64_layers2", 64, 2, 0.0005, 1e-4, 1_048_576),
    RebuildConfig("config_b_lr0005_l2_5e4_dim64_layers2", 64, 2, 0.0005, 5e-4, 1_048_576),
    RebuildConfig("config_c_lr001_l2_1e4_dim128_layers2", 128, 2, 0.001, 1e-4, 1_048_576),
    RebuildConfig("config_d_lr0005_l2_1e4_dim64_layers3", 64, 3, 0.0005, 1e-4, 1_048_576),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "model_rebuild")
    parser.add_argument("--configs", nargs="*", default=[cfg.config_id for cfg in CONFIGS])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-users", type=int, default=1000)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    outputs_dir = ROOT / "outputs" / "model_rebuild"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    project_config = json.loads(args.config.read_text())
    dataset = load_dataset(project_config)
    k = int(project_config["evaluation"]["k"])

    interactions = dataset.train[["user_id", "item_id"]].astype(int).drop_duplicates().reset_index(drop=True)
    adjacency = build_normalized_adjacency(interactions, len(dataset.user_ids), len(dataset.item_ids))
    positive_users = interactions["user_id"].to_numpy(dtype=np.int64)
    positive_items = interactions["item_id"].to_numpy(dtype=np.int64)
    positives_by_user = positive_items_by_user(interactions)
    popularity_by_item = dataset.train.groupby("item_id").size().astype(float).to_dict()
    genre_by_item = genre_sets_by_item(dataset.item_features)
    val_seen = build_seen_items(dataset.train)

    selected_configs = [cfg for cfg in CONFIGS if cfg.config_id in set(args.configs)]
    if not selected_configs:
        raise ValueError(f"No rebuild configs selected from: {args.configs}")

    summaries = []
    for cfg in selected_configs:
        out_dir = args.output / cfg.config_id
        summary_path = out_dir / "summary.json"
        if summary_path.exists() and not args.force:
            print(f"skip completed {cfg.config_id}", flush=True)
            summaries.append(json.loads(summary_path.read_text()))
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = train_config(
            cfg,
            out_dir,
            adjacency,
            positive_users,
            positive_items,
            positives_by_user,
            len(dataset.user_ids),
            len(dataset.item_ids),
            dataset.val,
            dataset.item_ids,
            val_seen,
            args.eval_users,
            k,
            popularity_by_item,
            genre_by_item,
        )
        summary_path.write_text(json.dumps(summary, indent=2))
        (outputs_dir / f"{cfg.config_id}.json").write_text(json.dumps(summary, indent=2))
        summaries.append(summary)
        write_overall_summary(summaries, outputs_dir)

    write_overall_summary(summaries, outputs_dir)


def train_config(
    cfg: RebuildConfig,
    out_dir: Path,
    adjacency: torch.Tensor,
    positive_users: np.ndarray,
    positive_items: np.ndarray,
    positives_by_user: dict[int, set[int]],
    num_users: int,
    num_items: int,
    val_rows: pd.DataFrame,
    item_ids: list[int],
    val_seen: dict[int, set[int]],
    eval_users: int,
    k: int,
    popularity_by_item: dict[int, float],
    genre_by_item: dict[int, set[str]],
) -> dict:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    model = LightGCN(num_users=num_users, num_items=num_items, embedding_dim=cfg.embedding_dim, num_layers=cfg.num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    best_ndcg = -1.0
    best_epoch = 0
    checks_without_improvement = 0
    history: list[dict] = []
    start_time = time.perf_counter()
    checkpoints_dir = out_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = checkpoints_dir / "best_model.pt"

    print(f"start {cfg.config_id}: {asdict(cfg)}", flush=True)
    for epoch in range(1, cfg.max_epochs + 1):
        epoch_start = time.perf_counter()
        loss_value = train_one_epoch(
            model,
            optimizer,
            adjacency,
            positive_users,
            positive_items,
            positives_by_user,
            num_items,
            cfg.sampled_pairs_per_epoch,
            cfg.l2_reg,
            cfg.sampler,
        )
        train_row = {
            "epoch": epoch,
            "split": "train",
            "bpr_loss": loss_value,
            "sampled_pairs": cfg.sampled_pairs_per_epoch,
            "sampler": cfg.sampler,
            "seconds": time.perf_counter() - epoch_start,
        }
        history.append(train_row)
        print(
            f"{cfg.config_id} epoch {epoch}/{cfg.max_epochs}: loss={loss_value:.4f} seconds={train_row['seconds']:.2f}",
            flush=True,
        )

        if epoch % cfg.eval_every != 0:
            continue

        with torch.no_grad():
            user_embeddings, item_embeddings = model(adjacency)
        metrics = evaluate_embeddings(
            user_embeddings.detach().cpu().numpy().astype(np.float32),
            item_embeddings.detach().cpu().numpy().astype(np.float32),
            val_rows,
            item_ids,
            val_seen,
            eval_users,
            k,
            popularity_by_item,
            genre_by_item,
        )
        current_ndcg = float(metrics[f"ndcg@{k}"])
        history.append({"epoch": epoch, "split": "val", "sampled_pairs": cfg.sampled_pairs_per_epoch, "metrics": metrics})
        if current_ndcg > best_ndcg:
            best_ndcg = current_ndcg
            best_epoch = epoch
            checks_without_improvement = 0
            torch.save(model.state_dict(), best_checkpoint)
            np.save(out_dir / "best_user_embeddings.npy", user_embeddings.detach().cpu().numpy().astype(np.float32))
            np.save(out_dir / "best_movie_embeddings.npy", item_embeddings.detach().cpu().numpy().astype(np.float32))
            print(f"{cfg.config_id} epoch {epoch}: val_ndcg@{k}={current_ndcg:.6f} best=saved", flush=True)
        else:
            checks_without_improvement += 1
            print(
                f"{cfg.config_id} epoch {epoch}: val_ndcg@{k}={current_ndcg:.6f} no_improvement={checks_without_improvement}/{cfg.patience}",
                flush=True,
            )
            if checks_without_improvement >= cfg.patience:
                print(f"{cfg.config_id}: early stopping at epoch {epoch}; best_epoch={best_epoch}", flush=True)
                break

    if not best_checkpoint.exists():
        raise RuntimeError(f"No best checkpoint was saved for {cfg.config_id}")

    best_metrics = next(
        row["metrics"]
        for row in history
        if row["split"] == "val" and int(row["epoch"]) == best_epoch and abs(row["metrics"][f"ndcg@{k}"] - best_ndcg) < 1e-12
    )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "output_dir": str(out_dir),
        "best_checkpoint": str(best_checkpoint),
        "best_epoch": best_epoch,
        "best_validation_metric": f"ndcg@{k}",
        "best_validation_ndcg": best_ndcg,
        "best_validation_metrics": best_metrics,
        "early_stopped": best_epoch < cfg.max_epochs,
        "elapsed_seconds": time.perf_counter() - start_time,
        "history": history,
    }


def train_one_epoch(
    model: LightGCN,
    optimizer: torch.optim.Optimizer,
    adjacency: torch.Tensor,
    positive_users: np.ndarray,
    positive_items: np.ndarray,
    positives_by_user: dict[int, set[int]],
    num_items: int,
    sampled_pairs: int,
    reg: float,
    sampler: str,
) -> float:
    sample_size = min(sampled_pairs, len(positive_users))
    sampled = np.random.randint(0, len(positive_users), size=sample_size)
    users_np = positive_users[sampled]
    users = torch.tensor(users_np, dtype=torch.long)
    positives = torch.tensor(positive_items[sampled], dtype=torch.long)
    negatives = torch.tensor(sample_negatives(users_np, positives_by_user, num_items, sampler), dtype=torch.long)
    user_embeddings, item_embeddings = model(adjacency)
    loss = bpr_loss(user_embeddings[users], item_embeddings[positives], item_embeddings[negatives], lambda_reg=reg)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def sample_negatives(user_indices: np.ndarray, positives: dict[int, set[int]], num_items: int, sampler: str) -> np.ndarray:
    if sampler != "uniform":
        raise ValueError(f"Unsupported sampler in rebuild training: {sampler}")
    negatives = np.random.randint(0, num_items, size=len(user_indices), dtype=np.int64)
    for index, user_index in enumerate(user_indices):
        user_positives = positives.get(int(user_index), set())
        while int(negatives[index]) in user_positives:
            negatives[index] = np.random.randint(0, num_items)
    return negatives


def write_overall_summary(summaries: list[dict], outputs_dir: Path) -> None:
    if not summaries:
        return
    best = max(summaries, key=lambda row: (row["best_validation_ndcg"], row["best_validation_metrics"].get("hr@10", 0.0)))
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_checkpoint_epoch": 70,
        "baseline_validation_ndcg@10": json.loads((ROOT / "outputs" / "early_stopping_summary.json").read_text())["best_validation_ndcg"],
        "selection_metric": "validation ndcg@10",
        "num_configs_completed": len(summaries),
        "best_config_id": best["config"]["config_id"],
        "best_validation_ndcg@10": best["best_validation_ndcg"],
        "best_summary_path": str(ROOT / "outputs" / "model_rebuild" / f"{best['config']['config_id']}.json"),
        "summaries": [
            {
                "config_id": row["config"]["config_id"],
                "best_epoch": row["best_epoch"],
                "best_validation_ndcg@10": row["best_validation_ndcg"],
                "best_validation_hr@10": row["best_validation_metrics"].get("hr@10"),
                "best_checkpoint": row["best_checkpoint"],
                "elapsed_seconds": row["elapsed_seconds"],
            }
            for row in summaries
        ],
    }
    (outputs_dir / "lightgcn_rebuild_summary.json").write_text(json.dumps(payload, indent=2))
    (ROOT / "report" / "model_rebuild_summary.md").write_text(render_summary_report(payload))


def render_summary_report(payload: dict) -> str:
    lines = [
        "# LightGCN Model Rebuild Summary",
        "",
        f"- Created at: {payload['created_at']}",
        f"- Baseline checkpoint epoch: {payload['baseline_checkpoint_epoch']}",
        f"- Baseline validation NDCG@10: {payload['baseline_validation_ndcg@10']:.6f}",
        f"- Selection metric: {payload['selection_metric']}",
        f"- Completed configs: {payload['num_configs_completed']}",
        f"- Best rebuild config: `{payload['best_config_id']}`",
        f"- Best rebuild validation NDCG@10: {payload['best_validation_ndcg@10']:.6f}",
        "",
        "| Config | Best epoch | Validation HR@10 | Validation NDCG@10 | Checkpoint |",
        "|---|---:|---:|---:|---|",
    ]
    for row in payload["summaries"]:
        lines.append(
            f"| `{row['config_id']}` | {row['best_epoch']} | {row['best_validation_hr@10']:.4f} | "
            f"{row['best_validation_ndcg@10']:.6f} | `{row['best_checkpoint']}` |"
        )
    lines.extend(
        [
            "",
            "## Promotion Status",
            "",
            "A rebuild checkpoint is eligible for all-user test evaluation only if validation NDCG@10 improves over the epoch-70 baseline. It is not promoted by training loss.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
