from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools" / "py312"
SRC = ROOT / "src"
if TOOLS.exists() and str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch

from hybrid_movie_rec.data import build_seen_items, load_dataset
from hybrid_movie_rec.kg_rerank import GraphRerankConfig, MetadataGraphReranker, genre_sets_by_item
from hybrid_movie_rec.metrics import evaluate_rankings
from hybrid_movie_rec.models import (
    LightGCN,
    build_normalized_adjacency,
    bpr_loss,
    positive_items_by_user,
    sample_negatives_fast,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "experiments" / "latest_ml32m" / "model_artifacts" / "model.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "lightgcn_ml32m_earlystop")
    parser.add_argument("--start-epoch", type=int, default=50)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--sampled-pairs", type=int, default=524288)
    parser.add_argument("--try-sampled-pairs", type=int, nargs="*", default=[524288, 1048576])
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    lightgcn_config = config["lightgcn"]
    eval_config = config["evaluation"]
    k = int(eval_config["k"])
    max_users = int(eval_config.get("max_users", 1000))
    seed = int(lightgcn_config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = args.output / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    epoch50_path = checkpoints_dir / "epoch_050.pt"
    shutil.copy2(args.checkpoint, epoch50_path)

    dataset = load_dataset(config)
    interactions = dataset.train[["user_id", "item_id"]].astype(int).drop_duplicates().reset_index(drop=True)
    adjacency = build_normalized_adjacency(interactions, len(dataset.user_ids), len(dataset.item_ids))
    model = LightGCN(
        num_users=len(dataset.user_ids),
        num_items=len(dataset.item_ids),
        embedding_dim=int(lightgcn_config["embedding_dim"]),
        num_layers=int(lightgcn_config["num_layers"]),
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lightgcn_config["learning_rate"]))

    positive_users = interactions["user_id"].to_numpy(dtype=np.int64)
    positive_items = interactions["item_id"].to_numpy(dtype=np.int64)
    positives_by_user = positive_items_by_user(interactions)
    popularity_by_item = dataset.train.groupby("item_id").size().astype(float).to_dict()
    genre_by_item = genre_sets_by_item(dataset.item_features)
    val_seen = build_seen_items(dataset.train)
    test_seen = build_seen_items(dataset.train)
    for user_id, items in build_seen_items(dataset.val).items():
        test_seen.setdefault(user_id, set()).update(items)

    sampled_pairs, benchmark = choose_sampled_pairs(
        args.try_sampled_pairs,
        args.sampled_pairs,
        model,
        adjacency,
        positive_users,
        positive_items,
        positives_by_user,
        len(dataset.item_ids),
        float(lightgcn_config["reg"]),
    )
    (args.output / "sampled_pair_benchmark.json").write_text(json.dumps(benchmark, indent=2))

    history = []
    best_ndcg = -1.0
    best_epoch = args.start_epoch
    checks_without_improvement = 0

    with torch.no_grad():
        user_embeddings, item_embeddings = model(adjacency)
    val_metrics = evaluate_embeddings(
        user_embeddings.detach().cpu().numpy().astype(np.float32),
        item_embeddings.detach().cpu().numpy().astype(np.float32),
        dataset.val,
        dataset.item_ids,
        val_seen,
        max_users,
        k,
        popularity_by_item,
        genre_by_item,
    )
    history.append({"epoch": args.start_epoch, "split": "val", "sampled_pairs": 0, "metrics": val_metrics})
    best_ndcg = float(val_metrics[f"ndcg@{k}"])
    torch.save(model.state_dict(), checkpoints_dir / "best_model.pt")
    best_epoch = args.start_epoch
    print(f"epoch {args.start_epoch}: val_ndcg@{k}={best_ndcg:.6f} checkpoint=saved", flush=True)

    for epoch in range(args.start_epoch + 1, args.max_epochs + 1):
        start = time.perf_counter()
        loss_value = train_one_epoch(
            model,
            optimizer,
            adjacency,
            positive_users,
            positive_items,
            positives_by_user,
            len(dataset.item_ids),
            sampled_pairs,
            float(lightgcn_config["reg"]),
        )
        elapsed = time.perf_counter() - start
        row = {
            "epoch": epoch,
            "split": "train",
            "sampled_pairs": sampled_pairs,
            "bpr_loss": loss_value,
            "seconds": elapsed,
        }
        history.append(row)
        print(f"epoch {epoch}/{args.max_epochs}: sampled_pairs={sampled_pairs} loss={loss_value:.4f} seconds={elapsed:.2f}", flush=True)
        torch.save(model.state_dict(), checkpoints_dir / f"epoch_{epoch:03d}.pt")

        if epoch % args.eval_every != 0:
            continue
        with torch.no_grad():
            user_embeddings, item_embeddings = model(adjacency)
        val_metrics = evaluate_embeddings(
            user_embeddings.detach().cpu().numpy().astype(np.float32),
            item_embeddings.detach().cpu().numpy().astype(np.float32),
            dataset.val,
            dataset.item_ids,
            val_seen,
            max_users,
            k,
            popularity_by_item,
            genre_by_item,
        )
        current_ndcg = float(val_metrics[f"ndcg@{k}"])
        history.append({"epoch": epoch, "split": "val", "sampled_pairs": sampled_pairs, "metrics": val_metrics})
        if current_ndcg > best_ndcg:
            best_ndcg = current_ndcg
            best_epoch = epoch
            checks_without_improvement = 0
            torch.save(model.state_dict(), checkpoints_dir / "best_model.pt")
            print(f"epoch {epoch}: val_ndcg@{k}={current_ndcg:.6f} best=saved", flush=True)
        else:
            checks_without_improvement += 1
            print(
                f"epoch {epoch}: val_ndcg@{k}={current_ndcg:.6f} no_improvement={checks_without_improvement}/{args.patience}",
                flush=True,
            )
            if checks_without_improvement >= args.patience:
                print(f"early stopping at epoch {epoch}; best_epoch={best_epoch}", flush=True)
                break

    model.load_state_dict(torch.load(checkpoints_dir / "best_model.pt", map_location="cpu"))
    with torch.no_grad():
        user_embeddings, item_embeddings = model(adjacency)
    user_np = user_embeddings.detach().cpu().numpy().astype(np.float32)
    item_np = item_embeddings.detach().cpu().numpy().astype(np.float32)
    np.save(args.output / "best_user_embeddings.npy", user_np)
    np.save(args.output / "best_movie_embeddings.npy", item_np)
    test_metrics = evaluate_embeddings(
        user_np,
        item_np,
        dataset.test,
        dataset.item_ids,
        test_seen,
        max_users,
        k,
        popularity_by_item,
        genre_by_item,
    )
    history.append({"epoch": best_epoch, "split": "test", "sampled_pairs": sampled_pairs, "metrics": test_metrics})

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "monitor": f"validation ndcg@{k}",
        "max_epochs": args.max_epochs,
        "start_epoch": args.start_epoch,
        "best_epoch": best_epoch,
        "eval_every": args.eval_every,
        "early_stopping_patience": args.patience,
        "sampled_pairs_per_epoch": sampled_pairs,
        "epoch50_checkpoint": str(epoch50_path),
        "best_checkpoint": str(checkpoints_dir / "best_model.pt"),
        "validation_metrics_at_epoch50": history[0]["metrics"],
        "best_validation_ndcg": best_ndcg,
        "test_metrics_from_best_checkpoint": test_metrics,
        "sampled_pair_benchmark": benchmark,
        "history": history,
    }
    (args.output / "early_stopping_summary.json").write_text(json.dumps(payload, indent=2))
    (ROOT / "outputs" / "early_stopping_summary.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ["best_epoch", "sampled_pairs_per_epoch", "best_validation_ndcg", "test_metrics_from_best_checkpoint"]}, indent=2), flush=True)


def choose_sampled_pairs(
    candidates: list[int],
    fallback: int,
    model: LightGCN,
    adjacency: torch.Tensor,
    positive_users: np.ndarray,
    positive_items: np.ndarray,
    positives_by_user: dict[int, set[int]],
    num_items: int,
    reg: float,
) -> tuple[int, list[dict]]:
    benchmark = []
    selected = fallback
    for candidate in candidates:
        try:
            start = time.perf_counter()
            loss = sampled_loss(model, adjacency, positive_users, positive_items, positives_by_user, num_items, candidate, reg)
            elapsed = time.perf_counter() - start
            benchmark.append({"sampled_pairs": candidate, "seconds": elapsed, "loss": float(loss.detach()), "status": "ok"})
            selected = candidate
        except RuntimeError as exc:
            benchmark.append({"sampled_pairs": candidate, "status": "failed", "error": repr(exc)})
            break
        if elapsed > 90:
            break
    return selected, benchmark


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
) -> float:
    loss = sampled_loss(model, adjacency, positive_users, positive_items, positives_by_user, num_items, sampled_pairs, reg)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def sampled_loss(
    model: LightGCN,
    adjacency: torch.Tensor,
    positive_users: np.ndarray,
    positive_items: np.ndarray,
    positives_by_user: dict[int, set[int]],
    num_items: int,
    sampled_pairs: int,
    reg: float,
) -> torch.Tensor:
    sample_size = min(sampled_pairs, len(positive_users))
    sampled = np.random.randint(0, len(positive_users), size=sample_size)
    users_np = positive_users[sampled]
    users = torch.tensor(users_np, dtype=torch.long)
    positives = torch.tensor(positive_items[sampled], dtype=torch.long)
    negatives = torch.tensor(sample_negatives(users_np, positives_by_user, num_items), dtype=torch.long)
    user_embeddings, item_embeddings = model(adjacency)
    return bpr_loss(user_embeddings[users], item_embeddings[positives], item_embeddings[negatives], lambda_reg=reg)


def sample_negatives(user_indices: np.ndarray, positives: dict[int, set[int]], num_items: int) -> np.ndarray:
    negatives = np.random.randint(0, num_items, size=len(user_indices), dtype=np.int64)
    for index, user_index in enumerate(user_indices):
        user_positives = positives.get(int(user_index), set())
        while int(negatives[index]) in user_positives:
            negatives[index] = np.random.randint(0, num_items)
    return negatives


def evaluate_embeddings(
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    eval_rows,
    item_ids: list[int],
    seen_items: dict[int, set[int]],
    max_users: int,
    k: int,
    popularity_by_item: dict[int, float],
    genre_by_item: dict[int, set[str]],
) -> dict[str, float]:
    rows = eval_rows
    if max_users > 0 and len(rows) > max_users:
        rows = rows.sample(n=max_users, random_state=42)
    ranking_rows = []
    catalog = np.array(item_ids, dtype=np.int64)
    for row in rows.itertuples(index=False):
        user_id = int(row.user_id)
        target_item = int(row.item_id)
        scores = item_embeddings @ user_embeddings[user_id]
        blocked = list(seen_items.get(user_id, set()))
        if blocked:
            scores[np.array(blocked, dtype=np.int64)] = -np.inf
        scores[target_item] = item_embeddings[target_item] @ user_embeddings[user_id]
        top_positions = np.argpartition(-scores, kth=min(k - 1, len(scores) - 1))[:k]
        top_positions = top_positions[np.argsort(-scores[top_positions])]
        ranking_rows.append((catalog[top_positions].astype(int).tolist(), target_item))
    return evaluate_rankings(
        ranking_rows,
        k,
        catalog_size=len(item_ids),
        popularity_by_item=popularity_by_item,
        genre_by_item=genre_by_item,
    )


if __name__ == "__main__":
    main()
