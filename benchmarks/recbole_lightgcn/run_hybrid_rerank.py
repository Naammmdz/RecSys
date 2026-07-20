"""Post-hoc LightGCN + metadata-graph hybrid rerank.

Loads a trained RecBole LightGCN checkpoint, takes a top-N candidate pool per
user, then reorders with genre/year evidence (same idea as
`hybrid_movie_rec.kg_rerank.MetadataGraphReranker`) and reports RecBole-style
Recall/NDCG@10/20 on the test split.

Usage:
  python run_hybrid_rerank.py --dataset ml-100k-positive --seed 42
  python run_hybrid_rerank.py --dataset ml-1m --seed 42 --tune
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.utils import get_model, get_trainer, init_seed

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prepare_datasets import (  # noqa: E402
    prepare_amazon_beauty,
    prepare_amazon_digital_music,
    prepare_ml1m,
)
from run_model_zoo_benchmark import (  # noqa: E402
    COMMON_CONFIG,
    OUTPUT_DIR,
    build_config_dict,
    ensure_dataset,
)

RESULTS_JSON = OUTPUT_DIR / "hybrid_rerank_results.json"
ABLATION_JSON = OUTPUT_DIR / "lightgcn_hybrid_ablation.json"

ML100K_GENRES = [
    "unknown",
    "action",
    "adventure",
    "animation",
    "children",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "fantasy",
    "film_noir",
    "horror",
    "musical",
    "mystery",
    "romance",
    "sci_fi",
    "thriller",
    "war",
    "western",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGCN + metadata-graph rerank.")
    parser.add_argument(
        "--dataset",
        default="ml-100k-positive",
        choices=[
            "ml-100k-positive",
            "ml-1m",
            "amazon-beauty",
            "amazon-digital-music",
        ],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional multi-seed ablation run (overrides --seed).",
    )
    parser.add_argument("--pool-size", type=int, default=500, help="LightGCN top-N pool.")
    parser.add_argument("--alpha", type=float, default=0.7, help="Weight on LightGCN score.")
    parser.add_argument("--beta", type=float, default=0.2, help="Weight on genre evidence.")
    parser.add_argument(
        "--diversity", type=float, default=0.1, help="Weight on genre diversity."
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Grid-search alpha/beta on validation users (small grid).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help=(
            "Compare vanilla LightGCN, genre evidence only, diversity only, "
            "and the full evidence+diversity hybrid. Each variant is tuned on validation."
        ),
    )
    parser.add_argument(
        "--max-eval-users",
        type=int,
        default=None,
        help="Optional cap for smoke / faster eval.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to a RecBole .pth checkpoint. If omitted, train LightGCN.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--stopping-step", type=int, default=10)
    return parser.parse_args()


def load_ml100k_item_genres() -> dict[str, set[str]]:
    """Map original ml-100k item token -> genre set."""
    item_path = ROOT / "data" / "raw" / "ml-100k" / "u.item"
    if not item_path.exists():
        item_path = PROJECT_ROOT / "data" / "raw" / "ml-100k" / "u.item"
    if not item_path.exists():
        raise FileNotFoundError(f"ml-100k u.item not found at {item_path}")

    genres_by_item: dict[str, set[str]] = {}
    with item_path.open("r", encoding="latin-1") as src:
        for line in src:
            parts = line.rstrip("\n").split("|")
            item_id = parts[0]
            flags = parts[5:24]
            genres = {
                name
                for name, flag in zip(ML100K_GENRES, flags, strict=False)
                if flag == "1" and name != "unknown"
            }
            genres_by_item[item_id] = genres
    return genres_by_item


def load_ml1m_item_genres() -> dict[str, set[str]]:
    movies_path = ROOT / "data" / "raw" / "ml-1m" / "ml-1m" / "movies.dat"
    if not movies_path.exists():
        movies_path = PROJECT_ROOT / "data" / "raw" / "ml-1m" / "movies.dat"
    if not movies_path.exists():
        # after prepare_ml1m unzip layout
        alt = ROOT / "data" / "raw" / "ml-1m" / "movies.dat"
        movies_path = alt if alt.exists() else movies_path
    if not movies_path.exists():
        prepare_ml1m()
        candidates = list((ROOT / "data" / "raw" / "ml-1m").rglob("movies.dat"))
        if not candidates:
            raise FileNotFoundError("ml-1m movies.dat not found")
        movies_path = candidates[0]

    genres_by_item: dict[str, set[str]] = {}
    with movies_path.open("r", encoding="latin-1") as src:
        for line in src:
            item_id, _title, genres = line.rstrip("\n").split("::")
            genres_by_item[item_id] = {g.strip().lower().replace("-", "_") for g in genres.split("|") if g}
    return genres_by_item


def load_amazon_item_categories(dataset_name: str) -> dict[str, set[str]]:
    """Load asin -> category tokens from the prepared compact JSON cache."""
    if dataset_name == "amazon-beauty":
        prepare_amazon_beauty()
    elif dataset_name == "amazon-digital-music":
        prepare_amazon_digital_music()
    else:
        return {}

    cache_path = ROOT / "data" / "recbole" / dataset_name / f"{dataset_name}.categories.json"
    if not cache_path.exists():
        return {}
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    return {asin: set(cats) for asin, cats in raw.items() if cats}


def load_item_genres(dataset_name: str) -> dict[str, set[str]]:
    if dataset_name == "ml-100k-positive":
        return load_ml100k_item_genres()
    if dataset_name == "ml-1m":
        return load_ml1m_item_genres()
    if dataset_name in {"amazon-beauty", "amazon-digital-music"}:
        return load_amazon_item_categories(dataset_name)
    return {}


def normalize(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum <= minimum:
        return np.full_like(values, 0.5, dtype=np.float64)
    return (values - minimum) / (maximum - minimum)


def genre_evidence(user_genres: set[str], item_genres: set[str]) -> float:
    if not user_genres or not item_genres:
        return 0.0
    overlap = len(user_genres & item_genres)
    return min(1.0, overlap / max(3.0, len(user_genres)))


def diversity_gain(item_genres: set[str], selected_genres: list[set[str]]) -> float:
    if not selected_genres:
        return 1.0
    total = 0.0
    for other in selected_genres:
        union = item_genres | other
        sim = len(item_genres & other) / len(union) if union else 0.0
        total += 1.0 - sim
    return total / len(selected_genres)


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def jaccard_distance(a: set[str], b: set[str]) -> float:
    return 1.0 - jaccard_similarity(a, b)


def ild_at_k(
    ranked: list[str],
    genres_by_item: dict[str, set[str]],
    k: int = 20,
) -> float:
    """Intra-list diversity: mean pairwise Jaccard distance of item attributes."""
    genres = [genres_by_item.get(item, set()) for item in ranked[:k]]
    if len(genres) < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(len(genres)):
        for j in range(i + 1, len(genres)):
            total += jaccard_distance(genres[i], genres[j])
            count += 1
    return total / count if count else 0.0


def coverage_at_k(
    ranked: list[str],
    genres_by_item: dict[str, set[str]],
    k: int = 20,
) -> float:
    """Number of unique attributes covered by the top-k list."""
    attrs: set[str] = set()
    for item in ranked[:k]:
        attrs |= genres_by_item.get(item, set())
    return float(len(attrs))


def find_checkpoint(dataset_name: str, seed: int) -> Path | None:
    folder = ROOT / "saved" / f"LightGCN_{dataset_name}_seed{seed}"
    if not folder.exists():
        return None
    candidates = sorted(folder.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def rerank_candidates(
    candidate_ids: list[str],
    scores: np.ndarray,
    user_genres: set[str],
    genres_by_item: dict[str, set[str]],
    alpha: float,
    beta: float,
    diversity: float,
    top_k: int = 20,
) -> list[str]:
    base = normalize(scores.astype(np.float64))
    n = len(candidate_ids)
    if beta == 0.0 and diversity == 0.0:
        order = np.argsort(-base)[:top_k]
        return [candidate_ids[int(i)] for i in order]

    item_genre_list = [genres_by_item.get(cid, set()) for cid in candidate_ids]
    if beta != 0.0:
        evidence = np.array(
            [genre_evidence(user_genres, item_genre_list[i]) for i in range(n)],
            dtype=np.float64,
        )
    else:
        evidence = np.zeros(n, dtype=np.float64)

    # Fast path: no sequential diversity — pure weighted sort.
    if diversity == 0.0:
        combined = alpha * base + beta * evidence
        order = np.argsort(-combined)[:top_k]
        return [candidate_ids[int(i)] for i in order]

    remaining = list(range(n))
    selected: list[int] = []
    selected_genres: list[set[str]] = []
    while remaining and len(selected) < top_k:
        best_idx = remaining[0]
        best_score = -1e9
        for idx in remaining:
            item_genres = item_genre_list[idx]
            score = (
                alpha * base[idx]
                + beta * evidence[idx]
                + diversity * diversity_gain(item_genres, selected_genres)
            )
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        selected_genres.append(item_genre_list[best_idx])
        remaining.remove(best_idx)
    return [candidate_ids[idx] for idx in selected]


def rerank_pure_mmr(
    candidate_ids: list[str],
    scores: np.ndarray,
    genres_by_item: dict[str, set[str]],
    lambda_mmr: float,
    top_k: int = 20,
) -> list[str]:
    """Classic MMR without history evidence: λ·relevance − (1−λ)·max Jaccard sim."""
    base = normalize(scores.astype(np.float64))
    n = len(candidate_ids)
    item_genre_list = [genres_by_item.get(cid, set()) for cid in candidate_ids]
    remaining = list(range(n))
    selected: list[int] = []
    selected_genres: list[set[str]] = []
    while remaining and len(selected) < top_k:
        best_idx = remaining[0]
        best_score = -1e9
        for idx in remaining:
            if not selected_genres:
                score = float(base[idx])
            else:
                max_sim = max(
                    jaccard_similarity(item_genre_list[idx], other)
                    for other in selected_genres
                )
                score = lambda_mmr * float(base[idx]) - (1.0 - lambda_mmr) * max_sim
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        selected_genres.append(item_genre_list[best_idx])
        remaining.remove(best_idx)
    return [candidate_ids[idx] for idx in selected]


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for index, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def build_user_history_genres(
    train_inter: pd.DataFrame,
    user_field: str,
    item_field: str,
    id2token_user,
    id2token_item,
    genres_by_item: dict[str, set[str]],
) -> dict[int, set[str]]:
    history: dict[int, set[str]] = defaultdict(set)
    for user_id, item_id in zip(
        train_inter[user_field].tolist(), train_inter[item_field].tolist(), strict=False
    ):
        uid = int(user_id)
        item_token = str(id2token_item[int(item_id)])
        history[uid].update(genres_by_item.get(item_token, set()))
    return history


def full_sort_topk(
    model,
    dataset,
    user_ids: list[int],
    pool_size: int,
    device: torch.device,
) -> dict[int, tuple[list[str], np.ndarray]]:
    """Return token ids + scores for top-`pool_size` items per user."""
    model.eval()
    item_num = dataset.item_num
    id2token_item = dataset.field2id_token[dataset.iid_field]
    results: dict[int, tuple[list[str], np.ndarray]] = {}

    batch_size = 64
    for start in range(0, len(user_ids), batch_size):
        batch_users = user_ids[start : start + batch_size]
        # RecBole full_sort_predict expects Interaction with uid field.
        interaction = Interaction({dataset.uid_field: torch.tensor(batch_users)})
        interaction = interaction.to(device)
        with torch.no_grad():
            scores = model.full_sort_predict(interaction)
            if scores.dim() == 1:
                scores = scores.view(len(batch_users), -1)
            # Mask padding item 0
            scores[:, 0] = -np.inf
            # Also mask items already in history if model exposes history — RecBole
            # trainer usually does this; here we mask via dataset history if available.
            topk = min(pool_size, item_num - 1)
            values, indices = torch.topk(scores, k=topk, dim=1)
        for row, user_id in enumerate(batch_users):
            item_indices = indices[row].cpu().numpy().tolist()
            item_scores = values[row].cpu().numpy()
            tokens = [str(id2token_item[idx]) for idx in item_indices]
            results[int(user_id)] = (tokens, item_scores)
    return results


def evaluate_ranking_dict(
    predictions: dict[int, list[str]],
    ground_truth: dict[int, set[str]],
    genres_by_item: dict[str, set[str]] | None = None,
) -> dict[str, float]:
    users = sorted(set(predictions) & set(ground_truth))
    empty = {
        "recall@10": 0.0,
        "ndcg@10": 0.0,
        "hit@10": 0.0,
        "recall@20": 0.0,
        "ndcg@20": 0.0,
        "hit@20": 0.0,
        "ild@20": 0.0,
        "coverage@20": 0.0,
        "num_users": 0,
    }
    if not users:
        return empty
    metrics: dict[str, list[float]] = {
        "recall@10": [],
        "ndcg@10": [],
        "hit@10": [],
        "recall@20": [],
        "ndcg@20": [],
        "hit@20": [],
        "ild@20": [],
        "coverage@20": [],
    }
    for user_id in users:
        ranked = predictions[user_id]
        relevant = ground_truth[user_id]
        metrics["recall@10"].append(recall_at_k(ranked, relevant, 10))
        metrics["ndcg@10"].append(ndcg_at_k(ranked, relevant, 10))
        metrics["hit@10"].append(hit_at_k(ranked, relevant, 10))
        metrics["recall@20"].append(recall_at_k(ranked, relevant, 20))
        metrics["ndcg@20"].append(ndcg_at_k(ranked, relevant, 20))
        metrics["hit@20"].append(hit_at_k(ranked, relevant, 20))
        if genres_by_item is not None:
            metrics["ild@20"].append(ild_at_k(ranked, genres_by_item, 20))
            metrics["coverage@20"].append(coverage_at_k(ranked, genres_by_item, 20))
        else:
            metrics["ild@20"].append(0.0)
            metrics["coverage@20"].append(0.0)
    return {key: float(np.mean(values)) for key, values in metrics.items()} | {
        "num_users": len(users)
    }


def ground_truth_from_dataloader(dataloader, dataset) -> dict[int, set[str]]:
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    id2token_item = dataset.field2id_token[iid_field]
    truth: dict[int, set[str]] = defaultdict(set)
    for row in dataloader.dataset.inter_feat.iterrows() if hasattr(dataloader.dataset.inter_feat, "iterrows") else []:
        pass  # unused path

    # Prefer the interaction feature matrix used by RecBole eval datasets.
    inter = dataloader.dataset.inter_feat
    user_ids = inter[uid_field].numpy() if hasattr(inter[uid_field], "numpy") else np.asarray(inter[uid_field])
    item_ids = inter[iid_field].numpy() if hasattr(inter[iid_field], "numpy") else np.asarray(inter[iid_field])
    for user_id, item_id in zip(user_ids.tolist(), item_ids.tolist(), strict=False):
        truth[int(user_id)].add(str(id2token_item[int(item_id)]))
    return truth


def train_or_load_lightgcn(args: argparse.Namespace):
    ensure_dataset(args.dataset)
    config_dict = build_config_dict("LightGCN", args.dataset, args.seed, args)
    config_dict["epochs"] = args.epochs
    config = Config(
        model="LightGCN",
        dataset=args.dataset,
        config_file_list=[str(COMMON_CONFIG)],
        config_dict=config_dict,
    )
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])

    if args.checkpoint and args.checkpoint.exists():
        checkpoint = torch.load(args.checkpoint, map_location=config["device"], weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print(f"loaded checkpoint {args.checkpoint}")
    else:
        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
        best_valid_score, best_valid_result = trainer.fit(
            train_data, valid_data, saved=True, show_progress=config["show_progress"]
        )
        print(f"trained LightGCN best_valid={best_valid_score} result={best_valid_result}")
        # Prefer the saved best model from trainer.
        model = trainer.model

    return config, dataset, train_data, valid_data, test_data, model


def prepare_hybrid_context(
    model,
    dataset,
    train_data,
    eval_data,
    genres_by_item: dict[str, set[str]],
    pool_size: int,
    max_eval_users: int | None,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    ground_truth = ground_truth_from_dataloader(eval_data, dataset)
    user_ids = sorted(ground_truth)
    if max_eval_users is not None:
        user_ids = user_ids[:max_eval_users]

    # Build user genre profiles + train history sets from train interactions.
    train_inter = train_data.dataset.inter_feat
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    id2token_item = dataset.field2id_token[iid_field]
    user_genres: dict[int, set[str]] = defaultdict(set)
    train_history: dict[int, set[str]] = defaultdict(set)
    train_users = (
        train_inter[uid_field].numpy()
        if hasattr(train_inter[uid_field], "numpy")
        else np.asarray(train_inter[uid_field])
    )
    train_items = (
        train_inter[iid_field].numpy()
        if hasattr(train_inter[iid_field], "numpy")
        else np.asarray(train_inter[iid_field])
    )
    for user_id, item_id in zip(train_users.tolist(), train_items.tolist(), strict=False):
        token = str(id2token_item[int(item_id)])
        uid = int(user_id)
        train_history[uid].add(token)
        user_genres[uid].update(genres_by_item.get(token, set()))

    pools = full_sort_topk(model, dataset, user_ids, pool_size, device)

    return {
        "ground_truth": ground_truth,
        "user_ids": user_ids,
        "user_genres": user_genres,
        "train_history": train_history,
        "pools": pools,
    }


def evaluate_hybrid_context(
    context: dict[str, Any],
    genres_by_item: dict[str, set[str]],
    alpha: float,
    beta: float,
    diversity: float,
) -> tuple[dict[str, float], dict[str, float]]:
    ground_truth = context["ground_truth"]
    user_ids = context["user_ids"]
    user_genres = context["user_genres"]
    train_history = context["train_history"]
    pools = context["pools"]

    lightgcn_preds: dict[int, list[str]] = {}
    hybrid_preds: dict[int, list[str]] = {}
    for user_id in user_ids:
        tokens, scores = pools[user_id]
        seen = train_history.get(user_id, set())
        filtered = [
            (token, float(score))
            for token, score in zip(tokens, scores, strict=False)
            if token not in seen
        ]
        if not filtered:
            lightgcn_preds[user_id] = []
            hybrid_preds[user_id] = []
            continue
        cand_tokens, cand_scores = zip(*filtered, strict=False)
        cand_tokens = list(cand_tokens)
        cand_scores_arr = np.asarray(cand_scores, dtype=np.float64)
        lightgcn_preds[user_id] = cand_tokens[:20]
        hybrid_preds[user_id] = rerank_candidates(
            cand_tokens,
            cand_scores_arr,
            user_genres.get(user_id, set()),
            genres_by_item,
            alpha=alpha,
            beta=beta,
            diversity=diversity,
            top_k=20,
        )

    return (
        evaluate_ranking_dict(lightgcn_preds, ground_truth, genres_by_item),
        evaluate_ranking_dict(hybrid_preds, ground_truth, genres_by_item),
    )


def evaluate_mmr_context(
    context: dict[str, Any],
    genres_by_item: dict[str, set[str]],
    lambda_mmr: float,
) -> dict[str, float]:
    ground_truth = context["ground_truth"]
    user_ids = context["user_ids"]
    train_history = context["train_history"]
    pools = context["pools"]
    preds: dict[int, list[str]] = {}
    for user_id in user_ids:
        tokens, scores = pools[user_id]
        seen = train_history.get(user_id, set())
        filtered = [
            (token, float(score))
            for token, score in zip(tokens, scores, strict=False)
            if token not in seen
        ]
        if not filtered:
            preds[user_id] = []
            continue
        cand_tokens, cand_scores = zip(*filtered, strict=False)
        preds[user_id] = rerank_pure_mmr(
            list(cand_tokens),
            np.asarray(cand_scores, dtype=np.float64),
            genres_by_item,
            lambda_mmr=lambda_mmr,
            top_k=20,
        )
    return evaluate_ranking_dict(preds, ground_truth, genres_by_item)


def apply_hybrid(
    model,
    dataset,
    train_data,
    eval_data,
    genres_by_item: dict[str, set[str]],
    alpha: float,
    beta: float,
    diversity: float,
    pool_size: int,
    max_eval_users: int | None,
) -> tuple[dict[str, float], dict[str, float]]:
    context = prepare_hybrid_context(
        model,
        dataset,
        train_data,
        eval_data,
        genres_by_item,
        pool_size,
        max_eval_users,
    )
    return evaluate_hybrid_context(context, genres_by_item, alpha, beta, diversity)


def tune_grid_on_context(
    context: dict[str, Any],
    genres_by_item: dict[str, set[str]],
    grid: list[tuple[float, float, float]],
    variant_name: str,
) -> tuple[float, float, float, dict[str, float]]:
    best = grid[0]
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    for alpha, beta, diversity in grid:
        _base, hybrid = evaluate_hybrid_context(
            context, genres_by_item, alpha, beta, diversity
        )
        score = hybrid.get("ndcg@20", 0.0)
        print(
            f"tune variant={variant_name} alpha={alpha} beta={beta} "
            f"div={diversity} val_ndcg@20={score:.6f}"
        )
        if score > best_score:
            best_score = score
            best = (alpha, beta, diversity)
            best_metrics = hybrid
    return (*best, best_metrics)


def tune_on_validation(
    model,
    dataset,
    train_data,
    valid_data,
    genres_by_item: dict[str, set[str]],
    pool_size: int,
    max_eval_users: int | None,
) -> tuple[float, float, float, dict[str, float]]:
    grid = [
        (0.9, 0.1, 0.0),
        (0.7, 0.2, 0.1),
        (0.6, 0.3, 0.1),
        (0.5, 0.4, 0.1),
        (0.5, 0.3, 0.2),
    ]
    context = prepare_hybrid_context(
        model,
        dataset,
        train_data,
        valid_data,
        genres_by_item,
        pool_size,
        max_eval_users,
    )
    return tune_grid_on_context(context, genres_by_item, grid, "full_hybrid")


def run_ablation(
    model,
    dataset,
    train_data,
    valid_data,
    test_data,
    genres_by_item: dict[str, set[str]],
    pool_size: int,
    max_eval_users: int | None,
) -> dict[str, Any]:
    """Tune and compare focused LightGCN-derived reranking variants."""
    print("[ablation] building validation candidate pools...", flush=True)
    valid_context = prepare_hybrid_context(
        model,
        dataset,
        train_data,
        valid_data,
        genres_by_item,
        pool_size,
        max_eval_users,
    )
    print(
        f"[ablation] validation users={len(valid_context['user_ids'])}",
        flush=True,
    )
    print("[ablation] building test candidate pools...", flush=True)
    test_context = prepare_hybrid_context(
        model,
        dataset,
        train_data,
        test_data,
        genres_by_item,
        pool_size,
        max_eval_users,
    )
    print(f"[ablation] test users={len(test_context['user_ids'])}", flush=True)

    grids = {
        "genre_evidence": [
            (0.9, 0.1, 0.0),
            (0.8, 0.2, 0.0),
            (0.7, 0.3, 0.0),
            (0.6, 0.4, 0.0),
        ],
        "genre_diversity": [
            (0.9, 0.0, 0.1),
            (0.8, 0.0, 0.2),
            (0.7, 0.0, 0.3),
        ],
        "full_hybrid": [
            (0.9, 0.1, 0.0),
            (0.8, 0.1, 0.1),
            (0.7, 0.2, 0.1),
            (0.6, 0.3, 0.1),
            (0.5, 0.3, 0.2),
        ],
    }

    vanilla, _ = evaluate_hybrid_context(
        test_context, genres_by_item, 1.0, 0.0, 0.0
    )
    print(
        f"[ablation] original LightGCN test ndcg@20={vanilla.get('ndcg@20')}",
        flush=True,
    )
    variants: dict[str, Any] = {
        "lightgcn_original": {
            "weights": {"alpha": 1.0, "beta": 0.0, "diversity": 0.0},
            "test": vanilla,
        }
    }
    for name, grid in grids.items():
        print(f"[ablation] tuning {name} on validation ({len(grid)} configs)", flush=True)
        alpha, beta, diversity, validation = tune_grid_on_context(
            valid_context, genres_by_item, grid, name
        )
        print(
            f"[ablation] {name} best weights a={alpha} b={beta} d={diversity} "
            f"valid_ndcg@20={validation.get('ndcg@20')} "
            f"valid_ild@20={validation.get('ild@20')}",
            flush=True,
        )
        _base, test = evaluate_hybrid_context(
            test_context, genres_by_item, alpha, beta, diversity
        )
        print(
            f"[ablation] {name} test ndcg@20={test.get('ndcg@20')} "
            f"ild@20={test.get('ild@20')} coverage@20={test.get('coverage@20')}",
            flush=True,
        )
        variants[name] = {
            "weights": {
                "alpha": alpha,
                "beta": beta,
                "diversity": diversity,
            },
            "validation": validation,
            "test": test,
        }

    # Pure MMR baseline: relevance vs max attribute similarity (no history evidence).
    mmr_grid = [0.5, 0.6, 0.7, 0.8, 0.9]
    print(f"[ablation] tuning pure_mmr on validation ({len(mmr_grid)} lambdas)", flush=True)
    best_lambda = mmr_grid[0]
    best_val_score = -1.0
    best_val_metrics: dict[str, float] = {}
    for lambda_mmr in mmr_grid:
        val_metrics = evaluate_mmr_context(valid_context, genres_by_item, lambda_mmr)
        score = val_metrics.get("ndcg@20", 0.0)
        print(f"tune variant=pure_mmr lambda={lambda_mmr} val_ndcg@20={score:.6f}", flush=True)
        if score > best_val_score:
            best_val_score = score
            best_lambda = lambda_mmr
            best_val_metrics = val_metrics
    mmr_test = evaluate_mmr_context(test_context, genres_by_item, best_lambda)
    print(
        f"[ablation] pure_mmr best lambda={best_lambda} "
        f"test ndcg@20={mmr_test.get('ndcg@20')} ild@20={mmr_test.get('ild@20')}",
        flush=True,
    )
    variants["pure_mmr"] = {
        "weights": {"lambda": best_lambda},
        "validation": best_val_metrics,
        "test": mmr_test,
    }

    base_ndcg = vanilla.get("ndcg@20", 0.0)
    base_ild = vanilla.get("ild@20", 0.0)
    for result in variants.values():
        value = result["test"].get("ndcg@20", 0.0)
        ild = result["test"].get("ild@20", 0.0)
        result["ndcg20_gain_pct"] = (
            100.0 * (value - base_ndcg) / base_ndcg if base_ndcg else 0.0
        )
        result["ild20_gain_pct"] = (
            100.0 * (ild - base_ild) / base_ild if base_ild else 0.0
        )
    return variants


def aggregate_seed_variants(by_seed: dict[str, Any]) -> dict[str, Any]:
    """Compute mean±std across seeds for each variant metric."""
    if not by_seed:
        return {}
    variant_names = sorted(next(iter(by_seed.values()))["variants"].keys())
    metric_keys = [
        "recall@20",
        "ndcg@20",
        "ild@20",
        "coverage@20",
        "ndcg20_gain_pct",
        "ild20_gain_pct",
    ]
    aggregate: dict[str, Any] = {}
    for name in variant_names:
        bucket: dict[str, list[float]] = {key: [] for key in metric_keys}
        weights_list: list[dict[str, float]] = []
        for seed_entry in by_seed.values():
            variant = seed_entry["variants"][name]
            test = variant["test"]
            for key in ("recall@20", "ndcg@20", "ild@20", "coverage@20"):
                bucket[key].append(float(test.get(key, 0.0)))
            bucket["ndcg20_gain_pct"].append(float(variant.get("ndcg20_gain_pct", 0.0)))
            bucket["ild20_gain_pct"].append(float(variant.get("ild20_gain_pct", 0.0)))
            weights_list.append(variant.get("weights", {}))
        summary: dict[str, Any] = {"weights_per_seed": weights_list}
        for key, values in bucket.items():
            arr = np.asarray(values, dtype=np.float64)
            summary[f"{key}_mean"] = float(arr.mean())
            summary[f"{key}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        aggregate[name] = summary
    return aggregate


def write_ablation_result(
    dataset_name: str,
    seed: int,
    pool_size: int,
    variants: dict[str, Any],
) -> None:
    if ABLATION_JSON.exists():
        data = json.loads(ABLATION_JSON.read_text(encoding="utf-8"))
    else:
        data = {"generated_at": datetime.now().isoformat(timespec="seconds"), "datasets": {}}

    data["generated_at"] = datetime.now().isoformat(timespec="seconds")
    dataset_entry = data["datasets"].get(dataset_name, {})

    # Migrate legacy single-seed format if present.
    if "variants" in dataset_entry and "by_seed" not in dataset_entry:
        legacy_seed = str(dataset_entry.get("seed", "legacy"))
        dataset_entry = {
            "pool_size": dataset_entry.get("pool_size", pool_size),
            "by_seed": {
                legacy_seed: {
                    "seed": dataset_entry.get("seed"),
                    "variants": dataset_entry["variants"],
                }
            },
        }

    by_seed = dataset_entry.get("by_seed", {})
    by_seed[str(seed)] = {"seed": seed, "variants": variants}
    dataset_entry["pool_size"] = pool_size
    dataset_entry["by_seed"] = by_seed
    dataset_entry["seeds"] = sorted(int(s) for s in by_seed.keys() if str(s).isdigit())
    dataset_entry["aggregate"] = aggregate_seed_variants(by_seed)
    # Keep a convenience pointer to the latest seed for older plot scripts.
    dataset_entry["seed"] = seed
    dataset_entry["variants"] = variants

    data["datasets"][dataset_name] = dataset_entry
    ABLATION_JSON.parent.mkdir(parents=True, exist_ok=True)
    ABLATION_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"wrote {ABLATION_JSON}")


def append_result(path: Path, entry: dict[str, Any]) -> None:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"generated_at": datetime.now().isoformat(timespec="seconds"), "runs": []}
    data["runs"].append(entry)
    data["generated_at"] = datetime.now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"wrote {path}")


def main() -> None:
    args = parse_args()
    seeds = args.seeds if args.seeds else [args.seed]

    for seed in seeds:
        seed_args = argparse.Namespace(**vars(args))
        seed_args.seed = seed
        if seed_args.checkpoint is None:
            auto_ckpt = find_checkpoint(seed_args.dataset, seed)
            if auto_ckpt is not None:
                seed_args.checkpoint = auto_ckpt
                print(f"[seed={seed}] auto checkpoint {auto_ckpt}", flush=True)
            else:
                print(
                    f"[seed={seed}] no checkpoint found; will train LightGCN",
                    flush=True,
                )

        genres_by_item = load_item_genres(seed_args.dataset)
        print(
            f"[seed={seed}] loaded genres for {len(genres_by_item)} items "
            f"(dataset={seed_args.dataset})",
            flush=True,
        )

        config, dataset, train_data, valid_data, test_data, model = train_or_load_lightgcn(
            seed_args
        )
        print(f"[seed={seed}] model ready; starting evaluation", flush=True)

        if seed_args.ablation:
            if not genres_by_item:
                raise SystemExit(
                    f"ablation requires item metadata; none available for {seed_args.dataset}"
                )
            variants = run_ablation(
                model,
                dataset,
                train_data,
                valid_data,
                test_data,
                genres_by_item,
                seed_args.pool_size,
                seed_args.max_eval_users,
            )
            print(json.dumps(variants, indent=2))
            write_ablation_result(
                seed_args.dataset, seed_args.seed, seed_args.pool_size, variants
            )
            continue

        alpha, beta, diversity = seed_args.alpha, seed_args.beta, seed_args.diversity
        tune_metrics = None
        if seed_args.tune and genres_by_item:
            alpha, beta, diversity, tune_metrics = tune_on_validation(
                model,
                dataset,
                train_data,
                valid_data,
                genres_by_item,
                seed_args.pool_size,
                seed_args.max_eval_users,
            )
            print(f"selected alpha={alpha} beta={beta} diversity={diversity}")

        lightgcn_metrics, hybrid_metrics = apply_hybrid(
            model,
            dataset,
            train_data,
            test_data,
            genres_by_item,
            alpha,
            beta,
            diversity,
            seed_args.pool_size,
            seed_args.max_eval_users,
        )
        entry = {
            "dataset": seed_args.dataset,
            "seed": seed_args.seed,
            "pool_size": seed_args.pool_size,
            "alpha": alpha,
            "beta": beta,
            "diversity": diversity,
            "num_items_with_genres": len(genres_by_item),
            "lightgcn_test": lightgcn_metrics,
            "hybrid_test": hybrid_metrics,
            "validation_tune": tune_metrics,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        print(json.dumps(entry, indent=2))
        append_result(RESULTS_JSON, entry)


if __name__ == "__main__":
    main()
