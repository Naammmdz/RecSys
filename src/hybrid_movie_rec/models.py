from __future__ import annotations

import random
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hybrid_movie_rec.data import build_seen_items, genre_matrix

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised by environment setup.
    torch = None
    F = None
    nn = object
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


class Recommender:
    name = "base"

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame, user_ids: list[int], item_ids: list[int]) -> None:
        raise NotImplementedError

    def score(self, user_id: int, candidate_item_ids: list[int]) -> np.ndarray:
        scores = self.score_all(user_id)
        return scores[np.array(candidate_item_ids, dtype=np.int64)]

    def score_all(self, user_id: int) -> np.ndarray:
        raise NotImplementedError

    def rank(self, user_id: int, candidate_item_ids: list[int]) -> list[int]:
        scores = self.score(user_id, candidate_item_ids)
        order = np.argsort(-scores, kind="stable")
        return [candidate_item_ids[index] for index in order]


class PopularityRecommender(Recommender):
    name = "popularity"

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame, user_ids: list[int], item_ids: list[int]) -> None:
        self.item_ids = item_ids
        counts = train.groupby("item_id").size()
        self.scores = np.zeros(len(item_ids), dtype=np.float32)
        for item_id, count in counts.items():
            self.scores[int(item_id)] = float(count)

    def score_all(self, user_id: int) -> np.ndarray:
        return self.scores.copy()


class ContentBasedRecommender(Recommender):
    name = "content_based_genre"

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame, user_ids: list[int], item_ids: list[int]) -> None:
        self.item_ids = item_ids
        self.features = genre_matrix(item_features, item_ids)
        self.user_profiles: dict[int, np.ndarray] = {}
        for user_id, frame in train.groupby("user_id"):
            indices = frame["item_id"].to_numpy(dtype=np.int64)
            if len(indices):
                profile = self.features[indices].mean(axis=0)
                norm = np.linalg.norm(profile)
                self.user_profiles[int(user_id)] = profile / max(norm, 1e-8)

    def score_all(self, user_id: int) -> np.ndarray:
        profile = self.user_profiles.get(user_id)
        if profile is None:
            return np.zeros(len(self.item_ids), dtype=np.float32)
        return self.features @ profile


@dataclass
class ItemKNNConfig:
    top_neighbors: int = 80
    shrinkage: float = 10.0


class ItemKNNRecommender(Recommender):
    name = "itemknn"

    def __init__(self, config: ItemKNNConfig | None = None) -> None:
        self.config = config or ItemKNNConfig()

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame, user_ids: list[int], item_ids: list[int]) -> None:
        self.item_ids = item_ids
        self.seen_items = build_seen_items(train)
        num_items = len(item_ids)
        num_users = len(user_ids)
        matrix = np.zeros((num_items, num_users), dtype=np.float32)
        for row in train.itertuples(index=False):
            matrix[int(row.item_id), int(row.user_id)] = 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = matrix / np.maximum(norms, 1e-8)
        similarity = normalized @ normalized.T
        co_counts = matrix @ matrix.T
        similarity *= co_counts / (co_counts + self.config.shrinkage)
        np.fill_diagonal(similarity, 0.0)
        if self.config.top_neighbors and self.config.top_neighbors < num_items:
            cutoff = self.config.top_neighbors
            keep = np.argpartition(similarity, -cutoff, axis=1)[:, -cutoff:]
            sparse_similarity = np.zeros_like(similarity, dtype=np.float32)
            rows = np.arange(num_items)[:, None]
            sparse_similarity[rows, keep] = similarity[rows, keep]
            similarity = sparse_similarity
        self.similarity = similarity.astype(np.float32)

    def score_all(self, user_id: int) -> np.ndarray:
        positives = list(self.seen_items.get(user_id, set()))
        if not positives:
            return np.zeros(len(self.item_ids), dtype=np.float32)
        return self.similarity[:, positives].sum(axis=1)


if torch is not None:

    class LightGCN(nn.Module):
        def __init__(self, num_users: int, num_items: int, embedding_dim: int, num_layers: int) -> None:
            super().__init__()
            self.num_users = num_users
            self.num_items = num_items
            self.num_layers = num_layers
            self.user_embedding = nn.Embedding(num_users, embedding_dim)
            self.item_embedding = nn.Embedding(num_items, embedding_dim)
            nn.init.normal_(self.user_embedding.weight, std=0.1)
            nn.init.normal_(self.item_embedding.weight, std=0.1)

        def forward(self, adjacency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            all_embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
            embeddings = [all_embeddings]
            propagated = all_embeddings
            for _ in range(self.num_layers):
                propagated = torch.sparse.mm(adjacency, propagated)
                embeddings.append(propagated)
            final = torch.stack(embeddings, dim=0).mean(dim=0)
            users, items = torch.split(final, [self.num_users, self.num_items])
            return users, items


def bpr_loss(
    user_vectors: "torch.Tensor",
    positive_vectors: "torch.Tensor",
    negative_vectors: "torch.Tensor",
    lambda_reg: float,
) -> "torch.Tensor":
    positive_scores = (user_vectors * positive_vectors).sum(dim=1)
    negative_scores = (user_vectors * negative_vectors).sum(dim=1)
    ranking_loss = -F.logsigmoid(positive_scores - negative_scores).mean()
    reg_loss = (
        user_vectors.norm(2).pow(2)
        + positive_vectors.norm(2).pow(2)
        + negative_vectors.norm(2).pow(2)
    ) / user_vectors.shape[0]
    return ranking_loss + lambda_reg * reg_loss


@dataclass
class LightGCNConfig:
    embedding_dim: int
    num_layers: int
    epochs: int
    batch_size: int
    learning_rate: float
    reg: float
    seed: int
    early_stopping_patience: int = 0
    max_batches_per_epoch: int = 0
    epoch_sample_size: int = 0
    device: str = "auto"


class LightGCNRecommender(Recommender):
    name = "lightgcn_service_aligned"

    def __init__(self, config: LightGCNConfig) -> None:
        if torch is None:
            raise RuntimeError(f"PyTorch is required for LightGCN: {TORCH_IMPORT_ERROR}")
        self.config = config

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame, user_ids: list[int], item_ids: list[int]) -> None:
        self.user_ids = user_ids
        self.item_ids = item_ids
        self.seen_items = build_seen_items(train)
        self.num_users = len(user_ids)
        self.num_items = len(item_ids)

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        self.device = select_torch_device(self.config.device)

        interactions = train[["user_id", "item_id"]].astype(int).drop_duplicates().reset_index(drop=True)
        adjacency = build_normalized_adjacency(interactions, self.num_users, self.num_items)
        self.model = LightGCN(
            num_users=self.num_users,
            num_items=self.num_items,
            embedding_dim=self.config.embedding_dim,
            num_layers=self.config.num_layers,
        )
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        positives_by_user = positive_items_by_user(interactions)
        all_items = set(range(self.num_items))
        positive_pairs = list(zip(interactions["user_id"], interactions["item_id"], strict=False))
        positive_users = interactions["user_id"].to_numpy(dtype=np.int64)
        positive_items = interactions["item_id"].to_numpy(dtype=np.int64)

        for epoch in range(self.config.epochs):
            if self.config.epoch_sample_size > 0:
                sample_size = min(self.config.epoch_sample_size, len(positive_users))
                sampled = np.random.randint(0, len(positive_users), size=sample_size)
                users = torch.tensor(positive_users[sampled], dtype=torch.long)
                positives = torch.tensor(positive_items[sampled], dtype=torch.long)
                negatives = torch.tensor(
                    sample_negatives_fast(positive_users[sampled], positives_by_user, self.num_items),
                    dtype=torch.long,
                )
                user_embeddings, item_embeddings = self.model(adjacency)
                loss = bpr_loss(
                    user_embeddings[users],
                    item_embeddings[positives],
                    item_embeddings[negatives],
                    lambda_reg=self.config.reg,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                print(
                    f"lightgcn epoch {epoch + 1}/{self.config.epochs}: "
                    f"sampled_pairs={sample_size} loss={float(loss.detach()):.4f}",
                    flush=True,
                )
                continue

            random.shuffle(positive_pairs)
            batches_seen = 0
            for start in range(0, len(positive_pairs), self.config.batch_size):
                batch = positive_pairs[start : start + self.config.batch_size]
                users = torch.tensor([pair[0] for pair in batch], dtype=torch.long)
                positives = torch.tensor([pair[1] for pair in batch], dtype=torch.long)
                negatives = torch.tensor(
                    [sample_negative(user, positives_by_user, all_items) for user in users.tolist()],
                    dtype=torch.long,
                )
                user_embeddings, item_embeddings = self.model(adjacency)
                loss = bpr_loss(
                    user_embeddings[users],
                    item_embeddings[positives],
                    item_embeddings[negatives],
                    lambda_reg=self.config.reg,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                batches_seen += 1
                if self.config.max_batches_per_epoch and batches_seen >= self.config.max_batches_per_epoch:
                    break
            print(
                f"lightgcn epoch {epoch + 1}/{self.config.epochs}: "
                f"trained_batches={batches_seen}",
                flush=True,
            )

        with torch.no_grad():
            user_embeddings, item_embeddings = self.model(adjacency)
        self.final_user_embedding = user_embeddings.detach().cpu().numpy().astype(np.float32)
        self.final_item_embedding = item_embeddings.detach().cpu().numpy().astype(np.float32)

    def score_all(self, user_id: int) -> np.ndarray:
        if user_id < 0 or user_id >= len(self.final_user_embedding):
            return np.zeros(len(self.item_ids), dtype=np.float32)
        return self.final_item_embedding @ self.final_user_embedding[user_id]


def build_normalized_adjacency(interactions: pd.DataFrame, num_users: int, num_items: int) -> "torch.Tensor":
    user_indices = interactions["user_id"].astype(int).to_numpy()
    item_indices = interactions["item_id"].astype(int).to_numpy() + num_users
    rows = np.concatenate([user_indices, item_indices])
    cols = np.concatenate([item_indices, user_indices])
    values = np.ones(len(rows), dtype=np.float32)
    node_count = num_users + num_items
    degree = np.zeros(node_count, dtype=np.float32)
    np.add.at(degree, rows, values)
    norm_values = values / np.sqrt(np.maximum(degree[rows], 1.0) * np.maximum(degree[cols], 1.0))
    if rows.shape != cols.shape or rows.shape != norm_values.shape:
        raise ValueError("Sparse adjacency rows, cols, and values must have the same shape.")
    if rows.min(initial=0) < 0 or cols.min(initial=0) < 0:
        raise ValueError("Sparse adjacency indices must be non-negative.")
    if rows.max(initial=0) >= node_count or cols.max(initial=0) >= node_count:
        raise ValueError("Sparse adjacency indices exceed node count.")
    if not np.isfinite(norm_values).all():
        raise ValueError("Sparse adjacency contains non-finite normalized values.")
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    tensor_values = torch.tensor(norm_values, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Sparse invariant checks are implicitly disabled.*",
            category=UserWarning,
        )
        return torch.sparse_coo_tensor(
            indices,
            tensor_values,
            (node_count, node_count),
            check_invariants=False,
        ).coalesce()


def positive_items_by_user(interactions: pd.DataFrame) -> dict[int, set[int]]:
    result: dict[int, set[int]] = {}
    for row in interactions.itertuples(index=False):
        result.setdefault(int(row.user_id), set()).add(int(row.item_id))
    return result


def sample_negative(user_index: int, positives: dict[int, set[int]], all_items: set[int]) -> int:
    candidates = list(all_items - positives.get(user_index, set()))
    if not candidates:
        return random.choice(list(all_items))
    return random.choice(candidates)


def sample_negatives_fast(user_indices: np.ndarray, positives: dict[int, set[int]], num_items: int) -> np.ndarray:
    negatives = np.random.randint(0, num_items, size=len(user_indices), dtype=np.int64)
    for index, user_index in enumerate(user_indices):
        user_positives = positives.get(int(user_index), set())
        while int(negatives[index]) in user_positives:
            negatives[index] = np.random.randint(0, num_items)
    return negatives


def select_torch_device(requested: str) -> "torch.device":
    if requested == "mps":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
