from __future__ import annotations

import re
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


GENRE_COLUMNS = [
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


@dataclass(frozen=True)
class Dataset:
    interactions: pd.DataFrame
    item_features: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    user_ids: list[int]
    item_ids: list[int]
    raw_stats: dict[str, int | float]


def load_dataset(config: dict) -> Dataset:
    dataset_config = config["dataset"]
    name = dataset_config.get("name", "ml-1m")
    if name == "ml-32m":
        return load_movielens_32m_dataset(dataset_config)
    if name != "ml-1m":
        raise ValueError(f"Unsupported dataset: {name}")
    interactions, item_features, raw_stats = load_movielens_1m(
        Path(dataset_config["raw_dir"]),
        positive_threshold=int(dataset_config["positive_threshold"]),
    )
    train, val, test = temporal_leave_two_out(
        interactions,
        min_train_positives=int(dataset_config.get("min_train_positives", 3)),
    )
    user_ids = list(range(int(interactions["user_id"].max()) + 1))
    item_ids = list(range(int(item_features["item_id"].max()) + 1))
    val = val[val["user_id"].isin(user_ids)].reset_index(drop=True)
    test = test[test["user_id"].isin(user_ids)].reset_index(drop=True)

    stats = dataset_statistics(interactions, item_features, train, val, test, raw_stats)
    return Dataset(interactions, item_features, train, val, test, user_ids, item_ids, stats)


def load_movielens_32m_dataset(dataset_config: dict) -> Dataset:
    raw_dir = Path(dataset_config["raw_dir"])
    processed_dir = Path(dataset_config.get("processed_dir", "data/processed/ml-32m"))
    positive_threshold = int(dataset_config.get("positive_threshold", 4))
    min_train_positives = int(dataset_config.get("min_train_positives", 3))
    chunksize = int(dataset_config.get("chunksize", 1_000_000))
    max_tags_per_movie = int(dataset_config.get("max_tags_per_movie", 12))
    min_tag_frequency = int(dataset_config.get("min_tag_frequency", 20))
    processed_dir.mkdir(parents=True, exist_ok=True)

    split_path = processed_dir / "splits.npz"
    features_path = processed_dir / "item_features.csv"
    stats_path = processed_dir / "stats.json"
    if split_path.exists() and features_path.exists() and stats_path.exists():
        arrays = np.load(split_path)
        item_features = pd.read_csv(features_path)
        stats = json.loads(stats_path.read_text())
        interactions = _frame_from_arrays(arrays["interactions"])
        train = _frame_from_arrays(arrays["train"])
        val = _frame_from_arrays(arrays["val"])
        test = _frame_from_arrays(arrays["test"])
        user_ids = list(range(int(stats["processed_num_users"])))
        item_ids = list(range(int(stats["processed_num_movies"])))
        return Dataset(interactions, item_features, train, val, test, user_ids, item_ids, stats)

    ratings_path = raw_dir / "ratings.csv"
    movies_path = raw_dir / "movies.csv"
    tags_path = raw_dir / "tags.csv"
    if not ratings_path.exists() or not movies_path.exists() or not tags_path.exists():
        raise FileNotFoundError("MovieLens 32M files not found. Run scripts/download_movielens.py --dataset ml-32m first.")

    movies = pd.read_csv(movies_path, usecols=["movieId", "title", "genres"])
    raw_movie_ids = np.sort(movies["movieId"].unique())
    item_mapping = {int(raw_id): idx for idx, raw_id in enumerate(raw_movie_ids)}

    raw_user_chunks: list[np.ndarray] = []
    raw_item_chunks: list[np.ndarray] = []
    timestamp_chunks: list[np.ndarray] = []
    all_user_chunks: list[np.ndarray] = []
    raw_rating_count = 0
    for chunk in pd.read_csv(
        ratings_path,
        usecols=["userId", "movieId", "rating", "timestamp"],
        chunksize=chunksize,
    ):
        raw_rating_count += len(chunk)
        all_user_chunks.append(chunk["userId"].to_numpy(dtype=np.int32))
        positives = chunk[chunk["rating"] >= positive_threshold]
        if positives.empty:
            continue
        raw_user_chunks.append(positives["userId"].to_numpy(dtype=np.int32))
        raw_item_chunks.append(positives["movieId"].to_numpy(dtype=np.int32))
        timestamp_chunks.append(positives["timestamp"].to_numpy(dtype=np.int64))

    raw_users = np.concatenate(raw_user_chunks)
    raw_items = np.concatenate(raw_item_chunks)
    timestamps = np.concatenate(timestamp_chunks)
    all_raw_user_ids = np.sort(np.unique(np.concatenate(all_user_chunks)))
    raw_user_ids = np.sort(np.unique(raw_users))
    user_mapping = {int(raw_id): idx for idx, raw_id in enumerate(raw_user_ids)}

    interactions = pd.DataFrame(
        {
            "user_id": pd.Series(raw_users).map(user_mapping).to_numpy(dtype=np.int32),
            "item_id": pd.Series(raw_items).map(item_mapping).to_numpy(dtype=np.int32),
            "timestamp": timestamps,
        }
    )
    train, val, test = temporal_leave_two_out_vectorized(interactions, min_train_positives)
    item_features, tag_stats = build_ml32m_item_features(
        movies,
        tags_path,
        item_mapping,
        max_tags_per_movie=max_tags_per_movie,
        min_tag_frequency=min_tag_frequency,
    )
    raw_tag_count = int(sum(1 for _ in tags_path.open(encoding="utf-8")) - 1)
    raw_stats = {
        "raw_num_users": int(len(all_raw_user_ids)),
        "raw_num_movies": int(len(raw_movie_ids)),
        "raw_num_ratings": int(raw_rating_count),
        "raw_tag_applications": raw_tag_count,
        **tag_stats,
    }
    stats = dataset_statistics(interactions, item_features, train, val, test, raw_stats)
    stats["dataset_name"] = "ml-32m"

    np.savez_compressed(
        split_path,
        interactions=_frame_to_array(interactions),
        train=_frame_to_array(train),
        val=_frame_to_array(val),
        test=_frame_to_array(test),
    )
    item_features.to_csv(features_path, index=False)
    stats_path.write_text(json.dumps(stats, indent=2))
    user_ids = list(range(int(stats["processed_num_users"])))
    item_ids = list(range(int(stats["processed_num_movies"])))
    return Dataset(interactions, item_features, train, val, test, user_ids, item_ids, stats)


def temporal_leave_two_out_vectorized(
    interactions: pd.DataFrame,
    min_train_positives: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    positives = interactions.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    group = positives.groupby("user_id", sort=False)
    positions = group.cumcount()
    counts = group["item_id"].transform("size")
    eligible = counts >= min_train_positives + 2
    train = positives[eligible & (positions < counts - 2)].reset_index(drop=True)
    val = positives[eligible & (positions == counts - 2)].reset_index(drop=True)
    test = positives[eligible & (positions == counts - 1)].reset_index(drop=True)
    if train.empty or val.empty or test.empty:
        raise RuntimeError("Not enough positive interactions for MovieLens 32M split.")
    return train, val, test


def build_ml32m_item_features(
    movies: pd.DataFrame,
    tags_path: Path,
    item_mapping: dict[int, int],
    max_tags_per_movie: int,
    min_tag_frequency: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    item_features = movies.copy()
    item_features["item_id"] = item_features["movieId"].map(item_mapping).astype(int)
    item_features = item_features.rename(columns={"movieId": "raw_item_id"})
    item_features["year"] = item_features["title"].map(extract_year)
    item_features["decade"] = item_features["year"].map(
        lambda year: f"{int(year) // 10 * 10}s" if pd.notna(year) else "unknown"
    )
    split_genres = item_features["genres"].fillna("").str.split("|")
    for column in GENRE_COLUMNS:
        source = column.replace("_", "-").title()
        if column == "sci_fi":
            source = "Sci-Fi"
        elif column == "film_noir":
            source = "Film-Noir"
        elif column == "children":
            source = "Children's"
        item_features[column] = split_genres.map(lambda values, source=source: int(source in values))

    tags = pd.read_csv(tags_path, usecols=["movieId", "tag"])
    tags["tag"] = tags["tag"].astype(str).str.strip().str.lower()
    tag_counts = tags["tag"].value_counts()
    allowed_tags = set(tag_counts[tag_counts >= min_tag_frequency].index)
    tags = tags[tags["tag"].isin(allowed_tags)]
    tag_lists = (
        tags.groupby("movieId")["tag"]
        .agg(lambda values: "|".join(pd.Series(values).value_counts().head(max_tags_per_movie).index))
        .to_dict()
    )
    item_features["tags"] = item_features["raw_item_id"].map(tag_lists).fillna("")
    item_features = item_features.sort_values("item_id").reset_index(drop=True)
    return item_features, {"num_unique_tags_used": int(len(allowed_tags))}


def _frame_to_array(frame: pd.DataFrame) -> np.ndarray:
    return frame[["user_id", "item_id", "timestamp"]].to_numpy(dtype=np.int64)


def _frame_from_arrays(array: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(array, columns=["user_id", "item_id", "timestamp"]).astype(
        {"user_id": np.int32, "item_id": np.int32, "timestamp": np.int64}
    )


def load_movielens_1m(raw_dir: Path, positive_threshold: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ratings_path = raw_dir / "ratings.dat"
    movies_path = raw_dir / "movies.dat"
    users_path = raw_dir / "users.dat"
    if not ratings_path.exists() or not movies_path.exists() or not users_path.exists():
        raise FileNotFoundError("MovieLens 1M files not found. Run scripts/download_movielens.py first.")

    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        names=["raw_user_id", "raw_item_id", "rating", "timestamp"],
        engine="python",
        encoding="latin-1",
    )
    movies = pd.read_csv(
        movies_path,
        sep="::",
        names=["raw_item_id", "title", "genres"],
        engine="python",
        encoding="latin-1",
    )
    users = pd.read_csv(
        users_path,
        sep="::",
        names=["raw_user_id", "gender", "age", "occupation", "zip_code"],
        engine="python",
        encoding="latin-1",
    )

    user_mapping = {raw_id: idx for idx, raw_id in enumerate(sorted(ratings["raw_user_id"].unique()))}
    item_mapping = {raw_id: idx for idx, raw_id in enumerate(sorted(movies["raw_item_id"].unique()))}
    ratings["user_id"] = ratings["raw_user_id"].map(user_mapping).astype(int)
    ratings["item_id"] = ratings["raw_item_id"].map(item_mapping).astype(int)
    ratings["is_positive"] = ratings["rating"] >= positive_threshold
    interactions = ratings[ratings["is_positive"]].copy().reset_index(drop=True)

    item_features = movies.copy()
    item_features["item_id"] = item_features["raw_item_id"].map(item_mapping).astype(int)
    item_features["year"] = item_features["title"].map(extract_year)
    item_features["decade"] = item_features["year"].map(
        lambda year: f"{int(year) // 10 * 10}s" if pd.notna(year) else "unknown"
    )
    for column in GENRE_COLUMNS:
        source = column.replace("_", "-").title()
        if column == "sci_fi":
            source = "Sci-Fi"
        elif column == "film_noir":
            source = "Film-Noir"
        elif column == "children":
            source = "Children's"
        item_features[column] = item_features["genres"].str.split("|").map(
            lambda values, source=source: int(source in values)
        )
    item_features = item_features.sort_values("item_id").reset_index(drop=True)

    raw_stats = {
        "raw_num_users": int(users["raw_user_id"].nunique()),
        "raw_num_movies": int(movies["raw_item_id"].nunique()),
        "raw_num_ratings": int(len(ratings)),
    }
    return interactions, item_features, raw_stats


def extract_year(title: str) -> float:
    match = re.search(r"\((\d{4})\)\s*$", str(title))
    return float(match.group(1)) if match else float("nan")


def temporal_leave_two_out(
    interactions: pd.DataFrame,
    min_train_positives: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    positives = interactions.sort_values(["user_id", "timestamp"])
    train_parts: list[pd.DataFrame] = []
    val_rows: list[pd.Series] = []
    test_rows: list[pd.Series] = []

    for _, user_frame in positives.groupby("user_id", sort=False):
        if len(user_frame) < min_train_positives + 2:
            continue
        test_rows.append(user_frame.iloc[-1])
        val_rows.append(user_frame.iloc[-2])
        train_parts.append(user_frame.iloc[:-2])

    if not train_parts or not val_rows or not test_rows:
        raise RuntimeError("Not enough positive interactions for temporal leave-two-out split.")

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.DataFrame(val_rows).reset_index(drop=True),
        pd.DataFrame(test_rows).reset_index(drop=True),
    )


def dataset_statistics(
    interactions: pd.DataFrame,
    item_features: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    raw_stats: dict,
) -> dict[str, int | float]:
    num_users = int(interactions["user_id"].nunique())
    num_movies = int(item_features["item_id"].nunique())
    positive_count = int(len(interactions))
    return {
        **raw_stats,
        "processed_num_users": num_users,
        "processed_num_movies": num_movies,
        "processed_positive_interactions": positive_count,
        "train_interactions": int(len(train)),
        "val_interactions": int(len(val)),
        "test_interactions": int(len(test)),
        "num_genres": int(sum(item_features[GENRE_COLUMNS].sum() > 0)),
        "sparsity": float(positive_count / max(num_users * num_movies, 1)),
        "avg_positives_per_user": float(positive_count / max(num_users, 1)),
        "avg_positives_per_movie": float(positive_count / max(num_movies, 1)),
    }


def build_seen_items(train: pd.DataFrame) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for row in train.itertuples(index=False):
        seen.setdefault(int(row.user_id), set()).add(int(row.item_id))
    return seen


def genre_matrix(item_features: pd.DataFrame, item_ids: list[int]) -> np.ndarray:
    feature_by_item = item_features.set_index("item_id")[GENRE_COLUMNS]
    matrix = feature_by_item.reindex(item_ids).fillna(0).to_numpy(dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1.0)


def sample_eval_candidates(
    user_id: int,
    target_item: int,
    all_item_ids: list[int],
    seen_items: dict[int, set[int]],
    negative_sample_size: int,
    rng: np.random.Generator,
) -> list[int]:
    blocked = set(seen_items.get(user_id, set()))
    blocked.add(target_item)
    negatives = [item_id for item_id in all_item_ids if item_id not in blocked]
    if negative_sample_size and len(negatives) > negative_sample_size:
        negatives = rng.choice(negatives, size=negative_sample_size, replace=False).tolist()
    return [target_item, *negatives]
