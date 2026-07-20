from __future__ import annotations

import csv
import gzip
import json
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RECBOLE_DIR = ROOT / "data" / "recbole"
PROJECT_RAW_DIR = ROOT.parents[1] / "data" / "raw"

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
AMAZON_BEAUTY_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Beauty.csv"
)
AMAZON_BEAUTY_META_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz"
)
AMAZON_DIGITAL_MUSIC_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Digital_Music.csv"
)
AMAZON_DIGITAL_MUSIC_META_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Digital_Music.json.gz"
)
# LightGCN-processed Gowalla (already ~10-core). We merge train+test into one
# interaction file and let RecBole apply the same RS 80/10/10 protocol as the
# other datasets for a fair applied benchmark.
GOWALLA_TRAIN_URL = (
    "https://huggingface.co/datasets/reczoo/Gowalla_m1/resolve/main/train.txt"
)
GOWALLA_TEST_URL = (
    "https://huggingface.co/datasets/reczoo/Gowalla_m1/resolve/main/test.txt"
)
GOWALLA_TRAIN_FALLBACK = (
    "https://raw.githubusercontent.com/kuandeng/LightGCN/master/Data/gowalla/train.txt"
)
GOWALLA_TEST_FALLBACK = (
    "https://raw.githubusercontent.com/kuandeng/LightGCN/master/Data/gowalla/test.txt"
)


def download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {destination}")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "600",
            "--output",
            str(destination),
            url,
        ],
        check=True,
    )


def download_with_fallback(urls: list[str], destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    last_error: Exception | None = None
    for url in urls:
        try:
            download(url, destination)
            return
        except Exception as exc:  # noqa: BLE001 — try next mirror
            last_error = exc
            if destination.exists():
                destination.unlink()
    raise RuntimeError(f"Failed to download {destination}: {last_error}")


def _parse_gowalla_line(line: str) -> tuple[str, list[str]]:
    parts = line.strip().split()
    if not parts:
        raise ValueError("empty gowalla line")
    user_id = parts[0]
    item_ids = parts[1:]
    return user_id, item_ids


def prepare_gowalla() -> None:
    """Convert LightGCN-processed Gowalla train+test into a RecBole .inter file.

    Interactions are already 10-core filtered. Timestamps are synthetic
    (monotonic per-user) so RecBole's temporal order (TO) remains well-defined
    even though the original processed split has no timestamps.
    """
    raw_dir = RAW_DIR / "gowalla"
    train_path = raw_dir / "train.txt"
    test_path = raw_dir / "test.txt"
    out_dir = RECBOLE_DIR / "gowalla"
    output = out_dir / "gowalla.inter"

    if output.exists() and output.stat().st_size > 0:
        return

    download_with_fallback([GOWALLA_TRAIN_URL, GOWALLA_TRAIN_FALLBACK], train_path)
    download_with_fallback([GOWALLA_TEST_URL, GOWALLA_TEST_FALLBACK], test_path)

    pairs: list[tuple[str, str]] = []
    for path in (train_path, test_path):
        with path.open("r", encoding="utf-8") as src:
            for line in src:
                if not line.strip():
                    continue
                user_id, item_ids = _parse_gowalla_line(line)
                for item_id in item_ids:
                    pairs.append((user_id, item_id))

    # Deduplicate while keeping first occurrence order for stable timestamps.
    seen: set[tuple[str, str]] = set()
    unique_pairs: list[tuple[str, str]] = []
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        unique_pairs.append(pair)

    out_dir.mkdir(parents=True, exist_ok=True)
    user_counters: Counter[str] = Counter()
    with output.open("w", encoding="utf-8", newline="") as dst:
        dst.write("user_id:token\titem_id:token\trating:float\ttimestamp:float\n")
        for user_id, item_id in unique_pairs:
            user_counters[user_id] += 1
            # Synthetic timestamp: order of appearance within each user.
            timestamp = float(user_counters[user_id])
            dst.write(f"{user_id}\t{item_id}\t1.0\t{timestamp}\n")

    users = {u for u, _ in unique_pairs}
    items = {i for _, i in unique_pairs}
    print(
        f"wrote {output} interactions={len(unique_pairs)} "
        f"users={len(users)} items={len(items)}"
    )


def prepare_ml1m() -> None:
    archive = RAW_DIR / "ml-1m.zip"
    extract_dir = RAW_DIR / "ml-1m"
    source = extract_dir / "ml-1m" / "ratings.dat"
    project_source = PROJECT_RAW_DIR / "ml-1m" / "ratings.dat"
    out_dir = RECBOLE_DIR / "ml-1m"
    output = out_dir / "ml-1m.inter"

    if output.exists() and output.stat().st_size > 0:
        return

    if project_source.exists():
        source = project_source
    else:
        download(ML_1M_URL, archive)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    kept = 0
    with source.open("r", encoding="latin-1") as src, output.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        dst.write("user_id:token\titem_id:token\trating:float\ttimestamp:float\n")
        for line in src:
            total += 1
            user_id, item_id, rating, timestamp = line.rstrip("\n").split("::")
            if float(rating) < 4.0:
                continue
            kept += 1
            dst.write(f"{user_id}\t{item_id}\t{rating}\t{timestamp}\n")
    print(f"wrote {output} raw_interactions={total} implicit_positive_interactions={kept}")


def _prepare_amazon_ratings(
    *,
    dataset_name: str,
    ratings_url: str,
    ratings_filename: str,
) -> Path:
    source = RAW_DIR / dataset_name / ratings_filename
    out_dir = RECBOLE_DIR / dataset_name
    output = out_dir / f"{dataset_name}.inter"

    if output.exists() and output.stat().st_size > 0:
        return output

    download(ratings_url, source)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    kept = 0
    with source.open("r", encoding="utf-8", newline="") as src, output.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.reader(src)
        dst.write("user_id:token\titem_id:token\trating:float\ttimestamp:float\n")
        for user_id, item_id, rating, timestamp in reader:
            total += 1
            if float(rating) < 4.0:
                continue
            kept += 1
            dst.write(f"{user_id}\t{item_id}\t{rating}\t{timestamp}\n")
    print(f"wrote {output} raw_interactions={total} implicit_positive_interactions={kept}")
    return output


def _normalize_category_token(token: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", token.strip().lower()).strip("_")
    return cleaned


def _categories_from_meta_obj(obj: dict, root_skip: set[str]) -> set[str]:
    raw = obj.get("categories") or []
    tokens: set[str] = set()
    paths = raw if isinstance(raw, list) else []
    for path in paths:
        if not isinstance(path, (list, tuple)) or not path:
            continue
        parts: list[str] = []
        for part in path:
            if not isinstance(part, str) or not part.strip():
                continue
            token = _normalize_category_token(part)
            if not token or token in root_skip:
                continue
            parts.append(token)
        if not parts:
            continue
        # Keep leaf (+ parent when available) for compact evidence/diversity sets.
        tokens.add(parts[-1])
        if len(parts) >= 2:
            tokens.add(parts[-2])
    return tokens


def prepare_amazon_item_categories(
    *,
    dataset_name: str,
    meta_url: str,
    meta_filename: str,
    root_skip: set[str],
) -> Path:
    """Parse McAuley meta JSON.gz into a compact asin -> category tokens cache."""
    meta_path = RAW_DIR / dataset_name / meta_filename
    cache_path = RECBOLE_DIR / dataset_name / f"{dataset_name}.categories.json"
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path

    download(meta_url, meta_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, list[str]] = {}
    with gzip.open(meta_path, "rt", encoding="utf-8", errors="ignore") as src:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                try:
                    obj = eval(line)  # McAuley legacy single-quote JSON
                except Exception:
                    continue
            asin = obj.get("asin")
            if not asin:
                continue
            cats = _categories_from_meta_obj(obj, root_skip)
            if cats:
                mapping[str(asin)] = sorted(cats)

    cache_path.write_text(json.dumps(mapping), encoding="utf-8")
    print(f"wrote {cache_path} items_with_categories={len(mapping)}")
    return cache_path


def prepare_amazon_beauty() -> None:
    _prepare_amazon_ratings(
        dataset_name="amazon-beauty",
        ratings_url=AMAZON_BEAUTY_URL,
        ratings_filename="ratings_Beauty.csv",
    )
    prepare_amazon_item_categories(
        dataset_name="amazon-beauty",
        meta_url=AMAZON_BEAUTY_META_URL,
        meta_filename="meta_Beauty.json.gz",
        root_skip={"beauty"},
    )


def prepare_amazon_digital_music() -> None:
    _prepare_amazon_ratings(
        dataset_name="amazon-digital-music",
        ratings_url=AMAZON_DIGITAL_MUSIC_URL,
        ratings_filename="ratings_Digital_Music.csv",
    )
    prepare_amazon_item_categories(
        dataset_name="amazon-digital-music",
        meta_url=AMAZON_DIGITAL_MUSIC_META_URL,
        meta_filename="meta_Digital_Music.json.gz",
        root_skip={"digital_music", "music"},
    )


def main() -> None:
    prepare_ml1m()
    prepare_amazon_beauty()
    prepare_amazon_digital_music()
    prepare_gowalla()


if __name__ == "__main__":
    main()
