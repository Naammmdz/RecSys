from __future__ import annotations

import csv
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
RECBOLE_DIR = ROOT / "data" / "recbole"
PROJECT_RAW_DIR = ROOT.parents[1] / "data" / "raw"

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
AMAZON_BEAUTY_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Beauty.csv"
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


def prepare_amazon_beauty() -> None:
    source = RAW_DIR / "amazon-beauty" / "ratings_Beauty.csv"
    out_dir = RECBOLE_DIR / "amazon-beauty"
    output = out_dir / "amazon-beauty.inter"

    if output.exists() and output.stat().st_size > 0:
        return

    download(AMAZON_BEAUTY_URL, source)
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


def main() -> None:
    prepare_ml1m()
    prepare_amazon_beauty()


if __name__ == "__main__":
    main()
