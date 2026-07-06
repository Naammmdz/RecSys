from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path


URLS = {
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-32m": "https://files.grouplens.org/datasets/movielens/ml-32m.zip",
}
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(URLS), default="ml-32m")
    args = parser.parse_args()
    dataset = args.dataset
    url = URLS[dataset]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / f"{dataset}.zip"
    target_dir = RAW_DIR / dataset
    marker = "ratings.csv" if dataset == "ml-32m" else "ratings.dat"
    if target_dir.exists() and (target_dir / marker).exists():
        print(f"{dataset} already exists at {target_dir}")
        return
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=240) as response, zip_path.open("wb") as output:
        shutil.copyfileobj(response, output)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(RAW_DIR)
    print(f"Extracted {dataset} to {target_dir}")


if __name__ == "__main__":
    main()
