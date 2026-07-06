from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "ml-100k" / "u.data"
OUT_DIR = ROOT / "data" / "recbole" / "ml-100k-positive"
OUT = OUT_DIR / "ml-100k-positive.inter"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    kept = 0
    with RAW.open("r", encoding="utf-8") as src, OUT.open("w", encoding="utf-8") as dst:
        dst.write("user_id:token\titem_id:token\trating:float\ttimestamp:float\n")
        for line in src:
            total += 1
            user_id, item_id, rating, timestamp = line.strip().split("\t")
            if float(rating) < 4.0:
                continue
            kept += 1
            dst.write(f"{user_id}\t{item_id}\t{rating}\t{timestamp}\n")
    print(f"wrote {OUT}")
    print(f"raw_interactions={total} implicit_positive_interactions={kept}")


if __name__ == "__main__":
    main()
