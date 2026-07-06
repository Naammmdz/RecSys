from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PO_LIT_SCRIPTS = ROOT / "external" / "PaperOrchestra" / "skills" / "literature-review-agent" / "scripts"
PYTHON = sys.executable


def run_json(args: list[str]) -> dict:
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def run_text(args: list[str]) -> str:
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def verify_candidates(workspace: Path, cutoff: str, sleep_seconds: float) -> None:
    deduped_path = workspace / "deduped_candidates.json"
    raw_pool_path = workspace / "raw_pool.json"
    citation_pool_path = workspace / "citation_pool.json"
    refs_path = workspace / "refs.bib"

    subprocess.run(
        [
            PYTHON,
            str(PO_LIT_SCRIPTS / "pre_dedup_candidates.py"),
            "--in",
            str(workspace / "raw_candidates.json"),
            "--out",
            str(deduped_path),
        ],
        check=True,
    )

    candidates_obj = json.loads(deduped_path.read_text())
    papers = []
    for index, candidate in enumerate(candidates_obj["candidates"], start=1):
        title = candidate["title"]
        print(f"[{index}/{len(candidates_obj['candidates'])}] S2 verify: {title}")
        response = run_json(
            [
                PYTHON,
                str(PO_LIT_SCRIPTS / "s2_search.py"),
                "--query",
                title,
                "--limit",
                "5",
                "--fields",
                "paperId,title,abstract,year,authors,venue,externalIds,citationCount,url",
            ]
        )
        data = response.get("data") or []
        if not data:
            print(f"  skip: no Semantic Scholar result for {title}")
            continue
        found = data[0]
        score_text = run_text(
            [
                PYTHON,
                str(PO_LIT_SCRIPTS / "levenshtein_match.py"),
                "--candidate",
                title,
                "--found",
                found.get("title") or "",
            ]
        )
        match_score = int(score_text.splitlines()[-1].strip().split()[0])
        year = found.get("year")
        if match_score < 70 or not year or int(year) > 2026 or not found.get("abstract"):
            print(
                f"  skip: match={match_score}, year={year}, abstract={bool(found.get('abstract'))}"
            )
            continue
        found["match_score"] = match_score
        found["discovered_for"] = candidate.get("discovered_for", [])
        papers.append(found)
        time.sleep(sleep_seconds)

    raw_pool_path.write_text(json.dumps({"papers": papers}, indent=2, ensure_ascii=False))
    subprocess.run(
        [
            PYTHON,
            str(PO_LIT_SCRIPTS / "dedupe_by_id.py"),
            "--in",
            str(raw_pool_path),
            "--out",
            str(citation_pool_path),
            "--cutoff",
            cutoff,
        ],
        check=True,
    )
    subprocess.run(
        [
            PYTHON,
            str(PO_LIT_SCRIPTS / "validate_pool.py"),
            "--pool",
            str(citation_pool_path),
            "--fix",
        ],
        check=True,
    )
    subprocess.run(
        [
            PYTHON,
            str(PO_LIT_SCRIPTS / "bibtex_format.py"),
            "--pool",
            str(citation_pool_path),
            "--out",
            str(refs_path),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=ROOT / "paper_orchestra_workspace")
    parser.add_argument("--cutoff", default="2026-06-01")
    parser.add_argument("--sleep-seconds", type=float, default=1.1)
    args = parser.parse_args()
    verify_candidates(args.workspace, args.cutoff, args.sleep_seconds)


if __name__ == "__main__":
    main()
