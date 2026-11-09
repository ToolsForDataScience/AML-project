"""Run the whole pipeline for one month: data, clustering, LSH, and anomaly scores.

Steps whose output already exists are skipped, so this is safe to rerun. Later
months reuse November's category mapping, as Person 1's guide requires.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.prepare_development import prepare
from src.run_clustering import ROOT, run as run_clustering
from src.run_lsh import run as run_lsh
from src.score_communities import score_month

MAPPING_MONTH = "2022-11"


def run_pipeline(month: str, csv_path: Path, processed: Path) -> dict:
    folder = processed / month
    done = {}
    if not (folder / "manifest.json").exists():
        mapping = processed / MAPPING_MONTH / "category_mapping.json"
        prepare(csv_path, month, folder, mapping if month != MAPPING_MONTH and mapping.exists() else None)
        done["prepare"] = True
    if not (folder / "clustering").exists():
        run_clustering(folder, folder / "clustering")
        done["clustering"] = True
    if not (folder / "lsh").exists():
        run_lsh(folder, folder / "lsh")
        done["lsh"] = True
    if not (folder / "scores").exists():
        score_month(folder, folder / "scores")
        done["scores"] = True
    return {"month": month, "ran": sorted(done) or "nothing: all outputs exist",
            "report": str(folder / "scores" / "top_groups.md")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True, help="Calendar month, YYYY-MM")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "SAML-D.csv")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.month, args.csv, args.processed_dir), indent=2))


if __name__ == "__main__":
    main()
