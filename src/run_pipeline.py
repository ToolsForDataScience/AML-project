"""Run the whole pipeline for one or more months: data, clustering, LSH, and anomaly scores.

Steps whose output already exists are skipped, so this is safe to rerun. Later
months reuse November's category mapping, as Person 1's guide requires.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.common import PROCESSED, ROOT
from src.evaluate_ranking import DEVELOPMENT_MONTH, EVALUATION_MONTHS
from src.prepare_development import prepare
from src.run_clustering import run as run_clustering
from src.run_lsh import run as run_lsh
from src.score_communities import score_month


def run_pipeline(month: str, csv_path: Path, processed: Path) -> dict:
    folder = processed / month
    done = []
    if not (folder / "manifest.json").exists():
        mapping = None if month == DEVELOPMENT_MONTH else processed / DEVELOPMENT_MONTH / "category_mapping.json"
        if mapping is not None and not mapping.exists():
            raise FileNotFoundError(f"Run {DEVELOPMENT_MONTH} first: later months reuse its {mapping.name}")
        prepare(csv_path, month, folder, mapping)
        done.append("prepare")
    if not (folder / "clustering").exists():
        run_clustering(folder, folder / "clustering")
        done.append("clustering")
    if not (folder / "lsh").exists():
        run_lsh(folder, folder / "lsh")
        done.append("lsh")
    if not (folder / "scores").exists():
        score_month(folder, folder / "scores")
        done.append("scores")
    return {"month": month, "ran": done or "nothing: all outputs exist",
            "report": str(folder / "scores" / "top_groups.md")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", nargs="+", default=[DEVELOPMENT_MONTH, *EVALUATION_MONTHS],
                        help="Calendar months, YYYY-MM; default: the development and evaluation months")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "SAML-D.csv")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    for month in args.month:
        print(json.dumps(run_pipeline(month, args.csv, args.processed_dir), indent=2), flush=True)


if __name__ == "__main__":
    main()
