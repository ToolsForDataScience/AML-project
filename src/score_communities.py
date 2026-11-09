"""Isolation Forest anomaly scores for one month's groups, and ranked lists for an analyst.

Isolation Forest (Liu, Ting and Zhou, 2008) isolates points with random splits.
Anomalies are few and different, so they are isolated after fewer splits. The
score s(x, n) = 2^(-E[h(x)] / c(n)) is near 1 for anomalies and at most about
0.5 for normal points. No labels are read. All settings below were fixed on the
development month before any evaluation month was scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import sklearn
from sklearn.ensemble import IsolationForest

from src.features import GROUP_FEATURES, HOME_CURRENCY, account_table, group_table, matrix, transaction_sides
from src.run_clustering import ROOT

LEVEL = "subcommunity"
N_ESTIMATORS = 200
MAX_SAMPLES = 256  # Liu et al.'s default subsample size
SEED = 0
REPORT_GROUPS = 20


def isolation_scores(features: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Liu et al.'s anomaly score s(x, n); scikit-learn's score_samples returns its negative."""
    forest = IsolationForest(n_estimators=N_ESTIMATORS, max_samples=MAX_SAMPLES, random_state=seed)
    return -forest.fit(features).score_samples(features)


def unusual_features(table: pl.DataFrame, features: tuple[str, ...], top: int = 3) -> list[str]:
    """The features whose value is most extreme among all groups, as a short explanation."""
    data = matrix(table, features)
    percentile = (pl.DataFrame(data, schema=list(features), orient="row")
                  .select(pl.all().rank("average") / len(data)).to_numpy())
    order = np.argsort(-np.abs(percentile - 0.5), axis=1, kind="stable")[:, :top]
    raw = table.select(pl.col(list(features)).cast(pl.Float64)).to_numpy()
    reasons = []
    for row, columns in enumerate(order):
        parts = []
        for column in columns:
            p, value = percentile[row, column], raw[row, column]
            side = f"top {100 * (1 - p):.2g}%" if p >= 0.5 else f"bottom {100 * p:.2g}%"
            parts.append(f"{features[column]} {'high' if p >= 0.5 else 'low'} ({value:.3g}, {side})")
        reasons.append("; ".join(parts))
    return reasons


def rank_accounts(accounts: pl.DataFrame, groups: pl.DataFrame, level: str) -> pl.DataFrame:
    """Accounts in group order; inside a group, intermediaries (high betweenness) come first."""
    return (accounts.join(groups.select(level, "group_rank", "anomaly_score"), on=level)
            .sort(["anomaly_score", "betweenness", "account"], descending=[True, True, False])
            .with_row_index("rank", offset=1)
            .with_columns(
                intermediary=(pl.col("bridge_edges") > 0)
                | ((pl.col("betweenness") > 0) & (pl.col("betweenness") == pl.col("betweenness").max().over(level))),
                behaves_alike=pl.col("lsh_partners").fill_null(0) > 0))


def report(groups: pl.DataFrame, accounts: pl.DataFrame, level: str, month: str, count: int) -> str:
    lines = [f"# Most unusual {level} groups, {month}", "",
             f"Ranked by Isolation Forest anomaly score (near 1 = easy to isolate). "
             f"{groups.height:,} groups were scored. No labels were used.", ""]
    for group in groups.head(count).iter_rows(named=True):
        members = accounts.filter(pl.col(level) == group[level])
        lines += [f"## {group['group_rank']}. {level.capitalize()} {group[level]}: score {group['anomaly_score']:.3f}", "",
                  f"- {group['size']} accounts, in a component of {group['component_size']}; "
                  f"{group['transactions']} transactions",
                  f"- Most unusual: {group['unusual_features']}"]
        intermediaries = members.filter(pl.col("intermediary")).sort("betweenness", descending=True).head(5)
        if intermediaries.height:
            lines.append("- Intermediaries: " + ", ".join(
                f"{row['account']} (betweenness {row['betweenness']:.0f}, "
                f"{row['bridge_edges']} bridge edge{'' if row['bridge_edges'] == 1 else 's'})"
                for row in intermediaries.iter_rows(named=True)))
        alike = (members.filter(pl.col("behaves_alike")).group_by("lsh_group")
                 .agg(pl.col("account").sort()).sort("lsh_group"))
        for row in alike.iter_rows(named=True):
            lines.append(f"- Behave alike (LSH group {row['lsh_group']}): {', '.join(row['account'])}")
        shown = members.sort("betweenness", descending=True)["account"].head(15).to_list()
        more = f" and {members.height - len(shown)} more" if members.height > len(shown) else ""
        lines += [f"- Accounts: {', '.join(shown)}{more}", ""]
    return "\n".join(lines)


def score_month(folder: Path, output_dir: Path | None = None, level: str = LEVEL) -> dict:
    output_dir = output_dir or folder / "scores"
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; choose another --output-dir")
    started = time.perf_counter()
    sides = transaction_sides(folder)
    accounts = account_table(folder, sides)
    groups = group_table(folder, level, accounts, sides)
    feature_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores = isolation_scores(matrix(groups, GROUP_FEATURES))
    forest_seconds = time.perf_counter() - started
    groups = (groups.with_columns(anomaly_score=pl.Series(scores),
                                  unusual_features=pl.Series(unusual_features(groups, GROUP_FEATURES)))
              .sort(["anomaly_score", level], descending=[True, False])
              .with_row_index("group_rank", offset=1))
    ranking = rank_accounts(accounts, groups, level)
    month = json.loads((folder / "manifest.json").read_text()).get("development_month", folder.name)
    manifest = {
        "input_folder": folder.name, "level": level, "groups": groups.height, "accounts": ranking.height,
        "features": list(GROUP_FEATURES),
        "isolation_forest": {"n_estimators": N_ESTIMATORS, "max_samples": MAX_SAMPLES, "random_state": SEED},
        "amount_policy": f"Amount features use {HOME_CURRENCY} payments only",
        "score_quantiles": {str(q): float(np.quantile(scores, q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "runtime_seconds": {"features": round(feature_seconds, 2), "isolation_forest": round(forest_seconds, 2)},
        "versions": {"polars": pl.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    output_dir.mkdir(parents=True)
    groups.write_parquet(output_dir / "group_scores.parquet")
    ranking.write_parquet(output_dir / "account_ranking.parquet")
    (output_dir / "top_groups.md").write_text(report(groups, ranking, level, month, REPORT_GROUPS) + "\n",
                                              encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    folder = args.input_dir or ROOT / "data" / "processed" / args.month
    print(json.dumps(score_month(folder, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
