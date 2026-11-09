"""Compare the unsupervised ranking with baselines and a supervised model on held-out months.

November 2022 is the development month: every setting was fixed on it, and the
supervised model is trained on its labels. December 2022 to July 2023 are the
evaluation months; October and August are partial and left out. Each month must
first be prepared with prepare_development (reusing the November category map),
run_clustering and run_lsh.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from src.evaluate_lsh import account_labels
from src.evaluation import ranking_metrics, random_metrics, typology_recall
from src.features import (ACCOUNT_FEATURES, BEHAVIOUR, GROUP_FEATURES, SIMILARITY, STRUCTURE, account_table,
                          group_table, matrix, transaction_sides)
from src.run_clustering import ROOT
from src.score_communities import LEVEL, isolation_scores, rank_accounts

DEVELOPMENT_MONTH = "2022-11"
EVALUATION_MONTHS = ("2022-12", "2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06", "2023-07")
SIZES = (100, 500, 1000, 2000)
TYPOLOGY_K = 1000
MAIN = "IF on subcommunities (main)"
SUPERVISED = "Gradient boosting (supervised)"
# Group variants: the main model, the other level, and ablations by feature source.
GROUP_METHODS = {
    MAIN: (LEVEL, GROUP_FEATURES),
    "IF on communities": ("community", GROUP_FEATURES),
    "IF, structure only": (LEVEL, STRUCTURE),
    "IF, structure + LSH": (LEVEL, STRUCTURE + SIMILARITY),
    "IF, behaviour only": (LEVEL, BEHAVIOUR),
}
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8981"
INK, MUTED, GRID = "#1a1a19", "#5f5e58", "#e4e3dd"


def order(accounts: pl.DataFrame, score) -> np.ndarray:
    """Accounts by score, highest first; ties broken by account ID, which carries no signal."""
    return (accounts.select("account").with_columns(score=pl.Series(np.asarray(score, float)))
            .sort(["score", "account"], descending=[True, False])["account"].to_numpy())


def group_order(accounts: pl.DataFrame, groups: pl.DataFrame, level: str, features) -> tuple[np.ndarray, pl.DataFrame]:
    scored = (groups.with_columns(anomaly_score=pl.Series(isolation_scores(matrix(groups, features))))
              .sort(["anomaly_score", level], descending=[True, False]).with_row_index("group_rank", offset=1))
    return rank_accounts(accounts, scored, level)["account"].to_numpy(), scored


def train_supervised(folder: Path) -> HistGradientBoostingClassifier:
    accounts = account_table(folder)
    suspicious = accounts["account"].is_in(account_labels(folder)["account"].implode()).to_numpy()
    model = HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0)
    return model.fit(matrix(accounts, ACCOUNT_FEATURES), suspicious)


def evaluate_month(folder: Path, model: HistGradientBoostingClassifier | None) -> tuple[list[dict], list[dict]]:
    sides = transaction_sides(folder)
    accounts = account_table(folder, sides)
    labels = account_labels(folder)
    suspicious = set(labels["account"])
    rankings = {
        "Degree": order(accounts, accounts["out_degree"] + accounts["in_degree"]),
        "Betweenness": order(accounts, accounts["betweenness"]),
        "IF on accounts": order(accounts, isolation_scores(matrix(accounts, ACCOUNT_FEATURES))),
    }
    group_metrics, seconds = {}, {}
    tables = {level: group_table(folder, level, accounts, sides) for level in ("community", "subcommunity")}
    for name, (level, features) in GROUP_METHODS.items():
        started = time.perf_counter()
        rankings[name], scored = group_order(accounts, tables[level], level, features)
        seconds[name] = time.perf_counter() - started
        hit_groups = accounts.filter(pl.col("account").is_in(list(suspicious)))[level].unique()
        holds = scored[level].is_in(hit_groups.implode()).to_numpy()
        group_metrics[name] = {f"group_precision@{k}": float(holds[:k].mean()) for k in (50, 100)}
    if model is not None:
        rankings[SUPERVISED] = order(accounts, model.predict_proba(matrix(accounts, ACCOUNT_FEATURES))[:, 1])
    month = folder.name
    rows = [{"month": month, "method": "Random (expected)",
             **random_metrics(accounts.height, len(suspicious), SIZES)}]
    typologies = [{"month": month, "method": "Random (expected)", "typology": typology,
                   "accounts": group.height, "recall": TYPOLOGY_K / accounts.height}
                  for (typology,), group in labels.group_by("typology", maintain_order=True)]
    counts = dict(labels.group_by("typology").len().iter_rows())
    for name, ranking in rankings.items():
        rows.append({"month": month, "method": name, **ranking_metrics(ranking, suspicious, SIZES),
                     **group_metrics.get(name, {}), "seconds": seconds.get(name)})
        typologies += [{"month": month, "method": name, "typology": typology, "accounts": counts[typology],
                        "recall": recall} for typology, recall in typology_recall(ranking, labels, TYPOLOGY_K).items()]
    for row in rows:
        row.update(accounts=accounts.height, suspicious=len(suspicious))
    return rows, typologies


def plot_methods(summary: pl.DataFrame, path: Path) -> None:
    data = summary.sort("precision@1000_mean")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, constrained_layout=True)
    colors = [ORANGE if name == MAIN else GREY if name == SUPERVISED else BLUE for name in data["method"]]
    for axis, metric, title in zip(axes, ("precision@1000", "recall@1000"),
                                   ("Precision in the top 1,000 accounts", "Recall in the top 1,000 accounts")):
        mean, sd = data[f"{metric}_mean"].to_numpy(), data[f"{metric}_std"].to_numpy()
        axis.barh(data["method"], mean, xerr=sd, color=colors, height=0.66,
                  error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
        for y, value in enumerate(mean):
            axis.text(value + sd[y] + 0.01, y, f"{value:.2f}", va="center", fontsize=8, color=INK)
        axis.set_xlim(0, 1)
        axis.set_title(title, loc="left", fontsize=10, color=INK)
        axis.set_xlabel("Mean over 8 evaluation months; bars show ± 1 SD", color=MUTED)
        axis.grid(axis="x", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.tick_params(colors=MUTED)
    figure.savefig(path, dpi=160)


def plot_typologies(typologies: pl.DataFrame, path: Path, methods: list[str]) -> None:
    data = (typologies.filter(pl.col("method").is_in(methods))
            .group_by("method", "typology").agg(pl.col("recall").mean(), pl.col("accounts").sum()))
    names = (data.group_by("typology").agg(pl.col("accounts").first()).sort("accounts")["typology"].to_list())
    figure, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 5.4), sharey=True,
                                constrained_layout=True)
    for axis, method in zip(axes, methods):
        part = dict(data.filter(pl.col("method") == method).select("typology", "recall").iter_rows())
        axis.barh(names, [part.get(name, 0.0) for name in names], color=ORANGE if method == MAIN else BLUE,
                  height=0.7)
        axis.set_xlim(0, 1)
        axis.set_title(method, loc="left", fontsize=9, color=INK)
        axis.set_xlabel("Recall in top 1,000", color=MUTED)
        axis.grid(axis="x", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.tick_params(colors=MUTED)
    figure.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "evaluation")
    args = parser.parse_args()
    processed = ROOT / "data" / "processed"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = train_supervised(processed / DEVELOPMENT_MONTH)
    rows, typologies = [], []
    for month, split in [(DEVELOPMENT_MONTH, "development"), *[(m, "evaluation") for m in EVALUATION_MONTHS]]:
        # The supervised model is trained on November, so it is only scored on held-out months.
        month_rows, month_typologies = evaluate_month(processed / month, model if split == "evaluation" else None)
        rows += [{"split": split, **row} for row in month_rows]
        typologies += [{"split": split, **row} for row in month_typologies]
        print(month, "done", flush=True)
    metrics = pl.DataFrame(rows, infer_schema_length=None)
    typology_table = pl.DataFrame(typologies, infer_schema_length=None)
    numeric = [c for c in metrics.columns if c not in ("split", "month", "method") and metrics[c].dtype.is_numeric()]
    summary = (metrics.filter(pl.col("split") == "evaluation").group_by("method")
               .agg(*[pl.col(c).mean().alias(f"{c}_mean") for c in numeric],
                    *[pl.col(c).std().alias(f"{c}_std") for c in numeric])
               .sort("precision@1000_mean", descending=True))
    metrics.write_csv(args.output_dir / "metrics.csv")
    typology_table.write_csv(args.output_dir / "typologies.csv")
    summary.write_csv(args.output_dir / "summary.csv")
    plot_methods(summary, ROOT / "docs" / "evaluation_methods.png")
    plot_typologies(typology_table.filter(pl.col("split") == "evaluation"), ROOT / "docs" / "evaluation_typologies.png",
                    [MAIN, "IF on accounts", "Betweenness", SUPERVISED])
    (args.output_dir / "settings.json").write_text(json.dumps({
        "development_month": DEVELOPMENT_MONTH, "evaluation_months": EVALUATION_MONTHS, "sizes": SIZES,
        "typology_k": TYPOLOGY_K, "group_methods": {k: [v[0], list(v[1])] for k, v in GROUP_METHODS.items()},
        "account_features": list(ACCOUNT_FEATURES)}, indent=2) + "\n")
    print(summary.select("method", *[f"{m}_mean" for m in ("precision@100", "precision@1000", "recall@1000",
                                                            "average_precision", "accounts_for_half_recall")]))


if __name__ == "__main__":
    main()
