"""Evaluation only: how communities, betweenness and cycles relate to the laundering labels.

Labels are joined after run_clustering has finished and are never used by it.
This reads labels.parquet from one month's folder, so it runs on the development
month only: do not tune anything on labels from an evaluation month.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from src.evaluate_lsh import account_labels
from src.run_clustering import ROOT

LEVELS = {"community": "communities.parquet", "subcommunity": "subcommunities.parquet"}
ACCOUNT_SCORES = ("degree", "betweenness", "betweenness_norm", "bridge_edges", "reciprocal_partners", "long_cycles")
GROUP_FEATURES = ("size", "component_size", "density", "hub_share", "cycle_rank", "reciprocal_pairs", "long_cycles",
                  "max_betweenness", "max_betweenness_norm", "external_edges", "component_modularity")


def group_concentration(accounts: pl.DataFrame, level: str) -> dict:
    """How tightly suspicious accounts gather in the groups of one level."""
    groups = accounts.group_by(level).agg(size=pl.len(), suspicious=pl.col("suspicious").sum())
    hit = groups.filter(pl.col("suspicious") > 0).with_columns(share=pl.col("suspicious") / pl.col("size"))
    total = int(groups["suspicious"].sum())
    return {
        "groups": groups.height,
        "groups_with_suspicious": hit.height,
        "accounts_in_those_groups": int(hit["size"].sum()),
        "precision_if_all_their_accounts_flagged": total / int(hit["size"].sum()),
        "median_suspicious_share": float(hit["share"].median()),
        "groups_with_majority_suspicious": hit.filter(pl.col("share") >= 0.5).height,
        "suspicious_in_majority_groups": int(hit.filter(pl.col("share") >= 0.5)["suspicious"].sum()),
    }


def ranking(accounts: pl.DataFrame, score: str, sizes: tuple[int, ...]) -> dict:
    """Precision and recall at k. Ties are broken by account, which carries no signal."""
    ordered = accounts.sort([score, "account"], descending=[True, False])["suspicious"].to_numpy()
    positive = int((accounts[score] > 0).sum())
    total = int(ordered.sum())
    # Past the accounts with a positive score the order is only the tie-break.
    return {"accounts_with_score_above_0": positive,
            "all_above_0": {"precision": float(ordered[:positive].mean()) if positive else None,
                            "recall": float(ordered[:positive].sum() / total)},
            **{f"at_{k}": {"precision": float(ordered[:k].mean()), "recall": float(ordered[:k].sum() / total)}
               for k in sizes if k <= positive}}


def split_components(accounts: pl.DataFrame) -> dict:
    """Treat "per-component Louvain splits this component" as a label-free flag."""
    components = accounts.group_by("component").agg(
        groups=pl.col("subcommunity").n_unique(), size=pl.len(), suspicious=pl.col("suspicious").sum())
    split = components.filter(pl.col("groups") > 1)
    return {
        "components": components.height,
        "components_split": split.height,
        "components_with_suspicious": components.filter(pl.col("suspicious") > 0).height,
        "split_with_suspicious": split.filter(pl.col("suspicious") > 0).height,
        "accounts_in_split": int(split["size"].sum()),
        "suspicious_in_split": int(split["suspicious"].sum()),
    }


def typology_table(accounts: pl.DataFrame, labels: pl.DataFrame, top: int) -> list[dict]:
    """Share of each typology's accounts with each structural signal; top is the size of the ranking."""
    in_top = accounts.sort(["betweenness", "account"], descending=[True, False]).head(top)["account"]
    joined = labels.join(accounts, on="account").with_columns(in_top=pl.col("account").is_in(in_top.implode()))
    return (joined.group_by("typology").agg(
                accounts=pl.len(),
                median_component_size=pl.col("component_size").median(),
                top_betweenness=pl.col("in_top").mean(),
                in_split_component=pl.col("component_split").mean(),
                top_betweenness_in_subcommunity=pl.col("is_top_betweenness").mean(),
                non_leaf=(pl.col("betweenness") > 0).mean(),
                bridge=(pl.col("bridge_edges") > 0).mean(),
                reciprocal=(pl.col("reciprocal_partners") > 0).mean(),
                long_cycle=(pl.col("long_cycles") > 0).mean())
            .sort("accounts", descending=True).to_dicts())


def evaluate(folder: Path, clustering_dir: Path, sizes: tuple[int, ...] = (100, 760, 5000)) -> dict:
    labels = account_labels(folder)
    suspicious = labels["account"].unique()
    tops = pl.read_parquet(clustering_dir / LEVELS["subcommunity"], columns=["top_betweenness_account"])
    accounts = pl.read_parquet(clustering_dir / "node_communities.parquet").with_columns(
        suspicious=pl.col("account").is_in(suspicious.implode()),
        degree=pl.col("out_degree") + pl.col("in_degree"),
        component_size=pl.len().over("component"),
        component_split=pl.col("subcommunity").n_unique().over("component") > 1,
        is_top_betweenness=pl.col("account").is_in(tops["top_betweenness_account"].implode()),
    )
    groups = {}
    for level, name in LEVELS.items():
        features = pl.read_parquet(clustering_dir / name)
        hit = accounts.filter(pl.col("suspicious"))[level].unique()
        target = features[level].is_in(hit.implode()).to_numpy()
        groups[level] = {
            **group_concentration(accounts, level),
            # AUC of each structural feature for "this group holds a suspicious account".
            # Below 0.5 means the feature is lower in those groups.
            "feature_auc": {feature: float(roc_auc_score(target, features[feature].to_numpy()))
                            for feature in GROUP_FEATURES},
        }
    count = accounts.height
    total = int(accounts["suspicious"].sum())
    return {
        "accounts": count,
        "suspicious_accounts": total,
        "base_rate": total / count,
        "split_components": split_components(accounts),
        "groups": groups,
        "account_rankings": {score: ranking(accounts, score, sizes) for score in ACCOUNT_SCORES},
        "typologies": typology_table(accounts, labels, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--clustering-dir", type=Path, help="default: <input-dir>/clustering")
    args = parser.parse_args()
    folder = args.input_dir or ROOT / "data" / "processed" / args.month
    clustering_dir = args.clustering_dir or folder / "clustering"
    result = evaluate(folder, clustering_dir)
    (clustering_dir / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
