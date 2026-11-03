"""Evaluation only: how LSH-flagged accounts relate to the laundering labels.

Labels are joined after run_lsh has finished and are never used by it. An
account is suspicious if it sends or receives at least one laundering
transaction in the month; its typologies are those of these transactions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.minhash import exact_pairs
from src.run_clustering import load_month
from src.run_lsh import PROFILES, ROOT, profile_sets


def account_labels(folder: Path) -> pl.DataFrame:
    """One row per (suspicious account, typology)."""
    transactions = pl.read_parquet(folder / "transactions.parquet",
                                   columns=["transaction_id", "Sender_account", "Receiver_account"])
    laundering = (pl.read_parquet(folder / "labels.parquet").filter(pl.col("Is_laundering") == 1)
                  .join(transactions, on="transaction_id"))
    return pl.concat([laundering.select(account=side, typology="Laundering_type")
                      for side in ("Sender_account", "Receiver_account")]).unique()


def flagged_summary(flagged: set[str], suspicious: set[str], accounts: int) -> dict:
    hits = len(flagged & suspicious)
    return {"flagged": len(flagged), "suspicious_flagged": hits,
            "precision": hits / len(flagged) if flagged else None,
            "recall": hits / len(suspicious), "lift_over_base_rate":
            hits / len(flagged) / (len(suspicious) / accounts) if flagged else None}


def evaluate(folder: Path, lsh_dir: Path, thresholds: list[float]) -> dict:
    labels = account_labels(folder)
    suspicious = set(labels["account"])
    nodes_lsh = pl.read_parquet(lsh_dir / "node_lsh.parquet")
    accounts = nodes_lsh.height
    flagged = set(nodes_lsh.filter(pl.col("lsh_partners") > 0)["account"])
    result = {"accounts": accounts, "suspicious_accounts": len(suspicious),
              "base_rate": len(suspicious) / accounts, "lsh": flagged_summary(flagged, suspicious, accounts)}

    # Same number of accounts, ranked by number of distinct counterparties.
    degree = nodes_lsh.with_columns(degree=pl.col("out_set_size") + pl.col("in_set_size"))
    top = set(degree.sort("degree", "account", descending=[True, False]).head(len(flagged))["account"])
    result["degree_baseline_same_k"] = flagged_summary(top, suspicious, accounts)

    typologies = (labels.join(nodes_lsh.select("account", "lsh_partners"), on="account")
                  .group_by("typology").agg(suspicious_accounts=pl.len(),
                                            flagged=(pl.col("lsh_partners") > 0).sum())
                  .with_columns(recall=pl.col("flagged") / pl.col("suspicious_accounts"))
                  .sort("recall", "suspicious_accounts", descending=True))
    result["by_typology"] = typologies.to_dicts()

    # Exact pairs at other thresholds and minimum set sizes, to show what the defaults trade off.
    nodes, edges = load_month(folder)
    sets = profile_sets(nodes.height, edges["source_id"].to_numpy(), edges["target_id"].to_numpy())
    account = nodes["account"].to_numpy()
    sensitivity = []
    for min_set_size in (1, 2):
        for threshold in thresholds:
            ends = set()
            pairs = 0
            for profile in PROFILES:
                a, b, _ = exact_pairs(sets[profile], threshold, sets[profile].sizes() >= min_set_size)
                pairs += len(a)
                ends.update(account[np.r_[a, b]].tolist())
            sensitivity.append({"min_set_size": min_set_size, "threshold": threshold, "pairs": pairs}
                               | flagged_summary(ends, suspicious, accounts))
    result["sensitivity_exact"] = sensitivity
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--lsh-dir", type=Path, help="default: <input-dir>/lsh")
    args = parser.parse_args()
    folder = args.input_dir or ROOT / "data" / "processed" / args.month
    lsh_dir = args.lsh_dir or folder / "lsh"
    result = evaluate(folder, lsh_dir, [0.1, 0.2, 0.3, 0.5, 0.8])
    (lsh_dir / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("base_rate", "lsh", "degree_baseline_same_k")}, indent=2))
    with pl.Config(tbl_rows=30, tbl_width_chars=120):
        print(pl.DataFrame(result["by_typology"]))
        print(pl.DataFrame(result["sensitivity_exact"]).drop("lift_over_base_rate"))


if __name__ == "__main__":
    main()
