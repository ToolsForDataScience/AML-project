"""Label-free account and group features for anomaly scoring.

Inputs are one month's folder after run_clustering and run_lsh. Labels are never
read. Amount features use UK-pound payments only (96% of transactions), so no
amounts in different currencies are combined; other currencies still count in
the shares.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

HOME_CURRENCY = "UK pounds"
CASH_TYPES = ["Cash Deposit", "Cash Withdrawal"]
LEVEL_FILES = {"community": "communities.parquet", "subcommunity": "subcommunities.parquet"}
LSH_FILES = {"community": "lsh_communities.parquet", "subcommunity": "lsh_subcommunities.parquet"}

# The final group features, grouped by who produces them.
STRUCTURE = ("size", "density", "hub_share", "cycle_rank", "reciprocal_pairs", "long_cycles",
             "max_betweenness", "external_edges", "component_modularity")
SIMILARITY = ("lsh_account_share", "max_jaccard")
BEHAVIOUR = ("max_pass_through", "cross_border_share", "cash_share", "tx_per_account",
             "median_amount_gbp", "max_amount_gbp")
GROUP_FEATURES = STRUCTURE + SIMILARITY + BEHAVIOUR
ACCOUNT_FEATURES = ("out_degree", "in_degree", "out_count", "in_count", "betweenness", "bridge_edges",
                    "reciprocal_partners", "long_cycles", "lsh_partners", "max_jaccard", "pass_through",
                    "cross_border_share", "cash_share", "currency_mismatch_share", "median_amount_gbp",
                    "max_amount_gbp", "active_days", "max_daily_share")
# Unbounded counts and amounts are log-transformed, so that Isolation Forest's
# uniform random split points are not spent on the far tail.
LOG_FEATURES = {"size", "cycle_rank", "reciprocal_pairs", "long_cycles", "max_betweenness", "external_edges",
                "tx_per_account", "median_amount_gbp", "max_amount_gbp", "out_degree", "in_degree", "out_count",
                "in_count", "betweenness", "bridge_edges", "reciprocal_partners", "lsh_partners", "active_days"}


def transaction_sides(folder: Path) -> pl.DataFrame:
    """One row per (account, transaction), for the sender and for the receiver."""
    transactions = pl.read_parquet(folder / "transactions.parquet", columns=[
        "transaction_id", "Sender_account", "Receiver_account", "Amount", "Payment_currency", "Received_currency",
        "Sender_bank_location", "Receiver_bank_location", "Payment_type", "timestamp"])
    base = transactions.with_columns(
        cross_border=pl.col("Sender_bank_location") != pl.col("Receiver_bank_location"),
        currency_mismatch=pl.col("Payment_currency") != pl.col("Received_currency"),
        cash=pl.col("Payment_type").is_in(CASH_TYPES),
        amount_gbp=pl.when(pl.col("Payment_currency") == HOME_CURRENCY).then(pl.col("Amount")),
        day=pl.col("timestamp").dt.date(),
    )
    columns = ["transaction_id", "cross_border", "currency_mismatch", "cash", "amount_gbp", "day"]
    return pl.concat([base.select(pl.col(side).alias("account"), *columns)
                      for side in ("Sender_account", "Receiver_account")])


def account_table(folder: Path, sides: pl.DataFrame | None = None) -> pl.DataFrame:
    """Every account with its group IDs, graph, similarity and behaviour features."""
    sides = transaction_sides(folder) if sides is None else sides
    behaviour = sides.group_by("account").agg(
        cross_border_share=pl.col("cross_border").mean(),
        currency_mismatch_share=pl.col("currency_mismatch").mean(),
        cash_share=pl.col("cash").mean(),
        median_amount_gbp=pl.col("amount_gbp").median(),
        max_amount_gbp=pl.col("amount_gbp").max(),
        active_days=pl.col("day").n_unique(),
        transactions=pl.len(),
    )
    busiest = sides.group_by("account", "day").len().group_by("account").agg(busiest_day=pl.col("len").max())
    lsh = pl.read_parquet(folder / "lsh" / "node_lsh.parquet", columns=["account", "lsh_partners", "max_jaccard",
                                                                        "lsh_group"])
    accounts = (pl.read_parquet(folder / "clustering" / "node_communities.parquet")
                .join(behaviour, on="account", how="left")
                .join(busiest, on="account", how="left")
                .join(lsh, on="account", how="left"))
    smaller = pl.min_horizontal("in_count", "out_count").cast(pl.Float64)
    larger = pl.max_horizontal("in_count", "out_count").cast(pl.Float64)
    return accounts.with_columns(
        # 1 when an account receives and sends equally often, 0 when it only does one of the two.
        pass_through=pl.when(larger > 0).then(smaller / larger).otherwise(0.0),
        max_daily_share=pl.col("busiest_day") / pl.col("transactions"),
    ).drop("busiest_day", "transactions")


def group_table(folder: Path, level: str, accounts: pl.DataFrame, sides: pl.DataFrame) -> pl.DataFrame:
    """Group features from Person 2 and Person 3 plus behaviour over all transactions touching the group."""
    structure = pl.read_parquet(folder / "clustering" / LEVEL_FILES[level])
    similarity = pl.read_parquet(folder / "lsh" / LSH_FILES[level],
                                 columns=[level, "lsh_accounts", "lsh_account_share", "max_jaccard",
                                          "lsh_pairs_internal", "lsh_pairs_external"])
    membership = accounts.select("account", level)
    touching = sides.join(membership, on="account").unique([level, "transaction_id"])
    behaviour = touching.group_by(level).agg(
        transactions=pl.len(),
        cross_border_share=pl.col("cross_border").mean(),
        cash_share=pl.col("cash").mean(),
        median_amount_gbp=pl.col("amount_gbp").median(),
        max_amount_gbp=pl.col("amount_gbp").max(),
    )
    pass_through = accounts.group_by(level).agg(max_pass_through=pl.col("pass_through").max())
    return (structure.join(similarity, on=level, how="left")
            .join(behaviour, on=level, how="left")
            .join(pass_through, on=level, how="left")
            .with_columns(tx_per_account=pl.col("transactions") / pl.col("size"))
            .sort(level))


def matrix(table: pl.DataFrame, features: tuple[str, ...]) -> np.ndarray:
    """Feature matrix with log1p on unbounded columns and missing values as 0."""
    columns = []
    for feature in features:
        values = table[feature].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).to_numpy()
        columns.append(np.log1p(values) if feature in LOG_FEATURES else values)
    return np.column_stack(columns)
