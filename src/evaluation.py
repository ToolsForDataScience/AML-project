"""Ranking metrics against account labels: precision@k, recall@k, and recall per typology.

A ranking is a sequence of accounts, most suspicious first. An account is
suspicious if it sends or receives a laundering transaction in the month, as in
Person 3's evaluation. Accuracy is not reported: with a base rate near 0.3%,
predicting "normal" for everyone would score 99.7%.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def hits(ranking, suspicious) -> np.ndarray:
    """1 where the account at that rank is suspicious."""
    return np.isin(np.asarray(ranking), np.asarray(list(suspicious))).astype(np.int64)


def precision_at_k(found: np.ndarray, k: int) -> float:
    return float(found[:k].sum() / min(k, len(found)))


def recall_at_k(found: np.ndarray, k: int, total: int) -> float:
    return float(found[:k].sum() / total)


def average_precision(found: np.ndarray, total: int) -> float:
    """Mean of precision@k over the ranks of the suspicious accounts; unranked ones count as 0."""
    ranks = np.flatnonzero(found) + 1
    return float((np.arange(1, len(ranks) + 1) / ranks).sum() / total)


def accounts_for_recall(found: np.ndarray, share: float, total: int) -> int | None:
    """How many accounts an analyst must review, from the top, to reach a share of recall."""
    reached = np.flatnonzero(np.cumsum(found) >= share * total)
    return int(reached[0] + 1) if len(reached) else None


def ranking_metrics(ranking, suspicious, sizes: tuple[int, ...]) -> dict:
    found = hits(ranking, suspicious)
    total = len(set(suspicious))
    return {
        **{f"precision@{k}": precision_at_k(found, k) for k in sizes},
        **{f"recall@{k}": recall_at_k(found, k, total) for k in sizes},
        "average_precision": average_precision(found, total),
        "accounts_for_half_recall": accounts_for_recall(found, 0.5, total),
    }


def random_metrics(accounts: int, total: int, sizes: tuple[int, ...]) -> dict:
    """Expected values of a uniformly random ranking, so no random draw is needed."""
    rate = total / accounts
    return {
        **{f"precision@{k}": rate for k in sizes},
        **{f"recall@{k}": k / accounts for k in sizes},
        "average_precision": rate,
        "accounts_for_half_recall": int(np.ceil(0.5 * accounts)),
    }


def typology_recall(ranking, labels: pl.DataFrame, k: int) -> dict[str, float]:
    """Share of each typology's suspicious accounts found in the top k."""
    top = set(np.asarray(ranking)[:k].tolist())
    return {typology: float(np.mean([account in top for account in group["account"]]))
            for (typology,), group in labels.group_by("typology", maintain_order=True)}
