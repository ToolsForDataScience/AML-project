"""Paths, hashing, month loading, and timing shared by the pipeline steps."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_month(folder: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return nodes and directed edges with integer endpoint IDs."""
    nodes = pl.read_parquet(folder / "nodes.parquet")
    if nodes["node_id"].to_list() != list(range(nodes.height)):
        raise ValueError("node_id must be 0..n-1 in order")
    ids = nodes.select("account", "node_id")
    edges = (pl.read_parquet(folder / "edges.parquet")
             .join(ids.rename({"account": "source", "node_id": "source_id"}), on="source", how="left")
             .join(ids.rename({"account": "target", "node_id": "target_id"}), on="target", how="left"))
    if edges["source_id"].null_count() or edges["target_id"].null_count():
        raise ValueError("Edge endpoint missing from nodes.parquet")
    return nodes, edges


@contextmanager
def timed(timings: dict[str, float], name: str):
    """Store the wall-clock seconds of the with-block under timings[name]."""
    started = time.perf_counter()
    yield
    timings[name] = time.perf_counter() - started
