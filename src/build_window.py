"""Graph tables for a span of calendar months, in the format of one development month.

Writes nodes.parquet, edges.parquet and manifest.json, which is everything
run_clustering and run_lsh read. With no arguments it covers the whole dataset.
Labels are never read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from src.prepare_development import SCHEMA, build_graph, month_bounds
from src.run_clustering import ROOT, sha256


def load_transactions(csv_path: Path) -> pl.DataFrame:
    """Sender, receiver and timestamp of every transaction; label columns stay unread."""
    return (pl.scan_csv(csv_path, schema_overrides=SCHEMA)
            .select("Sender_account", "Receiver_account",
                    timestamp=pl.concat_str(["Date", "Time"], separator=" ")
                    .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=True))
            .collect(engine="streaming"))


def build_window(csv_path: Path, output_dir: Path | None = None, first: str | None = None,
                 last: str | None = None) -> dict:
    transactions = load_transactions(csv_path)
    first = first or transactions["timestamp"].min().strftime("%Y-%m")
    last = last or transactions["timestamp"].max().strftime("%Y-%m")
    output_dir = output_dir or ROOT / "data" / "processed" / f"{first}_{last}"
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; choose another --output-dir")
    start, end = month_bounds(first)[0], month_bounds(last)[1]
    if start >= end:
        raise ValueError(f"First month {first} is after last month {last}")
    window = transactions.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") < end))
    if window.is_empty():
        raise ValueError(f"No transactions found from {first} to {last}")
    nodes, edges, _ = build_graph(window)
    manifest = {
        "window": f"{first}_{last}",
        "source_file": csv_path.name,
        "source_sha256": sha256(csv_path),
        "window_start_inclusive": start.isoformat(),
        "window_end_exclusive": end.isoformat(),
        "transactions": window.height,
        "accounts": nodes.height,
        "directed_edges": edges.height,
        "first_timestamp": window["timestamp"].min().isoformat(),
        "last_timestamp": window["timestamp"].max().isoformat(),
        "edge_weight": "Transaction count, aggregated by ordered (sender, receiver) pair",
        "versions": {"polars": pl.__version__},
    }
    output_dir.mkdir(parents=True)
    nodes.write_parquet(output_dir / "nodes.parquet")
    edges.write_parquet(output_dir / "edges.parquet")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "SAML-D.csv")
    parser.add_argument("--first", help="First month, YYYY-MM; default: the first in the data")
    parser.add_argument("--last", help="Last month, YYYY-MM, inclusive; default: the last in the data")
    parser.add_argument("--output-dir", type=Path, help="default: data/processed/<first>_<last>")
    args = parser.parse_args()
    print(json.dumps(build_window(args.csv, args.output_dir, args.first, args.last), indent=2))


if __name__ == "__main__":
    main()
