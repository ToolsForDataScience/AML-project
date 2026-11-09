"""Runtime and memory of Louvain and betweenness on growing windows of the raw CSV.

Windows are the first 1, 2, 4, 8 and 11 calendar months, the same as in
benchmark_lsh. Month 1 is the partial October 2022, from 7 October. Timing runs
are separate from memory runs, since tracemalloc slows Python code down.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
import tracemalloc
from typing import Callable

import igraph as ig
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.betweenness import betweenness, sample_sources
from src.louvain import Graph, louvain, symmetrize
from src.run_clustering import ROOT

# Fixed categorical order; the same method keeps its colour in both panels.
SERIES = {
    "louvain_own_seconds": ("Louvain, own", "#2a78d6"),
    "louvain_igraph_seconds": ("Louvain, igraph", "#eb6834"),
    "betweenness_own_seconds": ("Betweenness, own", "#1baf7a"),
    "betweenness_igraph_seconds": ("Betweenness, igraph", "#eda100"),
}
MEMORY_SERIES = {
    "louvain_own_peak_mb": ("Louvain, own", "#2a78d6"),
    "betweenness_own_peak_mb": ("Betweenness, own", "#1baf7a"),
}
INK, MUTED, GRID = "#1a1a19", "#5f5e58", "#e4e3dd"


def load_windows(csv_path: Path, months: list[int]):
    """Yield (k, count-weighted directed edges) for windows of the first k calendar months."""
    monthly = (pl.scan_csv(csv_path, schema_overrides={"Sender_account": pl.String, "Receiver_account": pl.String,
                                                       "Date": pl.String})
               .group_by("Sender_account", "Receiver_account",
                         month=pl.col("Date").str.strptime(pl.Date, "%Y-%m-%d").dt.truncate("1mo"))
               .agg(weight=pl.len())
               .collect(engine="streaming"))
    calendar = sorted(monthly["month"].unique().to_list())
    for k in months:
        k = min(k, len(calendar))
        yield k, (monthly.filter(pl.col("month") <= calendar[k - 1])
                  .group_by("Sender_account", "Receiver_account").agg(pl.col("weight").sum()))


def timed(function: Callable) -> float:
    started = time.perf_counter()
    function()
    return time.perf_counter() - started


def peak_mb(function: Callable) -> float:
    tracemalloc.start()
    function()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2 ** 20


def measure_window(months: int, edges: pl.DataFrame, seed: int = 0, memory_roots: int = 1000) -> dict:
    ids = pl.concat([edges["Sender_account"], edges["Receiver_account"]]).unique().sort()
    lookup = pl.DataFrame({"account": ids, "id": np.arange(len(ids))})
    source = edges.join(lookup, left_on="Sender_account", right_on="account", maintain_order="left")["id"].to_numpy()
    target = edges.join(lookup, left_on="Receiver_account", right_on="account", maintain_order="left")["id"].to_numpy()
    n = len(ids)
    u, v, w = symmetrize(n, source, target, edges["weight"].to_numpy())
    graph = Graph.from_edges(n, u, v, w)
    reference = ig.Graph(n=n, edges=np.column_stack([u, v]).tolist(), edge_attrs={"weight": w.tolist()})
    parts = reference.connected_components()
    components = np.asarray(parts.membership)
    random.seed(seed)
    ig.set_random_number_generator(random)
    row = {
        "months": months, "accounts": n, "directed_edges": len(source), "undirected_edges": len(u),
        "transactions": int(edges["weight"].sum()), "components": len(parts), "largest_component": max(parts.sizes()),
        "cycle_rank": len(u) - n + len(parts),
        "louvain_own_seconds": timed(lambda: louvain(graph, seed=seed)),
        "louvain_per_component_seconds": timed(lambda: louvain(graph, seed=seed, components=components)),
        "louvain_igraph_seconds": timed(lambda: reference.community_multilevel(weights="weight")),
        "betweenness_igraph_seconds": timed(lambda: reference.betweenness(directed=False)),
        "betweenness_own_seconds": timed(lambda: betweenness(graph)),
        "louvain_own_peak_mb": peak_mb(lambda: louvain(graph, seed=seed)),
        # Working memory does not depend on the number of roots, so a sample is enough.
        "betweenness_own_peak_mb": peak_mb(lambda: betweenness(graph, sample_sources(n, memory_roots, seed))),
    }
    ig.set_random_number_generator(random)
    return row


def plot(results: pl.DataFrame, path: Path) -> None:
    figure, (runtime, memory) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    accounts = results["accounts"] / 1000
    panels = ((runtime, SERIES, "Runtime (s, log scale)"), (memory, MEMORY_SERIES, "Peak Python memory (MB)"))
    for axis, series, title in panels:
        for column, (label, color) in series.items():
            axis.plot(accounts, results[column], color=color, linewidth=2, marker="o", markersize=5, label=label)
        axis.set_title(title, loc="left", fontsize=10, color=INK)
        axis.set_xlabel("Accounts in the window (thousands)", color=MUTED)
        axis.tick_params(colors=MUTED)
        axis.grid(color=GRID, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.legend(frameon=False, fontsize=9, labelcolor=INK)
    runtime.set_yscale("log")
    memory.set_ylim(bottom=0)
    figure.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "SAML-D.csv")
    parser.add_argument("--months", type=int, nargs="+", default=[1, 2, 4, 8, 11])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "clustering_benchmark")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for months, edges in load_windows(args.csv, args.months):
        rows.append(measure_window(months, edges))
        print(rows[-1], flush=True)
    results = pl.DataFrame(rows)
    results.write_csv(args.output_dir / "scaling.csv")
    plot(results, args.output_dir / "clustering_scaling.png")
    (args.output_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
