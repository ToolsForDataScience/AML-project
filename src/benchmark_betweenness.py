"""Runtime and accuracy of betweenness from sampled BFS roots versus exact igraph.

Two graphs: a connected Barabasi-Albert graph of medium size, and the month's
undirected transaction graph, which splits into many small components.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import igraph as ig
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.betweenness import betweenness, sample_sources
from src.louvain import Graph, symmetrize
from src.run_clustering import ROOT, load_month

COLORS = {"Barabási–Albert": "#2a78d6", "SAML-D November": "#eb6834"}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ranks = pl.DataFrame({"a": a, "b": b}).select(pl.all().rank("average"))
    return float(np.corrcoef(ranks["a"], ranks["b"])[0, 1])


def top_overlap(estimate: np.ndarray, exact: np.ndarray, share: float = 0.01) -> float:
    """Fraction of the exact top-1% nodes that are also in the estimated top 1%."""
    k = max(1, int(len(exact) * share))
    return len(np.intersect1d(np.argsort(-estimate)[:k], np.argsort(-exact)[:k])) / k


def measure(name: str, graph: Graph, reference: ig.Graph, sizes: list[int], seeds: int) -> list[dict]:
    started = time.perf_counter()
    exact = np.asarray(reference.betweenness(directed=False))
    rows = [{"graph": name, "n": graph.n, "roots": graph.n, "seed": None, "method": "igraph exact",
             "seconds": time.perf_counter() - started, "spearman": 1.0, "top1_overlap": 1.0}]
    for k in sizes:
        for seed in range(seeds):
            started = time.perf_counter()
            estimate = betweenness(graph, sample_sources(graph.n, k, seed))
            rows.append({"graph": name, "n": graph.n, "roots": k, "seed": seed, "method": "own sampled",
                         "seconds": time.perf_counter() - started,
                         "spearman": spearman(estimate, exact), "top1_overlap": top_overlap(estimate, exact)})
            print(rows[-1])
    return rows


def plot(results: pl.DataFrame, path: Path) -> None:
    summary = (results.filter(pl.col("method") == "own sampled")
               .group_by("graph", "roots").agg(pl.col("seconds", "spearman", "top1_overlap").mean())
               .with_columns(fraction=pl.col("roots") / pl.col("graph").replace_strict(
                   dict(results.select("graph", "n").unique().iter_rows())))
               .sort("graph", "roots"))
    exact = dict(results.filter(pl.col("method") == "igraph exact").select("graph", "seconds").iter_rows())
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    panels = [("seconds", "Runtime (s), log scale"), ("spearman", "Spearman ρ vs exact"),
              ("top1_overlap", "Overlap with exact top 1%")]
    for axis, (column, title) in zip(axes, panels):
        for name, color in COLORS.items():
            part = summary.filter(pl.col("graph") == name)
            axis.plot(part["fraction"], part[column], color=color, linewidth=2, marker="o",
                      markersize=5, label=name)
            if column == "seconds":
                axis.axhline(exact[name], color=color, linewidth=1, linestyle=":")
        axis.set_xscale("log")
        if column == "seconds":
            axis.set_yscale("log")
        else:
            axis.set_ylim(-0.05, 1.05)
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_xlabel("Share of nodes used as BFS roots")
        axis.grid(color="#e4e3dd", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].text(0.02, 0.97, "dotted: igraph exact", transform=axes[0].transAxes, fontsize=8,
                 va="top", color="#5f5e58")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    figure.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11")
    parser.add_argument("--nodes", type=int, default=10_000, help="Barabasi-Albert graph size")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    folder = ROOT / "data" / "processed" / args.month
    output_dir = args.output_dir or folder / "betweenness_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(0)
    ig.set_random_number_generator(random)
    synthetic = ig.Graph.Barabasi(args.nodes, 3)
    u, v = np.array(synthetic.get_edgelist()).T
    rows = measure("Barabási–Albert", Graph.from_edges(args.nodes, u, v), synthetic,
                   [10, 30, 100, 300, 1000], args.seeds)

    nodes, edges = load_month(folder)
    n = nodes.height
    u, v, w = symmetrize(n, edges["source_id"].to_numpy(), edges["target_id"].to_numpy(),
                         edges["weight"].to_numpy())
    transactions = ig.Graph(n=n, edges=np.column_stack([u, v]).tolist())
    rows += measure("SAML-D November", Graph.from_edges(n, u, v, w), transactions,
                    [300, 3000, 30_000, 100_000, n], args.seeds)

    results = pl.DataFrame(rows)
    results.write_csv(output_dir / "betweenness_benchmark.csv")
    plot(results, output_dir / "betweenness_benchmark.png")
    summary = (results.group_by("graph", "method", "roots").agg(pl.col("seconds", "spearman", "top1_overlap").mean())
               .sort("graph", "roots"))
    (output_dir / "summary.json").write_text(json.dumps(summary.to_dicts(), indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
