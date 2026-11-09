"""Louvain communities, betweenness, and structural community features for one month or window."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import igraph as ig
import networkx as nx
import numpy as np
import polars as pl
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.betweenness import betweenness
from src.louvain import (SYMMETRIZATION_RULES, Graph, component_modularity, directed_modularity, louvain,
                         modularity, symmetrize)

ROOT = Path(__file__).resolve().parents[1]
MAX_CYCLE_LENGTH = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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


def directed_cycles(n: int, source: np.ndarray, target: np.ndarray,
                    max_length: int = MAX_CYCLE_LENGTH) -> list[list[int]]:
    """Simple directed cycles up to max_length; a cycle can only lie inside a strongly connected part."""
    strong = np.asarray(ig.Graph(n=n, edges=np.column_stack([source, target]).tolist(), directed=True)
                        .connected_components(mode="strong").membership)
    inside = (strong[source] == strong[target]) & (source != target)
    digraph = nx.DiGraph(zip(source[inside].tolist(), target[inside].tolist()))
    return list(nx.simple_cycles(digraph, length_bound=max_length))


def disconnected_communities(level: np.ndarray, undirected: tuple[np.ndarray, ...]) -> int:
    """Communities that fall apart using only their internal edges (Louvain does not rule this out)."""
    u, v, _ = undirected
    inside = level[u] == level[v]
    parts = ig.Graph(n=len(level), edges=np.column_stack([u[inside], v[inside]]).tolist()).connected_components()
    return len(parts) - int(level.max() + 1)


def community_features(level: np.ndarray, nodes: pl.DataFrame, edges: pl.DataFrame,
                       undirected: tuple[np.ndarray, ...], cycles: list[list[int]],
                       component_q: np.ndarray) -> pl.DataFrame:
    """Label-free structural features per community; amounts are left to Person 4."""
    u, v, _ = undirected
    inside = (level[u] == level[v]) & (u != v)
    internal_degree = np.bincount(np.r_[u[inside], v[inside]], minlength=len(level))
    members = nodes.with_columns(community=pl.Series(level), degree=pl.Series(internal_degree))
    pairs = pl.DataFrame({"a": level[u], "b": level[v]})
    internal_pairs = (pairs.filter(pl.col("a") == pl.col("b"))
                      .group_by(community=pl.col("a")).agg(undirected_edges=pl.len()))
    community_of = pl.Series(level)
    directed = edges.select(
        pl.col("weight"),
        a=community_of.gather(edges["source_id"]), b=community_of.gather(edges["target_id"]),
    )
    internal = (directed.filter(pl.col("a") == pl.col("b"))
                .group_by(community=pl.col("a")).agg(internal_edges=pl.len(), internal_weight=pl.col("weight").sum()))
    external = pl.concat([
        directed.filter(pl.col("a") != pl.col("b")).select(community="a"),
        directed.filter(pl.col("a") != pl.col("b")).select(community="b"),
    ]).group_by("community").agg(external_edges=pl.len())
    hub = (members.sort(["betweenness", "account"], descending=[True, False])
           .group_by("community", maintain_order=True).first())
    # A cycle counts for a community only if all of its accounts are members.
    whole = [(int(level[cycle[0]]), len(cycle)) for cycle in cycles if len({int(level[v]) for v in cycle}) == 1]
    cycle_counts = (pl.DataFrame(whole, schema={"community": pl.Int64, "length": pl.Int64}, orient="row")
                    .group_by("community").agg(reciprocal_pairs=(pl.col("length") == 2).sum(),
                                               long_cycles=(pl.col("length") > 2).sum()))
    table = (members.group_by("community").agg(
                 component=pl.col("component").first(), size=pl.len(),
                 max_betweenness=pl.col("betweenness").max(),
                 max_betweenness_norm=pl.col("betweenness_norm").max(),
                 max_degree=pl.col("degree").max())
             .join(hub.select("community", top_betweenness_account="account"), on="community")
             .join(internal, on="community", how="left")
             .join(internal_pairs, on="community", how="left")
             .join(external, on="community", how="left")
             .join(cycle_counts, on="community", how="left")
             .with_columns(pl.col("internal_edges", "internal_weight", "undirected_edges", "external_edges",
                                  "reciprocal_pairs", "long_cycles").fill_null(0)))
    return (table.with_columns(
                component_modularity=pl.Series(component_q).gather(table["component"]),
                component_size=pl.col("size").sum().over("component"),
                density=pl.when(pl.col("size") > 1)
                .then(pl.col("internal_edges") / (pl.col("size") * (pl.col("size") - 1))).otherwise(0.0),
                # Independent undirected cycles; disconnected_communities in the manifest checks connectedness.
                cycle_rank=(pl.col("undirected_edges") - pl.col("size") + 1).clip(lower_bound=0),
                hub_share=pl.when(pl.col("size") > 1)
                .then(pl.col("max_degree") / (pl.col("size") - 1)).otherwise(0.0))
            .drop("max_degree", "undirected_edges").sort("community"))


def run(folder: Path, output_dir: Path, seed: int = 0, rule: str = "sum",
        max_cycle_length: int = MAX_CYCLE_LENGTH) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; choose another --output-dir")
    timings = {}
    started = time.perf_counter()
    nodes, edges = load_month(folder)
    n = nodes.height
    source, target = edges["source_id"].to_numpy(), edges["target_id"].to_numpy()
    weight = edges["weight"].to_numpy()
    undirected = symmetrize(n, source, target, weight, rule)
    graph = Graph.from_edges(n, *undirected)
    components = np.asarray(ig.Graph(n=n, edges=np.column_stack(undirected[:2]).tolist())
                            .connected_components().membership)
    timings["load_and_symmetrize"] = time.perf_counter() - started

    started = time.perf_counter()
    global_levels = louvain(graph, seed=seed)
    timings["louvain_global"] = time.perf_counter() - started
    started = time.perf_counter()
    local_levels = louvain(graph, seed=seed, components=components)
    timings["louvain_per_component"] = time.perf_counter() - started
    community, subcommunity = global_levels[-1], local_levels[-1]

    started = time.perf_counter()
    reference = ig.Graph(n=n, edges=np.column_stack(undirected[:2]).tolist(),
                         edge_attrs={"weight": undirected[2].tolist()})
    ig.set_random_number_generator(random.Random(seed))
    igraph_levels = reference.community_multilevel(weights="weight", return_levels=True)
    ig.set_random_number_generator(random)
    timings["louvain_igraph"] = time.perf_counter() - started

    started = time.perf_counter()
    scores = betweenness(graph)
    timings["betweenness_exact"] = time.perf_counter() - started
    component_size = np.bincount(components)[components]
    pairs = (component_size - 1) * (component_size - 2) / 2
    normalized = np.divide(scores, pairs, out=np.zeros(n), where=pairs > 0)

    started = time.perf_counter()
    comparison = {}
    for other in SYMMETRIZATION_RULES:
        other_graph = graph if other == rule else Graph.from_edges(n, *symmetrize(n, source, target, weight, other))
        for name, chosen, components_arg in (("community", community, None),
                                             ("subcommunity", subcommunity, components)):
            membership = chosen if other == rule else louvain(other_graph, seed=seed, components=components_arg)[-1]
            comparison[f"{other}/{name}"] = {
                "communities": int(membership.max() + 1),
                "modularity_undirected": modularity(other_graph, membership),
                "modularity_directed": directed_modularity(source, target, weight, membership),
                "ari_vs_" + rule: adjusted_rand_score(chosen, membership),
                "nmi_vs_" + rule: normalized_mutual_info_score(chosen, membership),
            }
    timings["symmetrization_comparison"] = time.perf_counter() - started

    started = time.perf_counter()
    cycles = directed_cycles(n, source, target, max_cycle_length)
    timings["directed_cycles"] = time.perf_counter() - started
    cycle_lengths = np.array([len(cycle) for cycle in cycles], np.int64)
    reciprocal = np.zeros(n, np.int64)
    long_cycles = np.zeros(n, np.int64)
    for cycle in cycles:
        (reciprocal if len(cycle) == 2 else long_cycles)[cycle] += 1
    u, v, _ = undirected
    crossing = subcommunity[u] != subcommunity[v]

    community_q = component_modularity(graph, community, components)
    subcommunity_q = component_modularity(graph, subcommunity, components)
    home = np.zeros(int(subcommunity.max()) + 1, np.int64)
    home[subcommunity] = components
    split = np.bincount(home) > 1
    largest = np.argsort(-np.bincount(components), kind="stable")[:15]
    node_table = nodes.with_columns(
        component=pl.Series(components, dtype=pl.UInt32),
        community=pl.Series(community, dtype=pl.UInt32),
        subcommunity=pl.Series(subcommunity, dtype=pl.UInt32),
        out_degree=pl.Series(np.bincount(source, minlength=n), dtype=pl.UInt32),
        in_degree=pl.Series(np.bincount(target, minlength=n), dtype=pl.UInt32),
        out_count=pl.Series(np.bincount(source, weights=weight, minlength=n), dtype=pl.UInt32),
        in_count=pl.Series(np.bincount(target, weights=weight, minlength=n), dtype=pl.UInt32),
        betweenness=pl.Series(scores), betweenness_norm=pl.Series(normalized),
        reciprocal_partners=pl.Series(reciprocal, dtype=pl.UInt32),
        long_cycles=pl.Series(long_cycles, dtype=pl.UInt32),
        bridge_edges=pl.Series(np.bincount(np.r_[u[crossing], v[crossing]], minlength=n), dtype=pl.UInt32),
    )
    tables = {
        "communities.parquet": community_features(community, node_table, edges, undirected, cycles, community_q),
        "subcommunities.parquet": community_features(subcommunity, node_table, edges, undirected, cycles,
                                                     subcommunity_q).rename({"community": "subcommunity"}),
    }

    manifest = {
        "input_folder": folder.name,
        "input_manifest_sha256": sha256(folder / "manifest.json"),
        "source_sha256": json.loads((folder / "manifest.json").read_text())["source_sha256"],
        "symmetrization": {"sum": "w(u,v) = w(u->v) + w(v->u)", "max": "max of both directions",
                           "binary": "1 if any transaction"}[rule],
        "louvain": "own implementation (src/louvain.py), phases 1 and 2 until no node moves",
        "seed": seed,
        "nodes": n, "directed_edges": len(source), "undirected_edges": len(undirected[0]),
        "components": int(components.max() + 1),
        "largest_component": int(np.bincount(components).max()),
        "community_levels": {
            "community": "Louvain with the global null model (2m of the whole graph)",
            "subcommunity": "Louvain with a per-component null model (2m of each component)",
        },
        "results": {
            "community": {
                "levels": [int(level.max() + 1) for level in global_levels],
                "communities": int(community.max() + 1),
                "modularity": modularity(graph, community),
                "modularity_directed": directed_modularity(source, target, weight, community),
                "ari_vs_components": adjusted_rand_score(components, community),
                "disconnected_communities": disconnected_communities(community, undirected),
            },
            "subcommunity": {
                "levels": [int(level.max() + 1) for level in local_levels],
                "communities": int(subcommunity.max() + 1),
                "modularity": modularity(graph, subcommunity),
                "modularity_directed": directed_modularity(source, target, weight, subcommunity),
                "components_split": int(split.sum()),
                "disconnected_communities": disconnected_communities(subcommunity, undirected),
                "component_modularity": {
                    "split_components_mean": float(subcommunity_q[split].mean()) if split.any() else None,
                    "split_components_min": float(subcommunity_q[split].min()) if split.any() else None,
                    "split_components_max": float(subcommunity_q[split].max()) if split.any() else None,
                    "components_above_0_3": int((subcommunity_q > 0.3).sum()),
                    "largest_15_components": [float(q) for q in subcommunity_q[largest]],
                },
            },
            "igraph_multilevel": {
                "levels": [len(level) for level in igraph_levels],
                "communities": len(igraph_levels[-1]),
                "modularity": igraph_levels[-1].modularity,
                "phase_one_modularity": igraph_levels[0].modularity,
            },
            "own_phase_one_modularity": modularity(graph, global_levels[0]),
            "modularity_one_community_per_component": modularity(graph, components),
        },
        "symmetrization_comparison": comparison,
        "directed_cycles": {
            "max_length": max_cycle_length,
            "by_length": {str(length): int(count)
                          for length, count in zip(*np.unique(cycle_lengths, return_counts=True))},
            "accounts_on_reciprocal_pair": int((reciprocal > 0).sum()),
            "accounts_on_long_cycle": int((long_cycles > 0).sum()),
        },
        "betweenness": "exact Brandes, hop distance, undirected; betweenness_norm divides by "
                       "(n_c-1)(n_c-2)/2 with n_c the component size",
        "runtime_seconds": {key: round(value, 1) for key, value in timings.items()},
        "versions": {"polars": pl.__version__, "igraph": ig.__version__, "numpy": np.__version__},
    }
    output_dir.mkdir(parents=True)
    node_table.write_parquet(output_dir / "node_communities.parquet")
    for name, table in tables.items():
        table.write_parquet(output_dir / name)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--symmetrization", choices=SYMMETRIZATION_RULES, default="sum")
    parser.add_argument("--max-cycle-length", type=int, default=MAX_CYCLE_LENGTH)
    args = parser.parse_args()
    folder = args.input_dir or ROOT / "data" / "processed" / args.month
    manifest = run(folder, args.output_dir or folder / "clustering", args.seed, args.symmetrization,
                   args.max_cycle_length)
    print(json.dumps({key: manifest[key] for key in ("components", "results", "directed_cycles",
                                                     "runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
