"""Louvain communities, betweenness, and structural community features for one month."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import igraph as ig
import numpy as np
import polars as pl
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.betweenness import betweenness
from src.louvain import SYMMETRIZATION_RULES, Graph, directed_modularity, louvain, modularity, symmetrize

ROOT = Path(__file__).resolve().parents[1]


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


def community_features(level: np.ndarray, nodes: pl.DataFrame, edges: pl.DataFrame,
                       undirected: tuple[np.ndarray, ...]) -> pl.DataFrame:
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
    hub = members.sort("betweenness", descending=True).group_by("community", maintain_order=True).first()
    table = (members.group_by("community").agg(
                 component=pl.col("component").first(), size=pl.len(),
                 max_betweenness_norm=pl.col("betweenness_norm").max(),
                 max_degree=pl.col("degree").max())
             .join(hub.select("community", top_betweenness_account="account"), on="community")
             .join(internal, on="community", how="left")
             .join(internal_pairs, on="community", how="left")
             .join(external, on="community", how="left")
             .with_columns(pl.col("internal_edges", "internal_weight", "undirected_edges", "external_edges")
                           .fill_null(0)))
    return (table.with_columns(
                density=pl.when(pl.col("size") > 1)
                .then(pl.col("internal_edges") / (pl.col("size") * (pl.col("size") - 1))).otherwise(0.0),
                # Independent undirected cycles, assuming the community is connected.
                cycle_rank=(pl.col("undirected_edges") - pl.col("size") + 1).clip(lower_bound=0),
                hub_share=pl.when(pl.col("size") > 1)
                .then(pl.col("max_degree") / (pl.col("size") - 1)).otherwise(0.0))
            .drop("max_degree", "undirected_edges").sort("community"))


def run(folder: Path, output_dir: Path, seed: int = 0, rule: str = "sum") -> dict:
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

    node_table = nodes.with_columns(
        component=pl.Series(components, dtype=pl.UInt32),
        community=pl.Series(community, dtype=pl.UInt32),
        subcommunity=pl.Series(subcommunity, dtype=pl.UInt32),
        out_degree=pl.Series(np.bincount(source, minlength=n), dtype=pl.UInt32),
        in_degree=pl.Series(np.bincount(target, minlength=n), dtype=pl.UInt32),
        out_count=pl.Series(np.bincount(source, weights=weight, minlength=n), dtype=pl.UInt32),
        in_count=pl.Series(np.bincount(target, weights=weight, minlength=n), dtype=pl.UInt32),
        betweenness=pl.Series(scores), betweenness_norm=pl.Series(normalized),
    )
    tables = {
        "communities.parquet": community_features(community, node_table, edges, undirected),
        "subcommunities.parquet": community_features(subcommunity, node_table, edges, undirected),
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
            },
            "subcommunity": {
                "levels": [int(level.max() + 1) for level in local_levels],
                "communities": int(subcommunity.max() + 1),
                "modularity": modularity(graph, subcommunity),
                "modularity_directed": directed_modularity(source, target, weight, subcommunity),
                "components_split": int((pl.DataFrame({"c": components, "s": subcommunity})
                                         .group_by("c").agg(pl.col("s").n_unique())["s"] > 1).sum()),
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
    args = parser.parse_args()
    folder = args.input_dir or ROOT / "data" / "processed" / args.month
    manifest = run(folder, args.output_dir or folder / "clustering", args.seed, args.symmetrization)
    print(json.dumps({key: manifest[key] for key in ("components", "results", "runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
