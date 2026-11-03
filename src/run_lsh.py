"""MinHash/LSH pairs of accounts with similar counterparty sets for one month."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import igraph as ig
import numpy as np
import polars as pl
import scipy

from src.minhash import Sets, candidate_probability, choose_bands, exact_pairs, similar_pairs
from src.run_clustering import load_month, sha256

ROOT = Path(__file__).resolve().parents[1]
# out: the receivers an account pays; in: the senders that pay it.
PROFILES = ("out", "in")


def profile_sets(n: int, source: np.ndarray, target: np.ndarray) -> dict[str, Sets]:
    return {"out": Sets.from_pairs(n, source, target), "in": Sets.from_pairs(n, target, source)}


def find_pairs(sets: Sets, threshold: float, num_perm: int, bands: int, rows: int,
               min_set_size: int, seed: int, max_bucket: int | None) -> tuple[pl.DataFrame, dict]:
    """LSH pairs verified with exact Jaccard, plus a check against all exact pairs."""
    active = sets.sizes() >= min_set_size
    started = time.perf_counter()
    result = similar_pairs(sets, threshold, num_perm, bands, rows, active, seed, max_bucket)
    lsh_seconds = time.perf_counter() - started
    started = time.perf_counter()
    true_a, true_b, _ = exact_pairs(sets, threshold, active)
    exact_seconds = time.perf_counter() - started

    a, b = result.a, result.b
    found = set(zip(a.tolist(), b.tolist()))
    truth = set(zip(true_a.tolist(), true_b.tolist()))
    sizes = sets.sizes()
    pairs = pl.DataFrame({
        "node_id_a": a, "node_id_b": b, "size_a": sizes[a], "size_b": sizes[b],
        # |A n B| = J (|A| + |B|) / (1 + J)
        "shared": np.rint(result.jaccard * (sizes[a] + sizes[b]) / (1 + result.jaccard)),
        "jaccard": result.jaccard, "jaccard_estimate": result.estimate,
    }, schema_overrides={"node_id_a": pl.UInt32, "node_id_b": pl.UInt32, "size_a": pl.UInt32,
                         "size_b": pl.UInt32, "shared": pl.UInt32})
    summary = {
        "active_sets": int(active.sum()),
        "candidates": result.candidates, "skipped_buckets": result.skipped_buckets,
        "pairs": len(found), "exact_pairs": len(truth),
        "recall_vs_exact": len(found & truth) / len(truth) if truth else 1.0,
        "candidate_precision": len(found) / result.candidates if result.candidates else 1.0,
        "jaccard_estimate_mae": float((pairs["jaccard"] - pairs["jaccard_estimate"]).abs().mean())
        if pairs.height else None,
        "runtime_seconds": {"lsh": round(lsh_seconds, 3), "exact_all_pairs": round(exact_seconds, 3)},
    }
    return pairs, summary


def node_table(nodes: pl.DataFrame, sets: dict[str, Sets], pairs: pl.DataFrame) -> pl.DataFrame:
    """Per-account partner counts and LSH groups, the components of the similarity graph."""
    n = nodes.height
    columns = {}
    for profile, chosen_sets in sets.items():
        chosen = pairs.filter(pl.col("profile") == profile)
        ends = np.r_[chosen["node_id_a"].to_numpy(), chosen["node_id_b"].to_numpy()]
        columns[f"{profile}_set_size"] = pl.Series(chosen_sets.sizes(), dtype=pl.UInt32)
        columns[f"lsh_partners_{profile}"] = pl.Series(np.bincount(ends, minlength=n), dtype=pl.UInt32)
    # A pair found in both profiles is one partner.
    unique = pairs.group_by("node_id_a", "node_id_b").agg(pl.col("jaccard").max())
    a, b = unique["node_id_a"].to_numpy().astype(np.int64), unique["node_id_b"].to_numpy().astype(np.int64)
    partners = np.bincount(np.r_[a, b], minlength=n)
    best = np.zeros(n)
    np.maximum.at(best, np.r_[a, b], np.r_[unique["jaccard"].to_numpy(), unique["jaccard"].to_numpy()])
    group = np.asarray(ig.Graph(n=n, edges=np.column_stack([a, b]).tolist()).connected_components().membership)
    has_partner = partners > 0
    # Renumber groups 0..g-1 over accounts that have a partner; others get null.
    _, group_id = np.unique(group[has_partner], return_inverse=True)
    lsh_group = pl.Series(np.zeros(n, np.int64)).scatter(np.flatnonzero(has_partner), group_id)
    return nodes.with_columns(
        **columns,
        lsh_partners=pl.Series(partners, dtype=pl.UInt32),
        max_jaccard=pl.Series(best),
        lsh_group=pl.when(pl.Series(has_partner)).then(lsh_group).cast(pl.UInt32),
        lsh_group_size=pl.Series(np.where(has_partner, np.bincount(group)[group], 0), dtype=pl.UInt32),
    )


def community_features(level: str, membership: pl.DataFrame, accounts: pl.DataFrame,
                       pairs: pl.DataFrame) -> pl.DataFrame:
    """Share of members with an LSH partner and LSH pairs inside/leaving each community."""
    lookup = membership.select("node_id", level)
    unique = pairs.select("node_id_a", "node_id_b").unique()
    ends = (unique.join(lookup.rename({"node_id": "node_id_a", level: "a"}), on="node_id_a")
            .join(lookup.rename({"node_id": "node_id_b", level: "b"}), on="node_id_b"))
    internal = ends.filter(pl.col("a") == pl.col("b")).group_by(pl.col("a").alias(level)).agg(
        lsh_pairs_internal=pl.len())
    external = pl.concat([ends.filter(pl.col("a") != pl.col("b")).select(pl.col(side).alias(level))
                          for side in ("a", "b")]).group_by(level).agg(lsh_pairs_external=pl.len())
    return (accounts.join(lookup, on="node_id")
            .group_by(level).agg(size=pl.len(), lsh_accounts=(pl.col("lsh_partners") > 0).sum(),
                                 max_jaccard=pl.col("max_jaccard").max())
            .join(internal, on=level, how="left").join(external, on=level, how="left")
            .with_columns(pl.col("lsh_pairs_internal", "lsh_pairs_external").fill_null(0).cast(pl.UInt32),
                          lsh_account_share=pl.col("lsh_accounts") / pl.col("size"))
            .sort(level))


def run(folder: Path, output_dir: Path, threshold: float = 0.3, num_perm: int = 128, min_set_size: int = 2,
        seed: int = 0, max_bucket: int | None = 1000, clustering_dir: Path | None = None,
        fn_weight: float = 0.9) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; choose another --output-dir")
    started = time.perf_counter()
    nodes, edges = load_month(folder)
    n = nodes.height
    sets = profile_sets(n, edges["source_id"].to_numpy(), edges["target_id"].to_numpy())
    load_seconds = time.perf_counter() - started
    # Candidates are verified exactly, so false positives only cost time: favour recall.
    bands, rows = choose_bands(num_perm, threshold, fn_weight)

    results, tables = {}, []
    for profile in PROFILES:
        pairs, results[profile] = find_pairs(sets[profile], threshold, num_perm, bands, rows,
                                             min_set_size, seed, max_bucket)
        tables.append(pairs.with_columns(profile=pl.lit(profile)))
    pairs = pl.concat(tables).select("profile", pl.all().exclude("profile"))
    account = nodes["account"]
    pairs = (pairs.with_columns(account_a=account.gather(pairs["node_id_a"]),
                                account_b=account.gather(pairs["node_id_b"]))
             .sort("profile", "node_id_a", "node_id_b"))
    accounts = node_table(nodes, sets, pairs)

    community_tables = {}
    clustering_dir = clustering_dir or folder / "clustering"
    membership_file = clustering_dir / "node_communities.parquet"
    if membership_file.exists():
        membership = pl.read_parquet(membership_file)
        if membership["account"].to_list() != nodes["account"].to_list():
            raise ValueError(f"{membership_file} does not match nodes.parquet")
        for level in ("community", "subcommunity"):
            community_tables[f"lsh_{level.replace('community', 'communities')}.parquet"] = \
                community_features(level, membership, accounts, pairs)

    has_partner = accounts["lsh_partners"] > 0
    manifest = {
        "input_folder": folder.name,
        "input_manifest_sha256": sha256(folder / "manifest.json"),
        "source_sha256": json.loads((folder / "manifest.json").read_text())["source_sha256"],
        "profiles": {"out": "set of receivers the account sent to in the month",
                     "in": "set of senders the account received from in the month"},
        "parameters": {"threshold": threshold, "num_perm": num_perm, "bands": bands, "rows": rows,
                       "fn_weight": fn_weight, "min_set_size": min_set_size, "max_bucket": max_bucket,
                       "seed": seed},
        "s_curve": {"steepest_point_approx": (1 / bands) ** (1 / rows),
                    "probability_at_threshold": float(candidate_probability(threshold, bands, rows)),
                    "probability_at_half_threshold": float(candidate_probability(threshold / 2, bands, rows))},
        "results": results,
        "accounts_with_partner": int(has_partner.sum()),
        "lsh_groups": int(accounts["lsh_group"].max() + 1) if has_partner.any() else 0,
        "largest_lsh_group": int(accounts["lsh_group_size"].max()),
        "community_tables": sorted(community_tables) or "skipped: run src.run_clustering first",
        "runtime_seconds": {"load": round(load_seconds, 2), "total": round(time.perf_counter() - started, 2)},
        "versions": {"polars": pl.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                     "igraph": ig.__version__},
    }
    output_dir.mkdir(parents=True)
    pairs.write_parquet(output_dir / "lsh_pairs.parquet")
    accounts.write_parquet(output_dir / "node_lsh.parquet")
    for name, table in community_tables.items():
        table.write_parquet(output_dir / name)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--clustering-dir", type=Path, help="default: <input-dir>/clustering")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--num-perm", type=int, default=128)
    parser.add_argument("--min-set-size", type=int, default=2)
    parser.add_argument("--max-bucket", type=int, default=1000)
    parser.add_argument("--fn-weight", type=float, default=0.9,
                        help="weight of false negatives vs false positives when choosing bands and rows")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    folder = args.input_dir or ROOT / "data" / "processed" / args.month
    manifest = run(folder, args.output_dir or folder / "lsh", args.threshold, args.num_perm,
                   args.min_set_size, args.seed, args.max_bucket, args.clustering_dir, args.fn_weight)
    print(json.dumps({key: manifest[key] for key in ("parameters", "s_curve", "results",
                                                     "accounts_with_partner", "lsh_groups")}, indent=2))


if __name__ == "__main__":
    main()
