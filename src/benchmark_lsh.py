"""Accuracy, runtime and memory of MinHash/LSH versus exact Jaccard.

1. Synthetic set pairs with known Jaccard: empirical S-curve against
   1 - (1 - s^r)^b, and signature estimate error against signature length.
2. SAML-D windows of 1, 2, 4, 8 and all months read from the raw CSV: LSH
   versus the exact sparse product X X^T, and the extrapolated cost of
   comparing all pairs one by one.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import tracemalloc

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.minhash import (Sets, candidate_probability, choose_bands, estimated_jaccard, exact_pairs, jaccard,
                         lsh_candidates, signatures, similar_pairs)
from src.run_clustering import ROOT

COLORS = {"out": "#2a78d6", "in": "#eb6834"}
BAND_CHOICES = {(42, 3): "#2a78d6", (64, 2): "#eb6834"}


def synthetic_pairs(count: int, seed: int = 0) -> tuple[Sets, np.ndarray]:
    """Sets 2i and 2i+1 of 5-60 elements share a uniform random number of them."""
    rng = np.random.default_rng(seed)
    owners, elements = [], []
    for i in range(count):
        size = rng.integers(5, 60)
        shared = rng.choice(10**6, rng.integers(0, size + 1), replace=False)
        for owner in (2 * i, 2 * i + 1):
            own = np.r_[shared, rng.choice(10**6, size - len(shared))]
            owners += [owner] * len(own)
            elements += own.tolist()
    return Sets.from_pairs(2 * count, owners, elements), np.arange(0, 2 * count, 2)


def synthetic_accuracy(count: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    sets, a = synthetic_pairs(count)
    exact = jaccard(sets, a, a + 1)
    errors = []
    for k in (16, 32, 64, 128, 256):
        estimate = estimated_jaccard(signatures(sets, k), a, a + 1)
        errors.append({"num_perm": k, "mae": float(np.abs(estimate - exact).mean()),
                       # Mean absolute error of a binomial share is about sqrt(2/pi) * sd.
                       "theory": float(np.mean(np.sqrt(2 / np.pi * exact * (1 - exact) / k)))})
    signature = signatures(sets, 128)
    rows = []
    for bands, rows_per_band in BAND_CHOICES:
        found = set(zip(*(x.tolist() for x in lsh_candidates(signature, bands, rows_per_band)[:2])))
        hit = np.array([(i, i + 1) in found for i in a])
        bins = np.minimum((exact * 20).astype(int), 19)
        for b in range(20):
            inside = bins == b
            if inside.any():
                rows.append({"bands": bands, "rows": rows_per_band, "jaccard": float(exact[inside].mean()),
                             "found": float(hit[inside].mean()), "pairs": int(inside.sum())})
    return pl.DataFrame(rows), pl.DataFrame(errors)


def load_windows(csv_path: Path, months: list[int]) -> dict[int, pl.DataFrame]:
    """Distinct (sender, receiver) pairs for windows of the first k calendar months."""
    raw = (pl.scan_csv(csv_path, schema_overrides={"Sender_account": pl.String, "Receiver_account": pl.String,
                                                   "Date": pl.String})
           .select("Sender_account", "Receiver_account",
                   month=pl.col("Date").str.strptime(pl.Date, "%Y-%m-%d").dt.truncate("1mo"))
           .collect())
    calendar = sorted(raw["month"].unique().to_list())
    windows = {}
    for k in months:
        k = min(k, len(calendar))
        windows[k] = (raw.filter(pl.col("month") <= calendar[k - 1])
                      .select("Sender_account", "Receiver_account").unique())
    return windows


def measure_window(months: int, edges: pl.DataFrame, threshold: float, num_perm: int, min_set_size: int,
                   bands: int, rows: int, brute_sample: int) -> list[dict]:
    ids = pl.concat([edges["Sender_account"], edges["Receiver_account"]]).unique().sort()
    lookup = pl.DataFrame({"account": ids, "id": np.arange(len(ids))})
    source = edges.join(lookup, left_on="Sender_account", right_on="account")["id"].to_numpy()
    target = edges.join(lookup, left_on="Receiver_account", right_on="account")["id"].to_numpy()
    results = []
    for profile, (owner, element) in {"out": (source, target), "in": (target, source)}.items():
        sets = Sets.from_pairs(len(ids), owner, element)
        active = sets.sizes() >= min_set_size
        tracemalloc.start()
        started = time.perf_counter()
        result = similar_pairs(sets, threshold, num_perm, bands, rows, active, max_bucket=1000)
        lsh_seconds = time.perf_counter() - started
        lsh_memory = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        tracemalloc.start()
        started = time.perf_counter()
        true_a, true_b, _ = exact_pairs(sets, threshold, active)
        exact_seconds = time.perf_counter() - started
        exact_memory = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        # Comparing every active pair: time a random sample and extrapolate.
        members = np.flatnonzero(active)
        rng = np.random.default_rng(0)
        left, right = rng.choice(members, brute_sample), rng.choice(members, brute_sample)
        matrix = sets.matrix()
        started = time.perf_counter()
        jaccard(sets, left, right, matrix)
        per_pair = (time.perf_counter() - started) / brute_sample
        all_pairs = len(members) * (len(members) - 1) / 2

        found = set(zip(result.a.tolist(), result.b.tolist()))
        truth = set(zip(true_a.tolist(), true_b.tolist()))
        results.append({
            "months": months, "profile": profile, "accounts": len(ids), "edges": edges.height,
            "active_sets": int(active.sum()), "candidates": result.candidates,
            "skipped_buckets": result.skipped_buckets,
            "pairs": len(found), "exact_pairs": len(truth),
            "recall": len(found & truth) / len(truth) if truth else 1.0,
            "lsh_seconds": lsh_seconds, "lsh_peak_mb": lsh_memory / 2**20,
            "exact_seconds": exact_seconds, "exact_peak_mb": exact_memory / 2**20,
            "all_pairs": all_pairs, "brute_force_seconds_extrapolated": per_pair * all_pairs,
        })
        print(results[-1])
    return results


def plot(curve: pl.DataFrame, errors: pl.DataFrame, scaling: pl.DataFrame, threshold: float, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    grid = np.linspace(0, 1, 200)
    for (bands, rows), color in BAND_CHOICES.items():
        part = curve.filter((pl.col("bands") == bands) & (pl.col("rows") == rows))
        axes[0].plot(grid, candidate_probability(grid, bands, rows), color=color, linewidth=1.5)
        axes[0].scatter(part["jaccard"], part["found"], color=color, s=14, zorder=3,
                        label=f"b={bands}, r={rows}")
    axes[0].axvline(threshold, color="#5f5e58", linewidth=1, linestyle=":")
    axes[0].set_title("Share of pairs that become candidates", loc="left", fontsize=10)
    axes[0].set_xlabel("Jaccard similarity (lines: 1 − (1 − sʳ)ᵇ)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")

    axes[1].plot(errors["num_perm"], errors["mae"], color="#2a78d6", linewidth=2, marker="o", markersize=5,
                 label="measured")
    axes[1].plot(errors["num_perm"], errors["theory"], color="#5f5e58", linewidth=1, linestyle="--",
                 label="≈ √(2/π · J(1−J)/k)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_title("Mean absolute error of estimated Jaccard", loc="left", fontsize=10)
    axes[1].set_xlabel("Signature length k")
    axes[1].legend(frameon=False, fontsize=9)

    for profile, color in COLORS.items():
        part = scaling.filter(pl.col("profile") == profile).sort("months")
        axes[2].plot(part["accounts"], part["lsh_seconds"], color=color, linewidth=2, marker="o", markersize=5,
                     label=f"LSH, {profile}")
        axes[2].plot(part["accounts"], part["brute_force_seconds_extrapolated"], color=color, linewidth=1,
                     linestyle="--", label=f"all pairs, {profile} (extrapolated)")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_title("Runtime (s) on growing SAML-D windows", loc="left", fontsize=10)
    axes[2].set_xlabel("Accounts in window")
    axes[2].legend(frameon=False, fontsize=8, loc="center right")
    for axis in axes:
        axis.grid(color="#e4e3dd", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "SAML-D.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "lsh_benchmark")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--num-perm", type=int, default=128)
    parser.add_argument("--min-set-size", type=int, default=2)
    parser.add_argument("--fn-weight", type=float, default=0.9)
    parser.add_argument("--synthetic-pairs", type=int, default=5000)
    parser.add_argument("--brute-sample", type=int, default=200_000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    curve, errors = synthetic_accuracy(args.synthetic_pairs)
    print(errors)
    bands, rows = choose_bands(args.num_perm, args.threshold, args.fn_weight)
    scaling = []
    for months, edges in load_windows(args.csv, [1, 2, 4, 8, 12]).items():
        scaling += measure_window(months, edges, args.threshold, args.num_perm, args.min_set_size,
                                  bands, rows, args.brute_sample)
    scaling = pl.DataFrame(scaling)

    curve.write_csv(args.output_dir / "s_curve.csv")
    errors.write_csv(args.output_dir / "estimate_error.csv")
    scaling.write_csv(args.output_dir / "scaling.csv")
    plot(curve, errors, scaling, args.threshold, args.output_dir / "lsh_benchmark.png")
    summary = {"created": datetime.now().isoformat(timespec="seconds"), "bands": bands, "rows": rows,
               "parameters": vars(args) | {"csv": args.csv.name, "output_dir": args.output_dir.name},
               "estimate_error": errors.to_dicts(), "scaling": scaling.to_dicts()}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(scaling)


if __name__ == "__main__":
    main()
