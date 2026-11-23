# MinHash and LSH (Person 3)

Pairs of accounts with nearly the same counterparties, found with our own
MinHash and banding, for the November 2022 development month. Read
[NOVEMBER_DATASET.md](NOVEMBER_DATASET.md) first. This step needs
`nodes.parquet`, `edges.parquet` and `manifest.json`, and optionally Person 2's
`clustering/node_communities.parquet` for the community features.

## Run it

From the repository root, with the environment active:

```bash
python -m src.run_clustering --month 2022-11   # optional, enables the community tables
python -m src.run_lsh --month 2022-11          # ~1 s
python -m src.benchmark_lsh                    # optional, ~10 s, reads data/SAML-D.csv
python -m src.evaluate_lsh --month 2022-11     # evaluation only, reads labels
python -m unittest discover -s tests -v
```

For a walk-through with figures, open
[notebooks/03_minhash_lsh.ipynb](../notebooks/03_minhash_lsh.ipynb) (saved
outputs included; it runs in about 5 s).

`run_lsh` writes `data/processed/2022-11/lsh/` and refuses to overwrite it;
pass `--output-dir` for a fresh copy. No labels are read.

| File | Contents |
| --- | --- |
| `lsh_pairs.parquet` | One row per similar pair and profile: `profile` (`out`/`in`), `node_id_a < node_id_b`, accounts, set sizes, `shared`, exact `jaccard`, signature `jaccard_estimate` |
| `node_lsh.parquet` | One row per account: `out_set_size`, `in_set_size`, `lsh_partners_out`, `lsh_partners_in`, `lsh_partners` (distinct, both profiles), `max_jaccard`, `lsh_group` (null without a partner), `lsh_group_size` |
| `lsh_communities.parquet`, `lsh_subcommunities.parquet` | Per Person 2 community/subcommunity: `size`, `lsh_accounts`, `lsh_account_share`, `lsh_pairs_internal`, `lsh_pairs_external`, `max_jaccard`. Only written if the clustering output exists |
| `manifest.json` | Parameters, chosen bands/rows, S-curve values, candidates, recall against exact Jaccard, runtimes, versions |
| `evaluation.json` | Written by `evaluate_lsh` only: precision/recall against labels, per typology, threshold sensitivity |

An `lsh_group` is a connected component of the similarity graph: accounts
linked by any chain of similar pairs.

## Sets, MinHash and banding (MMDS ch. 3)

Each account has two sets, built from the directed edges:

- **out**: the receivers it paid during the month,
- **in**: the senders that paid it.

Accounts controlled by one person tend to pay the same mules or be paid by the
same sources, so each profile is searched separately. Similarity is the Jaccard
similarity J(A, B) = |A ∩ B| / |A ∪ B|.

Implementation: [src/minhash.py](../src/minhash.py), NumPy only.

- **MinHash.** k = 128 universal hash functions h(x) = (a·x + b) mod p with
  p = 2³¹ − 1 stand in for random permutations of the account IDs. The
  signature of a set is the minimum hash over its elements, computed for all
  sets at once with `np.minimum.reduceat` over the CSR arrays. Two signatures
  agree on a row with probability J, so the share of agreeing rows estimates J.
- **Banding.** The signature is cut into b bands of r rows. Sets whose band
  values are equal in at least one band share a bucket and become candidates.
  A pair with similarity s becomes a candidate with probability
  1 − (1 − sʳ)ᵇ (the S-curve).
- **Verification.** Every candidate's exact Jaccard is computed from the sets.
  Only pairs with J ≥ threshold are kept, so the output has no false positives.
  Signatures are only computed for active sets (see below), so memory grows
  with their number and not with the number of accounts.

### Choosing b and r

`choose_bands` tries every r with b = ⌊k/r⌋ and minimizes
w·(false negative area) + (1 − w)·(false positive area) under the S-curve,
measured from the threshold t. With w = 0.5 and t = 0.3 this gives b = 42,
r = 3, whose steepest point (1/b)^(1/r) = 0.29 is at the threshold. A pair at
exactly J = 0.3 is then only found with probability 0.68. On November this
found 81% of the true pairs (`out`) and 84% (`in`).

Because every candidate is verified, a false positive costs one Jaccard
computation, while a false negative is a lost pair. **The pipeline therefore
uses w = 0.9, which gives b = 64, r = 2**: P(candidate) is 0.998 at J = 0.3
and 0.77 at J = 0.15. This puts the S-curve's knee below the threshold,
as MMDS recommends when false negatives must be avoided. It produces about
three times as many candidates (228 instead of 115 on November), which takes
milliseconds to verify.

### Decisions

- **Threshold 0.3.** The Jaccard values of overlapping pairs in November are
  low: of the 512 pairs (out + in) of accounts with ≥ 2 counterparties that
  share any counterparty at all, 113 have J ≥ 0.3 and only 37 have J ≥ 0.5.
  "Nearly identical" (≥ 0.8) would leave 12 pairs. These counts use no labels.
- **Minimum set size 2.** With singletons, two accounts that each made one
  payment to the same hub have J = 1. In this forest of stars that gives about
  2 million pairs, each pair being two leaves of the same star. That is the
  star structure Person 2 already describes, not common control. Only 17,423
  (`out`) and 7,618 (`in`) of 297,535 accounts have ≥ 2 counterparties.
- **Bucket cap 1,000.** A bucket of s accounts produces s(s−1)/2 pairs.
  Larger buckets are skipped and counted in the manifest. None were skipped
  in any window.

## Results on November

| | out | in |
| --- | ---: | ---: |
| Active sets (≥ 2 counterparties) | 17,423 | 7,618 |
| Candidate pairs | 135 | 93 |
| Verified pairs, J ≥ 0.3 | 43 | 70 |
| Exact pairs, J ≥ 0.3 | 43 | 70 |
| Recall vs exact | 1.00 | 1.00 |
| Share of candidates kept | 0.32 | 0.75 |
| MAE of signature estimate | 0.044 | 0.031 |
| LSH runtime | 0.11 s | 0.04 s |

112 accounts have at least one partner. They form 42 LSH groups of 2–6
accounts.

**Relation to Person 2's communities.** Two similar accounts share a
counterparty, so they are two hops apart and always fall in the same
component. Since the global communities equal the components, all 113 pairs
are internal at the `community` level. At the `subcommunity` level 144 of
the 185 pair ends are external: LSH links accounts that per-component Louvain
puts in different groups. Two senders paying the same mules land in
different subcommunities around their own stars. This is the case the
proposal's risk section describes, where LSH supplements clustering.

## Accuracy, runtime and memory

`src/benchmark_lsh.py` writes CSVs, `summary.json` and the figure to
`data/processed/lsh_benchmark/`.

![MinHash/LSH benchmark](lsh_benchmark.png)

- **Left:** 5,000 synthetic pairs of sets with 5–60 elements and uniformly
  spread Jaccard. The share of pairs that become candidates follows
  1 − (1 − sʳ)ᵇ for both band choices.
- **Middle:** the error of the signature estimate falls as 1/√k and matches
  the binomial prediction √(2/π · J(1 − J)/k). With k = 128 the MAE is 0.025.
- **Right:** windows of the full CSV starting with the first calendar month.
  Note that month 1 is the partial October 2022, from 7 October.

| Months | Accounts | Profile | Active sets | Candidates | Pairs | Recall | LSH (s) | LSH peak (MB) | Exact X Xᵀ (s) | All pairs (s, extrapolated) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 258,005 | out | 16,773 | 221 | 1 | 1.00 | 0.10 | 106 | 0.005 | 12.5 |
| | | in | 2,124 | 65 | 16 | 1.00 | 0.01 | 16 | 0.002 | 0.1 |
| 2 | 397,682 | out | 17,876 | 156 | 2 | 1.00 | 0.12 | 109 | 0.006 | 15.6 |
| | | in | 3,936 | 166 | 34 | 1.00 | 0.02 | 32 | 0.003 | 0.4 |
| 4 | 540,873 | out | 20,113 | 1,832 | 296 | 1.00 | 0.16 | 104 | 0.011 | 27.5 |
| | | in | 15,636 | 793 | 434 | 1.00 | 0.09 | 105 | 0.007 | 9.2 |
| 8 | 736,925 | out | 21,619 | 4,152 | 58 | 1.00 | 0.18 | 107 | 0.014 | 34.9 |
| | | in | 19,317 | 1,789 | 543 | 1.00 | 0.12 | 106 | 0.009 | 17.2 |
| 11 | 855,460 | out | 21,813 | 6,040 | 19 | 1.00 | 0.19 | 105 | 0.016 | 38.9 |
| | | in | 20,295 | 2,637 | 571 | 1.00 | 0.13 | 108 | 0.011 | 20.9 |

"All pairs" times the vectorized Jaccard of 200,000 random active pairs and
scales it to all n(n−1)/2 pairs. Peak memory is NumPy's, measured with
`tracemalloc`. It is dominated by the hash chunk, not by the number of
accounts.

Findings:

- LSH finds every pair in every window. It is 160–200× faster than comparing
  all pairs on the full 11 months, and 9–130× faster on the smaller windows,
  since its cost grows with the number of active sets and not with their square.
- **The exact sparse product X Xᵀ is faster still.** It only visits pairs that
  share an element, costing Σ over counterparties of (number of accounts that
  use it)². In SAML-D that sum is tiny because almost no counterparty is
  shared. Real bank data has popular counterparties, such as merchants,
  payroll and utilities, used by millions of accounts, and there X Xᵀ grows
  quadratically while LSH stays linear in the number of sets. We use X Xᵀ as
  the exact ground truth for recall. On this dataset, LSH is not the only
  feasible method.
- **Longer windows are not better for `out`.** Pairs with J ≥ 0.3 drop from 296
  (4 months) to 19 (11 months): as accounts keep paying new receivers, their
  sets grow and overlaps are diluted. LSH should be run per month (or per
  window of a few months), not once on the full year.

## Evaluation-only diagnostic

`src/evaluate_lsh.py` joins labels after the fact. An account is suspicious if
it sends or receives a laundering transaction in November: 760 of 297,535
accounts (base rate 0.26%).

| | Flagged | Suspicious | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| LSH (has a partner) | 112 | 112 | 1.00 | 0.15 |
| Top 112 accounts by number of counterparties | 112 | 0 | 0.00 | 0.00 |

Per typology (share of each typology's suspicious accounts that LSH flags):

| Caught | Recall | Missed (0 flagged) |
| --- | --- | --- |
| Bipartite 11/18, Stacked Bipartite 17/31, Scatter-Gather 2/4, Fan_Out 6/15 | 0.40–0.61 | Cash_Withdrawal, Behavioural_Change_1 and _2, Smurfing, Over-Invoicing, Cycle |
| Layered_Fan_Out 15/63, Fan_In 7/30, Structuring 34/185, Layered_Fan_In 5/43 | 0.12–0.24 | |
| Single_large 6/57, Gather-Scatter 5/54, Deposit-Send 4/127 | 0.03–0.11 | |

Typologies where several accounts pay or are paid by the same group of mule
accounts are caught. Typologies defined by amounts, cash, timing or a single
counterparty are invisible to set similarity. That is expected, and it is why
LSH is one feature among several for Isolation Forest.

Sensitivity, using exact pairs from both profiles:

| Min set size | Threshold | Pairs | Flagged accounts | Precision | Recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.3 | 1,986,874 | 266,325 | 0.002 | 0.60 |
| 2 | 0.1 | 227 | 190 | 1.00 | 0.25 |
| 2 | 0.2 | 160 | 155 | 1.00 | 0.20 |
| 2 | 0.3 | 113 | 112 | 1.00 | 0.15 |
| 2 | 0.5 | 37 | 24 | 1.00 | 0.03 |
| 2 | 0.8 | 12 | 13 | 1.00 | 0.02 |

**Caveats.**

- SAML-D is synthetic. Normal accounts in its generator almost never share
  counterparties, which is why precision is perfect. Real data would not be
  this clean.
- The minimum set size and threshold were motivated by the label-free counts
  above. However, this table was computed on the development month, so it is
  not an independent test. Keep the parameters fixed and check them on the
  evaluation month.
- Lowering the threshold to 0.1 raises recall to 0.25 without losing
  precision on November. Whether to use it is a group decision to make before
  looking at the evaluation month.

**Suggestions for Person 4:** use `lsh_account_share`, `lsh_pairs_external`
and `max_jaccard` from `lsh_subcommunities.parquet` (or the community
version) as Isolation Forest features. Also use `lsh_partners` from
`node_lsh.parquet` directly when ranking accounts. The supervised baseline
can use the same per-account columns.

## Files

| Path | Purpose |
| --- | --- |
| [src/minhash.py](../src/minhash.py) | Sets in CSR form, MinHash signatures, S-curve, choice of b and r, banding, verification, exact pairs via X Xᵀ |
| [src/run_lsh.py](../src/run_lsh.py) | Month pipeline: both profiles, per-account and per-community tables, manifest |
| [src/benchmark_lsh.py](../src/benchmark_lsh.py) | S-curve, estimate error, runtime and memory on growing windows, figure |
| [src/evaluate_lsh.py](../src/evaluate_lsh.py) | Evaluation only: labels, per-typology recall, threshold sensitivity |
| [tests/](../tests/) | `test_minhash.py`, `test_run_lsh.py` |

## References

- Leskovec, Rajaraman, Ullman. *Mining of Massive Datasets*, ch. 3 (MinHash, LSH banding, the S-curve).
- Broder (1997). On the resemblance and containment of documents. *Compression and Complexity of Sequences*.
