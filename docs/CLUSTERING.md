# Graph clustering and betweenness (Person 2)

Louvain communities, the symmetrization decision, betweenness, and directed
cycles, for the November 2022 development month and the full dataset. Read
[NOVEMBER_DATASET.md](NOVEMBER_DATASET.md) first; this step only needs
`nodes.parquet`, `edges.parquet`, and `manifest.json`.

## Run it

From the repository root, with the environment active (run as modules so
`src.` imports resolve):

```bash
python -m src.run_clustering --month 2022-11       # ~1.5 min
python -m src.evaluate_clustering --month 2022-11  # evaluation only, reads labels

# All 11 months: ~10 min. No labels are read.
python -m src.build_window
python -m src.run_clustering --input-dir data/processed/2022-10_2023-08

python -m src.benchmark_betweenness --month 2022-11  # optional, ~10 min
python -m src.benchmark_clustering                   # optional, ~15 min
python -m unittest discover -s tests -v
```

For a walk-through with figures, open
[notebooks/02_graph_clustering.ipynb](../notebooks/02_graph_clustering.ipynb)
(saved outputs included).

`run_clustering` writes `<input folder>/clustering/` and refuses to overwrite it;
pass `--output-dir` for a fresh copy. It is deterministic for a given seed. On
Windows, a virtual environment inside a deep OneDrive path can hit the
260-character path limit while installing NumPy; create it at a short path such
as `%USERPROFILE%\.venvs\aml-project` instead.

| File | Contents |
| --- | --- |
| `node_communities.parquet` | One row per account: `node_id`, `account`, `component`, `community`, `subcommunity`, in/out degree, in/out transaction counts, `betweenness`, `betweenness_norm`, `reciprocal_partners`, `long_cycles`, `bridge_edges` |
| `communities.parquet` | One row per `community`; see the feature table below |
| `subcommunities.parquet` | The same features per `subcommunity` |
| `manifest.json` | Modularity of every level, comparison with igraph and between symmetrization rules, cycle counts, runtimes, versions |
| `evaluation.json` | Written by `evaluate_clustering` only: labels against groups, account rankings, and typologies |

No labels are read, except by `evaluate_clustering`. Group IDs are arbitrary
integers.

| Feature | Meaning |
| --- | --- |
| `size`, `component_size` | Accounts in the group and in its connected component |
| `internal_edges`, `internal_weight`, `external_edges` | Directed edges inside the group, their transaction count, and directed edges crossing its border |
| `density` | `internal_edges` / (size · (size − 1)) |
| `hub_share` | Largest number of neighbours inside the group / (size − 1). 1 is a perfect star |
| `component_modularity` | Q of the group's whole component with that component's own 2m; 0 if the component is one group |
| `max_betweenness`, `top_betweenness_account` | Highest raw betweenness in the group, and its account |
| `max_betweenness_norm` | Highest `betweenness_norm`. See the warning under Betweenness |
| `cycle_rank` | Independent undirected cycles: undirected edges − size + 1 |
| `reciprocal_pairs`, `long_cycles` | Directed cycles of length 2 and of length 3–8 with all accounts inside the group |

Amount, country, and payment-type features belong to Person 4, and LSH features
to Person 3's `lsh_subcommunities.parquet`.

## Results at a glance

| | November | All 11 months |
| --- | ---: | ---: |
| Accounts | 297,535 | 855,460 |
| Undirected edges | 277,317 | 840,580 |
| Connected components | 20,242 | 15,592 |
| Largest component | 116 | 954 |
| Independent undirected cycles | 24 | 712 |
| `community` groups (= components, ARI 1.0) | 20,242 | 15,592 |
| `subcommunity` groups | 22,320 | 39,346 |
| Components split by Louvain | 1,821 (9%) | 11,119 (71%) |
| Q inside the 15 largest components | 0.58–0.79 | 0.96–0.97 |
| Components with Q > 0.3 | 81 | 706 |
| Directed cycles of length 2 | 6,943 | 46,917 |
| Directed cycles of length 3–8 | 0 | 9 |

Evaluation-only results for November are at the end. **Main finding: accounts
joining otherwise separate stars are the structural signal for laundering.**

## Louvain in short (Blondel et al., 2008)

Modularity of a partition of a weighted undirected graph is

Q = 1/(2m) Σ_ij [A_ij − γ k_i k_j / (2m)] δ(c_i, c_j),

with k_i the weighted degree, 2m = Σ_i k_i, and resolution γ = 1.

- **Phase 1 (local moving).** Every node starts alone. Visit nodes in random
  order; remove node i from its community and insert it into the neighbouring
  community D that maximizes ΔQ = (1/m)[k_i,D − γ Σ_tot(D) k_i / (2m)], where
  k_i,D is the weight from i into D. Stay put if nothing is strictly better.
  Sweep until no node moves; this is a local optimum for single moves.
- **Phase 2 (aggregation).** Each community becomes a node; edge weights are
  summed and internal weight becomes a self-loop, so Q is unchanged.
- Repeat both phases until phase 1 moves nothing. Each pass is one level.

Implementation: [src/louvain.py](../src/louvain.py) (both phases, modularity,
per-component and directed modularity, symmetrization). Phase 1 is plain Python
over CSR arrays.

### Check against igraph

On Zachary's karate club, 100 seeded runs each (the tests in
[tests/test_louvain.py](../tests/test_louvain.py) repeat this with 50):

| | Mean Q | Min | Max |
| --- | ---: | ---: | ---: |
| Own phase 1 | 0.352 | 0.256 | 0.399 |
| igraph level 0 | 0.353 | 0.277 | 0.399 |
| Own full Louvain | 0.416 | 0.392 | 0.4198 |
| igraph full | 0.415 | 0.392 | 0.4198 |

0.4198 is the known optimum. The tests also check that our modularity equals
igraph's on weighted graphs with loops, that no single move improves a phase-1
result, and that aggregation preserves Q.

On November (seed 0), both implementations go through nearly the same levels:
own 22,459 → 20,270 → 20,242 communities, igraph 22,458 → 20,270 → 20,242.
Phase-1 modularity is 0.99733 (own) vs 0.99734 (igraph); final Q is 0.99985
for both.

## Directed graph: symmetrization decision

Louvain's null model is for undirected graphs. **Decision: sum both directions,
w(u,v) = w(u→v) + w(v→u)**, i.e. A + Aᵀ with transaction counts as weights.
This is igraph's `as_undirected(combine_edges="sum")`.

- It keeps every transaction, so 2m equals twice the transaction count and a
  pair that trades both ways counts as more strongly tied.
- Direction is not lost for later steps: `node_communities.parquet` keeps
  in/out degree and counts, and directed cycles are counted on the directed
  graph.
- It barely matters here. Only 6,943 of 277,317 undirected pairs have
  transactions in both directions. Rerunning Louvain with the alternatives gives:

| Rule | November `subcommunity` groups | ARI vs sum | All months groups | ARI vs sum |
| --- | ---: | ---: | ---: | ---: |
| sum | 22,320 | 1 | 39,346 | 1 |
| max | 22,319 | 0.99999 | 39,331 | 0.99994 |
| binary | 22,334 | 0.9997 | 39,002 | 0.9989 |

At `community` level all three give the same partition. On November the directed
(Leicht–Newman, 2008) modularity of the resulting subcommunities is 0.99746 for
sum and max and 0.99735 for binary, so sum loses nothing on the directed
objective either.

## What the graph looks like, and what that means for Louvain

The month is not one network but **20,242 separate connected components**. The
largest has 116 accounts. The undirected graph is almost a forest, with **24
independent cycles in the whole month**. Median degree is 1, and components are
stars around hub accounts.

Consequences:

1. **Louvain with the global null model returns exactly the connected
   components** (ARI 1.0, also in igraph, and on all 11 months). Raising the
   resolution barely helps: in igraph, γ = 10 splits one component and
   γ = 1000 gives only 20,383 communities. With 2m ≈ 1.8 million, the penalty
   for joining two parts of a component is negligible, so every edge inside a
   component pulls it together. Louvain never joins separate components, since
   that gain is negative. Q = 0.99985 mostly reflects that there are 20k
   components, not good clustering.
2. We therefore also provide **`subcommunity`: Louvain run independently
   inside each component, with that component's own 2m.** It splits 1,821
   components, giving 22,320 groups, max size 54. Implemented as a per-node
   2m in the same code (`louvain(..., components=...)`), not as 20k separate
   runs.
3. **Judge these with Q inside each component**, where one group per component
   gives 0 (`component_modularity`). Whole-graph Q cannot tell the levels apart.

### Quality and stability

Q above about 0.3 is the usual rule of thumb for real community structure
(Clauset, Newman and Moore, 2004).

- **15 largest November components:** Q is 0.58–0.79. Our result matches
  igraph's within 0.001, with NMI at least 0.95. Girvan–Newman gets Q within
  about 0.01 and NMI at least 0.92.
- **Most components have no structure to find.** Only 7% of those under 20
  accounts are split (mean Q 0.008), against 78% of the 46 with 50 or more
  (mean Q 0.43). Leaving a single star whole is correct.
- **Stable across seeds.** Ten seeds give 22,318–22,322 groups, with ARI at
  least 0.998 between any two runs, even on accounts in split components only.
- **All communities are connected** (`disconnected_communities` = 0 in the
  manifest, in both windows), which Louvain does not guarantee. `cycle_rank` is
  therefore exact.

### Directed cycles

Symmetrizing hides the shortest directed cycle: A → B → A becomes one undirected
edge, so `cycle_rank` cannot see it. `directed_cycles` enumerates simple cycles
up to length 8 on the directed graph, using networkx on the strongly connected
parts. Longer cycles are not counted.

In November every directed cycle has length 2. Over all 11 months, 9 longer
cycles appear, of length 5–8, on 59 accounts. They cannot be seen in one month,
since their edges are spread over time.

## Betweenness

[src/betweenness.py](../src/betweenness.py) implements Brandes (2001) for
hop-count shortest paths on the undirected graph. Transaction counts measure
tie strength, not distance, so weights are ignored. With a sample S of BFS
roots, each root's dependencies are scaled by n/|S| (Brandes and Pich, 2007).
With all roots it equals igraph's exact `betweenness(directed=False)`; on
November the maximum absolute difference is 0.0.

`betweenness_norm` divides by (n_c − 1)(n_c − 2)/2, the number of pairs in the
account's component, so values are comparable across component sizes.

**Warning: use raw `betweenness` to find intermediaries, not `betweenness_norm`.**
The hub of any perfect star has `betweenness_norm` = 1.0, so every ordinary hub
gets the maximum. The highest raw value in any unsplit November component is
1,378, and only 56 accounts exceed it.

### Sampled BFS roots: runtime and accuracy

`src/benchmark_betweenness.py` compares our sampled estimate with igraph's
exact betweenness on two graphs: a connected, medium-sized Barabási–Albert
graph (10,000 nodes, 29,994 edges, seed 0) and the November graph. Values are
means over 3 root samples. The CSV, `summary.json`, and figure are written to
`data/processed/2022-11/betweenness_benchmark/`.

![Sampled betweenness benchmark](betweenness_benchmark.png)

| Graph | Roots | Share | Own sampled (s) | Spearman ρ | Top-1% overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Barabási–Albert | 10 | 0.1% | 0.8 | 0.82 | 0.49 |
| | 100 | 1% | 9.4 | 0.88 | 0.59 |
| | 300 | 3% | 28.2 | 0.90 | 0.80 |
| | 1,000 | 10% | 91.2 | 0.93 | 0.90 |
| | exact (igraph) | 100% | 29.7 | 1 | 1 |
| SAML-D November | 300 | 0.1% | 0.2 | 0.12 | 0.04 |
| | 3,000 | 1% | 0.5 | 0.38 | 0.26 |
| | 30,000 | 10% | 3.6 | 0.86 | 0.62 |
| | 100,000 | 34% | 11.6 | 0.98 | 0.80 |
| | 297,535 (own exact) | 100% | 29.0 | 1 | 1 |
| | exact (igraph) | 100% | 2.4 | 1 | 1 |

Runtime grows linearly with the number of roots: about 76 ms per root on the
BA graph and about 0.1 ms on November. Our exact betweenness on the BA graph
would therefore take about 13 minutes (extrapolated, not run), compared with
30 s for igraph's C implementation. Within one language, sampling 1% of the
roots is about 100× cheaper than exact.

Findings:

- **Connected graph:** sampling works as intended. 1% of the roots ranks
  nodes with ρ = 0.88, and 3–10% recovers 80–90% of the true top-1% nodes.
- **SAML-D:** sampling is the wrong tool. A root only reaches its own
  component, so k roots cover at most k of the 20,242 components. Every other
  component gets betweenness 0, and 1% sampling gives ρ = 0.38. Exact
  betweenness costs only Σ_c n_c·m_c because components are small. **`run_clustering`
  therefore computes exact betweenness**, which is the proposal's alternative of
  computing it within each community. Sampling is only needed if a future window
  produces a large connected component; it should then sample roots within each
  component.

## Runtime and memory on growing windows

`src/benchmark_clustering.py` runs on the first 1, 2, 4, 8, and 11 calendar
months, the same windows as Person 3's LSH benchmark. Month 1 is the partial
October 2022, from 7 October. Results are written to
`data/processed/clustering_benchmark/`.

![Clustering runtime and memory](clustering_scaling.png)

| Months | Accounts | Largest component | Louvain own (s) | Louvain igraph (s) | Betweenness own (s) | Betweenness igraph (s) | Louvain peak (MB) | Betweenness peak (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 258,005 | 102 | 4.4 | 1.1 | 18 | 1.5 | 97 | 40 |
| 2 | 397,682 | 218 | 10.7 | 3.4 | 53 | 4.5 | 150 | 63 |
| 4 | 540,873 | 395 | 14.1 | 2.5 | 83 | 6.8 | 205 | 86 |
| 8 | 736,925 | 632 | 16.3 | 3.4 | 189 | 14.3 | 281 | 118 |
| 11 | 855,460 | 954 | 15.1 | 3.6 | 320 | 24.0 | 327 | 138 |

These are single runs and timing is noisy: the full pipeline measured Louvain at
26 s and igraph at 7.5 s on the same 11-month graph. Peak memory is what
`tracemalloc` sees in our Python code, so igraph's C code is not included. The
betweenness peak uses a sample of 1,000 roots, since working memory does not
depend on the number of roots.

- **Louvain scales well,** and takes under half a minute on the full data.
- **Exact betweenness grows faster than the data:** 18× the time for 3.3× the
  accounts, because components grow with the window. Our Python is about 13×
  slower than igraph, which is the risk the proposal named, but it still finishes
  in about 6 minutes.
- **Memory grows linearly** and is not a limit for this dataset.

## Evaluation-only diagnostic

`src/evaluate_clustering.py` joins labels after the fact. An account is suspicious
if it sends or receives a laundering transaction in November: 760 of 297,535
accounts (base rate 0.26%). **It runs on the development month only.** Labels
outside November were deliberately not read.

| Flag or ranking | Accounts | Precision | Recall |
| --- | ---: | ---: | ---: |
| Bridge account (`bridge_edges` > 0) | 3,914 | 0.115 | 0.60 |
| Top 100 by raw `betweenness` | 100 | 0.82 | 0.11 |
| Top 760 by raw `betweenness` | 760 | 0.23 | 0.23 |
| Top 100 by `betweenness_norm` | 100 | 0.00 | 0.00 |
| Top 100 by number of connections | 100 | 0.00 | 0.00 |
| On a reciprocal pair | 8,536 | 0.003 | 0.03 |
| In a split component | 34,916 | 0.018 | 0.84 |

| Level | Groups | With a suspicious account | In groups with a suspicious majority |
| --- | ---: | ---: | ---: |
| `community` | 20,242 | 172 | 51 suspicious accounts |
| `subcommunity` | 22,320 | 479 | 211 suspicious accounts |

AUC of each group feature for "this group holds a suspicious account". Below 0.5
means the feature is lower in those groups, which Isolation Forest can still use:

| Feature | `community` | `subcommunity` |
| --- | ---: | ---: |
| `component_modularity` | 0.50 | 0.94 |
| `external_edges` | 0.50 | 0.89 |
| `component_size` | 0.68 | 0.81 |
| `max_betweenness` | 0.67 | 0.71 |
| `size` | 0.68 | 0.42 |
| `density` | 0.34 | 0.58 |
| `hub_share` | 0.11 | 0.42 |
| `max_betweenness_norm` | 0.19 | 0.19 |
| `reciprocal_pairs` | 0.53 | 0.49 |
| `cycle_rank` | 0.52 | 0.50 |
| `long_cycles` | 0.50 | 0.50 |

Share of each typology's accounts with each signal (top 760 by `betweenness`):

| Typology | Accounts | In split component | Bridge | Top 760 |
| --- | ---: | ---: | ---: | ---: |
| Structuring | 185 | 1.00 | 0.62 | 0.40 |
| Deposit-Send | 127 | 0.98 | 0.76 | 0.10 |
| Layered_Fan_Out | 63 | 0.87 | 0.63 | 0.35 |
| Single_large | 57 | 0.68 | 0.61 | 0.05 |
| Gather-Scatter | 54 | 1.00 | 0.57 | 0.44 |
| Layered_Fan_In | 43 | 1.00 | 0.63 | 0.58 |
| Cash_Withdrawal | 42 | 0.48 | 0.38 | 0.00 |
| Stacked Bipartite | 31 | 1.00 | 0.77 | 0.16 |
| Fan_In | 30 | 1.00 | 0.63 | 0.03 |
| Behavioural_Change_2 | 27 | 0.00 | 0.00 | 0.00 |
| Behavioural_Change_1 | 26 | 0.00 | 0.00 | 0.00 |
| Smurfing | 24 | 0.42 | 0.42 | 0.04 |
| Bipartite | 18 | 1.00 | 0.72 | 0.06 |
| Fan_Out | 15 | 1.00 | 0.67 | 0.47 |
| Over-Invoicing | 12 | 1.00 | 0.92 | 0.08 |
| Scatter-Gather | 4 | 1.00 | 0.75 | 0.00 |
| Cycle | 2 | 1.00 | 1.00 | 0.00 |

Accounts can have several typologies. Structure catches typologies where an
account links otherwise separate groups. It misses Behavioural_Change_1 and _2
completely, and they need amount and timing features. Neither Cycle account lies
on a directed cycle within November. That fits cycles being spread over time, but
the labels needed to confirm it are outside the development month.

**Caveats.**

- SAML-D is synthetic. Normal accounts form isolated stars because the generator
  rarely gives them shared counterparties, so anything joining two stars stands
  out. Real bank data has merchants, payroll, and utilities linking millions of
  accounts, and these numbers should not be expected there.
- This is the development month, so it is not an independent test.
- **Do not choose features from the AUC table.** That would leak labels into a
  method meant to be unsupervised. Fix the feature list on other grounds and check
  it on the evaluation month.
- The share of split components rises from 9% in November to 71% over 11 months,
  so joining stars stops being unusual on long windows. This is an inference from
  label-free counts, not a tested result.

**Suggestions for Person 4:**

- Score `subcommunities.parquet`, on monthly windows. `component_modularity` and
  `external_edges` only carry information at this level, and suspicious accounts
  are more concentrated there. For other months, run Person 1's
  `prepare_development` with the frozen encoding map, then `run_clustering`.
- Use raw `max_betweenness`, not `max_betweenness_norm`. When ranking accounts,
  use `betweenness` and `bridge_edges`.
- Join `lsh_subcommunities.parquet` on `subcommunity`. LSH links exactly the
  accounts that subcommunities separate.

## Files

| Path | Purpose |
| --- | --- |
| [src/louvain.py](../src/louvain.py) | Graph structure, symmetrization, modularity (whole-graph, per component, directed), Louvain phases 1 and 2 |
| [src/betweenness.py](../src/betweenness.py) | Brandes betweenness, exact or with sampled roots |
| [src/run_clustering.py](../src/run_clustering.py) | Pipeline for a month or window: communities, betweenness, directed cycles, community features, manifest |
| [src/build_window.py](../src/build_window.py) | Graph tables for a span of months, by default the whole dataset |
| [src/evaluate_clustering.py](../src/evaluate_clustering.py) | Evaluation only: labels, rankings, typologies |
| [src/benchmark_betweenness.py](../src/benchmark_betweenness.py) | Sampled vs exact betweenness and figure |
| [src/benchmark_clustering.py](../src/benchmark_clustering.py) | Runtime and memory on growing windows and figure |
| [notebooks/02_graph_clustering.ipynb](../notebooks/02_graph_clustering.ipynb) | Walk-through with figures and saved outputs |
| [tests/](../tests/) | `test_louvain.py`, `test_betweenness.py`, `test_run_clustering.py`, `test_build_window.py` |

## References

- Blondel, Guillaume, Lambiotte, Lefebvre (2008). Fast unfolding of communities in large networks. *J. Stat. Mech.* P10008.
- Brandes (2001). A faster algorithm for betweenness centrality. *J. Math. Sociol.* 25(2).
- Brandes, Pich (2007). Centrality estimation in large networks. *Int. J. Bifurcation and Chaos* 17(7).
- Clauset, Newman, Moore (2004). Finding community structure in very large networks. *Phys. Rev. E* 70, 066111.
- Girvan, Newman (2002). Community structure in social and biological networks. *PNAS* 99(12).
- Leicht, Newman (2008). Community structure in directed networks. *Phys. Rev. Lett.* 100, 118703.
