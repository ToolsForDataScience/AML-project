# Graph clustering and betweenness (Person 2)

Louvain communities, the symmetrization decision, and sampled betweenness for
the November 2022 development graph. Read [NOVEMBER_DATASET.md](NOVEMBER_DATASET.md)
first; this step only needs `nodes.parquet`, `edges.parquet`, and `manifest.json`.

## Run it

From the repository root, with the environment active (run as modules so
`src.` imports resolve):

```bash
python -m src.run_clustering --month 2022-11
python -m src.benchmark_betweenness --month 2022-11   # optional, ~10 min
python -m unittest discover -s tests -v
```

`run_clustering` writes `data/processed/2022-11/clustering/` and refuses to
overwrite it; pass `--output-dir` for a fresh copy. It takes about two minutes.
On Windows, a virtual environment inside a deep OneDrive path can hit the
260-character path limit while installing NumPy; create it at a short path
such as `%USERPROFILE%\.venvs\aml-project` instead.

| File | Contents |
| --- | --- |
| `node_communities.parquet` | One row per account: `node_id`, `account`, `component`, `community`, `subcommunity`, in/out degree, in/out transaction counts, `betweenness`, `betweenness_norm` |
| `communities.parquet` | One row per `community`: size, internal/external directed edges, internal weight, density, `cycle_rank`, `hub_share`, highest normalized betweenness and its account |
| `subcommunities.parquet` | The same features per `subcommunity` |
| `manifest.json` | Modularity of every level, comparison with igraph and between symmetrization rules, runtimes, versions |

No labels are read. Community IDs are arbitrary integers; join on `account`
or `node_id`.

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
directed modularity, symmetrization). Phase 1 is plain Python over CSR arrays;
one full Louvain run on November takes about 9 s.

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

On November (seed 0), both implementations go through the same levels:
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
  in/out degree and counts, and Person 4's money-in/money-out features use the
  directed edges.
- It barely matters here. Only 6,943 of 277,317 undirected pairs have
  transactions in both directions. On November, rerunning Louvain with the
  alternatives gives:

| Rule | Communities | ARI vs sum | Subcommunities | ARI vs sum |
| --- | ---: | ---: | ---: | ---: |
| sum | 20,242 | 1 | 22,320 | 1 |
| max | 20,242 | 1 | 22,319 | 0.99999 |
| binary | 20,242 | 1 | 22,334 | 0.9997 |

The directed (Leicht–Newman, 2008) modularity of the resulting partitions is
0.99746 for sum and max and 0.99735 for binary, so sum loses nothing on the
directed objective either.

## What the November graph looks like, and what that means for Louvain

The month is not one network but **20,242 separate connected components**. The
largest has 116 accounts, most have 10–100. The undirected graph is almost a
forest: 297,535 nodes and 277,317 edges give a cycle rank of
277,317 − 297,535 + 20,242 = **24 independent cycles in the whole month**.
Median degree is 1; components are stars around hub accounts. Using the full
11-month dataset does not change this (855,460 accounts, 15,592 components,
largest 954, cycle rank 712).

Consequences:

1. **Louvain with the global null model returns exactly the connected
   components** (ARI = 1.0 against components, also in igraph). Raising the
   resolution barely helps: in igraph, γ = 10 splits one component and
   γ = 1000 gives only 20,383 communities. With 2m ≈ 1.8 million, the penalty for joining two parts of a
   component is negligible, so every edge inside a component pulls it
   together. Louvain never joins separate components, since that gain is
   negative. Q = 0.99985 mostly reflects that there are 20k components, not
   good clustering.
2. We therefore also provide **`subcommunity`: Louvain run independently
   inside each component, with that component's own 2m.** It splits 1,821
   components, giving 22,320 groups, max size 54. Implemented as a per-node
   2m in the same code (`louvain(..., components=...)`), not as 20k
   separate runs.
3. Structure-only features have little spread: median `hub_share` is 1 (one
   account connected to all others) and `cycle_rank` is 0 for almost all
   communities. Expect amount, payment-type, and location features to carry
   most of the signal for Isolation Forest.

Evaluation-only diagnostic (labels joined after clustering, not used by it):
172 of the 20,242 components contain a laundering transaction, and in those
the median share of laundering transactions is 7%. Laundering therefore
sits inside otherwise normal components. This is the risk named in the
proposal, and a reason to score `subcommunity` as well as `community`.

**Suggestion for Person 4:** score both levels and keep whichever ranks better
on the development month. Decide before looking at the evaluation month.

## Betweenness

[src/betweenness.py](../src/betweenness.py) implements Brandes (2001) for
hop-count shortest paths on the undirected graph. Transaction counts measure
tie strength, not distance, so weights are ignored. With a sample S of BFS
roots, each root's dependencies are scaled by n/|S| (Brandes and Pich, 2007).
With all roots it equals igraph's exact `betweenness(directed=False)`; on
November the maximum absolute difference is 0.0.

`betweenness_norm` divides by (n_c − 1)(n_c − 2)/2, the number of pairs in the
account's component, so values are comparable across component sizes. 1.0 is
the hub of a perfect star.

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
  betweenness costs only Σ_c n_c·m_c because components are small (largest
  116 in November, 954 over all 11 months). It takes 2.4 s in igraph and 29 s
  in our code. **`run_clustering` therefore computes exact betweenness**,
  which is the proposal's alternative of computing it within each community.
  Sampling is only needed if a future window produces a large connected
  component; it should then sample roots within each component.

## Files

| Path | Purpose |
| --- | --- |
| [src/louvain.py](../src/louvain.py) | Graph structure, symmetrization, modularity (undirected and directed), Louvain phases 1 and 2 |
| [src/betweenness.py](../src/betweenness.py) | Brandes betweenness, exact or with sampled roots |
| [src/run_clustering.py](../src/run_clustering.py) | Month pipeline: communities, betweenness, community features, manifest |
| [src/benchmark_betweenness.py](../src/benchmark_betweenness.py) | Sampled vs exact betweenness benchmark and figure |
| [tests/](../tests/) | `test_louvain.py`, `test_betweenness.py`, `test_run_clustering.py` |

## References

- Blondel, Guillaume, Lambiotte, Lefebvre (2008). Fast unfolding of communities in large networks. *J. Stat. Mech.* P10008.
- Leicht, Newman (2008). Community structure in directed networks. *Phys. Rev. Lett.* 100, 118703.
- Brandes (2001). A faster algorithm for betweenness centrality. *J. Math. Sociol.* 25(2).
- Brandes, Pich (2007). Centrality estimation in large networks. *Int. J. Bifurcation and Chaos* 17(7).
