"""Louvain community detection (Blondel et al., 2008) on weighted undirected graphs.

The graph is stored as a symmetric adjacency matrix A in CSR form. A self-loop
on i is stored as A_ii = 2w, so k_i = sum_j A_ij and 2m = sum_ij A_ij. With
this convention, an aggregated node keeps all internal weight on its diagonal
and modularity is unchanged by aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SYMMETRIZATION_RULES = ("sum", "max", "binary")


@dataclass(frozen=True)
class Graph:
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray

    @property
    def n(self) -> int:
        return len(self.indptr) - 1

    def rows(self) -> np.ndarray:
        return np.repeat(np.arange(self.n), np.diff(self.indptr))

    def degrees(self) -> np.ndarray:
        """Weighted degree k_i, including twice any self-loop weight."""
        return np.bincount(self.rows(), weights=self.weights, minlength=self.n)

    @classmethod
    def from_entries(cls, n: int, rows, cols, values) -> "Graph":
        """Build from symmetric matrix entries; duplicate (row, col) pairs are summed."""
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        keys, inverse = np.unique(rows * n + cols, return_inverse=True)
        values = np.bincount(inverse, weights=np.asarray(values, float))
        rows, cols = keys // n, keys % n
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))])
        return cls(indptr, cols, values)

    @classmethod
    def from_edges(cls, n: int, u, v, w=None) -> "Graph":
        """Build from undirected edges; each edge is listed once, in either direction."""
        u, v = np.asarray(u, np.int64), np.asarray(v, np.int64)
        w = np.ones(len(u)) if w is None else np.asarray(w, float)
        loop = u == v
        return cls.from_entries(
            n,
            np.concatenate([u, v[~loop]]),
            np.concatenate([v, u[~loop]]),
            np.concatenate([np.where(loop, 2 * w, w), w[~loop]]),
        )


def symmetrize(n: int, source, target, weight, rule: str = "sum") -> tuple[np.ndarray, ...]:
    """Collapse directed edges to one undirected edge per unordered pair.

    sum:    w(u,v) = w(u->v) + w(v->u), i.e. A + A^T; keeps all transactions.
    max:    w(u,v) = max(w(u->v), w(v->u)).
    binary: w(u,v) = 1 if the accounts transacted in either direction.
    """
    if rule not in SYMMETRIZATION_RULES:
        raise ValueError(f"Unknown symmetrization rule {rule!r}")
    source, target = np.asarray(source, np.int64), np.asarray(target, np.int64)
    weight = np.asarray(weight, float)
    low, high = np.minimum(source, target), np.maximum(source, target)
    keys, inverse = np.unique(low * n + high, return_inverse=True)
    if rule == "sum":
        combined = np.bincount(inverse, weights=weight)
    elif rule == "max":
        combined = np.zeros(len(keys))
        np.maximum.at(combined, inverse, weight)
    else:
        combined = np.ones(len(keys))
    return keys // n, keys % n, combined


def modularity(graph: Graph, membership, resolution: float = 1.0) -> float:
    """Q = 1/(2m) sum_c [Sigma_in(c) - gamma Sigma_tot(c)^2 / (2m)]."""
    membership = np.asarray(membership)
    degrees = graph.degrees()
    two_m = degrees.sum()
    rows = membership[graph.rows()]
    inside = rows == membership[graph.indices]
    sigma_in = np.bincount(rows[inside], weights=graph.weights[inside])
    sigma_tot = np.bincount(membership, weights=degrees)
    return float(sigma_in.sum() / two_m - resolution * (sigma_tot ** 2).sum() / two_m ** 2)


def component_modularity(graph: Graph, membership, components) -> np.ndarray:
    """Modularity of each connected component on its own, using that component's 2m.

    Communities must not span components. Unlike whole-graph Q, this is not
    dominated by the number of components: one community per component gives 0.
    """
    membership, components = np.asarray(membership), np.asarray(components)
    degrees = graph.degrees()
    rows = membership[graph.rows()]
    inside = rows == membership[graph.indices]
    count = int(membership.max()) + 1
    sigma_in = np.bincount(rows[inside], weights=graph.weights[inside], minlength=count)
    sigma_tot = np.bincount(membership, weights=degrees, minlength=count)
    home = np.zeros(count, np.int64)
    home[membership] = components
    two_m = np.bincount(components, weights=degrees)[home]
    return np.bincount(home, weights=sigma_in / two_m - (sigma_tot / two_m) ** 2, minlength=components.max() + 1)


def directed_modularity(source, target, weight, membership) -> float:
    """Leicht-Newman (2008): Q_d = 1/m sum_c [W_c - k_out(c) k_in(c) / m]."""
    membership = np.asarray(membership)
    source, target = np.asarray(source), np.asarray(target)
    weight = np.asarray(weight, float)
    m = weight.sum()
    inside = membership[source] == membership[target]
    k_out = np.bincount(membership[source], weights=weight, minlength=membership.max() + 1)
    k_in = np.bincount(membership[target], weights=weight, minlength=membership.max() + 1)
    return float(weight[inside].sum() / m - (k_out * k_in).sum() / m ** 2)


def relabel(membership) -> np.ndarray:
    """Renumber communities 0..k-1 in order of first appearance."""
    _, first, inverse = np.unique(membership, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse]


def one_level(graph: Graph, resolution: float = 1.0, seed: int = 0,
              two_m=None, tolerance: float = 1e-10) -> tuple[np.ndarray, int]:
    """Phase 1: move single nodes to the neighbouring community with the largest gain.

    Moving an isolated node i into community D changes modularity by
    (1/m) [k_i,D - gamma Sigma_tot(D) k_i / (2m)], so only the bracket is compared.
    Nodes are visited in a seeded random order and sweeps repeat until no node
    moves. `two_m` may be a per-node array to use a component-local null model.
    Returns the relabelled membership and the number of moves.
    """
    n = graph.n
    degrees = graph.degrees()
    if two_m is None:
        two_m = np.full(n, degrees.sum())
    indptr, indices = graph.indptr.tolist(), graph.indices.tolist()
    weights, k, scale = graph.weights.tolist(), degrees.tolist(), (resolution / np.asarray(two_m, float)).tolist()
    community = list(range(n))
    sigma_tot = k.copy()
    order = np.random.default_rng(seed).permutation(n).tolist()
    total_moves = 0
    while True:
        moves = 0
        for i in order:
            links: dict[int, float] = {}
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                if j != i:
                    c = community[j]
                    links[c] = links.get(c, 0.0) + weights[p]
            current = community[i]
            sigma_tot[current] -= k[i]
            factor = k[i] * scale[i]
            best, best_gain = current, links.get(current, 0.0) - sigma_tot[current] * factor
            for c, w in links.items():
                gain = w - sigma_tot[c] * factor
                if gain > best_gain + tolerance:
                    best, best_gain = c, gain
            sigma_tot[best] += k[i]
            if best != current:
                community[i] = best
                moves += 1
        total_moves += moves
        if moves == 0:
            return relabel(community), total_moves


def aggregate(graph: Graph, membership) -> Graph:
    """Phase 2: one node per community; A'_CD = sum of A_ij for i in C, j in D."""
    membership = np.asarray(membership)
    return Graph.from_entries(
        int(membership.max()) + 1, membership[graph.rows()], membership[graph.indices], graph.weights,
    )


def louvain(graph: Graph, resolution: float = 1.0, seed: int = 0,
            components=None, max_levels: int | None = None) -> list[np.ndarray]:
    """Repeat phases 1 and 2 until no node moves; return memberships per level.

    Each returned membership maps the original nodes to communities, like
    igraph's `community_multilevel(return_levels=True)`. With `components`
    given, every component uses its own 2m, i.e. Louvain runs independently
    inside each connected component.
    """
    two_m = None
    if components is not None:
        components = np.asarray(components)
        two_m = np.bincount(components, weights=graph.degrees())[components]
    levels: list[np.ndarray] = []
    mapping = np.arange(graph.n)
    level_seed = seed
    while max_levels is None or len(levels) < max_levels:
        membership, moves = one_level(graph, resolution, level_seed, two_m)
        if moves == 0:
            break
        if two_m is not None:
            first = np.zeros(membership.max() + 1, int)
            first[membership] = np.arange(len(membership))
            two_m = two_m[first]
        mapping = membership[mapping]
        levels.append(mapping)
        graph = aggregate(graph, membership)
        level_seed += 1
    return levels or [mapping]
