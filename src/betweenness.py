"""Brandes (2001) node betweenness, exact or estimated from sampled BFS roots.

Paths are counted in hops on the undirected graph. Edge weights are
transaction counts, i.e. tie strength, not distances, so they are ignored.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from src.louvain import Graph


def sample_sources(n: int, k: int, seed: int = 0) -> np.ndarray:
    """Draw k distinct BFS roots uniformly at random."""
    return np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))


def betweenness(graph: Graph, sources=None) -> np.ndarray:
    """Unnormalized undirected betweenness, matching igraph's `betweenness(directed=False)`.

    With all nodes as sources this is exact. With a uniform sample S of roots,
    each root's dependencies are scaled by n/|S|, which is an unbiased estimate
    (Brandes and Pich, 2007). Each unordered pair is reached from both ends, so
    the sum is halved.
    """
    n = graph.n
    indptr, indices = graph.indptr.tolist(), graph.indices.tolist()
    sources = range(n) if sources is None else np.asarray(sources).tolist()
    centrality = [0.0] * n
    sigma = [0] * n
    distance = [-1] * n
    delta = [0.0] * n
    for s in sources:
        stack = []
        sigma[s], distance[s] = 1, 0
        queue = deque([s])
        while queue:
            v = queue.popleft()
            stack.append(v)
            for p in range(indptr[v], indptr[v + 1]):
                w = indices[p]
                if distance[w] < 0:
                    distance[w] = distance[v] + 1
                    queue.append(w)
                if distance[w] == distance[v] + 1:
                    sigma[w] += sigma[v]
        # Accumulate dependencies in reverse BFS order; predecessors are the
        # neighbours one hop closer to s.
        for w in reversed(stack):
            coefficient = (1.0 + delta[w]) / sigma[w]
            for p in range(indptr[w], indptr[w + 1]):
                v = indices[p]
                if distance[v] == distance[w] - 1:
                    delta[v] += sigma[v] * coefficient
            if w != s:
                centrality[w] += delta[w]
        for v in stack:
            sigma[v], distance[v], delta[v] = 0, -1, 0.0
    scale = n / len(sources) / 2 if len(sources) else 0.0
    return np.asarray(centrality) * scale
