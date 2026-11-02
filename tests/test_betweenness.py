"""Check exact and sampled betweenness against igraph."""
import unittest

import igraph as ig
import numpy as np

from src.betweenness import betweenness, sample_sources
from src.louvain import Graph


def convert(reference: ig.Graph) -> Graph:
    u, v = np.array(reference.get_edgelist()).T
    return Graph.from_edges(reference.vcount(), u, v)


class BetweennessTests(unittest.TestCase):
    def test_exact_matches_igraph(self):
        for reference in (ig.Graph.Famous("Zachary"),
                          ig.Graph.Erdos_Renyi(n=80, m=120) + ig.Graph.Tree(20, 3)):
            np.testing.assert_allclose(betweenness(convert(reference)),
                                       reference.betweenness(directed=False), atol=1e-9)

    def test_weights_are_ignored(self):
        reference = ig.Graph.Famous("Zachary")
        u, v = np.array(reference.get_edgelist()).T
        weighted = Graph.from_edges(34, u, v, np.arange(len(u)) + 1)
        np.testing.assert_allclose(betweenness(weighted), betweenness(convert(reference)))

    def test_all_sources_equals_exact_and_sample_is_unbiased(self):
        reference = ig.Graph.Barabasi(300, 2)
        graph = convert(reference)
        exact = betweenness(graph)
        np.testing.assert_allclose(betweenness(graph, np.arange(300)), exact)
        estimates = np.mean([betweenness(graph, sample_sources(300, 30, seed)) for seed in range(40)], axis=0)
        top = np.argsort(exact)[-10:]
        np.testing.assert_allclose(estimates[top], exact[top], rtol=0.15)


if __name__ == "__main__":
    unittest.main()
