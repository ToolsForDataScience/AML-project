"""Check modularity, both Louvain phases, and symmetrization against igraph/networkx."""
import random
import unittest

import igraph as ig
import networkx as nx
import numpy as np

from src.louvain import (
    Graph, aggregate, component_modularity, directed_modularity, louvain, modularity, one_level, symmetrize,
)


def karate() -> tuple[ig.Graph, Graph]:
    reference = ig.Graph.Famous("Zachary")
    u, v = np.array(reference.get_edgelist()).T
    return reference, Graph.from_edges(reference.vcount(), u, v)


class LouvainTests(unittest.TestCase):
    def test_modularity_matches_igraph_on_weighted_graph(self):
        rng = np.random.default_rng(1)
        reference = ig.Graph.Erdos_Renyi(n=60, m=200, loops=True)
        reference.es["weight"] = rng.integers(1, 6, reference.ecount()).tolist()
        u, v = np.array(reference.get_edgelist()).T
        graph = Graph.from_edges(60, u, v, reference.es["weight"])
        for _ in range(5):
            membership = rng.integers(0, 4, 60)
            self.assertAlmostEqual(
                modularity(graph, membership),
                reference.modularity(membership.tolist(), weights="weight"),
            )

    def test_phase_one_reaches_a_local_optimum_on_karate(self):
        reference, graph = karate()
        membership, moves = one_level(graph, seed=0)
        self.assertGreater(moves, 0)
        q = modularity(graph, membership)
        # No single-node move may increase modularity any further.
        for i in range(graph.n):
            for c in np.unique(membership):
                moved = membership.copy()
                moved[i] = c
                self.assertLessEqual(modularity(graph, moved), q + 1e-12)

    def test_modularity_distribution_matches_igraph_over_seeds(self):
        # Both depend on the random node order, so compare 50 seeded runs.
        reference, graph = karate()
        ig.set_random_number_generator(random.Random(0))
        igraph_levels = [reference.community_multilevel(return_levels=True) for _ in range(50)]
        igraph_phase_one = [levels[0].modularity for levels in igraph_levels]
        igraph_final = [levels[-1].modularity for levels in igraph_levels]
        ig.set_random_number_generator(random)
        ours_phase_one = [modularity(graph, one_level(graph, seed=seed)[0]) for seed in range(50)]
        ours_final = [modularity(graph, louvain(graph, seed=seed)[-1]) for seed in range(50)]
        self.assertAlmostEqual(np.mean(ours_phase_one), np.mean(igraph_phase_one), delta=0.02)
        self.assertAlmostEqual(np.mean(ours_final), np.mean(igraph_final), delta=0.01)
        self.assertAlmostEqual(max(ours_final), 0.4198, places=4)  # known optimum
        self.assertGreater(min(ours_final), 0.39)

    def test_aggregation_preserves_modularity(self):
        _, graph = karate()
        membership, _ = one_level(graph, seed=3)
        coarse = aggregate(graph, membership)
        self.assertAlmostEqual(coarse.degrees().sum(), graph.degrees().sum())
        self.assertAlmostEqual(modularity(coarse, np.arange(coarse.n)), modularity(graph, membership))

    def test_single_component_null_model_equals_global_one(self):
        _, graph = karate()
        for seed in range(5):
            np.testing.assert_array_equal(louvain(graph, seed=seed, components=np.zeros(graph.n, int))[-1],
                                          louvain(graph, seed=seed)[-1])

    def test_component_modularity_matches_each_component_alone(self):
        reference, graph = karate()
        u, v = np.array(reference.get_edgelist()).T
        n = graph.n
        twice = Graph.from_edges(2 * n, np.r_[u, u + n], np.r_[v, v + n])
        components = np.r_[np.zeros(n, int), np.ones(n, int)]
        first = one_level(graph, seed=1)[0]
        second = one_level(graph, seed=2)[0]
        membership = np.r_[first, second + first.max() + 1]
        np.testing.assert_allclose(component_modularity(twice, membership, components),
                                   [modularity(graph, first), modularity(graph, second)])
        np.testing.assert_allclose(component_modularity(twice, components, components), [0, 0], atol=1e-12)

    def test_component_local_null_model_keeps_components_apart(self):
        _, graph = karate()
        u, v = graph.rows(), graph.indices
        keep = u <= v
        n = graph.n
        twice = Graph.from_edges(2 * n, np.r_[u[keep], u[keep] + n], np.r_[v[keep], v[keep] + n])
        components = np.r_[np.zeros(n, int), np.ones(n, int)]
        joint = louvain(twice, seed=0, components=components)[-1]
        self.assertEqual(len(np.intersect1d(joint[:n], joint[n:])), 0)
        for half in (joint[:n], joint[n:]):
            self.assertGreater(modularity(graph, half), 0.39)
        # With a global 2m the null-model penalty halves, so communities grow.
        merged = louvain(twice, seed=0)[-1]
        self.assertLessEqual(len(np.unique(merged)), len(np.unique(joint)))

    def test_symmetrization_rules(self):
        source, target, weight = [0, 1, 1, 2], [1, 0, 2, 2], [3, 2, 4, 1]
        expected = {"sum": [5, 4, 1], "max": [3, 4, 1], "binary": [1, 1, 1]}
        for rule, weights in expected.items():
            u, v, w = symmetrize(3, source, target, weight, rule)
            self.assertEqual(list(zip(u, v)), [(0, 1), (1, 2), (2, 2)])
            self.assertEqual(w.tolist(), weights)
        with self.assertRaises(ValueError):
            symmetrize(3, source, target, weight, "mean")

    def test_sum_rule_equals_igraph_undirected_sum(self):
        rng = np.random.default_rng(2)
        directed = ig.Graph.Erdos_Renyi(n=40, m=150, directed=True)
        directed.es["weight"] = rng.integers(1, 5, directed.ecount()).tolist()
        source, target = np.array(directed.get_edgelist()).T
        graph = Graph.from_edges(40, *symmetrize(40, source, target, directed.es["weight"]))
        undirected = directed.as_undirected(combine_edges="sum")
        membership = rng.integers(0, 3, 40)
        self.assertAlmostEqual(modularity(graph, membership),
                               undirected.modularity(membership.tolist(), weights="weight"))

    def test_directed_modularity_matches_networkx(self):
        rng = np.random.default_rng(3)
        graph = nx.gnm_random_graph(30, 90, seed=3, directed=True)
        for a, b in graph.edges:
            graph[a][b]["weight"] = int(rng.integers(1, 5))
        source, target, weight = zip(*graph.edges(data="weight"))
        membership = rng.integers(0, 3, 30)
        groups = [set(np.flatnonzero(membership == c)) for c in range(3)]
        self.assertAlmostEqual(directed_modularity(source, target, weight, membership),
                               nx.community.modularity(graph, groups, weight="weight"))


if __name__ == "__main__":
    unittest.main()
