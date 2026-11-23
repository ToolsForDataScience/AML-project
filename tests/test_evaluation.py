"""Check the ranking metrics on small hand-computed cases."""
import unittest

import numpy as np
import polars as pl

from src.evaluation import (accounts_for_recall, average_precision, hits, precision_at_k, random_metrics,
                            ranking_metrics, recall_at_k, typology_recall)


class EvaluationTests(unittest.TestCase):
    def test_metrics_on_a_small_ranking(self):
        found = hits(["a", "b", "c", "d"], {"b", "d"})
        np.testing.assert_array_equal(found, [0, 1, 0, 1])
        self.assertEqual(precision_at_k(found, 1), 0.0)
        self.assertEqual(precision_at_k(found, 2), 0.5)
        self.assertEqual(precision_at_k(found, 10), 0.5)  # k beyond the ranking uses its length
        self.assertEqual(recall_at_k(found, 2, 2), 0.5)
        self.assertEqual(average_precision(found, 2), (1 / 2 + 2 / 4) / 2)
        self.assertEqual(accounts_for_recall(found, 0.5, 2), 2)
        self.assertEqual(accounts_for_recall(found, 1.0, 2), 4)

    def test_unranked_suspicious_accounts_lower_recall_and_average_precision(self):
        found = hits(["a", "b"], {"a", "z"})
        self.assertEqual(recall_at_k(found, 2, 2), 0.5)
        self.assertEqual(average_precision(found, 2), 0.5)
        self.assertIsNone(accounts_for_recall(found, 1.0, 2))

    def test_random_expectation_matches_simulation(self):
        rng = np.random.default_rng(0)
        accounts = np.array([f"x{i}" for i in range(2000)])
        suspicious = set(accounts[:40])
        simulated = np.mean([ranking_metrics(rng.permutation(accounts), suspicious, (100,))["precision@100"]
                             for _ in range(300)])
        expected = random_metrics(2000, 40, (100,))
        self.assertAlmostEqual(simulated, expected["precision@100"], delta=0.003)
        self.assertEqual(expected["recall@100"], 0.05)

    def test_recall_per_typology(self):
        labels = pl.DataFrame({"account": ["a", "b", "c", "a"], "typology": ["Fan_In", "Fan_In", "Cycle", "Cycle"]})
        self.assertEqual(typology_recall(["a", "x", "c"], labels, 2), {"Fan_In": 0.5, "Cycle": 0.5})


if __name__ == "__main__":
    unittest.main()
