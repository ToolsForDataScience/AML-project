"""Run the clustering pipeline end to end on a small two-component graph."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import polars as pl

from src.evaluate_clustering import evaluate
from src.run_clustering import directed_cycles, run


class RunClusteringTests(unittest.TestCase):
    def test_outputs_on_two_stars_and_a_triangle(self):
        # Component 1: two stars joined hub to hub. Component 2: a directed triangle.
        # 40 isolated pairs make 2m large, as in the real month with ~20k components.
        accounts = [f"A{i:02d}" for i in range(14)] + [f"B{i:02d}" for i in range(80)]
        pairs = [("A00", f"A{i:02d}") for i in range(1, 6)] + [(f"A{i:02d}", "A06") for i in range(7, 11)]
        pairs += [("A00", "A06"), ("A06", "A00"), ("A11", "A12"), ("A12", "A13"), ("A13", "A11")]
        pairs += [(f"B{2 * i:02d}", f"B{2 * i + 1:02d}") for i in range(40)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pl.DataFrame({"node_id": range(len(accounts)), "account": accounts},
                         schema={"node_id": pl.UInt32, "account": pl.String}).write_parquet(folder / "nodes.parquet")
            pl.DataFrame({"source": [a for a, _ in pairs], "target": [b for _, b in pairs],
                          "weight": [2] * len(pairs)},
                         schema={"source": pl.String, "target": pl.String, "weight": pl.UInt32},
                         ).write_parquet(folder / "edges.parquet")
            (folder / "manifest.json").write_text(json.dumps({"source_sha256": "test"}))
            manifest = run(folder, folder / "out")
            # The hub-to-hub edge and the triangle's first edge are "laundering".
            sender, receiver = ["A00", "A11"], ["A06", "A12"]
            pl.DataFrame({"transaction_id": [0, 1], "Sender_account": sender, "Receiver_account": receiver}
                         ).write_parquet(folder / "transactions.parquet")
            pl.DataFrame({"transaction_id": [0, 1], "Is_laundering": [1, 1], "Laundering_type": ["Fan_Out", "Cycle"]}
                         ).write_parquet(folder / "labels.parquet")
            result = evaluate(folder, folder / "out", sizes=(2,))
            with self.assertRaises(FileExistsError):
                run(folder, folder / "out")
            nodes = pl.read_parquet(folder / "out" / "node_communities.parquet")
            communities = pl.read_parquet(folder / "out" / "communities.parquet")
            subcommunities = pl.read_parquet(folder / "out" / "subcommunities.parquet")

        self.assertEqual(manifest["components"], 42)
        self.assertEqual(nodes["account"].to_list(), accounts)
        self.assertEqual(nodes.filter(pl.col("account") == "A00")["out_count"].item(), 12)
        self.assertEqual(nodes.filter(pl.col("account") == "A00")["in_count"].item(), 2)
        # The global null model keeps each component whole; the local one splits the two stars.
        main = nodes.filter(pl.col("account").str.starts_with("A"))
        self.assertEqual(main["community"].n_unique(), 2)
        self.assertEqual(main["subcommunity"].n_unique(), 3)
        self.assertEqual(nodes["community"].n_unique(), 42)
        hubs = set(nodes.sort("betweenness", descending=True)["account"][:2])
        self.assertEqual(hubs, {"A00", "A06"})
        triangle = subcommunities.filter(pl.col("size") == 3).row(0, named=True)
        self.assertEqual((triangle["cycle_rank"], triangle["density"]), (1, 0.5))
        self.assertTrue(subcommunities["hub_share"].le(1).all())
        # A00->A06 and A06->A00 cross the split; each is counted by both stars.
        self.assertEqual(subcommunities["external_edges"].sum(), 4)
        self.assertEqual(result["suspicious_accounts"], 4)
        self.assertEqual(result["split_components"]["components_split"], 1)
        self.assertEqual(result["split_components"]["split_with_suspicious"], 1)
        self.assertEqual(result["account_rankings"]["betweenness"]["at_2"]["precision"], 1.0)
        self.assertEqual(result["account_rankings"]["bridge_edges"]["all_above_0"]["recall"], 0.5)
        self.assertEqual({row["typology"]: row["long_cycle"] for row in result["typologies"]},
                         {"Fan_Out": 0.0, "Cycle": 1.0})
        self.assertEqual(subcommunities["max_betweenness"].max(), nodes["betweenness"].max())
        self.assertEqual(set(subcommunities.filter(pl.col("size") > 3)["component_size"]), {11})
        self.assertEqual(set(subcommunities["subcommunity"]), set(nodes["subcommunity"]))
        # Symmetrizing merges A00<->A06 into one edge, so only the directed count sees that cycle.
        self.assertEqual(manifest["directed_cycles"]["by_length"], {"2": 1, "3": 1})
        self.assertEqual(triangle["long_cycles"], 1)
        self.assertEqual(subcommunities["reciprocal_pairs"].sum(), 0)  # it crosses the two stars
        self.assertEqual(communities["reciprocal_pairs"].sum(), 1)
        self.assertEqual(nodes.filter(pl.col("reciprocal_partners") > 0)["account"].sort().to_list(), ["A00", "A06"])
        self.assertEqual(nodes.filter(pl.col("bridge_edges") > 0)["account"].sort().to_list(), ["A00", "A06"])
        self.assertEqual(nodes.filter(pl.col("long_cycles") > 0)["account"].sort().to_list(), ["A11", "A12", "A13"])
        for level in ("community", "subcommunity"):
            self.assertEqual(manifest["results"][level]["disconnected_communities"], 0)
        # One group per component has Q = 0 inside it; the two stars have Q > 0.3 once split.
        self.assertTrue(communities["component_modularity"].abs().le(1e-12).all())
        stars = subcommunities.filter(pl.col("size") > 3)
        self.assertGreater(stars["component_modularity"].min(), 0.3)

    def test_directed_cycles_respects_the_length_bound(self):
        source = np.array([0, 1, 2, 3, 4, 5, 5])
        target = np.array([1, 2, 3, 4, 0, 6, 7])
        self.assertEqual(sorted(len(cycle) for cycle in directed_cycles(8, source, target, max_length=8)), [5])
        self.assertEqual(directed_cycles(8, source, target, max_length=4), [])


if __name__ == "__main__":
    unittest.main()
