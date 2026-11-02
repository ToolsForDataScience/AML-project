"""Run the clustering pipeline end to end on a small two-component graph."""
import json
from pathlib import Path
import tempfile
import unittest

import polars as pl

from src.run_clustering import run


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
            with self.assertRaises(FileExistsError):
                run(folder, folder / "out")
            nodes = pl.read_parquet(folder / "out" / "node_communities.parquet")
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


if __name__ == "__main__":
    unittest.main()
