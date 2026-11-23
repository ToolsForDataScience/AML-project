"""Run the LSH pipeline end to end on a small graph with known similar accounts."""
import json
from pathlib import Path
import tempfile
import unittest

import polars as pl

from src.run_lsh import run


class RunLshTests(unittest.TestCase):
    def test_outputs_on_shared_receivers(self):
        # S0, S1, S2 pay the same receivers R0..R3 (Jaccard 1); S3 shares half of them.
        # L0 and L1 pay only R0: identical singleton sets that min_set_size=2 ignores.
        # T0 and T1 are paid by the same two senders, a similar pair in the "in" profile.
        pairs = [(f"S{i}", f"R{j}") for i in range(3) for j in range(4)]
        pairs += [("S3", "R0"), ("S3", "R1"), ("S3", "X0"), ("S3", "X1"), ("L0", "R0"), ("L1", "R0")]
        pairs += [(f"U{i}", f"T{j}") for i in range(2) for j in range(2)]
        accounts = sorted({account for pair in pairs for account in pair})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pl.DataFrame({"node_id": range(len(accounts)), "account": accounts},
                         schema={"node_id": pl.UInt32, "account": pl.String}).write_parquet(folder / "nodes.parquet")
            pl.DataFrame({"source": [a for a, _ in pairs], "target": [b for _, b in pairs],
                          "weight": [1] * len(pairs)},
                         schema={"source": pl.String, "target": pl.String, "weight": pl.UInt32},
                         ).write_parquet(folder / "edges.parquet")
            (folder / "manifest.json").write_text(json.dumps({"source_sha256": "test"}))
            manifest = run(folder, folder / "out", threshold=0.3)
            pl.DataFrame({"node_id": range(len(accounts)), "account": accounts,
                          "community": [0 if account[0] in "LRSX" else 1 for account in accounts],
                          "subcommunity": [int(account in ("S3", "X0", "X1")) + 2 * (account[0] in "TU")
                                           for account in accounts]},
                         schema_overrides={"node_id": pl.UInt32, "community": pl.UInt32,
                                           "subcommunity": pl.UInt32},
                         ).write_parquet(folder / "node_communities.parquet")
            run(folder, folder / "with_communities", clustering_dir=folder)
            communities = pl.read_parquet(folder / "with_communities" / "lsh_communities.parquet")
            subcommunities = pl.read_parquet(folder / "with_communities" / "lsh_subcommunities.parquet")
            with self.assertRaises(FileExistsError):
                run(folder, folder / "out")
            found = pl.read_parquet(folder / "out" / "lsh_pairs.parquet")
            nodes = pl.read_parquet(folder / "out" / "node_lsh.parquet")
            self.assertFalse((folder / "out" / "lsh_communities.parquet").exists())

        out = found.filter(pl.col("profile") == "out")
        expected = {("S0", "S1"), ("S0", "S2"), ("S1", "S2"), ("S0", "S3"), ("S1", "S3"), ("S2", "S3"),
                    ("U0", "U1")}
        self.assertEqual(set(zip(out["account_a"], out["account_b"])), expected)
        self.assertEqual(out.filter(pl.col("account_b") == "S3")["jaccard"].to_list(), [1 / 3] * 3)
        incoming = found.filter(pl.col("profile") == "in")
        # R0..R3 are all paid by S0, S1, S2 (and some by S3), so they are similar too.
        self.assertIn(("T0", "T1"), set(zip(incoming["account_a"], incoming["account_b"])))
        self.assertEqual(manifest["results"]["out"]["recall_vs_exact"], 1.0)
        row = nodes.filter(pl.col("account") == "S3").row(0, named=True)
        self.assertEqual((row["out_set_size"], row["lsh_partners_out"], row["lsh_partners"]), (4, 3, 3))
        self.assertIsNone(nodes.filter(pl.col("account") == "L0")["lsh_group"].item())
        self.assertEqual(nodes.filter(pl.col("account") == "S0")["lsh_group_size"].item(), 4)
        self.assertEqual(nodes["account"].to_list(), accounts)
        # Similar accounts share a counterparty, so they always fall in the same component.
        self.assertEqual(communities["lsh_pairs_external"].sum(), 0)
        # S3 sits in its own subcommunity, so its 3 pairs with S0..S2 leave it.
        self.assertEqual(subcommunities.filter(pl.col("subcommunity") == 1)["lsh_pairs_external"].item(), 3)
        self.assertEqual(subcommunities.filter(pl.col("subcommunity") == 1)["lsh_accounts"].item(), 1)


if __name__ == "__main__":
    unittest.main()
