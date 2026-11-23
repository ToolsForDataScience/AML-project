"""Run the whole pipeline on a tiny CSV: data, clustering, LSH, scores, and evaluation."""
import csv
from pathlib import Path
import tempfile
import unittest

import polars as pl

from src.evaluate_ranking import GROUP_METHODS, evaluate_month
from src.features import GROUP_FEATURES
from src.prepare_development import SCHEMA
from src.run_pipeline import run_pipeline


def row(day: int, sender: str, receiver: str, payment: str = "Debit card", laundering: int = 0) -> dict:
    return {"Time": "12:00:00", "Date": f"2022-11-{day:02d}", "Sender_account": sender, "Receiver_account": receiver,
            "Amount": 100.0 * day, "Payment_currency": "UK pounds", "Received_currency": "UK pounds",
            "Sender_bank_location": "UK", "Receiver_bank_location": "UK", "Payment_type": payment,
            "Is_laundering": laundering, "Laundering_type": "Fan_Out" if laundering else "Normal_Debit_card"}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.csv, self.processed = root / "source.csv", root / "processed"
        # Many plain stars, one pair of stars joined by a bridge account (labelled), and
        # two accounts paying the same three mules (an LSH pair).
        rows = []
        for star in range(30):
            rows += [row(1 + leaf, f"H{star:02d}", f"L{star:02d}{leaf}") for leaf in range(4)]
        rows += [row(5, "BRIDGE", "H00", "Cross-border", 1), row(6, "BRIDGE", "H01", "Cross-border", 1)]
        rows += [row(7, sender, f"M{mule}", "Cash Deposit") for sender in ("S1", "S2") for mule in range(3)]
        with self.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(SCHEMA))
            writer.writeheader()
            writer.writerows(rows)

    def test_pipeline_scores_every_group_and_account(self):
        result = run_pipeline("2022-11", self.csv, self.processed)
        self.assertEqual(result["ran"], ["prepare", "clustering", "lsh", "scores"])
        self.assertEqual(run_pipeline("2022-11", self.csv, self.processed)["ran"], "nothing: all outputs exist")
        scores = self.processed / "2022-11" / "scores"
        groups = pl.read_parquet(scores / "group_scores.parquet")
        accounts = pl.read_parquet(scores / "account_ranking.parquet")
        nodes = pl.read_parquet(self.processed / "2022-11" / "nodes.parquet")
        self.assertEqual(set(accounts["account"]), set(nodes["account"]))
        self.assertEqual(accounts["rank"].to_list(), list(range(1, nodes.height + 1)))
        self.assertTrue(groups["anomaly_score"].is_between(0, 1).all())
        self.assertEqual(groups["group_rank"].to_list(), list(range(1, groups.height + 1)))
        self.assertTrue(set(GROUP_FEATURES) <= set(groups.columns))
        # Labels stay out of every scoring output.
        for table in (groups, accounts):
            self.assertFalse({"Is_laundering", "Laundering_type"} & set(table.columns))
        bridge = accounts.filter(pl.col("account") == "BRIDGE").row(0, named=True)
        self.assertTrue(bridge["intermediary"])
        self.assertTrue(accounts.filter(pl.col("account").is_in(["S1", "S2"]))["behaves_alike"].all())
        report = (scores / "top_groups.md").read_text(encoding="utf-8")
        self.assertIn("# Most unusual subcommunity groups, 2022-11", report)

    def test_later_months_require_the_development_mapping(self):
        with self.assertRaises(FileNotFoundError):
            run_pipeline("2022-12", self.csv, self.processed)

    def test_evaluation_runs_every_method(self):
        run_pipeline("2022-11", self.csv, self.processed)
        rows, typologies = evaluate_month(self.processed / "2022-11", None)
        methods = {row["method"] for row in rows}
        self.assertTrue(set(GROUP_METHODS) | {"Random (expected)", "Degree", "Betweenness"} <= methods)
        self.assertEqual({row["suspicious"] for row in rows}, {3})  # BRIDGE, H00 and H01
        self.assertEqual({row["typology"] for row in typologies}, {"Fan_Out"})


if __name__ == "__main__":
    unittest.main()
