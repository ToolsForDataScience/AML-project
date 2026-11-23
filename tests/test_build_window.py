"""Check window boundaries, label isolation, and that the output feeds the clustering pipeline."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import polars as pl

from src.build_window import build_window
from src.common import load_month
from src.prepare_development import SCHEMA
from src.run_clustering import run


def row(date: str, sender: str, receiver: str, laundering: int = 0) -> dict:
    return {"Time": "12:00:00", "Date": date, "Sender_account": sender, "Receiver_account": receiver,
            "Amount": 10.0, "Payment_currency": "UK pounds", "Received_currency": "UK pounds",
            "Sender_bank_location": "UK", "Receiver_bank_location": "UK", "Payment_type": "Cash",
            "Is_laundering": laundering, "Laundering_type": "Normal_Cash"}


class BuildWindowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.csv = self.folder / "source.csv"
        rows = [row("2022-10-31", "01", "02"), row("2022-11-01", "01", "02"), row("2022-11-30", "02", "01"),
                row("2022-12-01", "03", "01"), row("2023-01-01", "04", "03", 1)]
        with self.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(SCHEMA))
            writer.writeheader()
            writer.writerows(rows)

    def test_whole_dataset_by_default(self):
        out = self.folder / "all"
        manifest = build_window(self.csv, out)
        self.assertEqual(manifest["window"], "2022-10_2023-01")
        self.assertEqual((manifest["transactions"], manifest["accounts"], manifest["directed_edges"]), (5, 4, 4))
        nodes, edges = load_month(out)
        self.assertEqual(nodes["account"].to_list(), ["01", "02", "03", "04"])
        self.assertEqual(edges.filter(source="01", target="02")["weight"].item(), 2)
        self.assertEqual(len(manifest["source_sha256"]), 64)
        with self.assertRaises(FileExistsError):
            build_window(self.csv, out)

    def test_month_boundaries_are_inclusive_of_first_and_last(self):
        manifest = build_window(self.csv, self.folder / "nov", "2022-11", "2022-11")
        self.assertEqual(manifest["transactions"], 2)
        self.assertEqual(manifest["window_end_exclusive"], "2022-12-01T00:00:00")
        with self.assertRaises(ValueError):
            build_window(self.csv, self.folder / "backwards", "2022-12", "2022-11")

    def test_labels_are_not_written(self):
        out = self.folder / "all"
        manifest = build_window(self.csv, out)
        written = " ".join(name for path in out.glob("*.parquet") for name in pl.read_parquet_schema(path))
        self.assertNotIn("laundering", (written + json.dumps(manifest)).lower())

    def test_output_runs_through_the_clustering_pipeline(self):
        out = self.folder / "all"
        build_window(self.csv, out)
        manifest = run(out, out / "clustering")
        self.assertEqual(manifest["components"], 1)
        self.assertEqual(manifest["directed_cycles"]["by_length"], {"2": 1})


if __name__ == "__main__":
    unittest.main()
