"""Check month boundaries, direction, repeated edges, IDs, and label isolation."""
import csv
import json
from datetime import datetime
from pathlib import Path
import tempfile
import unittest

import igraph as ig
import polars as pl

from src.prepare_development import (
    SCHEMA, ENCODED_COLUMNS, build_graph, encode_categories,
    fit_category_mapping, month_bounds, prepare,
)


class DevelopmentDataTests(unittest.TestCase):
    def test_encoding_is_deterministic_and_locations_share_codes(self):
        frame = pl.DataFrame({
            "transaction_id": [0, 1, 2],
            "Payment_type": [" Card ", "ACH", "Card"],
            "Sender_bank_location": ["UK", "USA", "UK"],
            "Receiver_bank_location": ["USA", "UK", "Japan"],
        })
        mapping = fit_category_mapping(frame, "2022-11")
        self.assertEqual(mapping, fit_category_mapping(frame.reverse(), "2022-11"))
        encoded, features, _ = encode_categories(frame, mapping)
        self.assertEqual(encoded['Sender_bank_location_code'][0], encoded['Receiver_bank_location_code'][1])
        self.assertEqual(encoded['Payment_type_code'][0], encoded['Payment_type_code'][2])
        for column in ENCODED_COLUMNS:
            columns = [name for name in features.columns if name.startswith(column + '__')]
            self.assertEqual(features.select(pl.sum_horizontal(columns)).to_series().to_list(), [1, 1, 1])

    def test_missing_unseen_and_frozen_feature_schema(self):
        training = pl.DataFrame({
            "transaction_id": [0], "Payment_type": ["Card"],
            "Sender_bank_location": ["UK"], "Receiver_bank_location": ["USA"],
        })
        mapping = fit_category_mapping(training, "2022-11")
        original = json.dumps(mapping, sort_keys=True)
        later = pl.DataFrame({
            "transaction_id": [1, 2, 3], "Payment_type": [None, " ", "New payment"],
            "Sender_bank_location": [None, "New country", "UK"],
            "Receiver_bank_location": ["USA", "", "New country"],
            "Is_laundering": [1, 0, 1], "Laundering_type": ["A", "B", "C"],
        })
        encoded, features, stats = encode_categories(later, mapping)
        self.assertEqual(encoded['Payment_type_code'].to_list(), [0, 0, 1])
        self.assertEqual(encoded['Sender_bank_location_code'].to_list(), [0, 1, 2])
        self.assertEqual(stats['Payment_type'], {'missing': 2, 'unknown': 1})
        self.assertEqual(features.columns, encode_categories(training, mapping)[1].columns)
        self.assertEqual(json.dumps(mapping, sort_keys=True), original)
        no_labels = later.drop('Is_laundering', 'Laundering_type')
        self.assertEqual(mapping, fit_category_mapping(training.with_columns(pl.lit(1).alias('Is_laundering')), '2022-11'))
        self.assertTrue(features.equals(encode_categories(no_labels, mapping)[1]))

    def test_all_missing_categories(self):
        frame = pl.DataFrame({
            'transaction_id': [0], 'Payment_type': [None],
            'Sender_bank_location': [''], 'Receiver_bank_location': [None],
        }, schema_overrides={column: pl.String for column in ENCODED_COLUMNS})
        mapping = fit_category_mapping(frame, '2022-11')
        encoded, _, stats = encode_categories(frame, mapping)
        self.assertEqual(encoded['Payment_type_code'][0], 0)
        self.assertTrue(all(value['missing'] == 1 for value in stats.values()))

    def test_calendar_bounds(self):
        self.assertEqual(month_bounds("2022-12"), (datetime(2022, 12, 1), datetime(2023, 1, 1)))
        with self.assertRaises(ValueError):
            month_bounds("2022-1")

    def test_export_boundaries_direction_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sample.csv"
            records = [
                ("2022-10-31", "23:59:59", "001", "002", 0),
                ("2022-11-01", "00:00:00", "001", "002", 1),
                ("2022-11-15", "12:00:00", "001", "002", 0),
                ("2022-11-30", "23:59:59", "002", "001", 0),
                ("2022-12-01", "00:00:00", "003", "001", 1),
            ]
            with source.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(SCHEMA))
                writer.writeheader()
                for date, time, sender, receiver, label in records:
                    writer.writerow(dict(Time=time, Date=date, Sender_account=sender,
                        Receiver_account=receiver, Amount=10, Payment_currency="GBP",
                        Received_currency="USD", Sender_bank_location="UK",
                        Receiver_bank_location="US", Payment_type="Transfer",
                        Is_laundering=label, Laundering_type="Test"))
            out = root / "output"
            result = prepare(source, "2022-11", out)
            self.assertEqual((result["transactions"], result["accounts"], result["directed_edges"]), (3, 2, 2))
            tx = pl.read_parquet(out / "transactions.parquet")
            labels = pl.read_parquet(out / "labels.parquet")
            self.assertEqual(tx["transaction_id"].to_list(), [1, 2, 3])
            self.assertEqual(labels["transaction_id"].to_list(), [1, 2, 3])
            self.assertNotIn("Is_laundering", tx.columns)
            self.assertNotIn("Laundering_type", tx.columns)
            self.assertEqual(tx["Sender_account"][0], "001")
            self.assertIn('Payment_type_code', tx.columns)
            features = pl.read_parquet(out / 'categorical_features.parquet')
            self.assertTrue(features['transaction_id'].equals(tx['transaction_id']))
            self.assertNotIn('Is_laundering', features.columns)
            second = root / 'reused'
            reused = prepare(source, '2022-11', second, out / 'category_mapping.json')
            self.assertEqual(reused['categorical_encoding']['mode'], 'reused')
            self.assertTrue(features.equals(pl.read_parquet(second / 'categorical_features.parquet')))
            graph = ig.Graph.Read_GraphMLz(str(out / "transaction_graph.graphml.gz"))
            self.assertTrue(graph.is_directed())
            self.assertEqual(graph.es[graph.get_eid("001", "002")]["weight"], 2)
            self.assertEqual(graph.es[graph.get_eid("002", "001")]["weight"], 1)
            self.assertEqual(sum(graph.es["weight"]), 3)
            self.assertEqual(graph.edge_attributes(), ["weight"])
            # Changing evaluation labels must not change graph structure or weights.
            changed = tx.with_columns(pl.lit(1).alias("Is_laundering"), pl.lit("Other").alias("Laundering_type"))
            _, edges, _ = build_graph(changed)
            self.assertTrue(edges.equals(pl.read_parquet(out / "edges.parquet")))
            with self.assertRaises(FileExistsError):
                prepare(source, "2022-11", out)


if __name__ == "__main__":
    unittest.main()
