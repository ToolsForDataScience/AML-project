"""Export a calendar month and a label-free, count-weighted directed graph."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import igraph as ig
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
LABEL_COLUMNS = ["Is_laundering", "Laundering_type"]
SCHEMA = {
    "Time": pl.String, "Date": pl.String,
    "Sender_account": pl.String, "Receiver_account": pl.String,
    "Amount": pl.Float64, "Payment_currency": pl.String,
    "Received_currency": pl.String, "Sender_bank_location": pl.String,
    "Receiver_bank_location": pl.String, "Payment_type": pl.String,
    "Is_laundering": pl.Int8, "Laundering_type": pl.String,
}
ENCODED_COLUMNS = {
    "Payment_type": "payment_type",
    "Sender_bank_location": "location",
    "Receiver_bank_location": "location",
}


def fit_category_mapping(transactions: pl.DataFrame, month: str) -> dict:
    """Fit nominal vocabularies on the development data, without labels."""
    vocabularies = {}
    for vocabulary in sorted(set(ENCODED_COLUMNS.values())):
        values = pl.concat([
            transactions[column].str.strip_chars()
            for column, name in ENCODED_COLUMNS.items() if name == vocabulary
        ])
        categories = sorted(value for value in values.drop_nulls().unique().to_list() if value)
        vocabularies[vocabulary] = {value: index + 2 for index, value in enumerate(categories)}
    return {
        "version": 1, "fitted_on_month": month,
        "missing_code": 0, "unknown_code": 1,
        "normalization": "Strip leading/trailing whitespace; preserve case; null/blank is missing",
        "columns": ENCODED_COLUMNS.copy(), "vocabularies": vocabularies,
    }


def encode_categories(transactions: pl.DataFrame, mapping: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Reuse a frozen vocabulary; never infer ordinal meaning from category IDs."""
    if (mapping.get("version") != 1 or mapping.get("missing_code") != 0
            or mapping.get("unknown_code") != 1 or mapping.get("columns") != ENCODED_COLUMNS):
        raise ValueError("Unsupported category mapping format")
    expressions = []
    feature_expressions = []
    for column, vocabulary in ENCODED_COLUMNS.items():
        codes = mapping["vocabularies"][vocabulary]
        if sorted(codes.values()) != list(range(2, len(codes) + 2)):
            raise ValueError(f"Invalid category codes for {vocabulary}")
        normalized = pl.col(column).str.strip_chars()
        expressions.append(
            pl.when(normalized.is_null() | (normalized == "")).then(pl.lit(0))
            .otherwise(normalized.replace_strict(codes, default=1, return_dtype=pl.UInt16))
            .cast(pl.UInt16).alias(f"{column}_code")
        )
        for code in range(len(codes) + 2):
            feature_expressions.append(
                (pl.col(f"{column}_code") == code).cast(pl.UInt8).alias(f"{column}__{code}")
            )
    encoded = transactions.with_columns(expressions)
    features = encoded.select("transaction_id", *feature_expressions)
    statistics = {
        column: {
            "missing": int((encoded[f"{column}_code"] == 0).sum()),
            "unknown": int((encoded[f"{column}_code"] == 1).sum()),
        }
        for column in ENCODED_COLUMNS
    }
    return encoded, features, statistics


def month_bounds(month: str) -> tuple[datetime, datetime]:
    start = datetime.strptime(month, "%Y-%m")
    if start.strftime("%Y-%m") != month:
        raise ValueError("Month must have format YYYY-MM")
    end = datetime(start.year + (start.month == 12), start.month % 12 + 1, 1)
    return start, end


def load_month(csv_path: Path, month: str) -> pl.DataFrame:
    start, end = month_bounds(month)
    raw = pl.scan_csv(csv_path, schema_overrides=SCHEMA, row_index_name="transaction_id")
    missing = set(SCHEMA) - set(raw.collect_schema().names())
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    # transaction_id is the zero-based data-row index in the source CSV.
    sample = raw.with_columns(
        pl.concat_str(["Date", "Time"], separator=" ")
        .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=True)
        .alias("timestamp")
    ).filter(
        (pl.col("timestamp") >= start) & (pl.col("timestamp") < end)
    ).collect(engine="streaming")
    if sample.is_empty():
        raise ValueError(f"No transactions found for {month}")
    for column in ["Sender_account", "Receiver_account"]:
        if sample[column].null_count() or sample.select(
            (pl.col(column).str.strip_chars() == "").any()
        ).item():
            raise ValueError(f"Missing or empty account identifiers in {column}")
    if set(sample["Is_laundering"].unique().to_list()) - {0, 1}:
        raise ValueError("Expected non-null binary Is_laundering labels")
    return sample


def build_graph(transactions: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, ig.Graph]:
    # Select only graph inputs: evaluation labels cannot affect structure or weights.
    graph_inputs = transactions.select("Sender_account", "Receiver_account", "timestamp")
    nodes = pl.concat([
        graph_inputs.select(pl.col("Sender_account").alias("account")),
        graph_inputs.select(pl.col("Receiver_account").alias("account")),
    ]).unique().sort("account").with_row_index("node_id")
    edges = graph_inputs.group_by(["Sender_account", "Receiver_account"]).agg(
        pl.len().alias("weight"),
        pl.col("timestamp").min().alias("first_timestamp"),
        pl.col("timestamp").max().alias("last_timestamp"),
    ).rename({"Sender_account": "source", "Receiver_account": "target"}).sort(["source", "target"])
    indexed = edges.join(
        nodes.rename({"account": "source", "node_id": "source_id"}), on="source"
    ).join(
        nodes.rename({"account": "target", "node_id": "target_id"}), on="target"
    ).sort(["source", "target"])
    graph = ig.Graph(
        n=nodes.height, edges=list(indexed.select("source_id", "target_id").iter_rows()),
        directed=True,
    )
    graph.vs["name"] = nodes["account"].to_list()
    graph.es["weight"] = indexed["weight"].to_list()
    graph["weight_description"] = "Number of transactions from source to target; no currency aggregation"
    if sum(graph.es["weight"]) != transactions.height:
        raise AssertionError("Graph weights do not reconcile with transaction count")
    return nodes, edges, graph


def prepare(csv_path: Path, month: str, output_dir: Path, encoding_map: Path | None = None) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new --output-dir.")
    sample = load_month(csv_path, month)
    transactions = sample.drop(LABEL_COLUMNS)
    labels = sample.select("transaction_id", *LABEL_COLUMNS)
    mapping = (json.loads(encoding_map.read_text()) if encoding_map is not None
               else fit_category_mapping(transactions, month))
    transactions, categorical_features, encoding_statistics = encode_categories(transactions, mapping)
    nodes, edges, graph = build_graph(transactions)
    graph["development_month"] = month
    with csv_path.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "development_month": month,
        "source_file": csv_path.name,
        "source_sha256": source_sha256,
        "transaction_id_definition": "Zero-based data-row index in the source CSV (header excluded)",
        "window_start_inclusive": month_bounds(month)[0].isoformat(),
        "window_end_exclusive": month_bounds(month)[1].isoformat(),
        "timestamp_timezone": "Unspecified in source; timestamps retained without conversion",
        "transactions": transactions.height,
        "accounts": nodes.height,
        "directed_edges": edges.height,
        "laundering_transactions": int(labels["Is_laundering"].sum()),
        "self_transfer_transactions": transactions.filter(
            pl.col("Sender_account") == pl.col("Receiver_account")
        ).height,
        "first_timestamp": transactions["timestamp"].min().isoformat(),
        "last_timestamp": transactions["timestamp"].max().isoformat(),
        "edge_weight": "Transaction count, aggregated by ordered (sender, receiver) pair",
        "labels": "Stored only in labels.parquet, joined via transaction_id; not attached to graph",
        "currency_policy": "Original currency columns retained; no amount totals on graph edges",
        "categorical_encoding": {
            "mapping_file": "category_mapping.json",
            "fitted_on_month": mapping["fitted_on_month"],
            "mode": "reused" if encoding_map is not None else "fitted",
            "code_columns": [f"{column}_code" for column in ENCODED_COLUMNS],
            "one_hot_file": "categorical_features.parquet",
            "one_hot_columns": categorical_features.width - 1,
            "statistics": encoding_statistics,
            "policy": "Nominal categories; missing=0, unseen=1; one-hot columns include both reserved codes",
        },
        "graph_format": "Gzip-compressed GraphML; vertex name is account identifier; edge weight is count",
        "versions": {"polars": pl.__version__, "igraph": ig.__version__},
    }
    output_dir.mkdir(parents=True)
    transactions.write_parquet(output_dir / "transactions.parquet", compression="zstd")
    categorical_features.write_parquet(output_dir / "categorical_features.parquet", compression="zstd")
    (output_dir / "category_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    labels.write_parquet(output_dir / "labels.parquet", compression="zstd")
    nodes.write_parquet(output_dir / "nodes.parquet", compression="zstd")
    edges.write_parquet(output_dir / "edges.parquet", compression="zstd")
    graph.write_graphmlz(str(output_dir / "transaction_graph.graphml.gz"))
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2022-11", help="Calendar month, YYYY-MM")
    parser.add_argument("--input", type=Path, default=ROOT / "data/SAML-D.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--encoding-map", type=Path,
                        help="Reuse a saved category_mapping.json; required for consistent later-month features")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "data/processed" / args.month
    print(json.dumps(prepare(args.input, args.month, output, args.encoding_map), indent=2))
    print(f"Saved development dataset and graph to {output}")


if __name__ == "__main__":
    main()
