# AML-project

02807 Computational Tools for Data Science: detecting money-laundering networks in
the synthetic SAML-D transaction dataset with Louvain, betweenness, MinHash/LSH,
and Isolation Forest.

## Reproduce the results

1. Set up the environment and download the dataset (next two sections).
2. From the repository root, run:

```bash
python -m src.run_pipeline       # data, clustering, LSH, and scores for Nov 2022 to Jul 2023
python -m src.evaluate_ranking   # metrics and figures on the eight held-out months
```

3. Read the notebooks in order. They contain saved outputs, and rerun from the
   files above:

| Notebook | Step | Notes |
| --- | --- | --- |
| [01_data_exploration](notebooks/01_data_exploration.ipynb) | Data and November graph | [NOVEMBER_DATASET.md](docs/NOVEMBER_DATASET.md) |
| [02_graph_clustering](notebooks/02_graph_clustering.ipynb) | Louvain and betweenness | [CLUSTERING.md](docs/CLUSTERING.md) |
| [03_minhash_lsh](notebooks/03_minhash_lsh.ipynb) | Similar accounts | [LSH.md](docs/LSH.md) |
| [04_anomaly_scoring](notebooks/04_anomaly_scoring.ipynb) | Isolation Forest and evaluation | [ANOMALY.md](docs/ANOMALY.md) |

Notebooks 02 and 04 also show optional benchmarks and evaluations; the commands
are in the notes. Run the tests with `python -m unittest discover -s tests -v`.

## Setup

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name aml-project --display-name "Python (AML-project)"
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1` for the first two commands. If installation fails
on a long path, create the environment at a short one, such as
`%USERPROFILE%\.venvs\aml-project`.

Dependencies cover Polars, NumPy, SciPy, Matplotlib, NetworkX, igraph, scikit-learn,
and Jupyter. Direct dependencies are pinned to the versions used to execute the
initial notebook; transitive dependencies are not locked.

## Dataset

Download [SAML-D from Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml)
separately and place the extracted CSV here:

```text
data/SAML-D.csv
```

The raw CSV and generated data are intentionally excluded from Git. Each group
member needs their own local copy. Preserve the source CSV unchanged.

## Start exploring

With `.venv` activated, run:

```bash
python -m jupyterlab
```

Open `notebooks/01_data_exploration.ipynb`, select **Python (AML-project)**,
and run all cells. The notebook works from the repository root or `notebooks/`.
It scans the full CSV, so allow time for multiple passes. It reports:

- Transaction count, distinct sender/receiver/account counts, and time span.
- Missing/empty values, invalid timestamps, amount checks, and self-transfers.
- Monthly coverage and laundering rates, with charts.
- Typology frequencies, currencies, amounts, payment types, and bank locations.

The notebook contains saved outputs from a local execution. Rerun it if the CSV
changes. It does not modify the dataset or export a sample.

## Analysis rules

- Keep `Is_laundering` and `Laundering_type` out of unsupervised model inputs.
- Preserve account identifiers as strings.
- Do not sum monetary amounts across currencies without a conversion policy.
- Distinguish transaction labels from any account/community labels defined later.
- Agree on a development month and evaluation split before tuning methods.

## Structure

```text
data/          Local datasets and generated data (ignored except .gitkeep)
docs/          Handoff notes per step, with figures
notebooks/     Exploration and analysis notebooks, one per step
report/        LaTeX template for Overleaf and a character counter
src/           Preprocessing, graph, LSH, scoring, and evaluation code
tests/         Unit and end-to-end tests
requirements.txt
```

## November 2022 development data and graph

The agreed development month is **November 2022**, covering timestamps from
2022-11-01 inclusive to 2022-12-01 exclusive. Source timestamps have no specified
timezone; no timezone conversion is applied.

From the repository root, with `.venv` activated:

```bash
python src/prepare_development.py --month 2022-11
```

The script writes these local, Git-ignored files to `data/processed/2022-11/`:

| File | Contents |
| --- | --- |
| `transactions.parquet` | November transactions, original input fields excluding labels, plus timestamp, transaction ID, and three category-code columns |
| `category_mapping.json` | Frozen payment-type and shared location vocabularies fitted on November |
| `categorical_features.parquet` | Transaction ID and nominal one-hot features, excluding labels |
| `labels.parquet` | `transaction_id`, `Is_laundering`, and `Laundering_type`, for evaluation only |
| `nodes.parquet` | Sorted account strings and their zero-based graph vertex IDs |
| `edges.parquet` | Ordered source/target account pairs, transaction-count weights, and first/last timestamps |
| `transaction_graph.graphml.gz` | Compressed directed igraph-compatible GraphML; account names and count weights only |
| `manifest.json` | Source SHA-256, month boundaries, counts, policies, and library versions |

Transaction IDs are zero-based row positions in the original CSV, excluding the
header. Join labels to transactions using this ID, never by row position after
filtering or sorting. Keep labels outside the graph and unsupervised features.

An edge A → B aggregates all November payments from A to B, with `weight` equal
to their count. B → A is a separate edge. Currency and payment-type columns are
retained in the transaction table; no mixed-currency amounts are summed.
Self-transfers, if present, are retained as loops and counted in the manifest.
Repeated transaction records are retained; the script does not deduplicate.

Load the graph from the repository root:

```python
import igraph as ig
import polars as pl

folder = "data/processed/2022-11"
graph = ig.Graph.Read_GraphMLz(f"{folder}/transaction_graph.graphml.gz")
edges = pl.read_parquet(f"{folder}/edges.parquet")
print(graph.vcount(), graph.ecount(), graph.is_directed())
```

GraphML readers may represent integer weights as floating-point numbers; the
Parquet edge table retains integer counts. The script refuses to overwrite an
existing output directory. Use `--output-dir` to generate a fresh copy elsewhere.

### Payment-type and location encoding

The November mapping covers 7 payment types and 18 locations. Sender and receiver
locations share the same vocabulary, so the same country has the same code in
both columns. Original text columns remain available for interpretation.

- `Payment_type_code`, `Sender_bank_location_code`, and
  `Receiver_bank_location_code` are unsigned integer category identifiers.
- Code `0` means missing (null or blank); code `1` means unseen in the frozen
  vocabulary. Known categories start at `2`, in sorted order.
- Leading/trailing whitespace is stripped for encoding, while case is preserved.
  Original text values are not changed.
- Numeric codes are nominal, not rankings or risk scores. Use the one-hot table
  for models that would otherwise interpret numeric distances or order.
- Each one-hot column is named `<original_column>__<code>`, with UInt8 values.
  Reserved missing/unseen columns are always present, giving 49 features for the
  November vocabulary. Each transaction activates one feature per category field.
- The one-hot table joins to transactions using `transaction_id`. Its columns and
  mappings are independent of laundering labels. No country risk classification
  is inferred or added to the graph.

Reuse November's mapping for later months so category IDs and feature columns
remain comparable. Do not fit a new vocabulary on evaluation data:

```bash
python src/prepare_development.py --month 2022-12 \
  --encoding-map data/processed/2022-11/category_mapping.json
```

New categories then receive code `1`; mappings are not extended automatically.
Missing/unseen counts per column are recorded in `manifest.json`.

Run the preprocessing checks:

```bash
python -m unittest discover -s tests -v
```

## Communities and betweenness

See [Graph clustering and betweenness](docs/CLUSTERING.md) for the Louvain
implementation, the symmetrization rule (w(u,v) = w(u→v) + w(v→u)), the
full-dataset run, and the per-account and per-community outputs:

```bash
python -m src.run_clustering --month 2022-11
```

## Similar accounts with MinHash and LSH

See [MinHash and LSH](docs/LSH.md) for the counterparty sets, the choice of
bands and rows, the benchmark against exact Jaccard, and the per-account and
per-community outputs:

```bash
python -m src.run_lsh --month 2022-11
```

## Anomaly scores, evaluation, and the whole pipeline

See [Anomaly scoring and evaluation](docs/ANOMALY.md) for the Isolation Forest,
the features per group, the evaluation on held-out months, and the analyst
report. One command runs every step and skips steps whose output exists:

```bash
python -m src.run_pipeline --month 2022-11 2022-12
```

The ranked list for an analyst is then in
`data/processed/2022-12/scores/top_groups.md`.

The report template for Overleaf is [report/main.tex](report/main.tex). Check
the 11,000-character limit with `python report/count_characters.py`.
