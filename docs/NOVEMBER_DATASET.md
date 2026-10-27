# Generate the November development dataset

This is the Person 1 handoff for the rest of the group. The agreed development
window is **1–30 November 2022**. Run the steps below to recreate the same
transactions, encodings, and directed transaction graph locally.

## 1. Get the code and environment

Prerequisites: Git, repository access, and Python **3.12**. Run these commands in a
terminal on macOS/Linux:

```bash
git clone https://github.com/ToolsForDataScience/AML-project.git
cd AML-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name aml-project --display-name "Python (AML-project)"
```

If you already cloned the repo, run `git pull --ff-only` from that checkout
instead of cloning again, then set up or activate its environment.

On Windows PowerShell, use `py -3.12 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1` in place of the environment creation/activation
commands above. The remaining `python` commands are the same.

## 2. Download the source data

Download the dataset from its author's
[SAML-D Kaggle page](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml).
Sign in if prompted, extract the archive, and put **SAML-D.csv** directly in
the repository's `data/` folder:

```text
AML-project/
  data/
    SAML-D.csv
```

The extracted CSV is about **996 MB**. Keep the entire CSV, not a prefiltered or
spreadsheet-resaved copy: transaction IDs refer to original CSV row positions.
The source CSV used for the verified export has SHA-256:

```text
5b71ce2ea7b47fe6f19da1aa151776b04ec74560a852c2c077df91d20b8b4ef9
```

The generator computes this hash and saves it in `manifest.json`. Compare it
after generation to confirm everyone used the same source file. Generated file
bytes can vary by library/platform; compare source hash, table contents, and
counts rather than compressed GraphML file hashes.

## 3. Generate November

From the repository root, with the environment active:

```bash
python src/prepare_development.py --month 2022-11
```

This scans the source CSV and writes `data/processed/2022-11/`. It filters the
half-open timestamp interval `[2022-11-01, 2022-12-01)` with no timezone conversion.
It also fits the payment/location mappings on November, exports one-hot features,
and builds the directed count-weighted graph. It does not require running the
exploration notebook first.

Expected results for the verified source:

| Item | Expected |
| --- | ---: |
| Transactions | 897,621 |
| Unique accounts / graph vertices | 297,535 |
| Directed edges | 284,260 |
| Sum of edge weights | 897,621 |
| Laundering transactions (evaluation only) | 794 |
| Payment types | 7 |
| Locations (shared sender/receiver vocabulary) | 18 |
| One-hot feature columns (excluding transaction ID) | 49 |

An existing output directory is never overwritten. To check regeneration while
keeping your first copy, choose another directory:

```bash
python src/prepare_development.py --month 2022-11 --output-dir data/processed/2022-11-check
```

## 4. Pick the inputs for your task

| Person / task | Files in `data/processed/2022-11/` |
| --- | --- |
| Person 2: clustering and betweenness | `transaction_graph.graphml.gz`, `nodes.parquet`, `edges.parquet` |
| Person 3: MinHash/LSH | `edges.parquet` to form sender/receiver counterparty sets; optionally `transactions.parquet` |
| Person 4: anomaly features and evaluation | `transactions.parquet`, `categorical_features.parquet`, `category_mapping.json`, plus graph/community outputs; `labels.parquet` only for evaluation |
| Everyone: provenance and counts | `manifest.json` |

Load the graph and tables from the repository root:

```python
from pathlib import Path
import igraph as ig
import polars as pl

folder = Path("data/processed/2022-11")
graph = ig.Graph.Read_GraphMLz(str(folder / "transaction_graph.graphml.gz"))
edges = pl.read_parquet(folder / "edges.parquet")
transactions = pl.scan_parquet(folder / "transactions.parquet")
features = pl.scan_parquet(folder / "categorical_features.parquet")

assert graph.is_directed()
assert (graph.vcount(), graph.ecount()) == (297535, 284260)
assert sum(graph.es["weight"]) == 897621
```

Accounts are strings; graph vertex `name` is the account identifier. A → B and
B → A are separate edges, each weighted by transaction count. If Person 2 uses
undirected Louvain, the symmetrization rule must be explicitly agreed and recorded.
Money amounts retain their original currencies; no mixed-currency totals are
used as graph weights.

`transaction_id` joins the transaction, feature, and label tables. Codes are
nominal: `0` means missing, `1` means unseen, and known categories start at `2`.
Use the one-hot features for models that would interpret numeric IDs as ordered.
Do not use `Is_laundering` or `Laundering_type` as unsupervised features or graph
attributes. Do not tune on evaluation labels.

For later months, reuse the November mapping rather than fitting new IDs:

```bash
python src/prepare_development.py --month 2022-12 --encoding-map data/processed/2022-11/category_mapping.json
```

## 5. Check the implementation and explore

```bash
python -m unittest discover -s tests -v
python -m pip check
python -m jupyterlab
```

Open `notebooks/01_data_exploration.ipynb` with **Python (AML-project)** for the
full-dataset exploration. Saved outputs are included; rerun them if your source
data changes.

All raw/generated data and the local Python environment are excluded from Git.
Commit code and documentation, and regenerate datasets locally using this guide.
