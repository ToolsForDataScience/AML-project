# Anomaly scoring and evaluation (Person 4)

Isolation Forest scores for every group of accounts, a ranked list for an
analyst, and the evaluation against baselines and a supervised model on eight
held-out months. Builds on [CLUSTERING.md](CLUSTERING.md) and [LSH.md](LSH.md).

## Run it

From the repository root, with the environment active:

```bash
python -m src.run_pipeline                   # November 2022 to July 2023, all steps
python -m src.run_pipeline --month 2022-12   # or single months; run 2022-11 first
python -m src.evaluate_ranking               # evaluation, needs all nine months
python -m unittest discover -s tests -v
```

`run_pipeline` runs data preparation (reusing November's category mapping),
`run_clustering`, `run_lsh` and `score_communities`, skipping any step whose
output exists.

For a walk-through with figures, open
[notebooks/04_anomaly_scoring.ipynb](../notebooks/04_anomaly_scoring.ipynb)
(saved outputs included; it runs in about 10 s once the evaluation exists).

| Output | Contents |
| --- | --- |
| `<month>/scores/top_groups.md` | **The product**: the 20 most unusual subcommunities, each with its most unusual features, intermediaries, accounts that behave alike, and members |
| `<month>/scores/group_scores.parquet` | Every subcommunity: `group_rank`, `anomaly_score`, all features, `unusual_features` |
| `<month>/scores/account_ranking.parquet` | Every account in review order: `rank`, its group's score, `intermediary`, `behaves_alike`, and the account features |
| `<month>/scores/manifest.json` | Settings, features, score quantiles, runtimes |
| `evaluation/metrics.csv`, `typologies.csv`, `summary.csv` | Every method per month, recall per typology, and means over the evaluation months |

No labels are read, except by `evaluate_ranking`.

## Isolation Forest in short (Liu, Ting and Zhou, 2008)

Isolation Forest builds random trees: each split picks a random feature and a
random value between that feature's minimum and maximum. Anomalies are few and
different, so they are isolated after fewer splits. With E[h(x)] the average
number of splits needed to isolate x, the score is

s(x, n) = 2^(−E[h(x)] / c(n)),

where c(n) normalizes by the average path length in a binary tree of n points.
Near 1 means anomalous; at most about 0.5 means indistinguishable from the rest.
We use scikit-learn's `IsolationForest`, with 200 trees of 256 samples each
(Liu et al.'s default subsample size). It is fitted afresh on each month's
groups, and its scores are Liu et al.'s s(x, n), i.e. `-score_samples`.

## Features per group (the final list)

Each subcommunity gets 17 features, computed from that month alone
([src/features.py](../src/features.py)):

| Source | Features |
| --- | --- |
| Person 2, structure | `size`, `density`, `hub_share`, `cycle_rank`, `reciprocal_pairs`, `long_cycles`, `max_betweenness`, `external_edges`, `component_modularity` |
| Person 3, LSH | `lsh_account_share`, `max_jaccard` |
| Person 4, behaviour | `max_pass_through`, `cross_border_share`, `cash_share`, `tx_per_account`, `median_amount_gbp`, `max_amount_gbp` |

Decisions:

- **Level: `subcommunity`**, for the reasons in CLUSTERING.md. The coarse
  `community` level is evaluated as a comparison.
- **Ratio of money in and out → `max_pass_through`.** Per account, the share
  min(in, out) / max(in, out), by transaction count, and the group's largest
  value. It is 1 for an account that passes on as many payments as it receives.
  Counts are used because the README forbids adding up amounts in different
  currencies.
- **Amounts use UK-pound payments only** (96% of transactions). Other
  currencies still count in the shares.
- **High-risk countries and payment types.** We did not invent a list of risky
  countries. `cross_border_share` (sender and receiver bank in different
  countries) and `cash_share` (cash deposits and withdrawals) cover the standard
  AML risk factors.
- **log1p on counts and amounts**, since Isolation Forest draws split values
  uniformly between minimum and maximum.

## Evaluation design

Fixed on November before any evaluation month was scored:

- **Development month:** November 2022. All settings above, and the supervised
  model's training labels.
- **Evaluation months:** December 2022 to July 2023, eight complete months, each
  scored once. October and August are partial and left out.
- **Suspicious account:** sends or receives a laundering transaction in the
  month, as in Person 3's evaluation.
- **Metrics** ([src/evaluation.py](../src/evaluation.py)): precision@k,
  recall@k, average precision, and the number of accounts an analyst reviews to
  find half of the suspicious ones. Group methods become an account ranking by
  group score and, within a group, by betweenness, so every method is judged on
  the same accounts.
- **Baselines:** random (expected value), degree, betweenness alone, Isolation
  Forest on accounts, and on Person 2's coarse communities. **Ablations:** the
  main model with only structure, structure + LSH, or behaviour features.
  **Upper reference:** gradient boosting (`HistGradientBoostingClassifier`,
  balanced classes) on the account features, trained on November's labels.

## Results on the eight evaluation months

Base rate 0.29%: on average 897 suspicious accounts among 307,000 per month.

![Precision and recall per method](evaluation_methods.png)

| Method | P@100 | P@1000 (± SD) | R@1000 | Avg. precision | Accounts for half recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient boosting (supervised) | 1.00 | 0.68 ± 0.04 | 0.76 | 0.79 | 450 |
| IF, structure + LSH | 0.43 | 0.28 ± 0.01 | 0.32 | 0.21 | 2,450 |
| IF, structure only | 0.42 | 0.27 ± 0.02 | 0.30 | 0.20 | 2,504 |
| **IF on subcommunities (main)** | **0.43** | **0.26 ± 0.02** | **0.29** | **0.19** | **2,919** |
| Betweenness | 0.90 | 0.24 ± 0.04 | 0.27 | 0.24 | 8,717 |
| IF on communities | 0.19 | 0.12 ± 0.02 | 0.14 | 0.11 | 3,685 |
| IF on accounts | 0.07 | 0.06 ± 0.01 | 0.07 | 0.05 | 7,192 |
| Degree | 0.01 | 0.01 ± 0.00 | 0.02 | 0.02 | 17,184 |
| IF, behaviour only | 0.00 | 0.01 ± 0.00 | 0.01 | 0.01 | 40,810 |
| Random (expected) | 0.003 | 0.003 | 0.003 | 0.003 | 153,452 |

- **The unsupervised ranking works:** 26% precision in the top 1,000, about
  90× the base rate, and stable between 0.24 and 0.30 in every month. November
  (0.25) is no better than the held-out months. Of the top 50 groups, 94% hold a
  suspicious account.
- **Betweenness alone is best at the very top but runs out:** 90% in its top
  100, yet three times as many accounts to reach half the recall.
- **Scoring subcommunities ranks better:** 26%, against 6% for Isolation Forest
  on accounts and 12% on the coarse communities. The account comparison is not a
  clean test of grouping alone: it uses a different feature list, and the group
  ranking also orders accounts by betweenness within each group.
- **Structure carries the signal; LSH adds a little; behaviour alone is near
  random** and slightly dilutes the full model. The full list was fixed in
  advance, as in the proposal, so it stays the main result. Switching now would
  be tuning on the evaluation months.
- **The supervised reference is far better** (68%), but it needs labels. Without
  any, the unsupervised ranking reaches 38% of its precision.

### Typologies

![Recall per typology](evaluation_typologies.png)

| Typology | Accounts (8 months) | Main | Betweenness | IF on accounts | Supervised |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structuring | 1,526 | 0.46 | 0.40 | 0.08 | 0.87 |
| Deposit-Send | 1,041 | 0.07 | 0.12 | 0.04 | 0.81 |
| Layered_Fan_In | 528 | 0.43 | 0.39 | 0.03 | 0.90 |
| Layered_Fan_Out | 473 | 0.31 | 0.35 | 0.03 | 0.81 |
| Cycle | 392 | 0.25 | 0.62 | 0.04 | 0.95 |
| Behavioural_Change_1 | 361 | 0.00 | 0.00 | 0.14 | 0.05 |
| Behavioural_Change_2 | 336 | 0.00 | 0.00 | 0.17 | 0.07 |
| Single_large | 331 | 0.05 | 0.03 | 0.03 | 0.65 |
| Fan_In | 318 | 0.38 | 0.25 | 0.04 | 0.78 |
| Scatter-Gather | 304 | 0.46 | 0.30 | 0.06 | 0.89 |
| Cash_Withdrawal | 284 | 0.01 | 0.02 | 0.07 | 0.66 |
| Gather-Scatter | 283 | 0.44 | 0.31 | 0.07 | 0.88 |
| Bipartite | 278 | 0.59 | 0.24 | 0.05 | 0.92 |
| Stacked Bipartite | 238 | 0.58 | 0.35 | 0.10 | 0.93 |
| Smurfing | 218 | 0.00 | 0.04 | 0.06 | 0.65 |
| Fan_Out | 196 | 0.40 | 0.31 | 0.03 | 0.85 |
| Over-Invoicing | 65 | 0.02 | 0.04 | 0.10 | 0.82 |

Recall in the top 1,000 accounts, averaged over the months.

- **Found (recall about 0.4–0.6):** network typologies, where accounts link
  separate stars or pay the same mules: Bipartite, Stacked Bipartite,
  Structuring, Scatter-Gather, Gather-Scatter, Layered_Fan_In, Fan_Out, and
  Fan_In. Betweenness alone finds Cycle best (0.62).
- **Missed (below 0.1):** typologies defined by amounts, cash, or behaviour over
  time. The supervised model finds most of them (0.65–0.82), so the account
  features hold some information about them. It also uses the graph features, so
  this does not show which features matter. Without labels Isolation Forest did
  not separate these accounts from normal ones. Even the
  supervised model misses Behavioural_Change (0.05–0.07): a change over time
  cannot be seen within one month. Comparing an account with its own earlier
  months is the natural next step.

## Runtime

Features and Isolation Forest for one month take about 3 s
(`scores/manifest.json`). The whole pipeline for one month took 73 s for November in one measured run,
mostly Louvain comparisons and exact betweenness. The evaluation over nine months
takes about 10 minutes.

## Caveats

- SAML-D is synthetic. Normal accounts form isolated stars, so structure
  separates laundering unusually well. Real data with shared merchants and
  payroll accounts will be harder.
- The supervised model is trained on one month only. More labelled months would
  probably raise it further, so it is a conservative upper reference.
- **November's labels were seen before the final choices.** The scores themselves
  use no labels, but the diagnostics in CLUSTERING.md and LSH.md had already shown
  on November which structures go with laundering when the level and the feature
  list were fixed. November's results are therefore optimistic by design; the
  eight evaluation months are the fair test.
- Only the development month was used for decisions. The ablation results are
  reported as found, not used to change the model.

## Files

| Path | Purpose |
| --- | --- |
| [src/features.py](../src/features.py) | Account and group features, without labels |
| [src/score_communities.py](../src/score_communities.py) | Isolation Forest, ranked groups and accounts, analyst report |
| [src/evaluation.py](../src/evaluation.py) | precision@k, recall@k, average precision, recall per typology |
| [src/evaluate_ranking.py](../src/evaluate_ranking.py) | All methods on the development and evaluation months, figures |
| [src/run_pipeline.py](../src/run_pipeline.py) | Every step for one month |
| [report/main.tex](../report/main.tex), [report/count_characters.py](../report/count_characters.py) | Overleaf template and the 11,000-character check |
| [notebooks/04_anomaly_scoring.ipynb](../notebooks/04_anomaly_scoring.ipynb) | Walk-through with figures and saved outputs |
| [tests/](../tests/) | `test_evaluation.py`, `test_score_communities.py` |

## References

- Liu, Ting, Zhou (2008). Isolation Forest. *Proc. IEEE ICDM*, 413–422.
- Oztas, Cetinkaya, Adedoyin, Budka, Dogan, Aksu (2023). Enhancing Anti-Money Laundering: Development of a Synthetic Transaction Monitoring Dataset. *IEEE ICEBE*, 47–54.
