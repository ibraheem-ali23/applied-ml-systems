# Task 2: Sales Forecasting (Walmart weekly sales)

> **Status:** work in progress (Day 1 of 3).

One-step-ahead forecasting of weekly store sales with a strictly chronological
train / validation / test split and strictly causal features (no future leakage).

## Data

Download the Kaggle **Walmart Sales Forecast** dataset and extract `train.csv`,
`features.csv` and `stores.csv` into `data/raw/` (git-ignored).

## Planned structure

```text
task-02-sales-forecasting/
|-- data/            # raw + processed data (git-ignored)
|-- models/          # saved model artifacts (git-ignored)
|-- reports/
|   |-- figures/     # charts
|   `-- metrics/     # JSON / CSV metrics
|-- src/             # config, loading, features, split, models, plots
|-- requirements.txt
`-- README.md
```

_Full report and results will be added on Day 3._