# Task 2: Sales Forecasting (Walmart weekly sales)

![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Task](https://img.shields.io/badge/task-time--series%20forecasting-blue)

One-step-ahead forecasting of weekly store sales with a strictly chronological train / validation / test split and strictly causal features (no future leakage). Simple time-series baselines are compared with feature-based ML models, followed by a segment-level error analysis. This page shows the main results; every table is in the full report, [`reports/forecast_report.md`](reports/forecast_report.md).

## Results

Models are selected on the **validation** weeks only and evaluated once on the held-out **test** weeks. The best ML model, `random_forest` (validation WAPE 5.01%), improves on the best baseline, `seasonal_naive_lag52` (validation WAPE 5.84%): on the test weeks the WAPE is **3.39%** vs **5.12%** (+33.73% relative change in WAPE; positive means the ML model is better). The ML forecast is closer to the actual value than the baseline in 67.7% of test store-weeks.

**Reading the comparison fairly:** the baseline that won on validation is the weakest of the 4 baselines on the test weeks. The strongest baseline there is `moving_avg_4` (WAPE 4.72%), and the improvement over it is **+28.15%**. Both numbers are given because the first one alone would overstate the gain.

![Actual vs forecast on the test weeks](reports/figures/actual_vs_predicted_test.png)

**Test weeks (held out).** WAPE = sum of absolute errors / sum of actual sales; MAE and RMSE in USD per store-week.

| Model | Family | MAE | RMSE | WAPE % | sMAPE % | Bias % | Selected on validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `random_forest` | ml | 35,301 | 56,016 | 3.39 | 3.38 | +0.51 | best ML |
| `hist_gradient_boosting` | ml | 35,939 | 54,320 | 3.45 | 3.56 | +0.01 |  |
| `lightgbm` | ml | 38,635 | 57,449 | 3.71 | 3.67 | +1.21 |  |
| `ridge` | ml | 41,727 | 62,557 | 4.01 | 4.09 | -1.71 |  |
| `moving_avg_4` | baseline | 49,131 | 70,518 | 4.72 | 4.73 | +0.38 |  |
| `naive_lag1` | baseline | 51,307 | 77,390 | 4.93 | 4.94 | +0.23 |  |
| `moving_avg_13` | baseline | 51,445 | 73,760 | 4.94 | 5.09 | +0.65 |  |
| `seasonal_naive_lag52` | baseline | 53,266 | 82,733 | 5.12 | 5.48 | -1.71 | best baseline |

![WAPE by model on validation and test weeks](reports/figures/model_comparison.png)

## Data and chronological split

- **Data:** 6,435 store-weeks, 45 stores, 143 weeks (2010-02-05 to 2012-10-26, weeks end on a Friday).
- **Forecasting task:** one-step-ahead weekly sales per store (history up to week t-1 is known); level = store (department sales summed per store-week).
- **Features:** 31 causal features (calendar, holiday flags, store attributes, target lags, rolling statistics, one-week-lagged exogenous variables).
- **Temporal sanity checks:** 6 of 6 critical checks passed (no duplicate store-weeks, all weeks on the same weekday, no gaps, same date range for every store, no missing values).
- **Markdowns:** promotional markdown data only exists from 2011-11-11; missing values are set to 0 and a `markdown_data_available` flag is added.

**Chronological split** (by calendar weeks: 70% train, 15% validation, the rest test; rows are never shuffled)

| Split | First week | Last week | Weeks | Store-weeks | Rows with all features |
| --- | --- | --- | --- | --- | --- |
| train | 2010-02-05 | 2011-12-30 | 100 | 4500 | 2160 |
| validation | 2012-01-06 | 2012-05-25 | 21 | 945 | 945 |
| test | 2012-06-01 | 2012-10-26 | 22 | 990 | 990 |

## Leakage safeguards

- Train, validation and test are separated by calendar weeks; every training week is earlier than every validation week, which is earlier than every test week (asserted in code).
- Lags and rolling statistics are computed on the series shifted by at least one week, so week *t* never sees its own sales.
- Temperature, fuel price, CPI, unemployment and total markdown enter only as last week's value; calendar and holiday flags are known in advance; store type and size are static.
- Missing exogenous values are forward-filled within each store (never back-filled); markdown gaps become 0 plus an availability flag.
- Imputers, scalers and encoders are fitted on training rows only; warm-up rows without a full history are dropped from training.
- Target and level features are divided by the previous-13-week mean (past data only) so that models are scale-free across stores.
- Hyper-parameters and the best baseline / best ML model are chosen on the validation weeks; the test weeks are evaluated once, and models are not refitted on validation data.
- **Automated causality audit:** perturbing the sales and exogenous values of week 2011-06-17 left every row up to that week unchanged (True) while later rows reacted (True); 300 rows recomputed by hand gave 0 mismatches.

## Where the model works and where it does not

| Store type | Store-weeks | ML WAPE % | Baseline WAPE % | Improvement % |
| --- | --- | --- | --- | --- |
| A | 484 | 3.40 | 5.31 | +35.96 |
| B | 374 | 3.55 | 4.66 | +23.92 |
| C | 132 | 2.59 | 5.34 | +51.49 |

- **Typical error:** the median absolute error is 2.59% and the 95th percentile is 9.19%.
- **Hardest store:** store 14 (ML WAPE 11.82%, baseline 18.30%). The five largest misses all come from store 14.
- **Where the baseline wins:** the seasonal baseline has a lower test WAPE than the ML model in 4 of 45 stores.
- **Holiday weeks:** ML WAPE 3.77% vs 3.37% in normal weeks, based on 45 holiday store-weeks only (labor_day).

![Holiday vs non-holiday error](reports/figures/holiday_performance.png)

![Residual diagnostics of the best ML model](reports/figures/residual_diagnostics.png)

Tables by store size, month and holiday, the hardest stores and the largest misses are in the [full report](reports/forecast_report.md#error-analysis-by-segment).

## Feature importance

The three features the model depends on most are `roll_mean_13`, `lag_52`, `lag_1` (permutation importance on the validation weeks). roll_mean_13 is also the scale reference of the models, so its importance includes that role.

![Permutation importance of the best ML model](reports/figures/feature_importance.png)

## Limitations

- **One test window:** the test set is a single stretch of 22 weeks (2012-06-01 to 2012-10-26); a rolling-origin backtest would give a more robust estimate. No confidence intervals are reported.
- **Few holiday weeks:** the test weeks contain 45 holiday store-weeks; holiday weeks not covered by the test period: super_bowl, thanksgiving, christmas.
- **One-step-ahead only:** forecasts assume actual sales are known up to the previous week; multi-week horizons would need recursive or direct multi-step models.
- **Tuning scope:** hyper-parameters were tuned on one validation window with small grids, and the models were not refitted on validation data (2,160 training rows were used after dropping 2,340 warm-up rows).
- **Data scope:** a single retailer, 2010-2012; results do not transfer automatically to other periods or businesses.

The complete list is in the [full report](reports/forecast_report.md#limitations).

## Quick start

1. Download the [Walmart Sales Forecast](https://www.kaggle.com/datasets/aslanahmedov/walmart-sales-forecast) dataset from Kaggle (free account needed) and put `train.csv`, `features.csv` and `stores.csv` in `task-02-sales-forecasting/data/raw/`.
2. Run from the repository root. Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

```bash
pip install -r task-02-sales-forecasting/requirements.txt
python task-02-sales-forecasting/src/data_loader.py
python task-02-sales-forecasting/src/eda.py
python task-02-sales-forecasting/src/prepare.py
python task-02-sales-forecasting/src/baselines.py
python task-02-sales-forecasting/src/train_models.py
python task-02-sales-forecasting/src/error_analysis.py
python task-02-sales-forecasting/src/visualize.py
python task-02-sales-forecasting/src/build_report.py
```

## Project structure

```text
task-02-sales-forecasting/
|-- data/                    # raw + processed data and saved forecasts (git-ignored)
|-- models/                  # trained models (git-ignored)
|-- reports/
|   |-- forecast_report.md   # generated report
|   |-- figures/             # charts
|   `-- metrics/             # JSON / CSV metrics
|-- src/
|   |-- config.py            # paths, schema, split and feature settings
|   |-- utils.py             # logging + JSON helpers
|   |-- data_loader.py       # loading, cleaning, temporal sanity checks
|   |-- split.py             # chronological split
|   |-- features.py          # causal features + leakage audit
|   |-- prepare.py           # split + features pipeline
|   |-- eda.py               # train-only EDA
|   |-- metrics.py           # MAE / RMSE / WAPE / sMAPE / bias
|   |-- forecasting.py       # forecast storage helpers
|   |-- baselines.py         # naive, seasonal naive, moving averages
|   |-- relative_forecaster.py  # scale-free model wrapper
|   |-- train_models.py      # Ridge, RandomForest, HistGradientBoosting, LightGBM
|   |-- error_analysis.py    # segment diagnostics
|   |-- visualize.py         # figures
|   `-- build_report.py      # this report and README
|-- requirements.txt
`-- README.md
```

## Reproducibility

Random seed 42 everywhere. This README and `reports/forecast_report.md` are generated by `src/build_report.py` from the files in `reports/metrics/`.
