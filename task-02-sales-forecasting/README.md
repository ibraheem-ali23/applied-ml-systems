# Task 2: Sales Forecasting (Walmart weekly sales)

![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Task](https://img.shields.io/badge/task-time--series%20forecasting-blue)

One-step-ahead forecasting of weekly store sales with a strictly chronological train / validation / test split and strictly causal features (no future leakage). Simple time-series baselines are compared with feature-based ML models, followed by a segment-level error analysis. The full report is in [`reports/forecast_report.md`](reports/forecast_report.md).

## Quick start

Download the Kaggle **Walmart Sales Forecast** dataset and extract `train.csv`, `features.csv` and `stores.csv` into `data/raw/`. Then run from the repository root:

```cmd
pip install -r task-02-sales-forecasting\requirements.txt
python task-02-sales-forecasting\src\data_loader.py
python task-02-sales-forecasting\src\eda.py
python task-02-sales-forecasting\src\prepare.py
python task-02-sales-forecasting\src\baselines.py
python task-02-sales-forecasting\src\train_models.py
python task-02-sales-forecasting\src\error_analysis.py
python task-02-sales-forecasting\src\visualize.py
python task-02-sales-forecasting\src\build_report.py
```

## Headline result

Models are selected on the **validation** weeks only and evaluated once on the held-out **test** weeks. The best ML model, `random_forest` (validation WAPE 5.01%), improves on the best baseline, `seasonal_naive_lag52` (validation WAPE 5.84%): on the test weeks the WAPE is **3.39%** vs **5.12%** (+33.73% relative change in WAPE; positive means the ML model is better). The ML forecast is closer to the actual value than the baseline in 67.7% of test store-weeks.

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

## Baselines vs ML models

WAPE = sum of absolute errors / sum of actual sales; sMAPE and bias in %; MAE and RMSE in USD per store-week.

**Validation weeks**

| Model | Family | MAE | RMSE | WAPE % | sMAPE % | Bias % | Selected on validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `random_forest` | ml | 51,395 | 78,806 | 5.01 | 5.02 | +0.72 | best ML |
| `hist_gradient_boosting` | ml | 53,103 | 78,358 | 5.17 | 5.19 | -0.48 |  |
| `seasonal_naive_lag52` | baseline | 59,989 | 86,680 | 5.84 | 6.36 | -3.36 | best baseline |
| `lightgbm` | ml | 60,517 | 94,202 | 5.89 | 5.79 | +1.75 |  |
| `ridge` | ml | 68,201 | 103,304 | 6.64 | 6.63 | -3.60 |  |
| `naive_lag1` | baseline | 69,302 | 104,776 | 6.75 | 6.74 | -0.19 |  |
| `moving_avg_13` | baseline | 101,146 | 151,646 | 9.85 | 9.23 | +6.11 |  |
| `moving_avg_4` | baseline | 101,898 | 171,205 | 9.93 | 9.10 | +3.04 |  |

**Test weeks (held out)**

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

**Selected hyper-parameters (lowest validation WAPE)**

| Model | Parameters |
| --- | --- |
| `random_forest` | `{"max_depth": 12, "min_samples_leaf": 5}` |
| `hist_gradient_boosting` | `{"learning_rate": 0.1, "max_depth": 3, "max_iter": 200}` |
| `lightgbm` | `{"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 300}` |
| `ridge` | `{"alpha": 100.0}` |

## Holiday vs non-holiday weeks

**Validation weeks**

| Model | Family | Week type | n | MAE | WAPE % | Bias % |
| --- | --- | --- | --- | --- | --- | --- |
| `lightgbm` | ml | holiday | 45 | 54,197 | 4.88 | -3.82 |
| `random_forest` | ml | holiday | 45 | 57,317 | 5.16 | -4.30 |
| `seasonal_naive_lag52` | baseline | holiday | 45 | 67,265 | 6.05 | -5.35 |
| `hist_gradient_boosting` | ml | holiday | 45 | 72,186 | 6.50 | -6.07 |
| `moving_avg_13` | baseline | holiday | 45 | 74,568 | 6.71 | +2.22 |
| `naive_lag1` | baseline | holiday | 45 | 90,552 | 8.15 | -7.85 |
| `moving_avg_4` | baseline | holiday | 45 | 167,947 | 15.11 | -15.00 |
| `ridge` | ml | holiday | 45 | 198,360 | 17.85 | -17.77 |
| `random_forest` | ml | non_holiday | 900 | 51,099 | 5.00 | +1.00 |
| `hist_gradient_boosting` | ml | non_holiday | 900 | 52,149 | 5.10 | -0.18 |
| `seasonal_naive_lag52` | baseline | non_holiday | 900 | 59,625 | 5.83 | -3.25 |
| `lightgbm` | ml | non_holiday | 900 | 60,834 | 5.95 | +2.05 |
| `ridge` | ml | non_holiday | 900 | 61,693 | 6.03 | -2.83 |
| `naive_lag1` | baseline | non_holiday | 900 | 68,240 | 6.67 | +0.23 |
| `moving_avg_4` | baseline | non_holiday | 900 | 98,595 | 9.64 | +4.02 |
| `moving_avg_13` | baseline | non_holiday | 900 | 102,475 | 10.02 | +6.32 |

**Test weeks**

| Model | Family | Week type | n | MAE | WAPE % | Bias % |
| --- | --- | --- | --- | --- | --- | --- |
| `lightgbm` | ml | holiday | 45 | 39,860 | 3.71 | -0.08 |
| `random_forest` | ml | holiday | 45 | 40,439 | 3.77 | -1.47 |
| `hist_gradient_boosting` | ml | holiday | 45 | 41,473 | 3.86 | -0.46 |
| `moving_avg_13` | baseline | holiday | 45 | 54,212 | 5.05 | -1.85 |
| `ridge` | ml | holiday | 45 | 56,449 | 5.26 | -3.98 |
| `seasonal_naive_lag52` | baseline | holiday | 45 | 64,234 | 5.98 | -3.24 |
| `moving_avg_4` | baseline | holiday | 45 | 64,558 | 6.01 | -2.05 |
| `naive_lag1` | baseline | holiday | 45 | 67,477 | 6.28 | -2.42 |
| `random_forest` | ml | non_holiday | 945 | 35,056 | 3.37 | +0.60 |
| `hist_gradient_boosting` | ml | non_holiday | 945 | 35,676 | 3.43 | +0.04 |
| `lightgbm` | ml | non_holiday | 945 | 38,577 | 3.71 | +1.27 |
| `ridge` | ml | non_holiday | 945 | 41,026 | 3.95 | -1.59 |
| `moving_avg_4` | baseline | non_holiday | 945 | 48,396 | 4.66 | +0.50 |
| `naive_lag1` | baseline | non_holiday | 945 | 50,537 | 4.87 | +0.36 |
| `moving_avg_13` | baseline | non_holiday | 945 | 51,314 | 4.94 | +0.78 |
| `seasonal_naive_lag52` | baseline | non_holiday | 945 | 52,744 | 5.08 | -1.63 |

Holiday rows are few (test: 45 store-weeks; holiday weeks in the test period: labor_day), so holiday conclusions are indicative only.

## Error analysis by segment

Test weeks, best ML model `random_forest` vs best baseline `seasonal_naive_lag52`. Groups with fewer than 100 store-weeks are marked *low n*. Improvement = relative WAPE reduction vs the baseline (negative = worse); win rate = share of store-weeks where the ML forecast is closer.

**Store type**

| Group | n | ML WAPE % | Baseline WAPE % | Improvement % | ML bias % | ML win rate % | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 484 | 3.40 | 5.31 | +35.96 | +0.78 | 71.1 |  |
| B | 374 | 3.55 | 4.66 | +23.92 | +0.14 | 60.4 |  |
| C | 132 | 2.59 | 5.34 | +51.49 | -0.59 | 75.8 |  |

**Store size group (terciles of store size)**

| Group | n | ML WAPE % | Baseline WAPE % | Improvement % | ML bias % | ML win rate % | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| large | 330 | 3.57 | 5.45 | +34.43 | +0.97 | 69.4 |  |
| medium | 330 | 2.99 | 4.15 | +27.84 | +0.22 | 61.2 |  |
| small | 330 | 3.61 | 5.98 | +39.70 | -0.39 | 72.4 |  |

Store size ranges: large = 184,109-219,622, medium = 112,238-158,114, small = 34,875-103,681.

**Holiday vs non-holiday weeks**

| Group | n | ML WAPE % | Baseline WAPE % | Improvement % | ML bias % | ML win rate % | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| holiday | 45 | 3.77 | 5.98 | +37.04 | -1.47 | 64.4 | low n |
| non_holiday | 945 | 3.37 | 5.08 | +33.54 | +0.60 | 67.8 |  |

**Holiday week by name**

| Group | n | ML WAPE % | Baseline WAPE % | Improvement % | ML bias % | ML win rate % | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| labor_day | 45 | 3.77 | 5.98 | +37.04 | -1.47 | 64.4 | low n |
| none | 945 | 3.37 | 5.08 | +33.54 | +0.60 | 67.8 |  |

**Calendar month**

| Group | n | ML WAPE % | Baseline WAPE % | Improvement % | ML bias % | ML win rate % | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-06 | 225 | 2.79 | 4.79 | +41.65 | -0.29 | 74.7 |  |
| 2012-07 | 180 | 4.27 | 5.52 | +22.67 | +0.63 | 66.1 |  |
| 2012-08 | 225 | 3.43 | 5.43 | +36.95 | +0.13 | 69.3 |  |
| 2012-09 | 180 | 3.31 | 5.23 | +36.66 | +0.59 | 67.2 |  |
| 2012-10 | 180 | 3.32 | 4.63 | +28.34 | +1.80 | 58.9 |  |

## Hardest stores and largest misses

Absolute percentage error of the ML model on the test weeks: median 2.59%, 90th percentile 7.23%, 95th percentile 9.19%, maximum 25.05%; 3.8% of store-weeks are off by more than 10% and 0.5% by more than 20%.

**Five hardest stores (by ML WAPE)**

| Store | Type | Size | ML WAPE % | Baseline WAPE % |
| --- | --- | --- | --- | --- |
| 14 | A | 200,898 | 11.82 | 18.30 |
| 7 | B | 70,713 | 6.11 | 3.91 |
| 21 | B | 140,167 | 5.76 | 7.99 |
| 16 | B | 57,197 | 5.27 | 3.15 |
| 36 | A | 39,910 | 4.93 | 19.52 |

**Five largest misses of the ML model**

| Store | Week | Week type | Actual | ML forecast | Error % |
| --- | --- | --- | --- | --- | --- |
| 14 | 2012-07-13 | non_holiday | 1,544,422 | 1,931,312 | +25.1 |
| 14 | 2012-06-29 | non_holiday | 1,591,835 | 1,969,014 | +23.7 |
| 14 | 2012-06-22 | non_holiday | 1,660,229 | 2,014,073 | +21.3 |
| 14 | 2012-07-27 | non_holiday | 1,479,515 | 1,822,932 | +23.2 |
| 14 | 2012-07-20 | non_holiday | 1,553,250 | 1,854,875 | +19.4 |

## Feature importance

Model: `random_forest`; validation weeks (increase in MAE when a feature is shuffled).

| Feature | Increase in MAE | Std |
| --- | --- | --- |
| `roll_mean_13` | 380,751 | 7,502 |
| `lag_52` | 109,887 | 2,149 |
| `lag_1` | 5,763 | 387 |
| `roll_std_13` | 2,973 | 386 |
| `roll_mean_4` | 2,453 | 537 |
| `temperature_lag1` | 906 | 144 |
| `lag_8` | 801 | 137 |
| `day_of_month` | 734 | 168 |
| `roll_std_4` | 554 | 42 |
| `unemployment_lag1` | 385 | 120 |

roll_mean_13 is also the scale reference of the models, so its importance includes that role.

## Figures

![Actual vs forecast on the test weeks](reports/figures/actual_vs_predicted_test.png)

![WAPE by model on validation and test weeks](reports/figures/model_comparison.png)

![Residual diagnostics of the best ML model](reports/figures/residual_diagnostics.png)

![Holiday vs non-holiday error](reports/figures/holiday_performance.png)

![Permutation importance of the best ML model](reports/figures/feature_importance.png)

## Limitations

- **One test window:** the test set is a single stretch of 22 weeks (2012-06-01 to 2012-10-26); a rolling-origin backtest would give a more robust estimate. No confidence intervals are reported.
- **Few holiday weeks:** the test weeks contain 45 holiday store-weeks; holiday weeks not covered by the test period: super_bowl, thanksgiving, christmas.
- **One-step-ahead only:** forecasts assume actual sales are known up to the previous week; multi-week horizons would need recursive or direct multi-step models.
- **Store-level aggregation:** department-level effects are summed away; negative department sales (returns) are netted inside store totals.
- **Markdown data starts late:** promotional markdowns exist only from 2011-11-11, so their effect is learned from a short history and enters only with a one-week lag.
- **Lagged exogenous data:** weather, fuel price, CPI and unemployment are used as last week's values; real future values are not assumed to be known.
- **Small segments:** groups with fewer than 100 store-weeks are flagged and should not be over-interpreted.
- **Tuning scope:** hyper-parameters were tuned on one validation window with small grids, and the models were not refitted on validation data (2,160 training rows were used after dropping 2,340 warm-up rows).
- **Importance caveat:** permutation importance describes model behaviour, not causal effects; the 13-week mean is also the scale reference of the models.
- **Data scope:** a single retailer, 2010-2012; results do not transfer automatically to other periods or businesses.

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
