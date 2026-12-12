# Task 03 — Time-Aware Ransomware Address Classification

Binary classification of Bitcoin addresses as ransomware-related or not, using the UCI **BitcoinHeist** transaction-graph dataset. The project is built around realistic deployment conditions: a strict chronological train / validation / test split, an address-overlap audit, train-only preprocessing and EDA, imbalance-appropriate metrics (PR-AUC first, never accuracy), validation-only model and threshold selection, and a drift audit on unseen ransomware families.

Full results: [`reports/ransomware_report.md`](reports/ransomware_report.md) (generated from `reports/metrics/`).

## Results at a glance

Test period 2016-10-05 → 2018-09-30, 731,164 rows, positive rate 0.84%. Thresholds and model choice use validation only.

| Model | Test PR-AUC | Test ROC-AUC | Test F1 | Recall@1% FPR |
| --- | --- | --- | --- | --- |
| HistGradientBoosting (cost-weighted) | 0.015 | 0.688 | 0.021 | 0.016 |
| LightGBM (cost-weighted) **(selected)** | 0.015 | 0.685 | 0.021 | 0.018 |
| Dummy (train prior) | 0.008 | 0.500 | 0.017 | 0.000 |
| Logistic Regression (class-balanced) | 0.008 | 0.519 | 0.022 | 0.002 |

- **LightGBM (cost-weighted)** was selected on validation PR-AUC (0.321). On the untouched test period it reaches PR-AUC **0.015** (day-block bootstrap 95% CI 0.013–0.017) against a no-skill base rate of 0.008, i.e. 1.7× the base rate; the class-balanced logistic regression reaches 0.008 (no better than the base rate).
- Test ROC-AUC is 0.685, while at a 1% false-positive rate the selected model recovers 1.8% of test ransomware rows. On a 0.84% base rate, flagging 1% of white rows already produces 1.18 false alerts for every ransomware row that exists, so ROC-AUC alone overstates operational usefulness.
- Validation → test PR-AUC for the selected model: 0.321 → 0.015 (-95%). The validation-chosen max-F1 threshold yields test precision 0.015 and recall 0.031 (F1 0.021).
- 6.5% of test ransomware rows belong to 11 family label(s) never seen in train. Because the two groups have very different prevalence, PR-AUC is not comparable between them; at a fixed 1% FPR the model recovers 8.0% of unseen-family rows vs 1.4% of seen-family rows.
- **Family-mix shift.** `princetonCerber` makes up 88.5% of test ransomware rows but only 4.5% of train ransomware rows; the model flags 0.6% of its test rows at the validation max-F1 threshold (0.3% at the 1%-FPR threshold). A family seen in train is therefore not a solved family: its on-chain behaviour moved after the training window.
- **Label coverage fades inside the test window.** 13 of 24 test months carry fewer than 10 labelled ransomware rows (8 carry none), and the first 6 test months hold 77.5% of all test positives. Monthly test PR-AUC falls from 0.097 in 2016-10 as both the base rate and the family mix move away from the training period; late-period "white" rows are also the least verified.
- **Alert budgets.** The 100 highest-scored test rows of the selected model contain 0 ransomware rows; at K = 5,000 precision is 1.86% (lift 2.2×) vs 1.14% for random review (random tie-breaking). The most confident alerts are all white rows, so a fixed review queue built from a stale model would be dominated by false positives without periodic retraining.
- 0.7% of test rows reuse an address seen in train. PR-AUC is 0.005 on reused addresses and 0.015 on new addresses; address identifiers are never model features, so the new-address figure is the estimate for never-before-seen wallets.

![Precision-recall curves](reports/figures/pr_curves.png)

## Dataset

- Source: [UCI BitcoinHeist Ransomware Address Dataset](https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset).
- 2,916,697 rows; columns `address`, `year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`, `label`.
- Target: `is_ransomware = (label != "white")`. The family `label` is used only for post-hoc error analysis, never as a feature.

### Getting the data

Automatic download (~110 MB zip), from the repo root:

```
python task-03-ransomware-detection\src\data_loader.py --download
```

Or download the zip manually from the UCI page and extract `BitcoinHeistData.csv` into `task-03-ransomware-detection\data\raw\`. Raw and processed data are git-ignored.

## Methodology

1. **Audit** (`data_loader.py`): schema, ranges, valid `(year, day)` dates, duplicates, conflicting labels; addresses replaced by collision-checked 64-bit hashes.
2. **Chronological split** (`prepare.py`): rows outside the labelled-ransomware window are dropped; cut dates are placed at fixed quantiles of the cumulative ransomware count so each split has positives; temporal-order, disjointness and feature-leakage assertions; address and family overlap audit.
3. **Train-only EDA** (`eda.py`).
4. **Baselines** (`train_baseline.py`): prior Dummy and class-balanced Logistic Regression.
5. **Boosting** (`train_models.py`): cost-weighted HistGradientBoosting and LightGBM, tuned and early-stopped on validation; thresholds (max-F1 and fixed-FPR) chosen on validation.
6. **Error analysis** (`error_analysis.py`): day-block bootstrap CIs, seen vs unseen families and addresses, top-K and daily alert budgets, monthly drift.
7. **Figures and report** (`visualize.py`, `build_report.py`).

## How to reproduce

```
pip install -r task-03-ransomware-detection\requirements.txt
python task-03-ransomware-detection\src\data_loader.py --download
python task-03-ransomware-detection\src\prepare.py
python task-03-ransomware-detection\src\eda.py
python task-03-ransomware-detection\src\train_baseline.py
python task-03-ransomware-detection\src\train_models.py
python task-03-ransomware-detection\src\error_analysis.py
python task-03-ransomware-detection\src\visualize.py
python task-03-ransomware-detection\src\build_report.py
```

## Project structure

```
task-03-ransomware-detection/
├── data/raw/            # BitcoinHeistData.csv (git-ignored)
├── data/processed/      # cleaned data, splits and model scores (git-ignored)
├── models/              # trained models (git-ignored, reproducible)
├── reports/metrics/     # JSON / CSV metric and audit artifacts
├── reports/figures/     # PNG diagnostic plots
├── reports/ransomware_report.md
└── src/                 # pipeline scripts (config.py holds every setting)
```
