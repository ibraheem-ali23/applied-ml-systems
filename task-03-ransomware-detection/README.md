# Task 03 — Time-Aware Ransomware Address Classification

Binary classification of Bitcoin addresses as ransomware-related or not, using the UCI **BitcoinHeist** transaction-graph dataset. The project is built around realistic deployment conditions: a chronological train / validation / test split in which no Bitcoin address belongs to more than one split, train-only preprocessing and EDA, imbalance-appropriate metrics (PR-AUC first, never accuracy), validation-only model and threshold selection, and a drift audit on unseen ransomware families.

Full results: [`reports/ransomware_report.md`](reports/ransomware_report.md) (generated from `reports/metrics/`).

## Results at a glance

**In short:** the selected model looks useful on validation (PR-AUC 0.303) but not on the later test period (PR-AUC 0.015, 1.7 times the base rate). The data changed over time: labelled ransomware almost disappears during the test period, and one family, `princetonCerber`, makes up 90.0% of the test ransomware rows while the model flags only 0.6% of them (threshold chosen on validation). A chronological split makes this drop visible; a random split would mix the two periods. In this form the model is not ready for real use.

Test period 2016-10-05 → 2018-09-30, 723,325 rows, positive rate 0.84%. Thresholds and model choice use validation only.

| Model | Test PR-AUC | Test ROC-AUC | Test F1 | Recall@1% FPR |
| --- | --- | --- | --- | --- |
| LightGBM (cost-weighted) **(selected)** | 0.015 | 0.686 | 0.019 | 0.017 |
| HistGradientBoosting (cost-weighted) | 0.015 | 0.683 | 0.019 | 0.016 |
| Dummy (train prior) | 0.008 | 0.500 | 0.017 | 0.000 |
| Logistic Regression (class-balanced) | 0.008 | 0.521 | 0.022 | 0.002 |

**How the data and the scores change over time.** Top: monthly share of ransomware rows. Bottom: monthly PR-AUC on validation and test.

![Monthly ransomware share and monthly PR-AUC (drift)](reports/figures/temporal_drift.png)

**Which families the model finds.** Share of each family's test rows that the model flags. Families in bold never appear in the training data.

![Test recall per ransomware family, seen vs unseen in train](reports/figures/family_recall.png)

**Ranking quality on validation and test.**

![Precision-recall curves on validation and test](reports/figures/pr_curves.png)

The ROC, feature-importance and alert-budget figures are in the [full report](reports/ransomware_report.md).

### Detailed findings

- **LightGBM (cost-weighted)** was selected on validation PR-AUC (0.303). On the held-out test period it reaches PR-AUC **0.015** (day-block bootstrap 95% CI 0.013–0.017) against a no-skill base rate of 0.008, i.e. 1.7× the base rate; the class-balanced logistic regression reaches 0.008 (no better than the base rate).
- Test ROC-AUC is 0.686, while at a 1% false-positive rate the selected model recovers 1.7% of test ransomware rows. On a 0.84% base rate, flagging 1% of white rows already produces 1.18 false alerts for every ransomware row that exists, so ROC-AUC alone overstates operational usefulness.
- Validation → test PR-AUC for the selected model: 0.303 → 0.015 (-95%). The validation-chosen max-F1 threshold yields test precision 0.015 and recall 0.029 (F1 0.019).
- 5.1% of test ransomware rows belong to 11 family label(s) never seen in train. Because the two groups have very different prevalence, PR-AUC is not comparable between them; at a fixed 1% FPR the model recovers 8.0% of unseen-family rows vs 1.3% of seen-family rows.
- **Family-mix shift.** `princetonCerber` makes up 90.0% of test ransomware rows but only 4.5% of train ransomware rows; the model flags 0.6% of its test rows at the validation max-F1 threshold (0.3% at the 1%-FPR threshold). A family seen in train is therefore not a solved family: its on-chain behaviour moved after the training window.
- **Label coverage fades inside the test window.** 13 of 24 test months carry fewer than 10 labelled ransomware rows (8 carry none), and the first 6 test months hold 77.2% of all test positives. Monthly test PR-AUC falls from 0.099 in 2016-10 as both the base rate and the family mix move away from the training period; late-period "white" rows are also the least verified.
- **Alert budgets.** The 100 highest-scored test rows of the selected model contain 0 ransomware rows; at K = 5,000 precision is 1.72% (lift 2.1×) vs 0.84% for random review (random tie-breaking). The most confident alerts are all white rows, so a fixed review queue built from a stale model would be dominated by false positives without periodic retraining.
- **Address-disjoint evaluation.** No Bitcoin address appears in more than one partition, so every test score is for an address never observed before the test window. 1.1% of the rows in the test window belonged to already-known addresses and are excluded. Adding them back would give PR-AUC 0.0147 instead of 0.0146.

## Changes after the technical review

This task was revised after the technical review of the Elevvo Pathways Program (Machine Learning Level 3).

| Finding | Priority | What changed |
| --- | --- | --- |
| The chronological split let the same Bitcoin address appear in more than one partition (2,791 addresses shared by train and test). | High | Each address now belongs to one partition only, the window in which it is first observed. Its rows in later windows are excluded, so the split stays chronological. |

- **Assertions:** `prepare.py` stops before saving if any two partitions share an address, and the training scripts repeat that check on the files they load.
- **Cost of the change:** 12,459 rows are excluded, 7,839 of them from the test window (1.07% of it). The train partition is unchanged, because the rule removes rows only from the later windows.
- **Re-run:** the partitions, the model search, the thresholds, the model comparison, the error analysis and the figures were all regenerated. The selected model is still LightGBM (cost-weighted).

Results under the first protocol (date cut only) → current protocol (address-disjoint):

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC | Test recall@1% FPR |
| --- | --- | --- | --- | --- |
| LightGBM (cost-weighted) | 0.321 → 0.303 | 0.015 → 0.015 | 0.685 → 0.686 | 0.018 → 0.017 |
| HistGradientBoosting (cost-weighted) | 0.268 → 0.254 | 0.015 → 0.015 | 0.688 → 0.683 | 0.016 → 0.016 |
| Dummy (train prior) | 0.047 → 0.046 | 0.008 → 0.008 | 0.500 → 0.500 | 0.000 → 0.000 |
| Logistic Regression (class-balanced) | 0.044 → 0.044 | 0.008 → 0.008 | 0.519 → 0.521 | 0.002 → 0.002 |

## Dataset

- Source: [UCI BitcoinHeist Ransomware Address Dataset](https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset).
- 2,916,697 rows; columns `address`, `year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`, `label`.
- Target: `is_ransomware = (label != "white")`. The family `label` is used only for post-hoc error analysis, never as a feature.

### Getting the data

Automatic download (~110 MB zip), from the repo root:

```bash
python task-03-ransomware-detection/src/data_loader.py --download
```

Or download the zip manually from the UCI page and extract `BitcoinHeistData.csv` into `task-03-ransomware-detection/data/raw/`. Raw and processed data are git-ignored.

## Methodology

1. **Audit** (`data_loader.py`): schema, ranges, valid `(year, day)` dates, duplicates, conflicting labels; addresses replaced by collision-checked 64-bit hashes.
2. **Chronological, address-disjoint split** (`prepare.py`): rows outside the labelled-ransomware window are dropped; cut dates are placed at fixed quantiles of the cumulative ransomware count so each split has positives; each address goes to the window of its first observation and its later rows in other windows are excluded; assertions on temporal order, pairwise address disjointness and feature leakage.
3. **Train-only EDA** (`eda.py`).
4. **Baselines** (`train_baseline.py`): prior Dummy and class-balanced Logistic Regression.
5. **Boosting** (`train_models.py`): cost-weighted HistGradientBoosting and LightGBM, tuned and early-stopped on validation; thresholds (max-F1 and fixed-FPR) chosen on validation.
6. **Error analysis** (`error_analysis.py`): day-block bootstrap CIs, seen vs unseen families, recurring addresses, top-K and daily alert budgets, monthly drift.
7. **Figures and report** (`visualize.py`, `build_report.py`).

## How to reproduce

Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

```bash
pip install -r task-03-ransomware-detection/requirements.txt
python task-03-ransomware-detection/src/data_loader.py --download
python task-03-ransomware-detection/src/prepare.py
python task-03-ransomware-detection/src/eda.py
python task-03-ransomware-detection/src/train_baseline.py
python task-03-ransomware-detection/src/train_models.py
python task-03-ransomware-detection/src/error_analysis.py
python task-03-ransomware-detection/src/visualize.py
python task-03-ransomware-detection/src/build_report.py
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
