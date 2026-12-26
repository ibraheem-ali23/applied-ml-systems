# Task 4: Explainability & Fairness Audit of an Income Prediction Model

![Status](https://img.shields.io/badge/status-complete-brightgreen) ![Dataset](https://img.shields.io/badge/dataset-UCI%20Adult-blue) ![Use](https://img.shields.io/badge/use-educational%20only-orange)

> **Educational use only.** This analysis is a learning exercise on a 1994 US Census extract. It does **not** justify, and must not be used for, real employment, lending, or eligibility decisions.

Predict whether an adult's reported income exceeds USD 50K with the UCI Adult (Census Income) dataset, then audit the model **beyond overall accuracy**: group-wise error rates, threshold trade-offs, and SHAP / permutation-importance explanations. A generated short audit report is available at [`reports/audit_report.md`](reports/audit_report.md).

## Quick start

Run from the repository root (all scripts resolve their paths from their own location). Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

```bash
pip install -r task-04-fairness-audit/requirements.txt
python task-04-fairness-audit/src/data_loader.py
python task-04-fairness-audit/src/eda.py
python task-04-fairness-audit/src/prepare.py
python task-04-fairness-audit/src/train_baseline.py
python task-04-fairness-audit/src/train_advanced.py
python task-04-fairness-audit/src/threshold_analysis.py
python task-04-fairness-audit/src/visualize.py
python task-04-fairness-audit/src/explain.py
python task-04-fairness-audit/src/build_report.py
```

## Data and preprocessing

- Source: UCI Adult (`adult.data`, `adult.test`, `adult.names`), downloaded by `src/data_loader.py`.
- `?` is treated as missing (never as a category); missing categoricals become an explicit `Missing` level, missing numerics use the median.
- The **official train/test split is preserved**. For `adult.test`, the opening comment line is removed and the trailing `.` is stripped from the income labels before evaluation.
- `fnlwgt` (census sampling weight) and `education` (duplicate of `education_num`) are dropped from the features.
- A validation split is carved from the **training file only** (stratified on target x sex) and used for threshold selection. The test set is never used for fitting or tuning.
- All preprocessing is fitted on the training portion only (no leakage). Models are trained **with** and **without** the protected attributes `sex` and `race`.

![Base rate by group](reports/figures/base_rate_by_group.png)

## Models and overall results

Test set, decision threshold 0.50 (`LogReg` = logistic regression, `GBM` = gradient boosting):

| Model | Accuracy | F1 | ROC-AUC |
| --- | --- | --- | --- |
| LogReg, with protected attributes | 0.8519 | 0.6569 | 0.9047 |
| LogReg, without protected attributes | 0.8526 | 0.6572 | 0.9048 |
| GBM, with protected attributes | 0.8731 | 0.7048 | 0.9235 |
| GBM, without protected attributes | 0.8726 | 0.7037 | 0.9234 |

For GBM (with / without protected attributes) the false-positive rate is 0.0552 / 0.0556 and the false-negative rate is 0.3588 / 0.3596. Removing `sex` and `race` changes accuracy, F1 and ROC-AUC by at most 0.0011, which is consistent with the model recovering the same information from other features. Full precision / recall tables: [`reports/metrics/model_comparison.csv`](reports/metrics/model_comparison.csv).

![Model comparison](reports/figures/model_comparison.png)
![ROC and precision-recall curves](reports/figures/roc_pr_curves.png)

## Group-wise audit (GBM, threshold 0.50)

Gaps are max minus min across groups. Because recall = 1 - FNR, the recall gap equals the FNR gap.

| Attribute | Metric gap | With protected | Without protected |
| --- | --- | --- | --- |
| sex (smallest group n = 5421) | Recall / FNR gap | 0.0746 | 0.0618 |
| sex | FPR gap | 0.0584 | 0.0574 |
| sex | Selection-rate gap | 0.1700 | 0.1671 |
| race (smallest group n = 135) | Recall / FNR gap | 0.2030 | 0.1642 |
| race | FPR gap | 0.0654 | 0.0683 |
| race | Selection-rate gap | 0.1678 | 0.1643 |

- Dropping `sex` and `race` moves the sex FPR gap by only 0.0010 and the sex selection-rate gap by 0.0029; the FNR gap shrinks by 0.0128 but does not disappear.
- For race, the FNR gap falls (0.2030 to 0.1642) while the FPR gap slightly **rises** (0.0654 to 0.0683). With only n = 135 in the smallest group, differences of this size should not be over-read.
- Selection rates differ by roughly 17 percentage points across both sex and race, partly reflecting the different base rates in the data (see the figure above).

![Group error rates](reports/figures/group_error_rates.png)

Per-group tables: [`reports/metrics/advanced_group_metrics.csv`](reports/metrics/advanced_group_metrics.csv) and [`reports/metrics/advanced_disparity_summary.csv`](reports/metrics/advanced_disparity_summary.csv).

## Threshold trade-offs (bonus)

The threshold is selected on the **validation** split (maximum F1) and then evaluated once on the **test** set. This section is generated by `src/build_report.py` from `reports/metrics/threshold_summary.json`.

<!-- BEGIN:threshold -->
For `gbm_with_protected`, the threshold that maximises F1 on the **validation** split is **0.36** (lower than the default 0.50). Evaluated once on the held-out **test** set, the change relative to 0.50 is: recall +0.1063, FPR +0.0510 (false alerts), FNR -0.1063 (missed high earners), sex FPR gap +0.0536, sex FNR gap +0.0136, race FPR gap +0.0456, race FNR gap -0.1140. A single global threshold shifts the balance between false alerts and misses for every group at once; it is not a fairness intervention, and the group gaps must be re-checked after every change (see the *Change* row).

| Operating point | Threshold | Accuracy | Precision | Recall | F1 | FPR | FNR | Sex FPR gap | Sex FNR gap | Race FPR gap | Race FNR gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default | 0.50 | 0.8731 | 0.7824 | 0.6412 | 0.7048 | 0.0552 | 0.3588 | 0.0584 | 0.0746 | 0.0654 | 0.2030 |
| Validation-F1 optimal | 0.36 | 0.8593 | 0.6853 | 0.7475 | 0.7151 | 0.1062 | 0.2525 | 0.1120 | 0.0882 | 0.1110 | 0.0890 |
| Change | -0.14 | -0.0138 | -0.0971 | +0.1063 | +0.0103 | +0.0510 | -0.1063 | +0.0536 | +0.0136 | +0.0456 | -0.1140 |

**All models (validation-selected threshold)**

| Model | Selected threshold | Test F1 (0.50 -> selected) | Test recall | Test FPR |
| --- | --- | --- | --- | --- |
| logreg_with_protected | 0.28 | 0.6569 -> 0.6795 | 0.6001 -> 0.8014 | 0.0702 -> 0.1723 |
| logreg_without_protected | 0.32 | 0.6572 -> 0.6845 | 0.5983 -> 0.7621 | 0.0688 -> 0.1437 |
| gbm_with_protected | 0.36 | 0.7048 -> 0.7151 | 0.6412 -> 0.7475 | 0.0552 -> 0.1062 |
| gbm_without_protected | 0.36 | 0.7037 -> 0.7140 | 0.6404 -> 0.7444 | 0.0556 -> 0.1054 |
<!-- END:threshold -->

![Threshold trade-off](reports/figures/threshold_overall_tradeoff.png)
![Threshold group rates](reports/figures/threshold_group_rates.png)

## Explainability

Generated by `src/build_report.py` from the outputs of `src/explain.py`.

<!-- BEGIN:explainability -->
Model explained: `gbm_with_protected` (SHAP on a random sample of 2000 test rows; permutation importance = drop in ROC-AUC, 5 repeats).

- **Top features by permutation importance:** `marital_status` (0.0860), `capital_gain` (0.0484), `education_num` (0.0287), `age` (0.0272), `occupation` (0.0120).
- **Top features by mean |SHAP| (share of total):** `marital_status` (28.6%), `age` (16.0%), `education_num` (11.5%), `capital_gain` (10.4%), `hours_per_week` (8.6%).
- **Top encoded SHAP columns:** `marital_status_Married-civ-spouse`, `age`, `education_num`, `capital_gain`, `hours_per_week`.
- **Protected attributes in the model:** `sex` carries 5.6% and `race` 0.7% of total mean |SHAP| (6.3% combined).

**Selected local explanations** (most confident error per sex, plus typical correct cases):

| Case | P(>50K) | True label | Sex | Race | Top 3 SHAP contributions |
| --- | --- | --- | --- | --- | --- |
| false_positive_female | 0.94 | <=50K | Female | White | capital_gain = 7978 (+4.89); marital_status_Married-civ-spouse = no (-0.67); education_num = 14 (+0.63) |
| false_negative_female | 0.01 | >50K | Female | White | marital_status_Married-civ-spouse = no (-0.82); education_num = 7 (-0.57); occupation_Other-service = yes (-0.45) |
| false_positive_male | 1.00 | <=50K | Male | Amer-Indian-Eskimo | workclass_State-gov = yes (+2.37); race_Amer-Indian-Eskimo = yes (+2.32); age = 30 (+2.01) |
| false_negative_male | 0.00 | >50K | Male | White | age = 22 (-1.16); marital_status_Married-civ-spouse = no (-0.88); hours_per_week = 15 (-0.59) |
| typical_true_positive | 0.83 | >50K | Female | White | capital_gain = 8614 (+6.33); age = 23 (-0.88); marital_status_Married-civ-spouse = no (-0.54) |
| typical_true_negative | 0.03 | <=50K | Male | Asian-Pac-Islander | marital_status_Married-civ-spouse = no (-1.03); age = 26 (-0.90); education_num = 13 (+0.44) |
<!-- END:explainability -->

![Permutation importance](reports/figures/permutation_importance.png)
![Global SHAP importance](reports/figures/shap_global_importance.png)
![Local SHAP explanations](reports/figures/shap_local_cases.png)

## Why removing protected attributes does not guarantee fairness

1. **Proxy features.** In the training data, `relationship` values such as `Husband` and `Wife` almost deterministically encode `sex` (see [`reports/metrics/eda_relationship_vs_sex.csv`](reports/metrics/eda_relationship_vs_sex.csv)). `marital_status`, `occupation` and `hours_per_week` also correlate with group membership. A flexible model can rebuild group information from them.
2. **The evidence in this audit.** Without `sex` and `race`, the sex FPR gap goes from 0.0584 to 0.0574 and the selection-rate gap from 0.1700 to 0.1671. Predictive performance is unchanged (F1 0.7048 vs 0.7037).
3. **Biased labels and base rates.** The target is observed 1994 income, which carries historical inequality. When base rates differ between groups, a model can reproduce the gap without ever seeing the protected attribute.
4. **Auditing needs the attributes.** Removing `sex` and `race` from the data (not only from the features) would make it impossible to measure any of the gaps above.

## Limits of these metrics

- **Small subgroups.** The smallest race group in the test set has n = 135, so its rates and every gap that involves it are noisy. No confidence intervals are reported.
- **Group averages are not individual fairness.** Equal group rates do not mean similar individuals are treated alike.
- **Metrics conflict.** When base rates differ, demographic parity and equalized odds cannot both be satisfied by a non-trivial classifier; choosing a metric is a value judgement, not a technical one.
- **One global threshold.** Changing it shifts false alerts and misses for every group together; it is not a fairness intervention.
- **Explanations are descriptive.** SHAP and permutation importance describe model behaviour, not causal effects, and correlated features share credit.
- **Scope.** Coarse self-reported categories, no intersectional analysis, one dataset from 1994.

## Project structure

```text
task-04-fairness-audit/
|-- data/                 # raw + processed data and saved predictions (git-ignored)
|-- models/               # trained pipelines (git-ignored)
|-- reports/
|   |-- audit_report.md   # generated short audit report
|   |-- figures/          # all charts
|   `-- metrics/          # JSON / CSV metrics
|-- src/
|   |-- config.py         # paths, schema, constants
|   |-- utils.py          # logging + JSON helpers
|   |-- data_loader.py    # download + rubric-compliant cleaning
|   |-- eda.py            # EDA summary and proxy check
|   |-- prepare.py        # leakage-safe splits and preprocessing
|   |-- metrics.py        # overall + group-wise (Fairlearn) metrics
|   |-- modeling.py       # shared training / evaluation helpers
|   |-- train_baseline.py # logistic regression
|   |-- train_advanced.py # gradient boosting + model comparison
|   |-- threshold_analysis.py
|   |-- visualize.py      # figures
|   |-- explain.py        # permutation importance + SHAP
|   `-- build_report.py   # audit report + README sections
|-- requirements.txt
`-- README.md
```

## Reproducibility

Random seed 42 everywhere; the official test file is never touched during training or tuning.

> **Educational use only.** This analysis does **not** justify real employment, lending, or eligibility decisions.