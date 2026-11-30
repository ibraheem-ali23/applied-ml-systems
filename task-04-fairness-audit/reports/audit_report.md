# Audit Report: Income Prediction Model (UCI Adult)

> **Educational use only.** This analysis is a learning exercise on a 1994 US Census extract. It does **not** justify, and must not be used for, real employment, lending, or eligibility decisions.

## 1. Scope

Predict whether reported income exceeds USD 50K, then audit the model beyond overall accuracy using group-wise error rates (sex, race), threshold analysis, and SHAP / permutation-importance explanations. The official `adult.data` / `adult.test` split is preserved; thresholds are chosen on a validation split carved from the training file only.

## 2. Model performance (test set, threshold 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logreg_with_protected | 0.8519 | 0.7256 | 0.6001 | 0.6569 | 0.9047 | 0.0702 | 0.3999 |
| logreg_without_protected | 0.8526 | 0.7291 | 0.5983 | 0.6572 | 0.9048 | 0.0688 | 0.4017 |
| gbm_with_protected | 0.8731 | 0.7824 | 0.6412 | 0.7048 | 0.9235 | 0.0552 | 0.3588 |
| gbm_without_protected | 0.8726 | 0.7809 | 0.6404 | 0.7037 | 0.9234 | 0.0556 | 0.3596 |

## 3. Group-wise audit

**Group-wise error rates (`gbm_with_protected`, threshold 0.50)**

| Attribute | Group | n (test) | Recall | FPR | FNR | Selection rate |
| --- | --- | --- | --- | --- | --- | --- |
| sex | Female | 5421 | 0.5780 | 0.0195 | 0.4220 | 0.0802 |
| sex | Male | 10860 | 0.6526 | 0.0779 | 0.3474 | 0.2502 |
| race | Amer-Indian-Eskimo | 159 | 0.4737 | 0.0286 | 0.5263 | 0.0818 |
| race | Asian-Pac-Islander | 480 | 0.6767 | 0.0836 | 0.3233 | 0.2479 |
| race | Black | 1561 | 0.5475 | 0.0195 | 0.4525 | 0.0801 |
| race | Other | 135 | 0.5600 | 0.0182 | 0.4400 | 0.1185 |
| race | White | 13946 | 0.6461 | 0.0597 | 0.3539 | 0.2064 |

**Gaps across groups**

| Model | Attribute | Recall/FNR gap | FPR gap | Selection-rate gap | Equalized-odds diff. | Demographic-parity diff. | Smallest group n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gbm_with_protected | sex | 0.0746 | 0.0584 | 0.1700 | 0.0747 | 0.1699 | 5421 |
| gbm_with_protected | race | 0.2030 | 0.0654 | 0.1678 | 0.2030 | 0.1678 | 135 |
| gbm_without_protected | sex | 0.0618 | 0.0574 | 0.1671 | 0.0617 | 0.1671 | 5421 |
| gbm_without_protected | race | 0.1642 | 0.0683 | 0.1643 | 0.1642 | 0.1643 | 135 |

![Group error rates](figures/group_error_rates.png)

## 4. Threshold trade-offs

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

![Threshold group rates](figures/threshold_group_rates.png)

## 5. Explainability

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

![Global SHAP importance](figures/shap_global_importance.png)

![Local SHAP explanations](figures/shap_local_cases.png)

## 6. Limits of this audit

- **Small subgroups:** the smallest race group in the test set has only n=135; its error rates and every gap that involves it are noisy. No confidence intervals are reported.
- **Group averages hide individual outcomes:** similar group-level rates do not guarantee that similar individuals are treated alike.
- **Metrics conflict:** when base rates differ between groups, demographic parity and equalized odds cannot both be satisfied by a non-trivial classifier.
- **Removing protected attributes is not enough:** proxy features such as `relationship` (Husband/Wife), `marital_status` and `occupation` let the model reconstruct group information, so the gaps shrink only modestly, or not at all, when `sex` and `race` are removed.
- **Explanations are descriptive:** SHAP and permutation importance describe model behaviour, not causal effects; correlated features share credit.
- **Scope:** coarse self-reported categories, no intersectional analysis, one dataset from 1994.

> **Educational use only.** This analysis is a learning exercise on a 1994 US Census extract. It does **not** justify, and must not be used for, real employment, lending, or eligibility decisions.
