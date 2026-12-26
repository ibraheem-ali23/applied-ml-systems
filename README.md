# Applied Machine Learning Projects

End-to-end Machine Learning projects covering Explainability & Fairness Audits, Time-Series Sales Forecasting, Q-Learning Inventory Simulation, and Time-Aware Ransomware Detection.

## Projects Index
- [x] **Task 04:** Explainability & Fairness Audit (Adult Income) - `./task-04-fairness-audit`
- [x] **Task 02:** Sales Forecasting (Walmart) - `./task-02-sales-forecasting`
- [x] **Task 05:** RL for Inventory Replenishment - `./task-05-rl-inventory`
- [x] **Task 03:** Ransomware Address Classification - `./task-03-ransomware-detection`

## Updates after the technical review

These projects were reviewed in the Elevvo Pathways Program (Machine Learning Level 3). The review raised two findings, and both are now addressed:

| Task | Priority | Finding | What changed | Details |
| --- | --- | --- | --- | --- |
| Task 03 | High | The chronological split let the same Bitcoin address appear in both training and test data (2,791 shared addresses). | Each address now belongs to one partition only and the split is still chronological: 0 shared addresses between any two partitions, enforced by assertions. Models, thresholds, comparison and error analysis were re-run. | [Task 03 README](task-03-ransomware-detection/README.md#changes-after-the-technical-review) |
| Task 05 | Medium | The policy comparison did not show total simulated cost as a separate measure. | Total cost per episode and its components (purchase, fixed order, holding, shortage penalty) are reported for every policy and product, next to the reward. | [Task 05 README](task-05-rl-inventory/README.md#changes-after-the-technical-review) |

The review raised no findings on Task 02 and Task 04.
