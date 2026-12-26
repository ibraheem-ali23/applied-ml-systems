# Applied Machine Learning Projects

Four end-to-end machine learning projects: sales forecasting, ransomware detection, a fairness audit and reinforcement learning for inventory. Each one runs from raw data to a written report, compares its models with simple baselines, and states where the result does not hold.

| Project | Question | Main result |
| --- | --- | --- |
| [Sales forecasting](task-02-sales-forecasting/README.md) | How much will each Walmart store sell next week? | Random forest: **3.39% WAPE** on held-out weeks. The error is 34% lower than the baseline chosen on validation and 28% lower than the best baseline on the test weeks. |
| [Ransomware detection](task-03-ransomware-detection/README.md) | Can a model trained on past Bitcoin data find later ransomware addresses? | **Not reliably.** PR-AUC falls from 0.303 on validation to 0.015 on the later test period, and the project examines why. |
| [Fairness audit](task-04-fairness-audit/README.md) | Does removing `sex` and `race` make an income model fair? | **No.** Accuracy stays at 87%, and most of the gaps between groups remain. |
| [Inventory control with RL](task-05-rl-inventory/README.md) | Can a learning agent order stock better than classical rules? | DQN earns **18% more** simulated reward than a tuned (s, S) rule (average over 5 products), but the gain almost disappears when leftover stock is given a value. |

## The projects

### Sales forecasting

One-week-ahead forecasts for 45 Walmart stores. The split is chronological, every feature uses only information known before the forecast week, and an automated check confirms that future values do not leak into the features.

![Actual and forecast weekly sales on the test weeks](task-02-sales-forecasting/reports/figures/actual_vs_predicted_test.png)

[README](task-02-sales-forecasting/README.md) · [Full report](task-02-sales-forecasting/reports/forecast_report.md)

### Ransomware detection

Built on a dataset with 2.9 million rows of Bitcoin address activity. Training uses the earliest period and testing uses the latest one, and no address appears in more than one of them. The figure shows the main finding: ransomware labels and model quality both fall after the training period.

![Monthly share of ransomware rows and monthly PR-AUC](task-03-ransomware-detection/reports/figures/temporal_drift.png)

[README](task-03-ransomware-detection/README.md) · [Full report](task-03-ransomware-detection/reports/ransomware_report.md)

### Fairness audit

An income model on the UCI Adult data, audited by group error rates, decision thresholds and SHAP explanations. The model is trained with and without the protected attributes to see what removing them changes. For learning only, not for real decisions about people.

![Error rates by group with and without the protected attributes](task-04-fairness-audit/reports/figures/group_error_rates.png)

[README](task-04-fairness-audit/README.md) · [Full report](task-04-fairness-audit/reports/audit_report.md)

### Inventory control with reinforcement learning

A simulated store orders stock every week. Q-learning and a DQN written in NumPy are compared with four ordering rules on identical demand, then tested in 9 shifted scenarios. All results are simulated.

![Reward, fill rate and stockout rate of all policies](task-05-rl-inventory/reports/figures/policy_comparison.png)

[README](task-05-rl-inventory/README.md) · [Full report](task-05-rl-inventory/reports/rl_inventory_report.md)

## How to run

Tested with Python 3.14 on Windows; the paths use forward slashes, so the same commands should also work on Linux and macOS.

```bash
git clone https://github.com/ibraheem-ali23/applied-ml-systems.git
cd applied-ml-systems
pip install -r task-04-fairness-audit/requirements.txt
python task-04-fairness-audit/src/data_loader.py
```

Every project has its own `requirements.txt` and a list of scripts to run in order, given in its README. The datasets are not stored in this repository:

| Project | Dataset | How to get it |
| --- | --- | --- |
| Sales forecasting | [Walmart Sales Forecast](https://www.kaggle.com/datasets/aslanahmedov/walmart-sales-forecast) (Kaggle) | Manual download |
| Ransomware detection | [BitcoinHeist](https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset) (UCI) | `data_loader.py --download` |
| Fairness audit | [Adult](https://archive.ics.uci.edu/dataset/2/adult) (UCI) | `data_loader.py` downloads it |
| Inventory control | [Sales Transactions Weekly](https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly) (UCI) | `data_loader.py` downloads it |

Each project folder has the same layout: `src/` for the pipeline scripts, `reports/` for the report, figures and metric files, and `data/` and `models/` for files created locally.

## Updates after the technical review

These projects were reviewed in the Elevvo Pathways Program (Machine Learning Level 3). The review raised two findings, and both are now addressed:

| Task | Priority | Finding | What changed | Details |
| --- | --- | --- | --- | --- |
| Task 03 | High | The chronological split let the same Bitcoin address appear in both training and test data (2,791 shared addresses). | Each address now belongs to one partition only and the split is still chronological: 0 shared addresses between any two partitions, enforced by assertions. Models, thresholds, comparison and error analysis were re-run. | [Task 03 README](task-03-ransomware-detection/README.md#changes-after-the-technical-review) |
| Task 05 | Medium | The policy comparison did not show total simulated cost as a separate measure. | Total cost per episode and its components (purchase, fixed order, holding, shortage penalty) are reported for every policy and product, next to the reward. | [Task 05 README](task-05-rl-inventory/README.md#changes-after-the-technical-review) |

The review raised no findings on Task 02 and Task 04.

## License

The code is available under the [MIT License](LICENSE). The datasets are not part of this repository and keep the terms of their original sources.
