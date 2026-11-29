"""Baseline: logistic regression with and without protected attributes.

Run:
    python task-04-fairness-audit\\src\\train_baseline.py
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression

import config
from modeling import print_report, save_results, train_and_evaluate
from utils import configure_logging

OVERALL_PATH = config.METRICS_DIR / "baseline_overall_metrics.json"
GROUPS_PATH = config.METRICS_DIR / "baseline_group_metrics.csv"
DISPARITY_PATH = config.METRICS_DIR / "baseline_disparity_summary.csv"


def build_estimator() -> LogisticRegression:
    return LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)


def main() -> None:
    configure_logging()
    results = [
        train_and_evaluate("logreg", build_estimator(), include_protected=include_protected)
        for include_protected in (True, False)
    ]
    save_results(results, OVERALL_PATH, GROUPS_PATH, DISPARITY_PATH)
    print_report(results)
    print(f"\nSaved baseline metrics to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()