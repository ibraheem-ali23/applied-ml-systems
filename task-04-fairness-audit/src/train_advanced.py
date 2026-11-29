"""Stronger model: gradient boosting with and without protected attributes.

Also builds the combined model comparison table (baseline + advanced).

Run (after train_baseline.py):
    python task-04-fairness-audit\\src\\train_advanced.py
"""

from __future__ import annotations

import json

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

import config
from modeling import print_report, save_results, train_and_evaluate
from train_baseline import OVERALL_PATH as BASELINE_OVERALL_PATH
from utils import configure_logging

OVERALL_PATH = config.METRICS_DIR / "advanced_overall_metrics.json"
GROUPS_PATH = config.METRICS_DIR / "advanced_group_metrics.csv"
DISPARITY_PATH = config.METRICS_DIR / "advanced_disparity_summary.csv"
COMPARISON_PATH = config.METRICS_DIR / "model_comparison.csv"

COMPARISON_COLUMNS = [
    "model",
    "family",
    "include_protected_attributes",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "fpr",
    "fnr",
]


def build_estimator() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        random_state=config.RANDOM_STATE,
    )


def build_comparison_table() -> pd.DataFrame:
    """Merge baseline and advanced overall metrics into one table."""
    if not BASELINE_OVERALL_PATH.exists():
        raise FileNotFoundError("Run train_baseline.py first to create baseline metrics.")
    rows = []
    for path in (BASELINE_OVERALL_PATH, OVERALL_PATH):
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.load(handle).values())
    return pd.DataFrame(rows)[COMPARISON_COLUMNS]


def main() -> None:
    configure_logging()
    results = [
        train_and_evaluate("gbm", build_estimator(), include_protected=include_protected)
        for include_protected in (True, False)
    ]
    save_results(results, OVERALL_PATH, GROUPS_PATH, DISPARITY_PATH)

    comparison = build_comparison_table()
    comparison.to_csv(COMPARISON_PATH, index=False)

    print_report(results)
    print("\n=== Model comparison (baseline vs advanced) ===")
    print(comparison.to_string(index=False))
    print(f"\nSaved advanced metrics to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()