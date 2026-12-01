"""Chronological split + causal feature pipeline; saves feature tables and summaries.

Outputs
  * data/processed/features_{train,validation,test}.csv   (git-ignored)
  * reports/metrics/split_summary.csv
  * reports/metrics/feature_missingness.csv
  * reports/metrics/split_and_feature_summary.json

Run:
    python task-02-sales-forecasting\\src\\prepare.py
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from data_loader import load_clean_data
from features import ALL_FEATURES, FEATURE_GROUPS, build_features, verify_causality
from split import chronological_split
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

SPLIT_SUMMARY_PATH = config.METRICS_DIR / "split_summary.csv"
MISSINGNESS_PATH = config.METRICS_DIR / "feature_missingness.csv"
SUMMARY_JSON_PATH = config.METRICS_DIR / "split_and_feature_summary.json"


def prepare_all(save: bool = True) -> tuple[dict[str, pd.DataFrame], dict]:
    """Clean data -> causal features -> chronological split, with audits."""
    clean = load_clean_data()
    features = build_features(clean)

    causality = verify_causality(clean, features)
    if not (
        causality["rows_up_to_pivot_unchanged_by_perturbation"]
        and causality["rows_after_pivot_react_to_perturbation"]
        and causality["manual_recompute_mismatches"] == 0
    ):
        raise AssertionError(f"Causality audit failed: {causality}")

    splits, split_info = chronological_split(features)

    missingness = pd.DataFrame(
        {name: part[ALL_FEATURES].isna().sum() for name, part in splits.items()}
    ).rename(columns=lambda name: f"{name}_missing")
    missingness.insert(0, "feature", missingness.index)
    missingness = missingness.reset_index(drop=True)
    complete_rows = {name: int(part[ALL_FEATURES].notna().all(axis=1).sum()) for name, part in splits.items()}

    summary = {
        "forecasting_task": "one-step-ahead weekly sales per store (history up to week t-1 is known)",
        "split": split_info,
        "complete_feature_rows": complete_rows,
        "feature_groups": FEATURE_GROUPS,
        "n_features": len(ALL_FEATURES),
        "causality_audit": causality,
        "notes": [
            "Chronological split by calendar weeks; no shuffling; all splits share the same stores.",
            "Lags/rolling statistics are computed on the full chronological series, which is causal: row t only sees weeks before t.",
            "Early weeks have missing lag/rolling values (warm-up); models must handle or drop them using training data only.",
            "Imputation, scaling and encoding are fitted on the training split only (done in the modelling step).",
        ],
    }

    if save:
        config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for name, part in splits.items():
            part.to_csv(config.FEATURE_PATHS[name], index=False)
        config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(split_info).T.rename_axis("split").reset_index().to_csv(SPLIT_SUMMARY_PATH, index=False)
        missingness.to_csv(MISSINGNESS_PATH, index=False)
        save_json(summary, SUMMARY_JSON_PATH)
    return splits, summary


def load_feature_splits() -> dict[str, pd.DataFrame]:
    """Return the saved feature tables, building them on first use."""
    if all(path.exists() for path in config.FEATURE_PATHS.values()):
        return {
            name: pd.read_csv(path, parse_dates=[config.DATE_COLUMN]) for name, path in config.FEATURE_PATHS.items()
        }
    splits, _ = prepare_all()
    return splits


def main() -> None:
    configure_logging()
    splits, summary = prepare_all()

    print("\n=== Chronological split ===")
    for name, info in summary["split"].items():
        print(f"{name:<11} {info['start']} -> {info['end']} | weeks={info['weeks']} rows={info['rows']}")
    print(f"\nrows with all features present: {summary['complete_feature_rows']}")
    print(f"number of features: {summary['n_features']}")

    audit = summary["causality_audit"]
    print("\n=== Causality audit ===")
    print(f"perturbation pivot week: {audit['perturbation_pivot_week']}")
    print(f"rows up to pivot unchanged by perturbation: {audit['rows_up_to_pivot_unchanged_by_perturbation']}")
    print(f"later rows react to perturbation (test is sensitive): {audit['rows_after_pivot_react_to_perturbation']}")
    print(f"manual recompute: {audit['manual_recompute_rows_checked']} rows, mismatches={audit['manual_recompute_mismatches']}")

    missing = pd.read_csv(MISSINGNESS_PATH)
    print("\nFeatures with warm-up missing values (train/validation/test):")
    print(missing[missing[["train_missing", "validation_missing", "test_missing"]].sum(axis=1) > 0].to_string(index=False))
    print(f"\nSaved summaries to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()