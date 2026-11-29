"""Exploratory data analysis summary for the cleaned UCI Adult dataset.

Produces numeric summaries only (charts come later in the visualization module):
  * reports/metrics/eda_summary.json
  * reports/metrics/eda_group_base_rates.csv
  * reports/metrics/eda_relationship_vs_sex.csv  (proxy-feature evidence)

Run:
    python task-04-fairness-audit\\src\\eda.py
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from data_loader import load_clean_datasets
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)


def describe_split(frame: pd.DataFrame) -> dict:
    """Compact descriptive statistics for one split."""
    missing = frame.isna().sum()
    return {
        "rows": int(len(frame)),
        "positive_rate": round(float(frame[config.TARGET_COLUMN].mean()), 4),
        "rows_with_any_missing": int(frame.isna().any(axis=1).sum()),
        "missing_by_column": {k: int(v) for k, v in missing.items() if v > 0},
        "numeric_summary": frame[config.NUMERIC_FEATURES].describe().round(3).to_dict(),
        "sex_counts": {k: int(v) for k, v in frame["sex"].value_counts().items()},
        "race_counts": {k: int(v) for k, v in frame["race"].value_counts().items()},
    }


def group_base_rates(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of >50K by protected group; unequal base rates shape every fairness metric."""
    tables = []
    for split_name, frame in splits.items():
        for attribute in config.PROTECTED_ATTRIBUTES:
            table = (
                frame.groupby(attribute)[config.TARGET_COLUMN]
                .agg(count="size", positives="sum", positive_rate="mean")
                .reset_index()
                .rename(columns={attribute: "group"})
            )
            table.insert(0, "attribute", attribute)
            table.insert(0, "split", split_name)
            tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result["positive_rate"] = result["positive_rate"].round(4)
    return result


def relationship_vs_sex(train: pd.DataFrame) -> pd.DataFrame:
    """Row-normalized crosstab showing `relationship` leaks `sex` (a proxy feature)."""
    return pd.crosstab(train["relationship"], train["sex"], normalize="index").round(3)


def main() -> None:
    configure_logging()
    train, test = load_clean_datasets()
    splits = {"train": train, "test": test}

    summary = {name: describe_split(frame) for name, frame in splits.items()}
    base_rates = group_base_rates(splits)
    proxy_table = relationship_vs_sex(train)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(summary, config.METRICS_DIR / "eda_summary.json")
    base_rates.to_csv(config.METRICS_DIR / "eda_group_base_rates.csv", index=False)
    proxy_table.to_csv(config.METRICS_DIR / "eda_relationship_vs_sex.csv")

    print("\n=== Split sizes and positive (>50K) rate ===")
    for name, info in summary.items():
        print(f"{name}: rows={info['rows']} | positive_rate={info['positive_rate']} | rows_with_missing={info['rows_with_any_missing']}")

    print("\n=== Base rate (>50K) by protected group ===")
    print(base_rates.to_string(index=False))

    print("\n=== Proxy check: share of each `sex` within each `relationship` (train) ===")
    print(proxy_table.to_string())

    print(f"\nSaved EDA outputs to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()