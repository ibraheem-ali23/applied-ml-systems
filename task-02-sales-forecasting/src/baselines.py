"""Simple time-series baselines, evaluated on the chronological validation and test weeks.

Each baseline forecasts week t using only past sales (the features are already causal):
  * naive_lag1            - last week's sales
  * seasonal_naive_lag52  - sales of the same week one year earlier
  * moving_avg_4 / _13    - mean of the previous 4 / 13 weeks

Outputs (reports/metrics/): baseline_metrics.csv, baseline_holiday_breakdown.csv

Run:
    python task-02-sales-forecasting\\src\\baselines.py
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from forecasting import make_prediction_frame, save_predictions
from metrics import evaluate_predictions
from prepare import load_feature_splits
from utils import configure_logging

logger = logging.getLogger(__name__)

BASELINES = {
    "naive_lag1": "lag_1",
    "seasonal_naive_lag52": "lag_52",
    "moving_avg_4": "roll_mean_4",
    "moving_avg_13": "roll_mean_13",
}
EVALUATION_SPLITS = ("validation", "test")

METRICS_PATH = config.METRICS_DIR / "baseline_metrics.csv"
BREAKDOWN_PATH = config.METRICS_DIR / "baseline_holiday_breakdown.csv"


def run_baselines(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create (and save) forecasts for every baseline on the validation and test weeks."""
    collected = []
    for name, source_column in BASELINES.items():
        frames = []
        for split in EVALUATION_SPLITS:
            part = splits[split]
            if part[source_column].isna().any():
                raise ValueError(f"{source_column} has missing values in the {split} split.")
            frames.append(make_prediction_frame(name, split, part, part[source_column].to_numpy()))
        save_predictions(name, frames)
        collected.extend(frames)
    return pd.concat(collected, ignore_index=True)


def main() -> None:
    configure_logging()
    splits = load_feature_splits()
    predictions = run_baselines(splits)
    overall, breakdown = evaluate_predictions(predictions)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(METRICS_PATH, index=False)
    breakdown.to_csv(BREAKDOWN_PATH, index=False)

    for split in EVALUATION_SPLITS:
        print(f"\n=== Baselines on the {split} weeks (WAPE/sMAPE/bias in %) ===")
        print(overall[overall["split"] == split].sort_values("wape").drop(columns="split").to_string(index=False))

    for split in EVALUATION_SPLITS:
        print(f"\n=== Holiday vs non-holiday weeks ({split}) ===")
        subset = breakdown[breakdown["split"] == split].sort_values(["week_type", "wape"])
        print(subset.drop(columns="split").to_string(index=False))

    best = overall[overall["split"] == "validation"].sort_values("wape").iloc[0]
    print(f"\nBest baseline on validation (lowest WAPE): {best['model']} ({best['wape']}%)")
    print(f"Saved baseline metrics to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()