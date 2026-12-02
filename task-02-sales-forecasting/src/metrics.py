"""Forecast accuracy metrics and grouped breakdowns.

Definitions (percent metrics are expressed in %):
  * MAE / RMSE  - in sales units (USD).
  * WAPE        - sum(|error|) / sum(|actual|); robust across stores of very different size.
  * sMAPE       - mean(2 * |error| / (|actual| + |forecast|)).
  * bias_pct    - sum(forecast - actual) / sum(actual); positive = over-forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

METRIC_COLUMNS = ["n", "mae", "rmse", "wape", "smape", "bias_pct"]


def forecast_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, WAPE, sMAPE and bias for one set of forecasts."""
    actual = np.asarray(y_true, dtype=float)
    forecast = np.asarray(y_pred, dtype=float)
    error = forecast - actual
    abs_error = np.abs(error)

    denominator = np.abs(actual) + np.abs(forecast)
    safe_denominator = np.where(denominator == 0, 1.0, denominator)
    smape_terms = np.where(denominator == 0, 0.0, 2 * abs_error / safe_denominator)

    total_abs_actual = np.abs(actual).sum()
    total_actual = actual.sum()
    result = {
        "n": int(len(actual)),
        "mae": float(abs_error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "wape": float(100 * abs_error.sum() / total_abs_actual) if total_abs_actual else float("nan"),
        "smape": float(100 * smape_terms.mean()),
        "bias_pct": float(100 * error.sum() / total_actual) if total_actual else float("nan"),
    }
    return {key: value if key == "n" else round(value, 4) for key, value in result.items()}


def add_week_type(frame: pd.DataFrame) -> pd.DataFrame:
    """Label each row as a holiday week or a non-holiday week."""
    labelled = frame.copy()
    labelled["week_type"] = np.where(labelled["is_holiday"] == 1, "holiday", "non_holiday")
    return labelled


def grouped_metrics(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Forecast metrics for every group in ``group_columns`` (frame needs weekly_sales and prediction)."""
    rows = []
    for keys, part in frame.groupby(group_columns, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, keys))
        row.update(forecast_metrics(part[config.TARGET_COLUMN], part["prediction"]))
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (overall metrics per model/split, holiday vs non-holiday breakdown)."""
    overall = grouped_metrics(predictions, ["model", "split"])
    breakdown = grouped_metrics(add_week_type(predictions), ["model", "split", "week_type"])
    return overall, breakdown