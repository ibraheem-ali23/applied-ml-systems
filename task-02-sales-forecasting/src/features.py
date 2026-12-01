"""Strictly causal feature engineering for one-step-ahead weekly forecasting.

Rule: a feature for week ``t`` may only use information that exists before ``t``.
  * Target lags and rolling statistics are computed on ``shift(1)`` of the target.
  * Time-varying exogenous variables (temperature, fuel price, CPI, unemployment,
    total markdown) enter only as their previous-week value.
  * Calendar and holiday flags are deterministic from the date, so they are
    known in advance; the store type/size are static.

``verify_causality`` proves this with a perturbation test and an independent
manual recomputation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

CALENDAR_FEATURES = ["week_of_year", "month", "quarter", "day_of_month", "woy_sin", "woy_cos"]
HOLIDAY_FEATURES = ["is_holiday"] + [f"holiday_{name}" for name in config.HOLIDAY_DATES]
STATIC_FEATURES = ["store_type", "store_size"]
FLAG_FEATURES = ["markdown_data_available"]
LAG_FEATURES = [f"lag_{lag}" for lag in config.TARGET_LAGS]
ROLLING_FEATURES = [f"roll_{stat}_{window}" for window in config.ROLLING_WINDOWS for stat in ("mean", "std")]
EXOGENOUS_LAG_FEATURES = [f"{column}_lag{config.EXOGENOUS_LAG}" for column in config.EXOGENOUS_COLUMNS + ["markdown_total"]]

FEATURE_GROUPS = {
    "calendar (known in advance)": CALENDAR_FEATURES,
    "holiday (known in advance)": HOLIDAY_FEATURES,
    "static store attributes": STATIC_FEATURES,
    "data-availability flag (known in advance)": FLAG_FEATURES,
    "target lags (past sales)": LAG_FEATURES,
    "rolling statistics of past sales": ROLLING_FEATURES,
    "exogenous variables lagged one week": EXOGENOUS_LAG_FEATURES,
}
ALL_FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]
KEY_COLUMNS = [config.STORE_COLUMN, config.DATE_COLUMN, config.TARGET_COLUMN]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``store, date, weekly_sales`` plus all causal features, sorted by store and date."""
    data = frame.sort_values([config.STORE_COLUMN, config.DATE_COLUMN]).reset_index(drop=True).copy()
    by_store = data.groupby(config.STORE_COLUMN)

    # Calendar (deterministic from the date)
    dates = data[config.DATE_COLUMN]
    week = dates.dt.isocalendar().week.astype(int)
    data["week_of_year"] = week
    data["month"] = dates.dt.month
    data["quarter"] = dates.dt.quarter
    data["day_of_month"] = dates.dt.day
    data["woy_sin"] = np.sin(2 * np.pi * week / 52.18)
    data["woy_cos"] = np.cos(2 * np.pi * week / 52.18)

    # Holidays (Walmart's holiday calendar is published in advance)
    data["is_holiday"] = data["is_holiday"].astype(int)
    for name, days in config.HOLIDAY_DATES.items():
        data[f"holiday_{name}"] = dates.isin(pd.to_datetime(days)).astype(int)

    # Static store attributes
    data["store_type"] = data["type"]
    data["store_size"] = data["size"]

    # Target lags: shift(k) only looks k weeks back
    for lag in config.TARGET_LAGS:
        data[f"lag_{lag}"] = by_store[config.TARGET_COLUMN].shift(lag)

    # Rolling statistics: computed on the series shifted by one week, so week t is never included
    for window in config.ROLLING_WINDOWS:
        data[f"roll_mean_{window}"] = by_store[config.TARGET_COLUMN].transform(
            lambda series, w=window: series.shift(1).rolling(w, min_periods=w).mean()
        )
        data[f"roll_std_{window}"] = by_store[config.TARGET_COLUMN].transform(
            lambda series, w=window: series.shift(1).rolling(w, min_periods=w).std()
        )

    # Exogenous variables: previous-week values only
    data["markdown_total"] = data[config.MARKDOWN_COLUMNS].sum(axis=1)
    for column in config.EXOGENOUS_COLUMNS + ["markdown_total"]:
        data[f"{column}_lag{config.EXOGENOUS_LAG}"] = data.groupby(config.STORE_COLUMN)[column].shift(config.EXOGENOUS_LAG)

    return data[KEY_COLUMNS + ALL_FEATURES]


def verify_causality(frame: pd.DataFrame, features: pd.DataFrame, n_samples: int = 300) -> dict:
    """Prove that features never use the current or future week.

    1. Perturbation test: change the target and every exogenous value of one
       store-week, rebuild the features, and check that every row up to and
       including that week is unchanged while later rows do change.
    2. Manual recomputation: re-derive lags and rolling statistics for random
       rows with plain Python/NumPy indexing and compare.
    """
    ordered = frame.sort_values([config.STORE_COLUMN, config.DATE_COLUMN]).reset_index(drop=True)
    weeks = sorted(ordered[config.DATE_COLUMN].unique())
    pivot = pd.Timestamp(weeks[len(weeks) // 2])
    store = ordered[config.STORE_COLUMN].iloc[0]

    perturbed = ordered.copy()
    mask = (perturbed[config.STORE_COLUMN] == store) & (perturbed[config.DATE_COLUMN] == pivot)
    perturbed.loc[mask, config.TARGET_COLUMN] *= 10
    for column in config.EXOGENOUS_COLUMNS + config.MARKDOWN_COLUMNS:
        perturbed.loc[mask, column] += 1000.0
    perturbed_features = build_features(perturbed)

    before = features[features[config.DATE_COLUMN] <= pivot][ALL_FEATURES]
    before_perturbed = perturbed_features[perturbed_features[config.DATE_COLUMN] <= pivot][ALL_FEATURES]
    after = features[features[config.DATE_COLUMN] > pivot][ALL_FEATURES]
    after_perturbed = perturbed_features[perturbed_features[config.DATE_COLUMN] > pivot][ALL_FEATURES]

    rng = np.random.default_rng(config.RANDOM_STATE)
    series_by_store = {
        key: group[config.TARGET_COLUMN].to_numpy() for key, group in features.groupby(config.STORE_COLUMN)
    }
    position_in_store = features.groupby(config.STORE_COLUMN).cumcount().to_numpy()
    sample_rows = rng.choice(len(features), size=min(n_samples, len(features)), replace=False)

    mismatches = 0
    for row in sample_rows:
        record = features.iloc[row]
        values = series_by_store[record[config.STORE_COLUMN]]
        position = int(position_in_store[row])
        for lag in config.TARGET_LAGS:
            expected = values[position - lag] if position - lag >= 0 else np.nan
            mismatches += int(not np.isclose(record[f"lag_{lag}"], expected, equal_nan=True))
        for window in config.ROLLING_WINDOWS:
            past = values[position - window:position] if position - window >= 0 else None
            expected_mean = np.nan if past is None else past.mean()
            expected_std = np.nan if past is None else past.std(ddof=1)
            mismatches += int(not np.isclose(record[f"roll_mean_{window}"], expected_mean, equal_nan=True))
            mismatches += int(not np.isclose(record[f"roll_std_{window}"], expected_std, equal_nan=True))

    return {
        "perturbation_pivot_week": pivot.strftime("%Y-%m-%d"),
        "rows_up_to_pivot_unchanged_by_perturbation": bool(before.equals(before_perturbed)),
        "rows_after_pivot_react_to_perturbation": bool(not after.equals(after_perturbed)),
        "manual_recompute_rows_checked": int(len(sample_rows)),
        "manual_recompute_mismatches": int(mismatches),
    }