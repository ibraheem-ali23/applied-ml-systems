"""Central configuration for Task 2: Sales Forecasting (Walmart weekly sales).

Every other module imports its paths, column names and constants from here so
that rubric-related decisions (split, causality, holidays) live in one place.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (resolved from this file, so scripts work from any working directory)
# --------------------------------------------------------------------------- #
TASK_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = TASK_DIR / "data" / "raw"
DATA_PROCESSED_DIR = TASK_DIR / "data" / "processed"
FIGURES_DIR = TASK_DIR / "reports" / "figures"
METRICS_DIR = TASK_DIR / "reports" / "metrics"
MODELS_DIR = TASK_DIR / "models"

# Raw files of the Kaggle "Walmart Sales Forecast" dataset (place them in data/raw/).
# test.csv is not used: it has no Weekly_Sales, so it cannot be evaluated.
RAW_FILES = {
    "sales": "train.csv",
    "features": "features.csv",
    "stores": "stores.csv",
}

CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "walmart_store_weekly_clean.csv"
SPLIT_NAMES = ("train", "validation", "test")
FEATURE_PATHS = {name: DATA_PROCESSED_DIR / f"features_{name}.csv" for name in SPLIT_NAMES}

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
STORE_COLUMN = "store"
DATE_COLUMN = "date"
TARGET_COLUMN = "weekly_sales"
MARKDOWN_COLUMNS = [f"markdown{i}" for i in range(1, 6)]
EXOGENOUS_COLUMNS = ["temperature", "fuel_price", "cpi", "unemployment"]

# Forecasting level: total weekly sales per store (all departments summed).
# Walmart weeks end on a Friday and are exactly 7 days apart.
WEEK_ENDING_WEEKDAY = 4
FORECAST_STEP_DAYS = 7

# Walmart's own definition of the four holiday weeks (week-ending Fridays).
HOLIDAY_DATES = {
    "super_bowl": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "labor_day": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "christmas": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}

# --------------------------------------------------------------------------- #
# Chronological split (by calendar weeks, never by shuffled rows)
# --------------------------------------------------------------------------- #
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15  # the remaining weeks form the test set

# --------------------------------------------------------------------------- #
# Feature engineering: every feature below only uses information available
# BEFORE the week being forecast (one-step-ahead forecasting).
# --------------------------------------------------------------------------- #
TARGET_LAGS = [1, 2, 3, 4, 8, 52]
ROLLING_WINDOWS = [4, 8, 13]
EXOGENOUS_LAG = 1

RANDOM_STATE = 42


if __name__ == "__main__":
    print(f"TASK_DIR: {TASK_DIR}")
    print(f"Raw files expected in {DATA_RAW_DIR}: {list(RAW_FILES.values())}")
    print(f"Holiday types: {len(HOLIDAY_DATES)} | split fractions: train={TRAIN_FRACTION}, validation={VALIDATION_FRACTION}")