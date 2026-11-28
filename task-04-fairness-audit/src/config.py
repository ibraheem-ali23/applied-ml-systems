"""Central configuration for Task 4: Explainability & Fairness Audit (UCI Adult).

Every other module imports its paths, column names and constants from here so
that rubric-related decisions live in exactly one place.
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

PROCESSED_TRAIN_PATH = DATA_PROCESSED_DIR / "adult_train_clean.csv"
PROCESSED_TEST_PATH = DATA_PROCESSED_DIR / "adult_test_clean.csv"

# --------------------------------------------------------------------------- #
# Data source (UCI Adult / Census Income)
# --------------------------------------------------------------------------- #
UCI_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"
RAW_FILENAMES = {
    "train": "adult.data",
    "test": "adult.test",
    "names": "adult.names",
}
DOWNLOAD_TIMEOUT_SECONDS = 60
USER_AGENT = "applied-ml-systems/task-04 (educational use)"

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
RAW_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]
NUMERIC_COLUMNS_RAW = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
RAW_CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

MISSING_TOKEN = "?"
MISSING_CATEGORY_LABEL = "Missing"

INCOME_COLUMN = "income"
TARGET_COLUMN = "target"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

# --------------------------------------------------------------------------- #
# Modelling features
# --------------------------------------------------------------------------- #
# `fnlwgt` is a census sampling weight, not a property of the person, and
# `education` is a 1:1 duplicate of `education_num`; both are excluded.
DROPPED_COLUMNS = ["fnlwgt", "education"]

NUMERIC_FEATURES = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
CATEGORICAL_FEATURES = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

# Attributes used for the group-wise fairness audit (and optionally removed
# from the features to demonstrate "fairness through unawareness" does not work).
PROTECTED_ATTRIBUTES = ["sex", "race"]

# --------------------------------------------------------------------------- #
# Experiment settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
# Fraction of the OFFICIAL training file held out for threshold selection.
# The official test file is never touched during training or tuning.
VALIDATION_SIZE = 0.2