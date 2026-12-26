"""Central configuration for Task 03: Time-Aware Ransomware Address Classification.

Paths, dataset schema, the chronological split protocol, feature lists and evaluation
settings live here so every script reads the same values.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (resolved from this file, so scripts work from any working directory)
# --------------------------------------------------------------------------- #
TASK_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = TASK_DIR / "data" / "raw"
DATA_PROCESSED_DIR = TASK_DIR / "data" / "processed"
MODELS_DIR = TASK_DIR / "models"
REPORTS_DIR = TASK_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# --------------------------------------------------------------------------- #
# Dataset: UCI BitcoinHeist Ransomware Address Dataset (id 526, ~2.9M rows)
# --------------------------------------------------------------------------- #
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset"
DATASET_URL = "https://archive.ics.uci.edu/static/public/526/bitcoinheistransomwareaddressdataset.zip"
DATASET_ZIP_PATH = DATA_RAW_DIR / "bitcoinheistransomwareaddressdataset.zip"
RAW_CSV_PATH = DATA_RAW_DIR / "BitcoinHeistData.csv"
DOWNLOAD_TIMEOUT_SECONDS = 120
USER_AGENT = "applied-ml-systems/task-03 (educational use)"

# Memory-efficient dtypes for the raw CSV (income can exceed int32, so it stays int64).
RAW_DTYPES = {
    "address": "object",
    "year": "int16",
    "day": "int16",
    "length": "int32",
    "weight": "float64",   # parsed in float64, stored as float32 after validation
    "count": "int32",
    "looped": "int32",
    "neighbors": "int32",
    "income": "int64",
    "label": "category",
}
RAW_COLUMNS = list(RAW_DTYPES)
RAW_NUMERIC_FEATURES = ["length", "weight", "count", "looped", "neighbors", "income"]

TARGET = "is_ransomware"          # 1 if label != "white"
WHITE_LABEL = "white"
FAMILY_SOURCES = ("montreal", "princeton", "padua")  # label prefixes = labelling study

# Columns that must NEVER be used as model features (identifiers, time, target, family).
NON_FEATURE_COLUMNS = [
    "address_id", "year", "day", "date", "label", "family_source", "family",
    TARGET, "family_seen_in_train",
]

# --------------------------------------------------------------------------- #
# Processed artifacts (git-ignored)
# --------------------------------------------------------------------------- #
CLEAN_PATH = DATA_PROCESSED_DIR / "bitcoinheist_clean.pkl"
TRAIN_PATH = DATA_PROCESSED_DIR / "train.pkl"
VAL_PATH = DATA_PROCESSED_DIR / "val.pkl"
TEST_PATH = DATA_PROCESSED_DIR / "test.pkl"
EXCLUDED_PATH = DATA_PROCESSED_DIR / "excluded_recurring.pkl"  # rows removed to keep addresses disjoint

# --------------------------------------------------------------------------- #
# Chronological split protocol
# --------------------------------------------------------------------------- #
# Rows are ordered by calendar date built from (year, day). Rows are NEVER shuffled
# across time. Two strategies:
#   "positive_quantile": cut the timeline at the first dates where the cumulative
#       ransomware count reaches TRAIN_POS_FRACTION and TRAIN_POS_FRACTION +
#       VAL_POS_FRACTION of all positives. Guarantees every split contains ransomware.
#   "manual": use MANUAL_TRAIN_END / MANUAL_VAL_END (inclusive ISO dates).
# The cut dates define three windows. Each Bitcoin address then belongs to exactly one
# partition, the window of its first observation, and its rows in later windows are removed.
# The partitions are therefore both chronological and pairwise address-disjoint.
SPLIT_STRATEGY = "positive_quantile"
TRAIN_POS_FRACTION = 0.70
VAL_POS_FRACTION = 0.15
MANUAL_TRAIN_END = "2015-12-31"
MANUAL_VAL_END = "2016-06-30"
MIN_POSITIVES_PER_SPLIT = 500

# Ransomware labels exist only for the period the three source studies covered.
# Outside [first labelled ransomware date, last labelled ransomware date] "white"
# does not mean "verified benign", so those rows are dropped before splitting.
TRIM_TO_LABELED_WINDOW = True

# --------------------------------------------------------------------------- #
# Features (row-wise transforms only, so nothing is learned from future data)
# --------------------------------------------------------------------------- #
LOG_FEATURES = [f"log_{col}" for col in RAW_NUMERIC_FEATURES]
RATIO_FEATURES = [
    "weight_per_count",
    "looped_ratio",
    "log_income_per_neighbor",
    "log_neighbors_per_count",
]
FLAG_FEATURES = ["is_looped", "is_single_count", "is_zero_length"]
MODEL_FEATURES = LOG_FEATURES + RATIO_FEATURES + FLAG_FEATURES

# Per-model validation / test scores (row order matches the split pickles; git-ignored)
SCORES_PATHS = {
    "val": DATA_PROCESSED_DIR / "scores_val.parquet",
    "test": DATA_PROCESSED_DIR / "scores_test.parquet",
}

# --------------------------------------------------------------------------- #
# Evaluation settings
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
FPR_TARGETS = (0.01, 0.05)
TOP_K_ALERTS = (100, 500, 1000, 5000)        # analyst budget over the whole test period
DAILY_ALERT_BUDGETS = (10, 25, 50)            # analyst budget per calendar day
PRIMARY_METRIC = "pr_auc"                     # model selection metric (validation only)

# Day-block bootstrap of test metrics (days are resampled, preserving within-day correlation)
BOOTSTRAP_REPS = 200

# --------------------------------------------------------------------------- #
# Model search spaces (every candidate is scored on validation only)
# --------------------------------------------------------------------------- #
LOGREG_C_GRID = (0.01, 0.1, 1.0, 10.0)
LOGREG_MAX_ITER = 2000

HGB_PARAM_GRID = [
    {"learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 200, "max_iter": 300},
    {"learning_rate": 0.1, "max_leaf_nodes": 63, "min_samples_leaf": 500, "max_iter": 300},
    {"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 200, "max_iter": 500},
    {"learning_rate": 0.05, "max_leaf_nodes": 127, "min_samples_leaf": 1000, "max_iter": 500},
]
# Weight on the positive class relative to "balanced" (1.0 = fully balanced, smaller = milder)
HGB_POS_WEIGHT_SCALES = (1.0, 0.1)

LGBM_PARAM_GRID = [
    {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 200, "feature_fraction": 0.9},
    {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 500, "feature_fraction": 0.8},
    {"learning_rate": 0.03, "num_leaves": 127, "min_child_samples": 1000, "feature_fraction": 0.8},
]
LGBM_POS_WEIGHT_SCALES = (1.0, 0.1)
LGBM_MAX_ROUNDS = 2000
LGBM_EARLY_STOPPING = 100          # monitored on the validation split
N_JOBS = -1

# Permutation importance of the selected model, on a validation subsample
PERMUTATION_SAMPLE = 200_000
PERMUTATION_REPEATS = 3

if __name__ == "__main__":
    print(f"TASK_DIR: {TASK_DIR}")
    print(f"Raw CSV expected at: {RAW_CSV_PATH}")
    print(f"Raw CSV present: {RAW_CSV_PATH.exists()}")
    print(f"Split strategy: {SPLIT_STRATEGY} "
          f"(train={TRAIN_POS_FRACTION:.0%}, val={VAL_POS_FRACTION:.0%}, "
          f"test={1 - TRAIN_POS_FRACTION - VAL_POS_FRACTION:.0%} of positives)")
    print(f"Model features ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")
    print(f"Feature/identifier overlap: {sorted(set(MODEL_FEATURES) & set(NON_FEATURE_COLUMNS))}")
