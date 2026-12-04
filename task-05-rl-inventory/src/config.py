"""Central configuration for Task 5: Reinforcement Learning for Inventory Replenishment.

Paths, dataset settings and the train / validation / test seed protocol live here.
The environment parameters themselves (prices, costs, lead time, capacity, ...) are the
defaults of ``InventoryConfig`` in ``env.py`` and are recorded in
``reports/metrics/env_config.json``.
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

# --------------------------------------------------------------------------- #
# Dataset: UCI "Sales Transactions Dataset Weekly" (811 products, 52 weeks)
# --------------------------------------------------------------------------- #
DATASET_URL = "https://archive.ics.uci.edu/static/public/396/sales%2Btransactions%2Bdataset%2Bweekly.zip"
DATASET_ZIP_PATH = DATA_RAW_DIR / "sales_transactions_dataset_weekly.zip"
DATASET_CSV_PATH = DATA_RAW_DIR / "Sales_Transactions_Dataset_Weekly.csv"
DOWNLOAD_TIMEOUT_SECONDS = 60
USER_AGENT = "applied-ml-systems/task-05 (educational use)"

PRODUCT_COLUMN = "Product_Code"
# Raw weekly quantities W0..W51 only; the separate normalized columns are NOT used.
WEEK_COLUMNS = [f"W{week}" for week in range(52)]

# --------------------------------------------------------------------------- #
# Product subset and demand derivation (documented in the README)
# --------------------------------------------------------------------------- #
N_PRODUCTS = 5
MIN_NONZERO_WEEKS = 45          # keep products that sold in at least this many of the 52 weeks
MIN_MEAN_WEEKLY_DEMAND = 3.0    # keep products with at least this mean weekly quantity
SMOOTHING_WINDOW = 3            # circular moving average used to obtain the weekly mean demand
MIN_DEMAND_RATE = 0.1           # floor for the Poisson rate of any week

# --------------------------------------------------------------------------- #
# Seed protocol: demand paths depend only on the episode seed, so every policy
# sees exactly the same demand on the same seed. The three sets are disjoint.
# --------------------------------------------------------------------------- #
TRAIN_SEEDS = tuple(range(0, 100))            # tune baseline parameters / train RL agents
VALIDATION_SEEDS = tuple(range(1_000, 1_050))  # model selection (used in later steps)
TEST_SEEDS = tuple(range(10_000, 10_200))      # final held-out evaluation only

if __name__ == "__main__":
    print(f"TASK_DIR: {TASK_DIR}")
    print(f"Dataset CSV expected at: {DATASET_CSV_PATH}")
    print(f"Seeds: train={len(TRAIN_SEEDS)}, validation={len(VALIDATION_SEEDS)}, test={len(TEST_SEEDS)}")
    print(f"Seed sets disjoint: {not (set(TRAIN_SEEDS) & set(VALIDATION_SEEDS) | set(TRAIN_SEEDS) & set(TEST_SEEDS) | set(VALIDATION_SEEDS) & set(TEST_SEEDS))}")