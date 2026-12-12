"""Chronological train / validation / test split, leakage checks and feature engineering.

Protocol
  1. Load the cleaned data produced by ``data_loader.py``.
  2. Optionally trim to the labelled-ransomware window (``config.TRIM_TO_LABELED_WINDOW``):
     outside the period covered by the three labelling studies "white" is not a reliable
     negative.
  3. Cut the timeline at two calendar dates (strategy in ``config.SPLIT_STRATEGY``). Rows are
     ordered by the date built from (year, day) and are never shuffled across time. Every split
     must contain at least ``config.MIN_POSITIVES_PER_SPLIT`` ransomware rows.
  4. Verify there is no temporal overlap and no shared rows between splits.
  5. Audit Bitcoin addresses shared across splits and flag ``seen_in_train`` on val/test rows,
     and flag whether a val/test ransomware family was already present in train.
  6. Engineer row-wise features (log1p transforms, ratios, flags). They use no statistics from
     any split, so they cannot leak future information; all fitted preprocessing (scalers)
     happens later on train only.

Outputs
  data/processed/{train,val,test}.pkl          (git-ignored)
  reports/metrics/split_summary.json
  reports/metrics/split_class_balance.csv

Run from the repo root:
    python task-03-ransomware-detection\\src\\prepare.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config
from utils import configure_logging, memory_mb, require_file, save_csv, save_json, timed

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
# Feature engineering (row-wise only)
# --------------------------------------------------------------------------- #
def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add log1p, ratio and flag features as float32. No fitted statistics are used."""
    count = np.maximum(frame["count"].to_numpy(np.float64), 1.0)
    neighbors = np.maximum(frame["neighbors"].to_numpy(np.float64), 1.0)
    for col in config.RAW_NUMERIC_FEATURES:
        frame[f"log_{col}"] = np.log1p(frame[col].to_numpy(np.float64)).astype(np.float32)
    frame["weight_per_count"] = (frame["weight"].to_numpy(np.float64) / count).astype(np.float32)
    frame["looped_ratio"] = (frame["looped"].to_numpy(np.float64) / count).astype(np.float32)
    frame["log_income_per_neighbor"] = np.log1p(
        frame["income"].to_numpy(np.float64) / neighbors).astype(np.float32)
    frame["log_neighbors_per_count"] = np.log1p(
        frame["neighbors"].to_numpy(np.float64) / count).astype(np.float32)
    frame["is_looped"] = (frame["looped"] > 0).astype(np.float32)
    frame["is_single_count"] = (frame["count"] == 1).astype(np.float32)
    frame["is_zero_length"] = (frame["length"] == 0).astype(np.float32)

    values = frame[config.MODEL_FEATURES].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Engineered features contain NaN or infinite values")
    return frame


# --------------------------------------------------------------------------- #
# Chronological split
# --------------------------------------------------------------------------- #
def trim_to_labeled_window(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep rows between the first and last date that has a labelled ransomware address."""
    positive_dates = frame.loc[frame[config.TARGET] == 1, "date"]
    start, end = positive_dates.min(), positive_dates.max()
    keep = frame["date"].between(start, end)
    info = {
        "enabled": True,
        "window": [start, end],
        "rows_dropped": int((~keep).sum()),
        "ransomware_rows_dropped": int(frame.loc[~keep, config.TARGET].sum()),
        "rows_kept": int(keep.sum()),
    }
    return frame.loc[keep].reset_index(drop=True), info


def compute_cutoffs(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive (train_end, val_end) calendar dates."""
    if config.SPLIT_STRATEGY == "manual":
        return pd.Timestamp(config.MANUAL_TRAIN_END), pd.Timestamp(config.MANUAL_VAL_END)
    if config.SPLIT_STRATEGY != "positive_quantile":
        raise ValueError(f"Unknown SPLIT_STRATEGY: {config.SPLIT_STRATEGY}")

    daily_pos = frame.groupby("date")[config.TARGET].sum().sort_index()
    cumulative = daily_pos.cumsum() / daily_pos.sum()
    train_end = cumulative.index[np.searchsorted(cumulative.to_numpy(), config.TRAIN_POS_FRACTION)]
    val_end = cumulative.index[np.searchsorted(
        cumulative.to_numpy(), config.TRAIN_POS_FRACTION + config.VAL_POS_FRACTION)]
    if val_end <= train_end:
        raise ValueError("Validation window collapsed; adjust the positive fractions")
    return train_end, val_end


def assign_splits(frame: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp) -> pd.Series:
    """Map each row to train / val / test from its calendar date."""
    split = np.where(frame["date"] <= train_end, "train",
                     np.where(frame["date"] <= val_end, "val", "test"))
    return pd.Series(pd.Categorical(split, categories=SPLITS), index=frame.index)


def split_stats(part: pd.DataFrame) -> dict:
    """Class balance and coverage statistics of one split."""
    n_pos = int(part[config.TARGET].sum())
    positives = part[part[config.TARGET] == 1]
    return {
        "n_rows": len(part),
        "n_ransomware": n_pos,
        "n_white": len(part) - n_pos,
        "positive_rate": n_pos / max(len(part), 1),
        "imbalance_ratio_white_per_ransomware": (len(part) - n_pos) / max(n_pos, 1),
        "date_range": [part["date"].min(), part["date"].max()],
        "n_days": int(part["date"].nunique()),
        "years": sorted(int(y) for y in part["year"].unique()),
        "n_unique_addresses": int(part["address_id"].nunique()),
        "n_ransomware_labels": int(positives["label"].nunique()),
        "n_ransomware_families": int(positives["family"].nunique()),
    }


# --------------------------------------------------------------------------- #
# Leakage and overlap audits
# --------------------------------------------------------------------------- #
def leakage_checks(parts: dict[str, pd.DataFrame], n_total: int) -> dict:
    """Assert strict temporal ordering, disjoint rows and full coverage."""
    checks = {
        "train_max_date_before_val_min_date": bool(parts["train"]["date"].max() < parts["val"]["date"].min()),
        "val_max_date_before_test_min_date": bool(parts["val"]["date"].max() < parts["test"]["date"].min()),
        "row_indices_disjoint": bool(
            not (set(parts["train"].index) & set(parts["val"].index))
            and not (set(parts["train"].index) & set(parts["test"].index))
            and not (set(parts["val"].index) & set(parts["test"].index))),
        "rows_cover_dataset": bool(sum(len(p) for p in parts.values()) == n_total),
        "no_identifier_or_time_in_features": bool(
            not set(config.MODEL_FEATURES) & set(config.NON_FEATURE_COLUMNS)),
    }
    for name, part in parts.items():
        checks[f"{name}_has_min_positives"] = bool(part[config.TARGET].sum() >= config.MIN_POSITIVES_PER_SPLIT)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Leakage / split checks failed: {failed}")
    return checks


def address_overlap(parts: dict[str, pd.DataFrame]) -> dict:
    """Count Bitcoin addresses (and rows) shared across splits."""
    ids = {name: set(part["address_id"].unique()) for name, part in parts.items()}
    pos_ids = {name: set(part.loc[part[config.TARGET] == 1, "address_id"].unique())
               for name, part in parts.items()}
    report = {
        "unique_addresses": {name: len(s) for name, s in ids.items()},
        "shared_addresses": {
            "train_val": len(ids["train"] & ids["val"]),
            "train_test": len(ids["train"] & ids["test"]),
            "val_test": len(ids["val"] & ids["test"]),
            "all_three": len(ids["train"] & ids["val"] & ids["test"]),
        },
        "shared_ransomware_addresses": {
            "train_val": len(pos_ids["train"] & pos_ids["val"]),
            "train_test": len(pos_ids["train"] & pos_ids["test"]),
            "val_test": len(pos_ids["val"] & pos_ids["test"]),
        },
    }
    for name in ("val", "test"):
        part = parts[name]
        seen = part["seen_in_train"].astype(bool)
        pos = part[config.TARGET] == 1
        report[f"{name}_rows_with_address_seen_in_train"] = int(seen.sum())
        report[f"{name}_rows_with_unseen_address"] = int((~seen).sum())
        report[f"{name}_ransomware_rows_seen_in_train"] = int((seen & pos).sum())
        report[f"{name}_ransomware_rows_unseen_address"] = int((~seen & pos).sum())
        report[f"{name}_share_rows_seen_in_train"] = float(seen.mean())
    return report


def family_overlap(parts: dict[str, pd.DataFrame]) -> dict:
    """Which ransomware labels in val/test were (not) present in train."""
    train_labels = set(parts["train"].loc[parts["train"][config.TARGET] == 1, "label"].astype(str))
    report = {"train_labels": sorted(train_labels)}
    for name in ("val", "test"):
        positives = parts[name][parts[name][config.TARGET] == 1]
        counts = positives["label"].astype(str).value_counts()
        unseen = counts[~counts.index.isin(train_labels)]
        report[name] = {
            "labels": sorted(counts.index),
            "unseen_labels": {label: int(n) for label, n in unseen.items()},
            "ransomware_rows_unseen_label": int(unseen.sum()),
            "ransomware_rows_seen_label": int(counts.sum() - unseen.sum()),
        }
    return report


def main() -> dict[str, pd.DataFrame]:
    configure_logging()
    require_file(config.CLEAN_PATH, "Run first: python task-03-ransomware-detection\\src\\data_loader.py")
    with timed("Loading clean data"):
        frame = pd.read_pickle(config.CLEAN_PATH)
    n_loaded = len(frame)

    trim_info = {"enabled": False}
    if config.TRIM_TO_LABELED_WINDOW:
        frame, trim_info = trim_to_labeled_window(frame)
        logger.info("Trimmed to labelled window: dropped %d rows", trim_info["rows_dropped"])

    frame = frame.sort_values(["date", "address_id"], kind="stable", ignore_index=True)
    train_end, val_end = compute_cutoffs(frame)
    frame["split"] = assign_splits(frame, train_end, val_end)

    with timed("Feature engineering"):
        frame = add_features(frame)

    train_addresses = frame.loc[frame["split"] == "train", "address_id"].unique()
    train_labels = frame.loc[(frame["split"] == "train") & (frame[config.TARGET] == 1), "label"].unique()
    frame["seen_in_train"] = frame["address_id"].isin(train_addresses).astype("int8")
    frame.loc[frame["split"] == "train", "seen_in_train"] = 1
    frame["family_seen_in_train"] = (
        (frame[config.TARGET] == 1) & frame["label"].isin(train_labels)).astype("int8")

    parts = {name: frame[frame["split"] == name].drop(columns="split") for name in SPLITS}
    checks = leakage_checks(parts, len(frame))
    overlap = address_overlap(parts)
    families = family_overlap(parts)
    stats = {name: split_stats(part) for name, part in parts.items()}

    paths = {"train": config.TRAIN_PATH, "val": config.VAL_PATH, "test": config.TEST_PATH}
    with timed("Saving split pickles"):
        for name, part in parts.items():
            part.reset_index(drop=True).to_pickle(paths[name])

    balance = pd.DataFrame([
        {"split": name, "n_rows": s["n_rows"], "n_ransomware": s["n_ransomware"],
         "n_white": s["n_white"], "positive_rate": s["positive_rate"],
         "imbalance_ratio": s["imbalance_ratio_white_per_ransomware"],
         "start_date": s["date_range"][0].strftime("%Y-%m-%d"),
         "end_date": s["date_range"][1].strftime("%Y-%m-%d"),
         "n_days": s["n_days"], "n_ransomware_labels": s["n_ransomware_labels"]}
        for name, s in stats.items()
    ])
    summary = {
        "split_strategy": config.SPLIT_STRATEGY,
        "target_positive_fractions": {
            "train": config.TRAIN_POS_FRACTION, "val": config.VAL_POS_FRACTION,
            "test": round(1 - config.TRAIN_POS_FRACTION - config.VAL_POS_FRACTION, 4)},
        "cutoffs_inclusive": {"train_end": train_end, "val_end": val_end},
        "cutoff_note": ("Cutoff dates are chosen from the cumulative count of labelled ransomware "
                        "over time so every split contains positives. Rows are assigned by date "
                        "only and never shuffled; no model statistic is fitted at this stage."),
        "rows_loaded": n_loaded,
        "labeled_window_trim": trim_info,
        "splits": stats,
        "leakage_checks": checks,
        "address_overlap": overlap,
        "family_overlap": families,
        "features": {
            "model_features": config.MODEL_FEATURES,
            "n_model_features": len(config.MODEL_FEATURES),
            "excluded_columns": config.NON_FEATURE_COLUMNS,
            "note": ("Features are row-wise log1p / ratio / flag transforms of the six graph "
                     "features. year, day and date are excluded so the model cannot learn the "
                     "time-varying base rate as a shortcut."),
        },
        "memory_mb": {name: round(memory_mb(part), 1) for name, part in parts.items()},
    }
    save_json(summary, config.METRICS_DIR / "split_summary.json")
    save_csv(balance, config.METRICS_DIR / "split_class_balance.csv")

    print("\n=== Chronological split ===")
    print(f"Strategy: {config.SPLIT_STRATEGY} | train_end={train_end:%Y-%m-%d} | val_end={val_end:%Y-%m-%d}")
    if trim_info["enabled"]:
        print(f"Labelled window trim: dropped {trim_info['rows_dropped']:,} rows "
              f"({trim_info['ransomware_rows_dropped']} ransomware)")
    print(balance.to_string(index=False, formatters={"positive_rate": "{:.4%}".format,
                                                      "imbalance_ratio": "{:.1f}".format}))
    print("\nLeakage checks:", "ALL PASSED" if all(checks.values()) else checks)
    print(f"Shared addresses train/val={overlap['shared_addresses']['train_val']:,} "
          f"train/test={overlap['shared_addresses']['train_test']:,} "
          f"val/test={overlap['shared_addresses']['val_test']:,}")
    print(f"Test rows with unseen address: {overlap['test_rows_with_unseen_address']:,} "
          f"({1 - overlap['test_share_rows_seen_in_train']:.2%}); unseen-address ransomware rows: "
          f"{overlap['test_ransomware_rows_unseen_address']:,}")
    print(f"Test ransomware rows from labels unseen in train: "
          f"{families['test']['ransomware_rows_unseen_label']:,} "
          f"-> {list(families['test']['unseen_labels'])}")
    return parts


if __name__ == "__main__":
    main()
