"""Chronological, address-disjoint train / validation / test split, leakage checks and features.

Protocol
  1. Load the cleaned data produced by ``data_loader.py``.
  2. Optionally trim to the labelled-ransomware window (``config.TRIM_TO_LABELED_WINDOW``):
     outside the period covered by the three labelling studies "white" is not a reliable
     negative.
  3. Cut the timeline at two calendar dates (strategy in ``config.SPLIT_STRATEGY``) into a train,
     a validation and a test window. Rows are ordered by the date built from (year, day) and are
     never shuffled across time.
  4. Assign every Bitcoin address, as one group, to the window in which it is first observed.
     Rows of that address in a later window are excluded: moving them back would break the
     chronological order, keeping them would evaluate a model on an address it has already met.
     The rule looks only at the past, so it is the check a deployed system could run itself.
  5. Assert strict temporal order, pairwise address-set disjointness, full row accounting and at
     least ``config.MIN_POSITIVES_PER_SPLIT`` ransomware rows per partition. A failed check
     stops the pipeline before anything is saved.
  6. Record how many addresses the date cut alone would have shared, and flag whether a val/test
     ransomware family was already present in train.
  7. Engineer row-wise features (log1p transforms, ratios, flags). They use no statistics from
     any split, so they cannot leak future information; all fitted preprocessing (scalers)
     happens later on train only.

Outputs
  data/processed/{train,val,test}.pkl          (git-ignored)
  data/processed/excluded_recurring.pkl        (git-ignored; never used for fitting or selection)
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
from utils import (address_disjointness, configure_logging, memory_mb, require_file, save_csv,
                   save_json, timed)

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


def assign_windows(dates: pd.Series, train_end: pd.Timestamp, val_end: pd.Timestamp) -> pd.Series:
    """Map calendar dates to the train / val / test window."""
    window = np.where(dates <= train_end, "train", np.where(dates <= val_end, "val", "test"))
    return pd.Series(pd.Categorical(window, categories=SPLITS, ordered=True), index=dates.index)


def assign_address_partitions(frame: pd.DataFrame, train_end: pd.Timestamp,
                              val_end: pd.Timestamp) -> pd.Series:
    """Map every row to the partition that owns its address: the window of the first observation."""
    first_seen = frame.groupby("address_id")["date"].transform("min")
    return assign_windows(first_seen, train_end, val_end)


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
def leakage_checks(parts: dict[str, pd.DataFrame], excluded: pd.DataFrame, n_total: int) -> dict:
    """Assert temporal ordering, pairwise address disjointness, disjoint rows and full coverage."""
    checks = {
        **address_disjointness(parts),
        "train_max_date_before_val_min_date": bool(parts["train"]["date"].max() < parts["val"]["date"].min()),
        "val_max_date_before_test_min_date": bool(parts["val"]["date"].max() < parts["test"]["date"].min()),
        "row_indices_disjoint": bool(
            not (set(parts["train"].index) & set(parts["val"].index))
            and not (set(parts["train"].index) & set(parts["test"].index))
            and not (set(parts["val"].index) & set(parts["test"].index))),
        "partitions_plus_excluded_cover_dataset": bool(
            sum(len(p) for p in parts.values()) + len(excluded) == n_total),
        "excluded_rows_are_later_than_their_partition": bool(
            (excluded["window"] > excluded["partition"]).all()),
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
    """Count Bitcoin addresses shared across a set of splits."""
    ids = {name: set(part["address_id"].unique()) for name, part in parts.items()}
    pos_ids = {name: set(part.loc[part[config.TARGET] == 1, "address_id"].unique())
               for name, part in parts.items()}
    return {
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


def excluded_summary(frame: pd.DataFrame, excluded: pd.DataFrame) -> dict:
    """How many rows were removed from each window, and which partition already owned the address."""
    window_rows = frame["window"].value_counts()
    report = {"n_rows": len(excluded), "n_ransomware": int(excluded[config.TARGET].sum()),
              "n_addresses": int(excluded["address_id"].nunique()), "by_window": {}}
    for window in ("val", "test"):
        part = excluded[excluded["window"] == window]
        report["by_window"][window] = {
            "rows_in_window": int(window_rows[window]),
            "rows_excluded": len(part),
            "share_of_window": len(part) / max(int(window_rows[window]), 1),
            "ransomware_rows_excluded": int(part[config.TARGET].sum()),
            "addresses_excluded": int(part["address_id"].nunique()),
            "rows_by_owning_partition": {
                owner: int((part["partition"] == owner).sum()) for owner in SPLITS[:SPLITS.index(window)]},
        }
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
    frame["window"] = assign_windows(frame["date"], train_end, val_end)
    frame["partition"] = assign_address_partitions(frame, train_end, val_end)
    keep = frame["window"] == frame["partition"]

    with timed("Feature engineering"):
        frame = add_features(frame)

    in_train = keep & (frame["partition"] == "train")
    train_labels = frame.loc[in_train & (frame[config.TARGET] == 1), "label"].unique()
    frame["family_seen_in_train"] = (
        (frame[config.TARGET] == 1) & frame["label"].isin(train_labels)).astype("int8")

    parts = {name: frame[keep & (frame["partition"] == name)].drop(columns=["window", "partition"])
             for name in SPLITS}
    excluded = frame[~keep]
    checks = leakage_checks(parts, excluded, len(frame))
    overlap = {
        "date_only_split": address_overlap({name: frame[frame["window"] == name] for name in SPLITS}),
        "final_partitions": address_overlap(parts),
    }
    exclusion = excluded_summary(frame, excluded)
    families = family_overlap(parts)
    stats = {name: split_stats(part) for name, part in parts.items()}

    paths = {"train": config.TRAIN_PATH, "val": config.VAL_PATH, "test": config.TEST_PATH}
    with timed("Saving split pickles"):
        for name, part in parts.items():
            part.reset_index(drop=True).to_pickle(paths[name])
        excluded.reset_index(drop=True).to_pickle(config.EXCLUDED_PATH)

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
                        "over time so every split contains positives. Rows are never shuffled "
                        "across time; no model statistic is fitted at this stage."),
        "address_rule": ("Each address belongs to the window of its first observation. Its rows in "
                         "later windows are excluded, so the partitions are chronological and "
                         "pairwise address-disjoint."),
        "rows_loaded": n_loaded,
        "labeled_window_trim": trim_info,
        "splits": stats,
        "leakage_checks": checks,
        "address_overlap": overlap,
        "excluded_recurring_rows": exclusion,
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

    print("\n=== Chronological, address-disjoint split ===")
    print(f"Strategy: {config.SPLIT_STRATEGY} | train_end={train_end:%Y-%m-%d} | val_end={val_end:%Y-%m-%d}")
    if trim_info["enabled"]:
        print(f"Labelled window trim: dropped {trim_info['rows_dropped']:,} rows "
              f"({trim_info['ransomware_rows_dropped']} ransomware)")
    print(balance.to_string(index=False, formatters={"positive_rate": "{:.4%}".format,
                                                      "imbalance_ratio": "{:.1f}".format}))
    print("\nLeakage checks:", "ALL PASSED" if all(checks.values()) else checks)
    for name, report in overlap.items():
        shared = report["shared_addresses"]
        print(f"Shared addresses, {name}: train/val={shared['train_val']:,} "
              f"train/test={shared['train_test']:,} val/test={shared['val_test']:,}")
    for window, info in exclusion["by_window"].items():
        print(f"Excluded from the {window} window: {info['rows_excluded']:,} rows "
              f"({info['share_of_window']:.2%}), {info['ransomware_rows_excluded']:,} ransomware")
    print(f"Test ransomware rows from labels unseen in train: "
          f"{families['test']['ransomware_rows_unseen_label']:,} "
          f"-> {list(families['test']['unseen_labels'])}")
    return parts


if __name__ == "__main__":
    main()
