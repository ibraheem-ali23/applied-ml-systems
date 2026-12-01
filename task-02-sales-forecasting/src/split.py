"""Strictly chronological train / validation / test split (by calendar weeks).

Rows are never shuffled. Every date belongs to exactly one split, and all
training dates come before all validation dates, which come before all test
dates, so no future information can reach the training data.
"""

from __future__ import annotations

import pandas as pd

import config


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = config.TRAIN_FRACTION,
    validation_fraction: float = config.VALIDATION_FRACTION,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Split ``frame`` by unique weeks into (train, validation, test) and describe the boundaries."""
    dates = pd.Index(sorted(frame[config.DATE_COLUMN].unique()))
    n_weeks = len(dates)
    n_train = int(round(n_weeks * train_fraction))
    n_validation = int(round(n_weeks * validation_fraction))
    n_test = n_weeks - n_train - n_validation
    if min(n_train, n_validation, n_test) < 1:
        raise ValueError(f"Split fractions leave an empty split (weeks: {n_train}/{n_validation}/{n_test}).")

    train_end = dates[n_train - 1]
    validation_end = dates[n_train + n_validation - 1]
    date_column = frame[config.DATE_COLUMN]
    splits = {
        "train": frame[date_column <= train_end],
        "validation": frame[(date_column > train_end) & (date_column <= validation_end)],
        "test": frame[date_column > validation_end],
    }
    splits = {name: part.reset_index(drop=True) for name, part in splits.items()}

    assert_chronological(splits, total_rows=len(frame))
    info = {
        name: {
            "start": part[config.DATE_COLUMN].min().strftime("%Y-%m-%d"),
            "end": part[config.DATE_COLUMN].max().strftime("%Y-%m-%d"),
            "weeks": int(part[config.DATE_COLUMN].nunique()),
            "rows": int(len(part)),
        }
        for name, part in splits.items()
    }
    return splits, info


def assert_chronological(splits: dict[str, pd.DataFrame], total_rows: int) -> None:
    """Raise if the splits overlap, are out of order, or lose rows."""
    train, validation, test = (splits[name][config.DATE_COLUMN] for name in config.SPLIT_NAMES)
    if not train.max() < validation.min():
        raise AssertionError("Training dates must all be earlier than validation dates.")
    if not validation.max() < test.min():
        raise AssertionError("Validation dates must all be earlier than test dates.")
    if sum(len(part) for part in splits.values()) != total_rows:
        raise AssertionError("Splits do not add up to the full dataset.")