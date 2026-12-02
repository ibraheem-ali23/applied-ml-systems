"""Shared helpers to store and reload forecasts so later steps never retrain."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

PREDICTIONS_DIR = config.DATA_PROCESSED_DIR / "predictions"
PREDICTION_COLUMNS = ["model", "split", "store", "date", "weekly_sales", "prediction", "is_holiday"]


def make_prediction_frame(model: str, split: str, frame: pd.DataFrame, predictions) -> pd.DataFrame:
    """Long-format forecasts for one model on one split."""
    out = frame[[config.STORE_COLUMN, config.DATE_COLUMN, config.TARGET_COLUMN, "is_holiday"]].copy()
    out["prediction"] = np.asarray(predictions, dtype=float)
    out.insert(0, "split", split)
    out.insert(0, "model", model)
    return out[PREDICTION_COLUMNS].reset_index(drop=True)


def save_predictions(model: str, frames: list[pd.DataFrame]) -> Path:
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS_DIR / f"{model}.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def load_predictions(model: str) -> pd.DataFrame:
    path = PREDICTIONS_DIR / f"{model}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run baselines.py / train_models.py first.")
    return pd.read_csv(path, parse_dates=[config.DATE_COLUMN])