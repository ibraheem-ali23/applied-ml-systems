"""Shared modelling utilities: pipelines, scoring, evaluation, persistence and reporting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import config
from metrics import disparity_summary, group_metrics, overall_metrics
from prepare import PreparedData, build_preprocessor, prepare_datasets
from utils import save_json

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5
PREDICTIONS_DIR = config.DATA_PROCESSED_DIR / "predictions"


@dataclass(frozen=True)
class ModelResult:
    """Evaluation outputs for one model at one decision threshold."""

    name: str
    overall: dict
    groups: pd.DataFrame
    disparity: pd.DataFrame


def model_name(family: str, include_protected: bool) -> str:
    suffix = "with_protected" if include_protected else "without_protected"
    return f"{family}_{suffix}"


def build_pipeline(estimator, data: PreparedData) -> Pipeline:
    """Preprocessing + estimator in one pipeline (fitted on training data only)."""
    preprocessor = build_preprocessor(data.numeric_features, data.categorical_features)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])


def predict_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Probability of the positive class (income > 50K)."""
    return pipeline.predict_proba(features)[:, 1]


def _prediction_frame(split: str, y_true: pd.Series, scores: np.ndarray, sensitive: pd.DataFrame) -> pd.DataFrame:
    frame = sensitive.reset_index(drop=True).copy()
    frame.insert(0, "y_score", np.round(scores, 6))
    frame.insert(0, "y_true", y_true.to_numpy())
    frame.insert(0, "split", split)
    return frame


def save_predictions(name: str, data: PreparedData, val_scores: np.ndarray, test_scores: np.ndarray) -> Path:
    """Persist validation + test scores so later steps never need to retrain."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(
        [
            _prediction_frame("validation", data.y_val, val_scores, data.A_val),
            _prediction_frame("test", data.y_test, test_scores, data.A_test),
        ],
        ignore_index=True,
    )
    path = PREDICTIONS_DIR / f"{name}.csv"
    frame.to_csv(path, index=False)
    return path


def load_predictions(name: str) -> pd.DataFrame:
    path = PREDICTIONS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train the models first (train_baseline.py / train_advanced.py).")
    return pd.read_csv(path)


def evaluate_scores(
    name: str,
    y_true,
    scores,
    sensitive: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> ModelResult:
    """Evaluate scores at ``threshold``: overall metrics + group-wise fairness metrics."""
    scores = np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)

    overall = {"model": name, "threshold": float(threshold), **overall_metrics(y_true, y_pred, scores)}
    groups = group_metrics(y_true, y_pred, sensitive)
    disparity = disparity_summary(y_true, y_pred, sensitive, groups)
    groups.insert(0, "model", name)
    disparity.insert(0, "model", name)
    return ModelResult(name=name, overall=overall, groups=groups, disparity=disparity)


def train_and_evaluate(family: str, estimator, include_protected: bool) -> ModelResult:
    """Fit on the training split, score validation + test, save model and predictions."""
    data = prepare_datasets(include_protected=include_protected)
    name = model_name(family, include_protected)
    logger.info("Training %s on %d rows", name, len(data.X_train))

    pipeline = build_pipeline(estimator, data).fit(data.X_train, data.y_train)
    val_scores = predict_scores(pipeline, data.X_val)
    test_scores = predict_scores(pipeline, data.X_test)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODELS_DIR / f"{name}.joblib")
    save_predictions(name, data, val_scores, test_scores)

    result = evaluate_scores(name, data.y_test, test_scores, data.A_test, DEFAULT_THRESHOLD)
    result.overall["family"] = family
    result.overall["include_protected_attributes"] = include_protected
    return result


def save_results(
    results: list[ModelResult],
    overall_path: Path,
    groups_path: Path,
    disparity_path: Path,
) -> None:
    """Write overall metrics (JSON) and group / disparity tables (CSV)."""
    save_json({r.name: r.overall for r in results}, overall_path)
    pd.concat([r.groups for r in results], ignore_index=True).to_csv(groups_path, index=False)
    pd.concat([r.disparity for r in results], ignore_index=True).to_csv(disparity_path, index=False)


def print_report(results: list[ModelResult]) -> None:
    """Console report used for the supervisor review."""
    overall_columns = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "fnr"]
    overall = pd.DataFrame([r.overall for r in results])[overall_columns]
    print("\n=== Overall test metrics (threshold = 0.50) ===")
    print(overall.to_string(index=False))

    for result in results:
        print(f"\n=== Group-wise metrics: {result.name} ===")
        print(result.groups.drop(columns="model").to_string(index=False))
        print(f"--- Disparity summary: {result.name} ---")
        print(result.disparity.drop(columns="model").to_string(index=False))