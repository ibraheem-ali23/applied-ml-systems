"""Leakage-safe data preparation for modelling and fairness auditing.

Design decisions
  * The official ``adult.test`` is the final test set and is never used for
    fitting, tuning or threshold selection.
  * A validation set is carved out of the OFFICIAL TRAINING file only
    (stratified on target x sex) for threshold selection later.
  * All preprocessing is a scikit-learn ``ColumnTransformer`` that is fitted on
    the training portion only (no leakage). Missing categoricals become an
    explicit "Missing" category; missing numerics use the median.
  * Two feature views are supported: with and without protected attributes, so
    we can later show that dropping them does not guarantee fairness.
  * Protected attributes are always returned separately (``A_*``) for auditing.

Run:
    python task-04-fairness-audit\\src\\prepare.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from data_loader import load_clean_datasets
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

SPLIT_SUMMARY_PATH = config.METRICS_DIR / "split_summary.json"


@dataclass(frozen=True)
class PreparedData:
    """Container for all splits, aligned protected attributes and feature lists."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    A_train: pd.DataFrame
    A_val: pd.DataFrame
    A_test: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]
    include_protected: bool


def select_feature_columns(include_protected: bool) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature names, optionally without protected attributes."""
    numeric = list(config.NUMERIC_FEATURES)
    categorical = list(config.CATEGORICAL_FEATURES)
    if not include_protected:
        numeric = [c for c in numeric if c not in config.PROTECTED_ATTRIBUTES]
        categorical = [c for c in categorical if c not in config.PROTECTED_ATTRIBUTES]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Unfitted preprocessing pipeline (fit it on training data only)."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=config.MISSING_CATEGORY_LABEL)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric),
            ("cat", categorical_pipeline, categorical),
        ],
        verbose_feature_names_out=False,
    )


def _make_view(
    frame: pd.DataFrame,
    feature_columns: list[str],
    categorical: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Split a cleaned frame into features, target and protected attributes."""
    features = frame[feature_columns].copy()
    features[categorical] = features[categorical].astype(object)
    target = frame[config.TARGET_COLUMN].astype(int).reset_index(drop=True)
    protected = frame[config.PROTECTED_ATTRIBUTES].reset_index(drop=True)
    return features.reset_index(drop=True), target, protected


def prepare_datasets(
    include_protected: bool = True,
    validation_size: float = config.VALIDATION_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> PreparedData:
    """Create train / validation / test views from the official cleaned splits."""
    train_full, test_df = load_clean_datasets()
    numeric, categorical = select_feature_columns(include_protected)
    feature_columns = numeric + categorical

    strata = train_full[config.TARGET_COLUMN].astype(str) + "|" + train_full["sex"].astype(str)
    train_df, val_df = train_test_split(
        train_full,
        test_size=validation_size,
        stratify=strata,
        random_state=random_state,
    )

    X_train, y_train, A_train = _make_view(train_df, feature_columns, categorical)
    X_val, y_val, A_val = _make_view(val_df, feature_columns, categorical)
    X_test, y_test, A_test = _make_view(test_df, feature_columns, categorical)

    if len(X_test) != len(test_df):
        raise RuntimeError("Official test split was altered during preparation.")

    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        A_train=A_train,
        A_val=A_val,
        A_test=A_test,
        numeric_features=numeric,
        categorical_features=categorical,
        include_protected=include_protected,
    )


def summarize_prepared(data: PreparedData) -> dict:
    """Sizes, positive rates and encoded-feature count for one feature view."""
    preprocessor = build_preprocessor(data.numeric_features, data.categorical_features)
    preprocessor.fit(data.X_train)
    encoded_test = preprocessor.transform(data.X_test)

    return {
        "include_protected_attributes": data.include_protected,
        "numeric_features": data.numeric_features,
        "categorical_features": data.categorical_features,
        "rows": {
            "train": int(len(data.X_train)),
            "validation": int(len(data.X_val)),
            "test": int(len(data.X_test)),
        },
        "positive_rate": {
            "train": round(float(data.y_train.mean()), 4),
            "validation": round(float(data.y_val.mean()), 4),
            "test": round(float(data.y_test.mean()), 4),
        },
        "n_encoded_features": int(len(preprocessor.get_feature_names_out())),
        "encoded_test_shape": [int(encoded_test.shape[0]), int(encoded_test.shape[1])],
    }


def main() -> None:
    configure_logging()
    summary: dict = {
        "design_decisions": [
            "Official adult.test is the final test set; never used for fitting or tuning.",
            "Validation set (20%) is carved from the official training file only, stratified on target x sex.",
            "Preprocessing is fitted on the training portion only; missing categoricals become 'Missing'.",
            f"Dropped columns: {config.DROPPED_COLUMNS} (sampling weight / duplicate of education_num).",
            f"Protected attributes for auditing: {config.PROTECTED_ATTRIBUTES}.",
        ]
    }
    for include_protected in (True, False):
        key = "with_protected_attributes" if include_protected else "without_protected_attributes"
        summary[key] = summarize_prepared(prepare_datasets(include_protected=include_protected))

    save_json(summary, SPLIT_SUMMARY_PATH)

    print("\n=== Prepared splits ===")
    for key in ("with_protected_attributes", "without_protected_attributes"):
        info = summary[key]
        print(f"[{key}]")
        print(f"  rows: {info['rows']}")
        print(f"  positive_rate: {info['positive_rate']}")
        print(f"  encoded features: {info['n_encoded_features']} | encoded test shape: {info['encoded_test_shape']}")
    print(f"\nSaved split summary to: {SPLIT_SUMMARY_PATH}")


if __name__ == "__main__":
    main()