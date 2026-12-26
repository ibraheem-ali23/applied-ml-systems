"""Reference baselines: a no-skill Dummy classifier and a class-weighted Logistic Regression.

Protocol
  * The three splits are checked to be address-disjoint before anything is fitted.
  * Fit on the train split only. The StandardScaler lives inside the pipeline, so its mean /
    variance come from train only.
  * Logistic Regression uses ``class_weight="balanced"``; its regularisation strength C is
    chosen by validation PR-AUC (the test split is never used for any choice).
  * Operating thresholds (max-F1 and the FPR targets) are chosen on validation and applied
    unchanged to test.

Outputs
  reports/metrics/baseline_results.csv     val / test metrics of both baselines
  reports/metrics/logreg_search.csv        validation PR-AUC for every C
  reports/metrics/logreg_coefficients.csv  standardised coefficients of the selected model
  reports/metrics/thresholds.json          validation-chosen thresholds (shared with boosting)
  data/processed/scores_{val,test}.parquet per-row scores (git-ignored)
  models/logreg.joblib                     fitted pipeline (git-ignored)

Run from the repo root:
    python task-03-ransomware-detection\\src\\train_baseline.py
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from metrics import evaluate_model
from utils import (configure_logging, load_disjoint_splits, load_json, save_csv, save_json,
                   save_scores, timed)

logger = logging.getLogger(__name__)

THRESHOLDS_PATH = config.METRICS_DIR / "thresholds.json"


def xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Model matrix (float32, model features only) and binary target."""
    return frame[config.MODEL_FEATURES].to_numpy(np.float32), frame[config.TARGET].to_numpy(np.int8)


def update_thresholds(model_thresholds: dict[str, dict]) -> None:
    """Merge per-model thresholds into thresholds.json."""
    current = load_json(THRESHOLDS_PATH) if THRESHOLDS_PATH.exists() else {}
    current.update(model_thresholds)
    save_json(current, THRESHOLDS_PATH)


def reset_scores() -> None:
    """Start a fresh score table (the split row counts may have changed since the last run)."""
    for path in config.SCORES_PATHS.values():
        path.unlink(missing_ok=True)
    if THRESHOLDS_PATH.exists():
        THRESHOLDS_PATH.unlink()


def main() -> pd.DataFrame:
    configure_logging()
    with timed("Loading splits"):
        parts = load_disjoint_splits(
            {"train": config.TRAIN_PATH, "val": config.VAL_PATH, "test": config.TEST_PATH})
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = (xy(part) for part in parts.values())
        del parts
    logger.info("Train %s | val %s | test %s", x_train.shape, x_val.shape, x_test.shape)
    reset_scores()

    rows: list[dict] = []
    thresholds: dict[str, dict] = {}

    # Dummy: predicts the train prior for every row (no ranking skill at all).
    dummy = DummyClassifier(strategy="prior").fit(x_train, y_train)
    s_val, s_test = dummy.predict_proba(x_val)[:, 1], dummy.predict_proba(x_test)[:, 1]
    model_rows, thresholds["dummy_prior"] = evaluate_model("dummy_prior", y_val, s_val, y_test, s_test)
    rows += model_rows
    save_scores("val", "dummy_prior", s_val, config.SCORES_PATHS)
    save_scores("test", "dummy_prior", s_test, config.SCORES_PATHS)

    # Class-weighted logistic regression, C tuned on validation PR-AUC.
    search = []
    best = None
    for c_value in config.LOGREG_C_GRID:
        pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, class_weight="balanced", max_iter=config.LOGREG_MAX_ITER,
                               random_state=config.RANDOM_SEED),
        )
        with timed(f"LogReg C={c_value}"):
            pipeline.fit(x_train, y_train)
        s_val = pipeline.predict_proba(x_val)[:, 1]
        record = {"C": c_value, "val_pr_auc": average_precision_score(y_val, s_val),
                  "val_roc_auc": roc_auc_score(y_val, s_val),
                  "n_iter": int(pipeline[-1].n_iter_[0])}
        search.append(record)
        if best is None or record["val_pr_auc"] > best[0]["val_pr_auc"]:
            best = (record, pipeline, s_val)
    search_frame = pd.DataFrame(search)
    search_frame["selected"] = search_frame["C"] == best[0]["C"]

    record, logreg, s_val = best
    s_test = logreg.predict_proba(x_test)[:, 1]
    model_rows, thresholds["logreg_balanced"] = evaluate_model(
        "logreg_balanced", y_val, s_val, y_test, s_test)
    for row in model_rows:
        row["params"] = f"C={record['C']}"
    rows += model_rows
    save_scores("val", "logreg_balanced", s_val, config.SCORES_PATHS)
    save_scores("test", "logreg_balanced", s_test, config.SCORES_PATHS)

    coefficients = pd.DataFrame({"feature": config.MODEL_FEATURES,
                                 "coefficient": logreg[-1].coef_[0]})
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False, ignore_index=True)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg, config.MODELS_DIR / "logreg.joblib")

    results = pd.DataFrame(rows)
    results.loc[results["model"] == "dummy_prior", "params"] = "strategy=prior"
    save_csv(results, config.METRICS_DIR / "baseline_results.csv")
    save_csv(search_frame, config.METRICS_DIR / "logreg_search.csv")
    save_csv(coefficients, config.METRICS_DIR / "logreg_coefficients.csv")
    update_thresholds(thresholds)

    print("\n=== Baselines (thresholds chosen on validation) ===")
    print(search_frame.to_string(index=False, float_format="{:.4f}".format))
    cols = ["model", "split", "pr_auc", "roc_auc", "precision", "recall", "f1",
            "recall_at_1pct_fpr", "recall_at_5pct_fpr"]
    print(results[cols].to_string(index=False, float_format="{:.4f}".format))
    return results


if __name__ == "__main__":
    main()
