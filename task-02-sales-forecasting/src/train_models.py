"""Feature-based ML forecasting models, tuned on the chronological validation split only.

Protocol (no leakage)
  * Models are scale-free: target and level features (lags, rolling stats) are divided by the
    previous-13-week mean and the forecast is multiplied back (see relative_forecaster.py).
  * Fit on TRAIN rows only. Warm-up rows (early weeks whose lag / rolling values do not
    exist yet) are dropped from training; a median imputer fitted on train sits in the
    pipeline as a safety net. Validation and test rows are complete.
  * Hyper-parameters are chosen by lowest WAPE on the VALIDATION weeks, which all come
    after the training weeks (time-aware validation; rows are never shuffled).
  * The selected model of each family is evaluated ONCE on the held-out TEST weeks.
  * Models are not refitted on validation data, so test weeks stay strictly unseen.

Outputs (reports/metrics/): model_comparison.csv, holiday_breakdown.csv, tuning_results.csv,
feature_importance.csv, ml_summary.json. Models are saved to models/ (git-ignored).

Run (after baselines.py):
    python task-02-sales-forecasting\\src\\train_models.py
"""

from __future__ import annotations

import itertools
import json
import logging
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from baselines import BREAKDOWN_PATH as BASELINE_BREAKDOWN_PATH
from baselines import METRICS_PATH as BASELINE_METRICS_PATH
from features import ALL_FEATURES
from forecasting import make_prediction_frame, save_predictions
from metrics import evaluate_predictions, forecast_metrics
from prepare import load_feature_splits
from relative_forecaster import RelativeForecaster
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["store", "store_type"]
NUMERIC_FEATURES = [name for name in ALL_FEATURES if name not in CATEGORICAL_FEATURES]
MODEL_INPUT_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
SCALED_FAMILIES = {"ridge"}

PARAM_GRIDS = {
    "ridge": {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
    "random_forest": {"max_depth": [6, 12, None], "min_samples_leaf": [1, 5]},
    "hist_gradient_boosting": {"learning_rate": [0.03, 0.1], "max_depth": [3, 6], "max_iter": [200, 400]},
    "lightgbm": {"num_leaves": [15, 31], "learning_rate": [0.03, 0.1], "n_estimators": [300]},
}

COMPARISON_PATH = config.METRICS_DIR / "model_comparison.csv"
HOLIDAY_PATH = config.METRICS_DIR / "holiday_breakdown.csv"
TUNING_PATH = config.METRICS_DIR / "tuning_results.csv"
IMPORTANCE_PATH = config.METRICS_DIR / "feature_importance.csv"
SUMMARY_PATH = config.METRICS_DIR / "ml_summary.json"


def available_families() -> list[str]:
    """All model families; LightGBM is skipped (with a warning) if it is not installed."""
    families = list(PARAM_GRIDS)
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        logger.warning("lightgbm is not installed; skipping that family.")
        families.remove("lightgbm")
    return families


def make_estimator(family: str, params: dict):
    if family == "ridge":
        return Ridge(**params)
    if family == "random_forest":
        return RandomForestRegressor(n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1, **params)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(early_stopping=False, random_state=config.RANDOM_STATE, **params)
    if family == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
            **params,
        )
    raise ValueError(f"Unknown model family: {family}")


def build_model(family: str, params: dict) -> RelativeForecaster:
    """Scale-free model; imputation / scaling / encoding are fitted on the training rows only."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if family in SCALED_FAMILIES:
        numeric_steps.append(("scaler", StandardScaler()))
    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(steps=[("preprocess", preprocess), ("model", make_estimator(family, params))])
    return RelativeForecaster(pipeline)


def parameter_combinations(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[key] for key in keys))]


def tune_family(family: str, train: pd.DataFrame, validation: pd.DataFrame) -> tuple[RelativeForecaster, dict, list[dict]]:
    """Grid search on the validation weeks; returns (best fitted pipeline, best params, all trials)."""
    best_pipeline, best_params, best_wape = None, None, float("inf")
    trials = []
    for params in parameter_combinations(PARAM_GRIDS[family]):
        started = time.time()
        pipeline = build_model(family, params).fit(train[MODEL_INPUT_COLUMNS], train[config.TARGET_COLUMN])
        scores = forecast_metrics(validation[config.TARGET_COLUMN], pipeline.predict(validation[MODEL_INPUT_COLUMNS]))
        trials.append(
            {
                "model": family,
                "params": json.dumps(params),
                "validation_wape": scores["wape"],
                "validation_mae": scores["mae"],
                "validation_rmse": scores["rmse"],
                "fit_seconds": round(time.time() - started, 2),
            }
        )
        if scores["wape"] < best_wape:
            best_pipeline, best_params, best_wape = pipeline, params, scores["wape"]
    return best_pipeline, best_params, trials


def main() -> None:
    configure_logging()
    for path in (BASELINE_METRICS_PATH, BASELINE_BREAKDOWN_PATH):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run baselines.py first.")

    splits = load_feature_splits()
    train_all, validation, test = splits["train"], splits["validation"], splits["test"]
    for name, part in (("validation", validation), ("test", test)):
        if part[ALL_FEATURES].isna().any().any():
            raise ValueError(f"The {name} split has missing feature values; expected none after warm-up.")
    train = train_all.dropna(subset=ALL_FEATURES).reset_index(drop=True)
    logger.info("Training rows: %d complete of %d (warm-up rows dropped)", len(train), len(train_all))

    all_trials, prediction_frames, best_params_by_model = [], [], {}
    fitted: dict[str, RelativeForecaster] = {}
    for family in available_families():
        logger.info("Tuning %s on the validation weeks", family)
        pipeline, params, trials = tune_family(family, train, validation)
        all_trials.extend(trials)
        best_params_by_model[family] = params
        fitted[family] = pipeline

        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, config.MODELS_DIR / f"{family}.joblib")
        frames = [
            make_prediction_frame(family, "validation", validation, pipeline.predict(validation[MODEL_INPUT_COLUMNS])),
            make_prediction_frame(family, "test", test, pipeline.predict(test[MODEL_INPUT_COLUMNS])),
        ]
        save_predictions(family, frames)
        prediction_frames.extend(frames)

    ml_overall, ml_breakdown = evaluate_predictions(pd.concat(prediction_frames, ignore_index=True))
    ml_overall["family"] = "ml"
    ml_overall["best_params"] = ml_overall["model"].map(lambda name: json.dumps(best_params_by_model[name]))
    ml_breakdown["family"] = "ml"

    baseline_overall = pd.read_csv(BASELINE_METRICS_PATH)
    baseline_overall["family"] = "baseline"
    baseline_overall["best_params"] = ""
    baseline_breakdown = pd.read_csv(BASELINE_BREAKDOWN_PATH)
    baseline_breakdown["family"] = "baseline"

    columns = ["model", "family", "split", "n", "mae", "rmse", "wape", "smape", "bias_pct", "best_params"]
    comparison = pd.concat([baseline_overall, ml_overall], ignore_index=True)[columns]
    comparison = comparison.sort_values(["split", "wape"]).reset_index(drop=True)
    breakdown = pd.concat([baseline_breakdown, ml_breakdown], ignore_index=True)

    # Permutation importance of the best ML model, measured on the validation weeks
    validation_scores = comparison[(comparison["split"] == "validation") & (comparison["family"] == "ml")]
    best_ml = validation_scores.sort_values("wape").iloc[0]
    importance = permutation_importance(
        fitted[best_ml["model"]],
        validation[MODEL_INPUT_COLUMNS],
        validation[config.TARGET_COLUMN],
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    importance_table = (
        pd.DataFrame(
            {
                "feature": MODEL_INPUT_COLUMNS,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .round(4)
        .reset_index(drop=True)
    )

    best_baseline = comparison[(comparison["split"] == "validation") & (comparison["family"] == "baseline")].sort_values("wape").iloc[0]

    def test_row(model: str) -> pd.Series:
        return comparison[(comparison["split"] == "test") & (comparison["model"] == model)].iloc[0]

    improvement = 100 * (test_row(best_baseline["model"])["wape"] - test_row(best_ml["model"])["wape"]) / test_row(best_baseline["model"])["wape"]
    summary = {
        "selection_rule": "model with the lowest validation WAPE within each group (baselines / ML)",
        "training_rows_used": int(len(train)),
        "warmup_rows_dropped": int(len(train_all) - len(train)),
        "best_baseline": {
            "model": best_baseline["model"],
            "validation_wape": float(best_baseline["wape"]),
            "test_wape": float(test_row(best_baseline["model"])["wape"]),
        },
        "best_ml": {
            "model": best_ml["model"],
            "best_params": best_params_by_model[best_ml["model"]],
            "validation_wape": float(best_ml["wape"]),
            "test_wape": float(test_row(best_ml["model"])["wape"]),
        },
        "test_wape_improvement_vs_best_baseline_pct": round(float(improvement), 2),
        "importance_model": best_ml["model"],
        "importance_measured_on": "validation weeks (increase in MAE when a feature is shuffled)",
        "importance_note": "roll_mean_13 is also the scale reference of the models, so its importance includes that role.",
    }

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)
    breakdown.to_csv(HOLIDAY_PATH, index=False)
    pd.DataFrame(all_trials).to_csv(TUNING_PATH, index=False)
    importance_table.to_csv(IMPORTANCE_PATH, index=False)
    save_json(summary, SUMMARY_PATH)

    print("\n=== Best hyper-parameters (lowest validation WAPE) ===")
    for family, params in best_params_by_model.items():
        print(f"  {family}: {params}")
    for split in ("validation", "test"):
        print(f"\n=== Model comparison on the {split} weeks (WAPE/sMAPE/bias in %) ===")
        print(comparison[comparison["split"] == split].drop(columns=["split", "best_params"]).to_string(index=False))
    print("\n=== Holiday vs non-holiday weeks (test) ===")
    holiday_test = breakdown[breakdown["split"] == "test"].sort_values(["week_type", "wape"])
    print(holiday_test[["model", "family", "week_type", "n", "mae", "wape", "bias_pct"]].to_string(index=False))
    print(f"\nBest baseline (validation): {summary['best_baseline']}")
    print(f"Best ML model (validation): {summary['best_ml']}")
    print(f"Test WAPE improvement vs best baseline: {summary['test_wape_improvement_vs_best_baseline_pct']}%")
    print("\nTop permutation importances (validation, increase in MAE):")
    print(importance_table.head(10).to_string(index=False))
    print(f"\nSaved model comparison and diagnostics to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()