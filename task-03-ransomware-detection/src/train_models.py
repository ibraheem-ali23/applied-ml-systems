"""Cost-sensitive gradient boosting (scikit-learn HistGradientBoosting and LightGBM).

Protocol
  * Every candidate is fitted on the train split only.
  * Class imbalance is handled with sample weights: positives get
    ``scale * n_white / n_ransomware`` (scale = 1 is fully balanced, smaller is milder).
  * Number of boosting rounds is chosen by early stopping on the validation split (weighted
    log-loss for HistGradientBoosting, average precision for LightGBM); every other
    hyper-parameter (tree size, learning rate, positive weight) is chosen by validation PR-AUC.
    The test split is scored once, after all choices are frozen.
  * Operating thresholds are chosen on validation (see ``metrics.select_thresholds``).
  * The overall selected model is the one with the best validation PR-AUC across baselines and
    boosting models.

Outputs
  reports/metrics/model_search.csv         validation scores of every boosting candidate
  reports/metrics/model_comparison.csv     val / test metrics of every final model
  reports/metrics/model_selection.json     selected model, parameters and thresholds
  reports/metrics/feature_importance.csv   permutation importance (validation subsample)
  reports/metrics/thresholds.json          updated with the boosting thresholds
  data/processed/scores_{val,test}.parquet per-row scores (git-ignored)
  models/*.joblib, models/lightgbm.txt     fitted models (git-ignored)

Run from the repo root (after train_baseline.py):
    python task-03-ransomware-detection\\src\\train_models.py
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from metrics import evaluate_model
from train_baseline import update_thresholds, xy
from utils import (configure_logging, load_disjoint_splits, load_json, require_file, save_csv,
                   save_json, save_scores, timed)

logger = logging.getLogger(__name__)


def positive_weight(y: np.ndarray, scale: float) -> float:
    """Weight of a ransomware row relative to a white row (never below 1)."""
    n_pos = int(y.sum())
    return max(1.0, scale * (len(y) - n_pos) / max(n_pos, 1))


def sample_weights(y: np.ndarray, pos_weight: float) -> np.ndarray:
    return np.where(y == 1, pos_weight, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Candidate fitting
# --------------------------------------------------------------------------- #
def fit_hgb(params: dict, pos_weight: float, x_train, y_train, x_val, y_val):
    """HistGradientBoosting with early stopping monitored on the validation split.

    The stopping criterion is the class-weighted validation log-loss (computed incrementally,
    so it stays cheap on large data); candidates are then ranked by validation PR-AUC.
    """
    model = HistGradientBoostingClassifier(
        **params, early_stopping=True, scoring="loss", n_iter_no_change=30,
        random_state=config.RANDOM_SEED)
    model.fit(x_train, y_train, sample_weight=sample_weights(y_train, pos_weight),
              X_val=x_val, y_val=y_val, sample_weight_val=sample_weights(y_val, pos_weight))
    return model, model.predict_proba(x_val)[:, 1], {"n_iter": int(model.n_iter_)}


def fit_lgbm(params: dict, pos_weight: float, x_train, y_train, x_val, y_val):
    """LightGBM with early stopping monitored on validation average precision."""
    full_params = {
        "objective": "binary", "metric": "average_precision", "verbosity": -1,
        "seed": config.RANDOM_SEED, "num_threads": max(config.N_JOBS, 0),
        "bagging_fraction": 0.8, "bagging_freq": 1, "scale_pos_weight": pos_weight, **params,
    }
    train_set = lgb.Dataset(x_train, label=y_train, feature_name=config.MODEL_FEATURES,
                            free_raw_data=False)
    val_set = lgb.Dataset(x_val, label=y_val, reference=train_set)
    booster = lgb.train(full_params, train_set, num_boost_round=config.LGBM_MAX_ROUNDS,
                        valid_sets=[val_set], valid_names=["val"],
                        callbacks=[lgb.early_stopping(config.LGBM_EARLY_STOPPING, verbose=False)])
    scores = booster.predict(x_val, num_iteration=booster.best_iteration)
    return booster, scores, {"n_iter": int(booster.best_iteration)}


def predict(model, x: np.ndarray) -> np.ndarray:
    if isinstance(model, lgb.Booster):
        return model.predict(x, num_iteration=model.best_iteration)
    return model.predict_proba(x)[:, 1]


def load_model(name: str):
    """Reload a fitted model saved by the training scripts (for post-hoc analysis only)."""
    if name == "lgbm_weighted":
        path = require_file(config.MODELS_DIR / "lightgbm.txt", "Run train_models.py first.")
        return lgb.Booster(model_file=str(path))
    filename = "logreg.joblib" if name == "logreg_balanced" else f"{name}.joblib"
    return joblib.load(require_file(config.MODELS_DIR / filename, "Run the training scripts first."))


def search(family: str, fit: Callable, grid: list[dict], scales: tuple[float, ...],
           data: tuple) -> tuple[list[dict], dict]:
    """Fit every (params, positive-weight) candidate and keep the best by validation PR-AUC."""
    x_train, y_train, x_val, y_val = data
    records, best = [], None
    for i, params in enumerate(grid):
        for scale in scales:
            pos_w = positive_weight(y_train, scale)
            start = time.perf_counter()
            model, s_val, extra = fit(params, pos_w, x_train, y_train, x_val, y_val)
            record = {"family": family, "candidate": i, **{f"param_{k}": v for k, v in params.items()},
                      "pos_weight_scale": scale, "pos_weight": pos_w, **extra,
                      "val_pr_auc": average_precision_score(y_val, s_val),
                      "val_roc_auc": roc_auc_score(y_val, s_val),
                      "fit_seconds": time.perf_counter() - start}
            logger.info("%s cand %d scale=%s -> val PR-AUC %.4f (%d iters, %.0fs)", family, i, scale,
                        record["val_pr_auc"], record["n_iter"], record["fit_seconds"])
            records.append(record)
            if best is None or record["val_pr_auc"] > best["record"]["val_pr_auc"]:
                best = {"record": record, "model": model, "s_val": s_val, "params": params}
    return records, best


def permutation_importance(model, x_val: np.ndarray, y_val: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Drop in validation PR-AUC when one feature is shuffled (stratified subsample)."""
    n = min(config.PERMUTATION_SAMPLE, len(y_val))
    pos, neg = np.flatnonzero(y_val == 1), np.flatnonzero(y_val == 0)
    n_pos = max(1, round(n * len(pos) / len(y_val)))
    idx = np.concatenate([rng.choice(pos, min(n_pos, len(pos)), replace=False),
                          rng.choice(neg, min(n - n_pos, len(neg)), replace=False)])
    x, y = x_val[idx].copy(), y_val[idx]
    base = average_precision_score(y, predict(model, x))
    rows = []
    for j, feature in enumerate(config.MODEL_FEATURES):
        original = x[:, j].copy()
        drops = []
        for _ in range(config.PERMUTATION_REPEATS):
            x[:, j] = rng.permutation(original)
            drops.append(base - average_precision_score(y, predict(model, x)))
        x[:, j] = original
        rows.append({"feature": feature, "importance_mean": float(np.mean(drops)),
                     "importance_std": float(np.std(drops)), "baseline_pr_auc": base})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False, ignore_index=True)


def describe(best: dict) -> str:
    params = ", ".join(f"{k}={v}" for k, v in best["params"].items())
    rec = best["record"]
    return f"{params}, pos_weight_scale={rec['pos_weight_scale']}, n_iter={rec['n_iter']}"


def main() -> pd.DataFrame:
    configure_logging()
    baseline_path = require_file(config.METRICS_DIR / "baseline_results.csv",
                                 "Run first: python task-03-ransomware-detection\\src\\train_baseline.py")
    with timed("Loading splits"):
        parts = load_disjoint_splits(
            {"train": config.TRAIN_PATH, "val": config.VAL_PATH, "test": config.TEST_PATH})
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = (xy(part) for part in parts.values())
        del parts
    data = (x_train, y_train, x_val, y_val)

    families = {
        "hgb_weighted": (fit_hgb, config.HGB_PARAM_GRID, config.HGB_POS_WEIGHT_SCALES),
        "lgbm_weighted": (fit_lgbm, config.LGBM_PARAM_GRID, config.LGBM_POS_WEIGHT_SCALES),
    }
    search_records, rows, thresholds, finals = [], [], {}, {}
    rng = np.random.default_rng(config.RANDOM_SEED)
    importances = []
    for name, (fit, grid, scales) in families.items():
        with timed(f"{name} search"):
            records, best = search(name, fit, grid, scales, data)
        search_records += records
        s_test = predict(best["model"], x_test)
        model_rows, thresholds[name] = evaluate_model(name, y_val, best["s_val"], y_test, s_test)
        for row in model_rows:
            row["params"] = describe(best)
        rows += model_rows
        save_scores("val", name, best["s_val"], config.SCORES_PATHS)
        save_scores("test", name, s_test, config.SCORES_PATHS)
        finals[name] = best
        with timed(f"{name} permutation importance"):
            imp = permutation_importance(best["model"], x_val, y_val, rng)
        imp.insert(0, "model", name)
        importances.append(imp)

        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if isinstance(best["model"], lgb.Booster):
            best["model"].save_model(str(config.MODELS_DIR / "lightgbm.txt"))
        else:
            joblib.dump(best["model"], config.MODELS_DIR / f"{name}.joblib")

    update_thresholds(thresholds)
    comparison = pd.concat([pd.read_csv(baseline_path), pd.DataFrame(rows)], ignore_index=True)
    val_rank = comparison[comparison["split"] == "val"].set_index("model")[config.PRIMARY_METRIC]
    selected = str(val_rank.idxmax())
    comparison["selected"] = comparison["model"] == selected

    search_frame = pd.DataFrame(search_records)
    search_frame["selected"] = False
    for name, best in finals.items():
        rec = best["record"]
        mask = ((search_frame["family"] == name) & (search_frame["candidate"] == rec["candidate"])
                & (search_frame["pos_weight_scale"] == rec["pos_weight_scale"]))
        search_frame.loc[mask, "selected"] = True

    all_thresholds = load_json(config.METRICS_DIR / "thresholds.json")
    selected_rows = comparison[comparison["model"] == selected].set_index("split")
    selection = {
        "selection_metric": f"validation {config.PRIMARY_METRIC.upper().replace('_', '-')}",
        "selected_model": selected,
        "selected_params": selected_rows.loc["val", "params"],
        "validation_ranking": val_rank.sort_values(ascending=False).to_dict(),
        "thresholds": all_thresholds[selected],
        "candidates_evaluated": {name: int((search_frame["family"] == name).sum()) for name in finals},
        "total_fit_seconds": float(search_frame["fit_seconds"].sum()),
        "class_weighting": "positives weighted by pos_weight_scale * n_white / n_ransomware (train counts)",
        "early_stopping": ("boosting rounds chosen on validation (weighted log-loss for "
                           "HistGradientBoosting, average precision for LightGBM)"),
        "refit_on_train_plus_val": False,
        "refit_note": ("Final models stay trained on train only, so the validation-chosen thresholds "
                       "match the score distribution of the model that is evaluated on test."),
    }

    save_csv(search_frame, config.METRICS_DIR / "model_search.csv")
    save_csv(comparison, config.METRICS_DIR / "model_comparison.csv")
    save_csv(pd.concat(importances, ignore_index=True), config.METRICS_DIR / "feature_importance.csv")
    save_json(selection, config.METRICS_DIR / "model_selection.json")

    print("\n=== Model comparison (thresholds chosen on validation) ===")
    cols = ["model", "split", "pr_auc", "roc_auc", "precision", "recall", "f1",
            "recall_at_1pct_fpr", "recall_at_5pct_fpr"]
    print(comparison[cols].to_string(index=False, float_format="{:.4f}".format))
    print(f"\nSelected by validation {config.PRIMARY_METRIC}: {selected}")
    return comparison


if __name__ == "__main__":
    main()
