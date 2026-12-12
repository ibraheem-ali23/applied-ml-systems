"""Imbalance-aware evaluation helpers shared by every training and analysis script.

Conventions
  * Scores are "higher = more likely ransomware"; a row is flagged when ``score >= threshold``.
  * Ranking metrics (PR-AUC, ROC-AUC, Recall@FPR) need no threshold.
  * Operating thresholds are always chosen on the validation split and then applied unchanged
    to the test split, so test numbers are an honest estimate of deployed behaviour.
  * Accuracy is never reported: with a positive rate near 1% it rewards flagging nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import config


def _fpr_key(target: float) -> str:
    """Column suffix for an FPR target, e.g. 0.01 -> '1pct_fpr'."""
    return f"{target * 100:g}pct_fpr".replace(".", "p")


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_target: float) -> float:
    """Highest recall (TPR) reachable on this data while keeping FPR <= ``fpr_target``."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Threshold-free metrics: PR-AUC (average precision), ROC-AUC and Recall@FPR targets."""
    out = {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }
    for target in config.FPR_TARGETS:
        out[f"recall_at_{_fpr_key(target)}"] = recall_at_fpr(y_true, scores, target)
    return out


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Confusion-matrix metrics when flagging ``score >= threshold``."""
    y_true = np.asarray(y_true).astype(bool)
    pred = np.asarray(scores) >= threshold
    tp = int((pred & y_true).sum())
    fp = int((pred & ~y_true).sum())
    fn = int((~pred & y_true).sum())
    tn = int((~pred & ~y_true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "n_alerts": tp + fp,
        "alert_rate": (tp + fp) / max(len(pred), 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def select_threshold_max_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises F1 on the given (validation) data."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]          # last point has no threshold
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(f1))])


def select_threshold_for_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_target: float) -> float:
    """Lowest threshold whose FPR on the given (validation) data stays <= ``fpr_target``."""
    fpr, _, thresholds = roc_curve(y_true, scores)
    ok = np.flatnonzero(fpr <= fpr_target)
    return float(thresholds[ok[-1]]) if len(ok) else float(np.inf)


def select_thresholds(y_val: np.ndarray, s_val: np.ndarray) -> dict[str, float]:
    """All operating thresholds used in the project, fitted on validation only."""
    thresholds = {"max_f1": select_threshold_max_f1(y_val, s_val)}
    for target in config.FPR_TARGETS:
        thresholds[f"fpr_{_fpr_key(target)}"] = select_threshold_for_fpr(y_val, s_val, target)
    return thresholds


def evaluate_model(model: str, y_val: np.ndarray, s_val: np.ndarray,
                   y_test: np.ndarray, s_test: np.ndarray) -> tuple[list[dict], dict]:
    """Rows for ``model_comparison.csv`` (val and test) plus the validation-chosen thresholds.

    The primary operating point is the validation max-F1 threshold. For every FPR target the
    validation threshold is also applied to test and the *realised* test FPR / recall reported.
    """
    thresholds = select_thresholds(y_val, s_val)
    rows = []
    for split, y, s in (("val", y_val, s_val), ("test", y_test, s_test)):
        row = {"model": model, "split": split, "n_rows": len(y), "n_ransomware": int(np.sum(y)),
               "base_rate": float(np.mean(y))}
        row.update(ranking_metrics(y, s))
        op = threshold_metrics(y, s, thresholds["max_f1"])
        row.update({k: op[k] for k in ("threshold", "precision", "recall", "f1", "fpr", "alert_rate")})
        for target in config.FPR_TARGETS:
            key = _fpr_key(target)
            at = threshold_metrics(y, s, thresholds[f"fpr_{key}"])
            row[f"op_{key}_recall"] = at["recall"]
            row[f"op_{key}_precision"] = at["precision"]
            row[f"op_{key}_realised_fpr"] = at["fpr"]
        rows.append(row)
    return rows, thresholds


def top_k_metrics(y_true: np.ndarray, scores: np.ndarray, k: int) -> dict:
    """Precision / recall when analysts can review only the ``k`` highest-scored rows.

    Ties are broken randomly (fixed seed). Breaking them by row order would leak the
    chronological ordering of the rows into a constant or coarse scorer.
    """
    y_true = np.asarray(y_true)
    k = int(min(k, len(y_true)))
    tie_breaker = np.random.default_rng(config.RANDOM_SEED).random(len(y_true))
    order = np.lexsort((tie_breaker, -np.asarray(scores)))[:k]
    hits = int(y_true[order].sum())
    n_pos = int(y_true.sum())
    return {"k": k, "hits": hits, "precision_at_k": hits / max(k, 1),
            "recall_at_k": hits / max(n_pos, 1), "lift_at_k": (hits / max(k, 1)) / max(y_true.mean(), 1e-12)}

