"""Evaluation helpers: overall classification metrics and group-wise fairness metrics.

Group-wise metrics are computed with Fairlearn's ``MetricFrame``. Gaps for very
small groups (e.g. race = "Other") are noisy; ``smallest_group_n`` is reported
next to every gap so the reader can judge how much to trust it.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    equalized_odds_difference,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

GROUP_METRIC_NAMES = ["count", "recall", "fpr", "fnr", "selection_rate"]
GAP_METRIC_NAMES = ["recall", "fpr", "fnr", "selection_rate"]


def _safe_rate(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def overall_metrics(y_true, y_pred, y_score=None) -> dict:
    """Overall metrics at a fixed decision threshold (flat, JSON friendly)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    result: dict = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "fpr": _safe_rate(fp, fp + tn),
        "fnr": _safe_rate(fn, fn + tp),
        "selection_rate": float(y_pred.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if y_score is not None:
        result["roc_auc"] = roc_auc_score(y_true, np.asarray(y_score))

    return {
        key: value if isinstance(value, (int, np.integer)) else round(float(value), 4)
        for key, value in result.items()
    }


def _group_metric_functions() -> dict:
    return {
        "count": count,
        "recall": partial(recall_score, zero_division=0),
        "fpr": false_positive_rate,
        "fnr": false_negative_rate,
        "selection_rate": selection_rate,
    }


def group_metrics(y_true, y_pred, sensitive: pd.DataFrame) -> pd.DataFrame:
    """Per-group count, recall, FPR, FNR and selection rate for every sensitive column."""
    tables = []
    for attribute in sensitive.columns:
        frame = MetricFrame(
            metrics=_group_metric_functions(),
            y_true=np.asarray(y_true),
            y_pred=np.asarray(y_pred),
            sensitive_features=sensitive[attribute],
        )
        table = frame.by_group[GROUP_METRIC_NAMES].copy()
        table.index.name = "group"
        table = table.reset_index()
        table.insert(0, "attribute", attribute)
        tables.append(table)

    result = pd.concat(tables, ignore_index=True)
    result[GROUP_METRIC_NAMES] = result[GROUP_METRIC_NAMES].astype(float)
    result["count"] = result["count"].astype(int)
    return result.round(4)


def disparity_summary(
    y_true,
    y_pred,
    sensitive: pd.DataFrame,
    groups: pd.DataFrame,
) -> pd.DataFrame:
    """Max-min gaps across groups plus Fairlearn's equalized-odds / demographic-parity differences."""
    rows = []
    for attribute in sensitive.columns:
        subset = groups[groups["attribute"] == attribute]
        row: dict = {"attribute": attribute}
        for metric in GAP_METRIC_NAMES:
            row[f"{metric}_gap"] = subset[metric].max() - subset[metric].min()
        row["equalized_odds_difference"] = equalized_odds_difference(
            np.asarray(y_true), np.asarray(y_pred), sensitive_features=sensitive[attribute]
        )
        row["demographic_parity_difference"] = demographic_parity_difference(
            np.asarray(y_true), np.asarray(y_pred), sensitive_features=sensitive[attribute]
        )
        row["smallest_group_n"] = int(subset["count"].min())
        rows.append(row)
    return pd.DataFrame(rows).round(4)