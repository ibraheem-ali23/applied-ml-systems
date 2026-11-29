"""Generate all report figures into reports/figures/.

Run (after train_baseline.py, train_advanced.py, threshold_analysis.py):
    python task-04-fairness-audit\\src\\visualize.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import config  # noqa: E402
from modeling import load_predictions  # noqa: E402
from utils import configure_logging  # noqa: E402

logger = logging.getLogger(__name__)

PRIMARY_MODEL = "gbm_with_protected"
COMPARISON_MODELS = [
    "logreg_with_protected",
    "logreg_without_protected",
    "gbm_with_protected",
    "gbm_without_protected",
]
MODEL_LABELS = {
    "logreg_with_protected": "LogReg (with protected)",
    "logreg_without_protected": "LogReg (without protected)",
    "gbm_with_protected": "GBM (with protected)",
    "gbm_without_protected": "GBM (without protected)",
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def _read_metrics_csv(filename: str) -> pd.DataFrame:
    path = config.METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first.")
    return pd.read_csv(path)


def _selected_threshold() -> float:
    path = config.METRICS_DIR / "threshold_summary.json"
    with path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    return float(summary[PRIMARY_MODEL]["validation_f1_optimal"]["threshold"])


def _mark_thresholds(ax: plt.Axes, selected: float) -> None:
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="default 0.50")
    ax.axvline(selected, color="crimson", linestyle=":", linewidth=1.5, label=f"validation-F1 optimum {selected:.2f}")


def _save(fig: plt.Figure, filename: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path.name)
    return path


def plot_base_rates() -> Path:
    rates = _read_metrics_csv("eda_group_base_rates.csv")
    rates = rates[rates["split"] == "train"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 5]})
    for ax, attribute in zip(axes, config.PROTECTED_ATTRIBUTES):
        subset = rates[rates["attribute"] == attribute].sort_values("positive_rate", ascending=False)
        bars = ax.bar(subset["group"], subset["positive_rate"], color="steelblue")
        ax.bar_label(bars, labels=[f"{r:.1%}\n(n={n})" for r, n in zip(subset["positive_rate"], subset["count"])], fontsize=8)
        ax.set_title(f"Share with income > 50K by {attribute} (train)")
        ax.set_ylabel("Positive rate")
        ax.set_ylim(0, subset["positive_rate"].max() * 1.3)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, "base_rate_by_group.png")


def plot_model_comparison() -> Path:
    comparison = _read_metrics_csv("model_comparison.csv").set_index("model").loc[COMPARISON_MODELS]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics))
    width = 0.8 / len(COMPARISON_MODELS)

    fig, ax = plt.subplots(figsize=(11, 5))
    for index, model in enumerate(COMPARISON_MODELS):
        values = comparison.loc[model, metrics].astype(float).to_numpy()
        offset = (index - (len(COMPARISON_MODELS) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=MODEL_LABELS[model])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() if m == "roc_auc" else m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_title("Model comparison on the official test set (threshold 0.50)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "model_comparison.png")


def plot_group_error_rates() -> Path:
    groups = pd.concat(
        [_read_metrics_csv("baseline_group_metrics.csv"), _read_metrics_csv("advanced_group_metrics.csv")],
        ignore_index=True,
    )
    models = ["gbm_with_protected", "gbm_without_protected"]
    rates = [("recall", "Recall (TPR)"), ("fpr", "FPR"), ("fnr", "FNR")]
    attributes = config.PROTECTED_ATTRIBUTES
    width = 0.27

    fig, axes = plt.subplots(len(attributes), len(models), figsize=(13, 8), sharey=True)
    for row, attribute in enumerate(attributes):
        for col, model in enumerate(models):
            ax = axes[row, col]
            subset = groups[(groups["model"] == model) & (groups["attribute"] == attribute)].reset_index(drop=True)
            x = np.arange(len(subset))
            for index, (rate, label) in enumerate(rates):
                ax.bar(x + (index - 1) * width, subset[rate], width, label=label)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(subset["group"], subset["count"])], fontsize=8)
            plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
            ax.set_ylim(0, 1)
            ax.set_title(f"{MODEL_LABELS[model]} | {attribute}")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    return _save(fig, "group_error_rates.png")


def plot_roc_pr_curves() -> Path:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    for model in COMPARISON_MODELS:
        predictions = load_predictions(model)
        test = predictions[predictions["split"] == "test"]
        y_true = test["y_true"].to_numpy()
        scores = test["y_score"].to_numpy()

        fpr, tpr, _ = roc_curve(y_true, scores)
        ax_roc.plot(fpr, tpr, label=f"{MODEL_LABELS[model]} (AUC={roc_auc_score(y_true, scores):.3f})")

        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax_pr.plot(recall, precision, label=f"{MODEL_LABELS[model]} (AP={average_precision_score(y_true, scores):.3f})")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_roc.set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC curves (test)")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test)")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_pr.legend(fontsize=8, loc="lower left")
    return _save(fig, "roc_pr_curves.png")


def plot_threshold_overall(selected: float) -> Path:
    sweep = _read_metrics_csv("threshold_sweep_overall.csv")
    subset = sweep[sweep["model"] == PRIMARY_MODEL].sort_values("threshold")

    fig, ax = plt.subplots(figsize=(9, 5))
    for metric, label in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("fpr", "FPR")]:
        ax.plot(subset["threshold"], subset[metric], marker="o", markersize=3, label=label)
    _mark_thresholds(ax, selected)
    ax.set_xlim(subset["threshold"].min(), subset["threshold"].max())
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Metric value")
    ax.set_title(f"Threshold trade-off: {MODEL_LABELS[PRIMARY_MODEL]} (test)")
    ax.legend(fontsize=8)
    return _save(fig, "threshold_overall_tradeoff.png")


def plot_threshold_group_rates(selected: float) -> Path:
    sweep = _read_metrics_csv("threshold_sweep_groups.csv")
    sweep = sweep[sweep["model"] == PRIMARY_MODEL]
    attributes = config.PROTECTED_ATTRIBUTES
    panels = [("fpr", "False-positive rate"), ("fnr", "False-negative rate")]

    fig, axes = plt.subplots(len(attributes), len(panels), figsize=(13, 8), sharex=True)
    for row, attribute in enumerate(attributes):
        attribute_data = sweep[sweep["attribute"] == attribute]
        for col, (rate, title) in enumerate(panels):
            ax = axes[row, col]
            for group, frame in attribute_data.groupby("group"):
                frame = frame.sort_values("threshold")
                ax.plot(frame["threshold"], frame[rate], marker="o", markersize=3, label=group)
            _mark_thresholds(ax, selected)
            ax.set_title(f"{title} by {attribute} ({MODEL_LABELS[PRIMARY_MODEL]})")
            ax.set_ylabel(title)
            if row == len(attributes) - 1:
                ax.set_xlabel("Decision threshold")
            ax.legend(fontsize=7)
    return _save(fig, "threshold_group_rates.png")


def main() -> None:
    configure_logging()
    selected = _selected_threshold()
    paths = [
        plot_base_rates(),
        plot_model_comparison(),
        plot_group_error_rates(),
        plot_roc_pr_curves(),
        plot_threshold_overall(selected),
        plot_threshold_group_rates(selected),
    ]
    print("\n=== Figures saved ===")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()