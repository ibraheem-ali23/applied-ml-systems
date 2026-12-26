"""Diagnostic figures for the ransomware detection pipeline.

Figures (reports/figures/)
  pr_curves.png           precision-recall curves on validation and test, with base rates
  roc_low_fpr.png         full ROC and the low-FPR region (log scale) on test
  temporal_drift.png      monthly ransomware rate over the labelled window and monthly PR-AUC
  feature_importance.png  permutation importance (boosting) and standardised LR coefficients
  family_recall.png       test recall per ransomware family, seen vs unseen in train
  alert_budget.png        precision and recall when only the top-K alerts are reviewed

Run from the repo root (after error_analysis.py):
    python task-03-ransomware-detection\\src\\visualize.py
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

import config  # noqa: E402
from utils import configure_logging, load_json, load_scores, load_split, timed  # noqa: E402

logger = logging.getLogger(__name__)

# Fixed categorical order: a model keeps its colour in every figure.
MODEL_STYLE = {
    "dummy_prior": {"color": "#8c8c8c", "label": "Dummy (prior)", "ls": ":"},
    "logreg_balanced": {"color": "#257de0", "label": "LogReg (balanced)", "ls": "-"},
    "hgb_weighted": {"color": "#f47230", "label": "HistGB (weighted)", "ls": "-"},
    "lgbm_weighted": {"color": "#00b894", "label": "LightGBM (weighted)", "ls": "-"},
}
SPLIT_FILL = {"train": "#e8f1fc", "val": "#fdeee6", "test": "#e5f7f3"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def style_axes(ax: plt.Axes) -> None:
    """Recessive grid and spines."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.title.set_color(TEXT)


def save(fig: plt.Figure, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Saved %s", name)


def label_for(model: str, selected: str) -> str:
    base = MODEL_STYLE.get(model, {"label": model})["label"]
    return f"{base} (selected)" if model == selected else base


def plot_pr_curves(ys: dict, scores: dict, selected: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, split in zip(axes, ("val", "test")):
        y = ys[split]
        top = y.mean()
        for model in scores[split].columns:
            if scores[split][model].nunique() == 1:     # a constant scorer is the base-rate line
                continue
            precision, recall, _ = precision_recall_curve(y, scores[split][model].to_numpy())
            st = MODEL_STYLE.get(model, {})
            ax.plot(recall, precision, color=st.get("color"), ls=st.get("ls", "-"),
                    lw=2.4 if model == selected else 1.6, label=label_for(model, selected))
            top = max(top, float(precision[recall >= 0.01].max()))
        ax.axhline(y.mean(), color=MUTED, lw=1, ls="--", label="Base rate (no skill)")
        ax.text(0.99, y.mean(), f"base rate {y.mean():.2%}", color=MUTED, fontsize=8,
                ha="right", va="bottom", transform=ax.get_yaxis_transform())
        ax.set_title(f"Precision-recall, {split} split (own y-scale)", fontsize=11)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, min(1.0, top * 1.15))
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "pr_curves.png")


def plot_roc(ys: dict, scores: dict, selected: str) -> None:
    y = ys["test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for model in scores["test"].columns:
        if scores["test"][model].nunique() == 1:        # a constant scorer is the diagonal
            continue
        fpr, tpr, _ = roc_curve(y, scores["test"][model].to_numpy())
        st = MODEL_STYLE.get(model, {})
        for ax in axes:
            ax.plot(fpr, tpr, color=st.get("color"), ls=st.get("ls", "-"),
                    lw=2.4 if model == selected else 1.6, label=label_for(model, selected))
    grid = np.logspace(np.log10(min(config.FPR_TARGETS) / 10), 0, 200)
    for ax in axes:
        ax.plot(grid, grid, color=MUTED, lw=1, ls="--", label="No skill")
    axes[0].set_title("ROC, test split", fontsize=11)
    axes[1].set_xscale("log")
    lo = min(config.FPR_TARGETS) / 10
    axes[1].set_xlim(lo, 1)
    for target in config.FPR_TARGETS:
        axes[1].axvline(target, color=MUTED, lw=1, ls="--")
        axes[1].text(target, 0.98, f" FPR {target:.0%}", color=MUTED, fontsize=8, va="top")
    axes[1].set_title("Low-FPR region (log scale), test split", fontsize=11)
    for ax in axes:
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("Recall (true positive rate)")
        ax.set_ylim(0, 1)
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "roc_low_fpr.png")


def plot_temporal_drift(parts: dict[str, pd.DataFrame], monthly: pd.DataFrame, selected: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for split, frame in parts.items():
        month = frame["date"].dt.to_period("M").dt.to_timestamp()
        rate = frame.groupby(month)[config.TARGET].mean()
        start, end = frame["date"].min(), frame["date"].max()
        for ax in axes:
            ax.axvspan(start, end, color=SPLIT_FILL[split], zorder=0)
        axes[0].text(start + (end - start) / 2, 1.0, split, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=9, color=MUTED)
        axes[0].plot(rate.index, rate.values * 100, color=TEXT, lw=1.8, marker="o", ms=3)
    axes[0].set_ylabel("Ransomware rows (%)")
    axes[0].set_title("Monthly ransomware share over the labelled window", fontsize=11, pad=16)

    for model in monthly["model"].unique():
        sub = monthly[monthly["model"] == model].copy()
        sub["month_ts"] = pd.PeriodIndex(sub["month"], freq="M").to_timestamp()
        st = MODEL_STYLE.get(model, {})
        for i, (_, part) in enumerate(sub.groupby("split", sort=False)):   # one segment per split
            axes[1].plot(part["month_ts"], part["pr_auc"], color=st.get("color"), marker="o", ms=4,
                         lw=2.4 if model == selected else 1.6,
                         label=label_for(model, selected) if i == 0 else None)
    axes[1].set_ylabel("Monthly PR-AUC")
    axes[1].set_title("Monthly PR-AUC on validation and test (models fitted on train only)", fontsize=11)
    axes[1].set_ylim(0, None)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes:
        style_axes(ax)
    save(fig, "temporal_drift.png")


def plot_feature_importance(importance: pd.DataFrame, coefficients: pd.DataFrame, selected: str) -> None:
    models = list(importance["model"].unique())
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(5 * (len(models) + 1), 5.2))
    for ax, model in zip(axes, models):
        sub = importance[importance["model"] == model].sort_values("importance_mean")
        ax.barh(sub["feature"], sub["importance_mean"], xerr=sub["importance_std"],
                color=MODEL_STYLE.get(model, {}).get("color"), height=0.6, edgecolor="white",
                error_kw={"ecolor": MUTED, "lw": 1})
        ax.set_title(f"{MODEL_STYLE.get(model, {}).get('label', model)}"
                     f"{' - selected' if model == selected else ''}\npermutation importance", fontsize=10)
        ax.set_xlabel("Drop in validation PR-AUC")
        style_axes(ax)
    sub = coefficients.sort_values("abs_coefficient")
    colors = np.where(sub["coefficient"] > 0, "#ec4647", "#257de0")
    axes[-1].barh(sub["feature"], sub["coefficient"], color=colors, height=0.6, edgecolor="white")
    axes[-1].axvline(0, color=MUTED, lw=1)
    axes[-1].set_title(f"{MODEL_STYLE['logreg_balanced']['label']}\nstandardised coefficients "
                       "(red = towards ransomware)", fontsize=10)
    axes[-1].set_xlabel("Coefficient")
    style_axes(axes[-1])
    fig.tight_layout()
    save(fig, "feature_importance.png")


def plot_family_recall(per_family: pd.DataFrame, selected: str) -> None:
    key = [c for c in per_family.columns if c.startswith("recall_fpr_")][0]
    data = per_family.sort_values("n_rows", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.42 * len(data) + 1.5)))
    y = np.arange(len(data))
    seen = data["seen_in_train"].to_numpy()
    ax.barh(y + 0.2, data["recall_max_f1"], height=0.38, color="#257de0", edgecolor="white",
            label="Recall at max-F1 threshold")
    ax.barh(y - 0.2, data[key], height=0.38, color="#f47230", edgecolor="white",
            label=f"Recall at {min(config.FPR_TARGETS):.0%}-FPR threshold")
    labels = [f"{lab}  (n={n:,}{'' if s else ', UNSEEN in train'})"
              for lab, n, s in zip(data["label"], data["n_rows"], seen)]
    ax.set_yticks(y, labels, fontsize=9)
    for tick, is_seen in zip(ax.get_yticklabels(), seen):
        tick.set_fontweight("normal" if is_seen else "bold")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of the family's test rows flagged")
    ax.set_title(f"Test recall per ransomware family ({MODEL_STYLE.get(selected, {}).get('label', selected)}; "
                 "thresholds chosen on validation)", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    style_axes(ax)
    save(fig, "family_recall.png")


def plot_alert_budget(topk: pd.DataFrame, selected: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for model in topk["model"].unique():
        sub = topk[topk["model"] == model].sort_values("k")
        st = MODEL_STYLE.get(model, {})
        for ax, col in zip(axes, ("precision_at_k", "recall_at_k")):
            ax.plot(sub["k"], sub[col], color=st.get("color"), ls=st.get("ls", "-"), marker="o", ms=5,
                    lw=2.4 if model == selected else 1.6, label=label_for(model, selected))
    axes[0].set_title("Precision of the top-K test alerts", fontsize=11)
    axes[1].set_title("Share of test ransomware caught in the top-K", fontsize=11)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Alert budget K (rows reviewed over the test period)")
        ax.set_ylim(0, None)
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, "alert_budget.png")


def main() -> None:
    configure_logging()
    selection = load_json(config.METRICS_DIR / "model_selection.json")
    selected = selection["selected_model"]
    with timed("Loading data"):
        cols = ["date", config.TARGET]
        parts = {name: load_split(path)[cols] for name, path in
                 (("train", config.TRAIN_PATH), ("val", config.VAL_PATH), ("test", config.TEST_PATH))}
        scores = {s: load_scores(s, config.SCORES_PATHS) for s in ("val", "test")}
    ys = {s: parts[s][config.TARGET].to_numpy() for s in ("val", "test")}
    metrics_dir = config.METRICS_DIR
    with timed("Figures"):
        plot_pr_curves(ys, scores, selected)
        plot_roc(ys, scores, selected)
        plot_temporal_drift(parts, pd.read_csv(metrics_dir / "monthly_metrics.csv"), selected)
        plot_feature_importance(pd.read_csv(metrics_dir / "feature_importance.csv"),
                                pd.read_csv(metrics_dir / "logreg_coefficients.csv"), selected)
        plot_family_recall(pd.read_csv(metrics_dir / "error_by_family.csv"), selected)
        plot_alert_budget(pd.read_csv(metrics_dir / "alert_budget_topk.csv"), selected)


if __name__ == "__main__":
    main()
