"""Diagnostic charts for the forecasting models, saved to reports/figures/.

Run (after baselines.py and train_models.py):
    python task-02-sales-forecasting\\src\\visualize.py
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

import config  # noqa: E402
from forecasting import load_predictions  # noqa: E402
from utils import configure_logging  # noqa: E402

logger = logging.getLogger(__name__)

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

SEASONAL_NAIVE = "seasonal_naive_lag52"


def _read_metrics_csv(filename: str) -> pd.DataFrame:
    path = config.METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run baselines.py and train_models.py first.")
    return pd.read_csv(path)


def _read_summary() -> dict:
    path = config.METRICS_DIR / "ml_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run train_models.py first.")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _save(fig: plt.Figure, filename: str) -> Path:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path.name)
    return path


def _test_predictions(model: str) -> pd.DataFrame:
    predictions = load_predictions(model)
    return predictions[predictions["split"] == "test"].reset_index(drop=True)


def _mark_holiday_weeks(ax: plt.Axes, holiday_dates: list[pd.Timestamp]) -> None:
    for index, day in enumerate(holiday_dates):
        ax.axvspan(day - pd.Timedelta(days=3), day + pd.Timedelta(days=3), color="gold", alpha=0.35, label="holiday week" if index == 0 else None)


def plot_actual_vs_predicted(best_ml: str, best_baseline: str) -> Path:
    ml = _test_predictions(best_ml)
    baseline = _test_predictions(best_baseline)
    seasonal = _test_predictions(SEASONAL_NAIVE)
    holiday_dates = sorted(ml.loc[ml["is_holiday"] == 1, config.DATE_COLUMN].unique())

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    series = {
        "Actual": ml.groupby(config.DATE_COLUMN)[config.TARGET_COLUMN].sum(),
        f"{best_ml} (best ML)": ml.groupby(config.DATE_COLUMN)["prediction"].sum(),
        f"{best_baseline} (best baseline)": baseline.groupby(config.DATE_COLUMN)["prediction"].sum(),
    }
    if best_baseline != SEASONAL_NAIVE:
        series[SEASONAL_NAIVE] = seasonal.groupby(config.DATE_COLUMN)["prediction"].sum()
    totals = pd.DataFrame(series)
    ax = axes[0, 0]
    ax.plot(totals.index, totals["Actual"], color="black", linewidth=2, label="Actual")
    for column, style in zip(totals.columns[1:], ["-", "--", ":"]):
        ax.plot(totals.index, totals[column], style, linewidth=1.5, label=column)
    _mark_holiday_weeks(ax, [pd.Timestamp(day) for day in holiday_dates])
    ax.set_title("All stores combined (test weeks)")
    ax.set_ylabel("Total weekly sales")
    ax.legend(fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    store_means = ml.groupby(config.STORE_COLUMN)[config.TARGET_COLUMN].mean().sort_values()
    chosen = {"largest": store_means.index[-1], "median": store_means.index[len(store_means) // 2], "smallest": store_means.index[0]}
    for ax, (label, store) in zip([axes[0, 1], axes[1, 0], axes[1, 1]], chosen.items()):
        store_ml = ml[ml[config.STORE_COLUMN] == store].sort_values(config.DATE_COLUMN)
        store_baseline = baseline[baseline[config.STORE_COLUMN] == store].sort_values(config.DATE_COLUMN)
        ax.plot(store_ml[config.DATE_COLUMN], store_ml[config.TARGET_COLUMN], color="black", linewidth=2, label="Actual")
        ax.plot(store_ml[config.DATE_COLUMN], store_ml["prediction"], "-", label=best_ml)
        ax.plot(store_baseline[config.DATE_COLUMN], store_baseline["prediction"], "--", label=best_baseline)
        _mark_holiday_weeks(ax, [pd.Timestamp(day) for day in holiday_dates])
        ax.set_title(f"Store {store} ({label} by mean sales)")
        ax.legend(fontsize=7)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    return _save(fig, "actual_vs_predicted_test.png")


def plot_model_comparison() -> Path:
    comparison = _read_metrics_csv("model_comparison.csv")
    pivot = comparison.pivot(index="model", columns="split", values="wape").sort_values("validation")
    family = comparison.drop_duplicates("model").set_index("model")["family"]

    x = np.arange(len(pivot))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars_validation = ax.bar(x - width / 2, pivot["validation"], width, label="Validation", color="steelblue")
    bars_test = ax.bar(x + width / 2, pivot["test"], width, label="Test", color="darkorange")
    ax.bar_label(bars_validation, fmt="%.1f", fontsize=7, padding=2)
    ax.bar_label(bars_test, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{model}\n[{family[model]}]" for model in pivot.index], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("WAPE (%) - lower is better")
    ax.set_title("Forecast error by model (chronological validation and held-out test weeks)")
    ax.legend()
    return _save(fig, "model_comparison.png")


def plot_residual_diagnostics(best_ml: str) -> Path:
    test = _test_predictions(best_ml)
    test["error"] = test["prediction"] - test[config.TARGET_COLUMN]
    test["pct_error"] = 100 * test["error"] / test[config.TARGET_COLUMN]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    ax.hist(test["pct_error"].clip(-30, 30), bins=40, color="steelblue", edgecolor="white")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Percentage error (clipped to +/-30%)")
    ax.set_xlabel("(forecast - actual) / actual, %")

    ax = axes[0, 1]
    ax.scatter(test[config.TARGET_COLUMN], test["prediction"], s=12, alpha=0.5)
    limits = [test[config.TARGET_COLUMN].min(), test[config.TARGET_COLUMN].max()]
    ax.plot(limits, limits, color="black", linestyle="--", linewidth=1)
    ax.set_title("Forecast vs actual (test)")
    ax.set_xlabel("Actual weekly sales")
    ax.set_ylabel("Forecast")

    ax = axes[1, 0]
    weekly = test.groupby(config.DATE_COLUMN).agg(mean_pct_error=("pct_error", "mean"), holiday=("is_holiday", "max"))
    ax.plot(weekly.index, weekly["mean_pct_error"], marker="o", markersize=3)
    holiday_weeks = weekly[weekly["holiday"] == 1]
    ax.scatter(holiday_weeks.index, holiday_weeks["mean_pct_error"], color="gold", edgecolor="black", zorder=3, label="holiday week")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Mean percentage error per week (bias over time)")
    ax.set_ylabel("%")
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    ax = axes[1, 1]
    store_abs_error = test["error"].abs().groupby(test[config.STORE_COLUMN]).sum()
    store_abs_actual = test[config.TARGET_COLUMN].abs().groupby(test[config.STORE_COLUMN]).sum()
    by_store = (100 * store_abs_error / store_abs_actual).sort_values(ascending=False)
    ax.bar(range(len(by_store)), by_store.to_numpy(), color="steelblue")
    ax.set_xticks(range(len(by_store)))
    ax.set_xticklabels(by_store.index.astype(str), rotation=90, fontsize=6)
    ax.set_title("WAPE per store (test)")
    ax.set_xlabel("Store")
    ax.set_ylabel("WAPE (%)")

    fig.suptitle(f"Residual diagnostics: {best_ml}", y=1.0)
    return _save(fig, "residual_diagnostics.png")


def plot_holiday_performance() -> Path:
    breakdown = _read_metrics_csv("holiday_breakdown.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, split in zip(axes, ("validation", "test")):
        subset = breakdown[breakdown["split"] == split]
        pivot = subset.pivot(index="model", columns="week_type", values="wape").sort_values("non_holiday")
        x = np.arange(len(pivot))
        width = 0.38
        bars_normal = ax.bar(x - width / 2, pivot["non_holiday"], width, label="Non-holiday weeks", color="steelblue")
        bars_holiday = ax.bar(x + width / 2, pivot["holiday"], width, label="Holiday weeks", color="gold", edgecolor="black")
        ax.bar_label(bars_normal, fmt="%.1f", fontsize=7, padding=2)
        ax.bar_label(bars_holiday, fmt="%.1f", fontsize=7, padding=2)
        n_holiday = int(subset[subset["week_type"] == "holiday"]["n"].iloc[0])
        ax.set_title(f"{split.capitalize()} (holiday rows: n={n_holiday})")
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("WAPE (%)")
        ax.legend(fontsize=8)
    fig.suptitle("Holiday vs non-holiday error (few holiday weeks: read with caution)", y=1.0)
    return _save(fig, "holiday_performance.png")


def plot_feature_importance(model_name: str, top_k: int = 15) -> Path:
    importance = _read_metrics_csv("feature_importance.csv").head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(importance["feature"], importance["importance_mean"], xerr=importance["importance_std"], color="steelblue")
    ax.set_xlabel("Increase in MAE when the feature is shuffled (validation weeks)")
    ax.set_title(f"Permutation importance: {model_name}")
    return _save(fig, "feature_importance.png")


def main() -> None:
    configure_logging()
    summary = _read_summary()
    best_ml = summary["best_ml"]["model"]
    best_baseline = summary["best_baseline"]["model"]
    paths = [
        plot_actual_vs_predicted(best_ml, best_baseline),
        plot_model_comparison(),
        plot_residual_diagnostics(best_ml),
        plot_holiday_performance(),
        plot_feature_importance(summary["importance_model"]),
    ]
    print(f"\nBest ML model: {best_ml} | best baseline: {best_baseline}")
    print("=== Figures saved ===")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()