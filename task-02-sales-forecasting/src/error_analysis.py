"""Error and segment diagnostics on the held-out TEST weeks.

Compares the best ML model with the best baseline (both selected on the validation
weeks, see ml_summary.json) across store type, store size group, holiday vs
non-holiday weeks, holiday name and calendar month, plus per-store errors and the
largest individual misses.

Outputs (reports/metrics/): error_segments.csv, error_by_store.csv,
error_worst_cases.csv, error_analysis_summary.json

Run (after train_models.py):
    python task-02-sales-forecasting\\src\\error_analysis.py
"""

from __future__ import annotations

import json
import logging

import pandas as pd

import config
from data_loader import load_clean_data
from forecasting import load_predictions
from metrics import add_week_type, forecast_metrics
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

LOW_SAMPLE_ROWS = 100
SEGMENT_COLUMNS = ["store_type", "size_group", "week_type", "holiday_name", "month"]
SIZE_LABELS = ["small", "medium", "large"]

SEGMENTS_PATH = config.METRICS_DIR / "error_segments.csv"
STORES_PATH = config.METRICS_DIR / "error_by_store.csv"
WORST_CASES_PATH = config.METRICS_DIR / "error_worst_cases.csv"
SUMMARY_PATH = config.METRICS_DIR / "error_analysis_summary.json"


def load_selected_models() -> tuple[str, str]:
    """Names of the best ML model and the best baseline (both chosen on validation)."""
    path = config.METRICS_DIR / "ml_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run train_models.py first.")
    with path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    return summary["best_ml"]["model"], summary["best_baseline"]["model"]


def build_test_frame(ml_model: str, baseline_model: str) -> tuple[pd.DataFrame, dict]:
    """One row per store-week of the test split with both forecasts and segment labels."""
    ml = load_predictions(ml_model)
    baseline = load_predictions(baseline_model)
    ml = ml[ml["split"] == "test"]
    baseline = baseline[baseline["split"] == "test"]

    merged = (
        ml[[config.STORE_COLUMN, config.DATE_COLUMN, config.TARGET_COLUMN, "is_holiday", "prediction"]]
        .rename(columns={"prediction": "ml_forecast"})
        .merge(
            baseline[[config.STORE_COLUMN, config.DATE_COLUMN, "prediction"]].rename(columns={"prediction": "baseline_forecast"}),
            on=[config.STORE_COLUMN, config.DATE_COLUMN],
            validate="one_to_one",
        )
    )

    stores = load_clean_data()[[config.STORE_COLUMN, "type", "size"]].drop_duplicates(config.STORE_COLUMN).reset_index(drop=True)
    stores["size_group"] = pd.qcut(stores["size"].rank(method="first"), 3, labels=SIZE_LABELS).astype(str)
    size_ranges = {
        label: [int(group["size"].min()), int(group["size"].max())] for label, group in stores.groupby("size_group")
    }
    merged = merged.merge(stores, on=config.STORE_COLUMN, how="left", validate="many_to_one").rename(columns={"type": "store_type"})

    date_to_holiday = {pd.Timestamp(day): name for name, days in config.HOLIDAY_DATES.items() for day in days}
    merged["holiday_name"] = merged[config.DATE_COLUMN].map(date_to_holiday).fillna("none")
    merged["month"] = merged[config.DATE_COLUMN].dt.strftime("%Y-%m")
    merged = add_week_type(merged)
    merged["ml_error"] = merged["ml_forecast"] - merged[config.TARGET_COLUMN]
    merged["ml_pct_error"] = 100 * merged["ml_error"] / merged[config.TARGET_COLUMN]
    return merged, size_ranges


def compare_rows(part: pd.DataFrame) -> dict:
    """ML vs baseline metrics for one group of store-weeks."""
    actual = part[config.TARGET_COLUMN]
    ml = forecast_metrics(actual, part["ml_forecast"])
    baseline = forecast_metrics(actual, part["baseline_forecast"])
    ml_wins = (part["ml_forecast"] - actual).abs() < (part["baseline_forecast"] - actual).abs()
    improvement = 100 * (baseline["wape"] - ml["wape"]) / baseline["wape"] if baseline["wape"] else float("nan")
    return {
        "n": ml["n"],
        "ml_mae": ml["mae"],
        "ml_wape": ml["wape"],
        "ml_bias_pct": ml["bias_pct"],
        "baseline_mae": baseline["mae"],
        "baseline_wape": baseline["wape"],
        "baseline_bias_pct": baseline["bias_pct"],
        "ml_win_rate_pct": round(float(100 * ml_wins.mean()), 2),
        "ml_wape_improvement_pct": round(float(improvement), 2),
        "low_sample": bool(ml["n"] < LOW_SAMPLE_ROWS),
    }


def segment_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = [{"segment": "overall", "value": "all test rows", **compare_rows(frame)}]
    for column in SEGMENT_COLUMNS:
        for value, part in frame.groupby(column, sort=True):
            rows.append({"segment": column, "value": str(value), **compare_rows(part)})
    return pd.DataFrame(rows)


def store_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for store, part in frame.groupby(config.STORE_COLUMN, sort=True):
        rows.append(
            {
                "store": store,
                "store_type": part["store_type"].iloc[0],
                "store_size": int(part["size"].iloc[0]),
                "size_group": part["size_group"].iloc[0],
                **compare_rows(part),
            }
        )
    return pd.DataFrame(rows).drop(columns="low_sample").sort_values("ml_wape", ascending=False).reset_index(drop=True)


def worst_cases(frame: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Largest absolute misses of the ML model (in USD)."""
    cases = frame.assign(abs_error=frame["ml_error"].abs()).nlargest(top_k, "abs_error")
    table = cases[
        [config.STORE_COLUMN, config.DATE_COLUMN, "week_type", "holiday_name", config.TARGET_COLUMN, "ml_forecast", "baseline_forecast", "ml_error", "ml_pct_error"]
    ].copy()
    table[config.DATE_COLUMN] = table[config.DATE_COLUMN].dt.strftime("%Y-%m-%d")
    return table.round(2).reset_index(drop=True)


def _describe_group(row: pd.Series) -> dict:
    return {"value": row["value"], "ml_wape": float(row["ml_wape"]), "n": int(row["n"]), "low_sample": bool(row["low_sample"])}


def segment_extremes(segments: pd.DataFrame) -> dict:
    """Best and worst group (by ML WAPE) inside each segment type."""
    extremes = {}
    for column in SEGMENT_COLUMNS:
        subset = segments[segments["segment"] == column].sort_values("ml_wape")
        if subset.empty:
            continue
        extremes[column] = {"best": _describe_group(subset.iloc[0]), "worst": _describe_group(subset.iloc[-1])}
    return extremes


def main() -> None:
    configure_logging()
    ml_model, baseline_model = load_selected_models()
    frame, size_ranges = build_test_frame(ml_model, baseline_model)

    segments = segment_table(frame)
    by_store = store_table(frame)
    cases = worst_cases(frame)

    abs_pct = frame["ml_pct_error"].abs()
    overall = segments[segments["segment"] == "overall"].iloc[0]
    summary = {
        "split": "test",
        "models": {"ml": ml_model, "baseline": baseline_model},
        "rows": int(len(frame)),
        "stores": int(frame[config.STORE_COLUMN].nunique()),
        "weeks": int(frame[config.DATE_COLUMN].nunique()),
        "overall": {
            key: (bool(overall[key]) if key == "low_sample" else float(overall[key]))
            for key in ("ml_wape", "baseline_wape", "ml_bias_pct", "ml_win_rate_pct", "ml_wape_improvement_pct")
        },
        "ml_abs_pct_error": {
            "median": round(float(abs_pct.median()), 3),
            "p90": round(float(abs_pct.quantile(0.90)), 3),
            "p95": round(float(abs_pct.quantile(0.95)), 3),
            "p99": round(float(abs_pct.quantile(0.99)), 3),
            "max": round(float(abs_pct.max()), 3),
            "share_over_10pct": round(float(100 * (abs_pct > 10).mean()), 2),
            "share_over_20pct": round(float(100 * (abs_pct > 20).mean()), 2),
        },
        "size_group_ranges": size_ranges,
        "holiday_rows": int((frame["week_type"] == "holiday").sum()),
        "holidays_in_test": sorted(name for name in frame["holiday_name"].unique() if name != "none"),
        "segment_extremes_by_ml_wape": segment_extremes(segments),
        "worst_stores_by_ml_wape": by_store.head(5)[["store", "store_type", "store_size", "ml_wape", "baseline_wape"]].to_dict("records"),
        "low_sample_threshold_rows": LOW_SAMPLE_ROWS,
    }

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    segments.to_csv(SEGMENTS_PATH, index=False)
    by_store.to_csv(STORES_PATH, index=False)
    cases.to_csv(WORST_CASES_PATH, index=False)
    save_json(summary, SUMMARY_PATH)

    show = ["value", "n", "ml_wape", "baseline_wape", "ml_wape_improvement_pct", "ml_bias_pct", "ml_win_rate_pct", "low_sample"]
    print(f"\n=== Test-set error analysis: {ml_model} (ML) vs {baseline_model} (baseline) ===")
    print(f"rows={summary['rows']} stores={summary['stores']} weeks={summary['weeks']} | holiday rows={summary['holiday_rows']}")
    print(f"overall: {summary['overall']}")
    print(f"abs % error of the ML model: {summary['ml_abs_pct_error']}")
    for column in ["overall"] + SEGMENT_COLUMNS:
        print(f"\n--- segment: {column} ---")
        print(segments[segments["segment"] == column][show].to_string(index=False))
    print("\n--- worst 5 stores by ML WAPE ---")
    print(by_store.head(5)[["store", "store_type", "store_size", "n", "ml_wape", "baseline_wape"]].to_string(index=False))
    print("\n--- largest 5 misses of the ML model ---")
    print(cases.head(5).to_string(index=False))
    print(f"\nSaved error analysis to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()