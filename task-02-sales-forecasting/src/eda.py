"""Time-series EDA on the TRAINING weeks only (validation/test stay unseen).

Outputs (reports/metrics/)
  * eda_total_weekly_sales.csv, eda_store_summary.csv
  * eda_holiday_effect.csv, eda_autocorrelation.csv, eda_summary.json

The holiday lift compares a holiday week with its two weeks before and after.
That centred comparison is descriptive only and is NOT used as a model feature.

Run:
    python task-02-sales-forecasting\\src\\eda.py
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from data_loader import load_clean_data
from split import chronological_split
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

AUTOCORRELATION_LAGS = [1, 2, 4, 13, 26, 52]


def total_weekly_sales(train: pd.DataFrame) -> pd.Series:
    return train.groupby(config.DATE_COLUMN)[config.TARGET_COLUMN].sum().sort_index()


def store_summary(train: pd.DataFrame) -> pd.DataFrame:
    table = train.groupby(config.STORE_COLUMN).agg(
        store_type=("type", "first"),
        store_size=("size", "first"),
        mean_weekly_sales=(config.TARGET_COLUMN, "mean"),
        std_weekly_sales=(config.TARGET_COLUMN, "std"),
        min_weekly_sales=(config.TARGET_COLUMN, "min"),
        max_weekly_sales=(config.TARGET_COLUMN, "max"),
    )
    table["cv"] = table["std_weekly_sales"] / table["mean_weekly_sales"]
    return table.round(3).reset_index()


def holiday_effect(totals: pd.Series) -> pd.DataFrame:
    """Total sales in each holiday week relative to the mean of the 2 weeks before and after."""
    neighbours = (totals.shift(1) + totals.shift(2) + totals.shift(-1) + totals.shift(-2)) / 4
    rows = []
    for name, days in config.HOLIDAY_DATES.items():
        for day in pd.to_datetime(days):
            if day in totals.index and pd.notna(neighbours.loc[day]):
                rows.append(
                    {
                        "holiday": name,
                        "week": day.strftime("%Y-%m-%d"),
                        "total_sales": float(totals.loc[day]),
                        "neighbour_mean": float(neighbours.loc[day]),
                        "lift_vs_neighbours": float(totals.loc[day] / neighbours.loc[day]),
                    }
                )
    return pd.DataFrame(rows).round(4)


def autocorrelation(totals: pd.Series) -> pd.DataFrame:
    rows = [{"lag_weeks": int(lag), "autocorrelation": round(float(totals.autocorr(lag=lag)), 4)} for lag in AUTOCORRELATION_LAGS if lag < len(totals) - 2]
    return pd.DataFrame(rows)


def main() -> None:
    configure_logging()
    clean = load_clean_data()
    splits, _ = chronological_split(clean)
    train = splits["train"]

    totals = total_weekly_sales(train)
    stores = store_summary(train)
    holidays = holiday_effect(totals)
    acf = autocorrelation(totals)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    totals.rename("total_weekly_sales").reset_index().to_csv(config.METRICS_DIR / "eda_total_weekly_sales.csv", index=False)
    stores.to_csv(config.METRICS_DIR / "eda_store_summary.csv", index=False)
    holidays.to_csv(config.METRICS_DIR / "eda_holiday_effect.csv", index=False)
    acf.to_csv(config.METRICS_DIR / "eda_autocorrelation.csv", index=False)

    type_means = train.groupby("type")[config.TARGET_COLUMN].mean().round(2).to_dict()
    holiday_means = train.groupby("is_holiday")[config.TARGET_COLUMN].mean().round(2)
    summary = {
        "period": {
            "start": train[config.DATE_COLUMN].min().strftime("%Y-%m-%d"),
            "end": train[config.DATE_COLUMN].max().strftime("%Y-%m-%d"),
            "weeks": int(train[config.DATE_COLUMN].nunique()),
            "stores": int(train[config.STORE_COLUMN].nunique()),
            "rows": int(len(train)),
        },
        "total_weekly_sales": {
            "mean": round(float(totals.mean()), 2),
            "std": round(float(totals.std()), 2),
            "min": round(float(totals.min()), 2),
            "max": round(float(totals.max()), 2),
            "max_week": totals.idxmax().strftime("%Y-%m-%d"),
        },
        "mean_store_week_sales_by_store_type": type_means,
        "mean_store_week_sales_holiday_vs_normal": {
            "holiday": float(holiday_means.get(True, float("nan"))),
            "normal": float(holiday_means.get(False, float("nan"))),
        },
        "holiday_lift_by_type": holidays.groupby("holiday")["lift_vs_neighbours"].mean().round(4).to_dict(),
        "autocorrelation_total_sales": {int(row.lag_weeks): float(row.autocorrelation) for row in acf.itertuples()},
        "markdown_data_available_share_of_train_rows": round(float(train["markdown_data_available"].mean()), 4),
        "highest_mean_sales_stores": stores.nlargest(3, "mean_weekly_sales")["store"].tolist(),
        "lowest_mean_sales_stores": stores.nsmallest(3, "mean_weekly_sales")["store"].tolist(),
    }
    save_json(summary, config.METRICS_DIR / "eda_summary.json")

    print("\n=== EDA on the training weeks only ===")
    print(f"period: {summary['period']}")
    print(f"total weekly sales: {summary['total_weekly_sales']}")
    print(f"mean store-week sales by store type: {type_means}")
    print(f"mean store-week sales, holiday vs normal: {summary['mean_store_week_sales_holiday_vs_normal']}")
    print("\nHoliday lift vs surrounding weeks:")
    print(holidays.to_string(index=False))
    print("\nAutocorrelation of total weekly sales:")
    print(acf.to_string(index=False))
    print(f"\nSaved EDA outputs to: {config.METRICS_DIR}")


if __name__ == "__main__":
    main()