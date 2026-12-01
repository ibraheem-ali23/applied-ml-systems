"""Load, clean and validate the Walmart weekly sales data (store level).

Steps
  1. Parse dates strictly (ISO ``YYYY-MM-DD``, falling back to ``DD-MM-YYYY``).
  2. Aggregate department sales to total weekly sales per store.
  3. Join the store features and store metadata (one-to-one / many-to-one only).
  4. Handle missing values: markdowns -> 0 plus an availability flag;
     temperature / fuel price / CPI / unemployment -> forward fill within each
     store (uses past values only, never backward fill).
  5. Run temporal sanity checks (no duplicates, Friday weeks, no gaps, same
     date range for every store, no missing values left).

Run:
    python task-02-sales-forecasting\\src\\data_loader.py
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

CLEANING_REPORT_PATH = config.METRICS_DIR / "data_cleaning_report.json"

SALES_RENAMES = {
    "Store": "store",
    "Dept": "dept",
    "Date": "date",
    "Weekly_Sales": "weekly_sales",
    "IsHoliday": "is_holiday",
}
FEATURES_RENAMES = {
    "Store": "store",
    "Date": "date",
    "Temperature": "temperature",
    "Fuel_Price": "fuel_price",
    "MarkDown1": "markdown1",
    "MarkDown2": "markdown2",
    "MarkDown3": "markdown3",
    "MarkDown4": "markdown4",
    "MarkDown5": "markdown5",
    "CPI": "cpi",
    "Unemployment": "unemployment",
    "IsHoliday": "is_holiday",
}
STORES_RENAMES = {"Store": "store", "Type": "type", "Size": "size"}


# --------------------------------------------------------------------------- #
# Reading & parsing
# --------------------------------------------------------------------------- #
def read_raw_tables() -> dict[str, pd.DataFrame]:
    """Read the three raw CSV files, with a clear message if any is missing."""
    missing = [name for name in config.RAW_FILES.values() if not (config.DATA_RAW_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {config.DATA_RAW_DIR}. Download the 'Walmart Sales Forecast' dataset "
            "from Kaggle and extract train.csv, features.csv and stores.csv into that folder."
        )
    return {key: pd.read_csv(config.DATA_RAW_DIR / filename) for key, filename in config.RAW_FILES.items()}


def _rename_and_check(frame: pd.DataFrame, renames: dict[str, str], table_name: str) -> pd.DataFrame:
    absent = [column for column in renames if column not in frame.columns]
    if absent:
        raise ValueError(f"{table_name}: missing expected columns {absent}. Found: {list(frame.columns)}")
    return frame.rename(columns=renames)[list(renames.values())]


def parse_dates(series: pd.Series) -> pd.Series:
    """Strict date parsing: no silent coercion to NaT."""
    for date_format in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return pd.to_datetime(series, format=date_format, errors="raise")
        except (ValueError, TypeError):
            continue
    raise ValueError("Unrecognised date format (expected YYYY-MM-DD or DD-MM-YYYY).")


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def aggregate_store_sales(sales_raw: pd.DataFrame) -> pd.DataFrame:
    """Total weekly sales per store (department rows summed)."""
    sales = _rename_and_check(sales_raw, SALES_RENAMES, "train.csv")
    sales["date"] = parse_dates(sales["date"])
    sales["is_holiday"] = sales["is_holiday"].astype(bool)
    return sales.groupby(["store", "date"], as_index=False).agg(
        weekly_sales=("weekly_sales", "sum"),
        n_departments=("dept", "nunique"),
        is_holiday=("is_holiday", "max"),
    )


def prepare_features_table(features_raw: pd.DataFrame) -> pd.DataFrame:
    features = _rename_and_check(features_raw, FEATURES_RENAMES, "features.csv")
    features["date"] = parse_dates(features["date"])
    features["is_holiday"] = features["is_holiday"].astype(bool)
    return features


def merge_tables(
    store_sales: pd.DataFrame,
    features: pd.DataFrame,
    stores_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Left-join features and store metadata onto the sales table; row count must not change."""
    stores = _rename_and_check(stores_raw, STORES_RENAMES, "stores.csv")
    n_before = len(store_sales)

    merged = store_sales.merge(
        features,
        on=["store", "date"],
        how="left",
        suffixes=("", "_features"),
        validate="one_to_one",
        indicator=True,
    )
    unmatched = int((merged["_merge"] == "left_only").sum())
    if unmatched:
        raise ValueError(f"{unmatched} store-weeks have no row in features.csv.")
    holiday_mismatch = int((merged["is_holiday"] != merged["is_holiday_features"]).sum())
    merged = merged.drop(columns=["_merge", "is_holiday_features"])

    merged = merged.merge(stores, on="store", how="left", validate="many_to_one")
    if merged["type"].isna().any():
        raise ValueError("Some stores are missing from stores.csv.")
    if len(merged) != n_before:
        raise ValueError("Row count changed during merge.")
    return merged, {"holiday_flag_mismatches_sales_vs_features": holiday_mismatch}


def handle_missing_values(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Markdowns -> 0 + availability flag; other exogenous columns -> past-only forward fill."""
    data = frame.sort_values(["store", "date"]).reset_index(drop=True).copy()
    info: dict = {}

    markdown_missing = {column: round(float(data[column].isna().mean()), 4) for column in config.MARKDOWN_COLUMNS}
    has_markdown = data[config.MARKDOWN_COLUMNS].notna().any(axis=1)
    markdown_start = data.loc[has_markdown, "date"].min() if has_markdown.any() else None
    data["markdown_data_available"] = 0 if markdown_start is None else (data["date"] >= markdown_start).astype(int)
    data[config.MARKDOWN_COLUMNS] = data[config.MARKDOWN_COLUMNS].fillna(0.0)
    info["markdown_missing_rate_before_fill"] = markdown_missing
    info["markdown_data_starts"] = None if markdown_start is None else markdown_start.strftime("%Y-%m-%d")
    info["negative_markdown_values"] = int((data[config.MARKDOWN_COLUMNS] < 0).sum().sum())

    info["exogenous_missing_before_ffill"] = {
        column: int(data[column].isna().sum()) for column in config.EXOGENOUS_COLUMNS
    }
    data[config.EXOGENOUS_COLUMNS] = data.groupby("store")[config.EXOGENOUS_COLUMNS].ffill()
    remaining = {column: int(data[column].isna().sum()) for column in config.EXOGENOUS_COLUMNS}
    if any(remaining.values()):
        raise ValueError(f"Missing exogenous values remain after forward fill (no earlier value to carry): {remaining}")
    return data, info


# --------------------------------------------------------------------------- #
# Temporal sanity checks
# --------------------------------------------------------------------------- #
def run_temporal_checks(frame: pd.DataFrame) -> tuple[dict, dict]:
    """Return (critical_checks, informational_checks). Critical checks must all be True."""
    gaps = frame.groupby("store")["date"].diff().dropna()
    per_store = frame.groupby("store")["date"].agg(["min", "max", "count"])
    weekdays = frame["date"].dt.weekday.unique()

    critical = {
        "no_duplicate_store_date": not bool(frame.duplicated(["store", "date"]).any()),
        "sorted_by_store_then_date": bool(frame.equals(frame.sort_values(["store", "date"]).reset_index(drop=True))),
        "all_weeks_end_on_friday": bool(len(weekdays) == 1 and int(weekdays[0]) == config.WEEK_ENDING_WEEKDAY),
        "no_gaps_exactly_7_days_apart": bool((gaps == pd.Timedelta(days=config.FORECAST_STEP_DAYS)).all()),
        "same_date_range_for_every_store": bool((per_store.nunique() == 1).all()),
        "no_missing_values": not bool(frame.isna().any().any()),
    }

    known = {pd.Timestamp(day) for days in config.HOLIDAY_DATES.values() for day in days}
    in_range = {day for day in known if frame["date"].min() <= day <= frame["date"].max()}
    flagged = set(frame.loc[frame["is_holiday"], "date"].unique())
    informational = {
        "holiday_flags_match_walmart_calendar": bool(flagged == in_range),
        "holiday_weeks_in_range": sorted(day.strftime("%Y-%m-%d") for day in flagged),
        "negative_weekly_sales_rows": int((frame["weekly_sales"] < 0).sum()),
        "zero_weekly_sales_rows": int((frame["weekly_sales"] == 0).sum()),
        "departments_per_store_week_min": int(frame["n_departments"].min()),
        "departments_per_store_week_max": int(frame["n_departments"].max()),
    }
    return critical, informational


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_clean_dataset(save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean the raw tables into one store-week table and validate it."""
    raw = read_raw_tables()
    store_sales = aggregate_store_sales(raw["sales"])
    features = prepare_features_table(raw["features"])
    merged, merge_info = merge_tables(store_sales, features, raw["stores"])
    clean, missing_info = handle_missing_values(merged)

    critical, informational = run_temporal_checks(clean)
    failed = [name for name, passed in critical.items() if not passed]
    if failed:
        raise ValueError(f"Temporal sanity checks failed: {failed}")

    report = {
        "forecasting_level": "store (department sales summed per store-week)",
        "rows": int(len(clean)),
        "stores": int(clean["store"].nunique()),
        "weeks": int(clean["date"].nunique()),
        "date_min": clean["date"].min().strftime("%Y-%m-%d"),
        "date_max": clean["date"].max().strftime("%Y-%m-%d"),
        "week_ending_weekday": clean["date"].dt.day_name().iloc[0],
        "critical_checks": critical,
        "informational_checks": informational,
        "merge": merge_info,
        "missing_values": missing_info,
        "notes": [
            "Dates parsed strictly; no silent coercion.",
            "Department rows are summed to store-week totals; n_departments is kept for auditing only (not a feature).",
            "Markdown columns: NaN -> 0 plus markdown_data_available flag (markdown data only exists from a start date).",
            "Temperature / fuel price / CPI / unemployment: forward fill within store (past values only).",
            "test.csv is not used because it has no Weekly_Sales.",
        ],
    }
    if save:
        config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        clean.to_csv(config.CLEAN_DATA_PATH, index=False)
        save_json(report, CLEANING_REPORT_PATH)
        logger.info("Saved cleaned data and report to %s", config.TASK_DIR)
    return clean, report


def load_clean_data(force_rebuild: bool = False) -> pd.DataFrame:
    """Return the cleaned store-week table, building it on first use."""
    if not force_rebuild and config.CLEAN_DATA_PATH.exists():
        return pd.read_csv(config.CLEAN_DATA_PATH, parse_dates=[config.DATE_COLUMN])
    clean, _ = build_clean_dataset()
    return clean


def main() -> None:
    configure_logging()
    _, report = build_clean_dataset()

    print("\n=== Cleaning summary ===")
    print(f"rows={report['rows']} | stores={report['stores']} | weeks={report['weeks']}")
    print(f"date range: {report['date_min']} -> {report['date_max']} ({report['week_ending_weekday']} weeks)")
    print("\nCritical temporal checks:")
    for name, passed in report["critical_checks"].items():
        print(f"  {name}: {passed}")
    info = report["informational_checks"]
    print(f"\nholiday weeks in range ({len(info['holiday_weeks_in_range'])}): {info['holiday_weeks_in_range']}")
    print(f"holiday flags match Walmart calendar: {info['holiday_flags_match_walmart_calendar']}")
    print(f"negative / zero weekly sales rows: {info['negative_weekly_sales_rows']} / {info['zero_weekly_sales_rows']}")
    print(f"departments per store-week: {info['departments_per_store_week_min']}..{info['departments_per_store_week_max']}")
    missing = report["missing_values"]
    print(f"\nmarkdown data starts: {missing['markdown_data_starts']}")
    print(f"markdown missing rate before fill: {missing['markdown_missing_rate_before_fill']}")
    print(f"exogenous missing before forward fill: {missing['exogenous_missing_before_ffill']}")
    print(f"\nReport saved to: {CLEANING_REPORT_PATH}")


if __name__ == "__main__":
    main()