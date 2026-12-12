"""Load the BitcoinHeist CSV, validate its schema and audit the temporal label distribution.

Steps
  1. Locate ``data/raw/BitcoinHeistData.csv`` (optionally download the UCI zip with ``--download``).
  2. Read it with memory-efficient dtypes.
  3. Validate: required columns, missing values, value ranges, valid (year, day) dates,
     exact duplicate rows, duplicate (address, year, day) keys and addresses with
     conflicting labels.
  4. Clean: drop exact duplicate rows, build a calendar ``date`` from (year, day), map the
     binary target ``is_ransomware = (label != "white")`` while keeping ``label``, split the
     label into ``family_source`` (montreal / princeton / padua) and ``family``, and replace the
     address string by a 64-bit hash ``address_id`` (collision-checked) to save memory.
  5. Audit positives per year and per day, and the ransomware family mix.

Outputs
  reports/metrics/data_summary.json
  reports/metrics/yearly_distribution.csv
  reports/metrics/family_distribution.csv
  data/processed/bitcoinheist_clean.pkl   (git-ignored, reused by prepare.py)

Run from the repo root:
    python task-03-ransomware-detection\\src\\data_loader.py [--download]
"""

from __future__ import annotations

import argparse
import logging
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils import configure_logging, memory_mb, save_csv, save_json, timed

logger = logging.getLogger(__name__)

MISSING_DATA_HINT = (
    "Download the UCI BitcoinHeist dataset and place the CSV at the path above:\n"
    f"  1. Automatic: python task-03-ransomware-detection\\src\\data_loader.py --download\n"
    f"  2. Manual:    download {config.DATASET_URL}\n"
    f"                (page: {config.DATASET_PAGE}, or a Kaggle mirror named 'BitcoinHeist'),\n"
    f"                extract BitcoinHeistData.csv into {config.DATA_RAW_DIR}"
)


# --------------------------------------------------------------------------- #
# Acquisition
# --------------------------------------------------------------------------- #
def download_dataset() -> Path:
    """Stream the UCI zip to disk (no full in-memory copy) and extract the CSV."""
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = config.DATASET_ZIP_PATH
    logger.info("Downloading %s (~110 MB) ...", config.DATASET_URL)
    request = urllib.request.Request(config.DATASET_URL, headers={"User-Agent": config.USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=config.DOWNLOAD_TIMEOUT_SECONDS) as response, \
                zip_path.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        with zipfile.ZipFile(zip_path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not members:
                raise RuntimeError("The downloaded archive does not contain a CSV file.")
            with archive.open(members[0]) as source, config.RAW_CSV_PATH.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
    except (urllib.error.URLError, zipfile.BadZipFile, RuntimeError, TimeoutError) as error:
        raise RuntimeError(f"Could not download the dataset ({error}).\n{MISSING_DATA_HINT}") from error
    logger.info("Extracted %s", config.RAW_CSV_PATH.name)
    return config.RAW_CSV_PATH


def ensure_dataset(download: bool = False) -> Path:
    """Return the raw CSV path, downloading it only when explicitly requested."""
    csv_path = config.RAW_CSV_PATH
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path
    if download:
        return download_dataset()
    raise FileNotFoundError(f"Dataset not found: {csv_path}\n{MISSING_DATA_HINT}")


def load_raw(csv_path: Path) -> pd.DataFrame:
    """Read the raw CSV with memory-efficient dtypes and verify the header."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    missing = [col for col in config.RAW_COLUMNS if col not in header]
    if missing:
        raise ValueError(f"CSV is missing required columns {missing}; found {header}")
    with timed("CSV load"):
        frame = pd.read_csv(csv_path, usecols=config.RAW_COLUMNS, dtype=config.RAW_DTYPES)
    logger.info("Loaded %d rows x %d cols (%.0f MB)", len(frame), frame.shape[1], memory_mb(frame))
    return frame


# --------------------------------------------------------------------------- #
# Validation and cleaning
# --------------------------------------------------------------------------- #
def build_dates(year: pd.Series, day: pd.Series) -> pd.Series:
    """Vectorized calendar date from (year, day-of-year); invalid days become NaT."""
    year_start = year.map({y: pd.Timestamp(year=int(y), month=1, day=1) for y in year.unique()})
    dates = year_start + pd.to_timedelta(day.astype("int64") - 1, unit="D")
    invalid = (day < 1) | (dates.dt.year != year)
    return dates.mask(invalid)


def validate(frame: pd.DataFrame) -> dict:
    """Schema and integrity checks. Raises on fatal problems, returns a report otherwise."""
    missing_values = {col: int(n) for col, n in frame.isna().sum().items()}
    if sum(missing_values.values()) > 0:
        raise ValueError(f"Unexpected missing values: {missing_values}")

    negative_counts = {col: int((frame[col] < 0).sum()) for col in config.RAW_NUMERIC_FEATURES}
    if sum(negative_counts.values()) > 0:
        raise ValueError(f"Negative values in non-negative features: {negative_counts}")

    dates = build_dates(frame["year"], frame["day"])
    invalid_dates = int(dates.isna().sum())
    if invalid_dates:
        raise ValueError(f"{invalid_dates} rows have an invalid (year, day) combination")

    with timed("Duplicate checks"):
        exact_duplicates = int(frame.duplicated().sum())
        key_duplicates = int(frame.duplicated(subset=["address", "year", "day"]).sum())
        labels_per_address = frame.groupby("address", observed=True, sort=False)["label"].nunique()
        conflicting_addresses = int((labels_per_address > 1).sum())

    ranges = {
        col: {"min": frame[col].min(), "max": frame[col].max()}
        for col in ["year", "day", *config.RAW_NUMERIC_FEATURES]
    }
    return {
        "missing_values": missing_values,
        "negative_values": negative_counts,
        "invalid_dates": invalid_dates,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_address_year_day_keys": key_duplicates,
        "addresses_with_conflicting_labels": conflicting_addresses,
        "value_ranges": ranges,
    }


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates and derive date, target, family and hashed address id."""
    n_before = len(frame)
    frame = frame.drop_duplicates(ignore_index=True)
    dropped = n_before - len(frame)

    frame["date"] = build_dates(frame["year"], frame["day"])
    frame["weight"] = frame["weight"].astype("float32")

    label = frame["label"].astype(str)
    frame[config.TARGET] = (label != config.WHITE_LABEL).astype("int8")
    pattern = r"^(" + "|".join(config.FAMILY_SOURCES) + r")(.+)$"
    parts = label.str.extract(pattern)
    frame["family_source"] = parts[0].fillna(config.WHITE_LABEL).astype("category")
    frame["family"] = parts[1].fillna(config.WHITE_LABEL).astype("category")
    unparsed = int(((frame[config.TARGET] == 1) & (frame["family_source"] == config.WHITE_LABEL)).sum())
    if unparsed:
        logger.warning("%d ransomware rows have a label without a known study prefix", unparsed)

    with timed("Address hashing"):
        frame["address_id"] = pd.util.hash_pandas_object(frame["address"], index=False).to_numpy(np.uint64)
        n_addresses = int(frame["address"].nunique())
        n_hashes = int(frame["address_id"].nunique())
    if n_addresses != n_hashes:
        raise RuntimeError(f"Address hash collision detected ({n_addresses} addresses vs {n_hashes} ids)")
    frame = frame.drop(columns="address")

    ordered = ["address_id", "year", "day", "date", *config.RAW_NUMERIC_FEATURES,
               "label", "family_source", "family", config.TARGET]
    frame = frame[ordered].sort_values(["date", "address_id"], kind="stable", ignore_index=True)
    info = {
        "rows_before_dedup": n_before,
        "exact_duplicates_dropped": dropped,
        "rows_after_dedup": len(frame),
        "unique_addresses": n_addresses,
        "address_hash_collisions": n_addresses - n_hashes,
        "ransomware_labels_without_study_prefix": unparsed,
    }
    return frame, info


# --------------------------------------------------------------------------- #
# Temporal audit
# --------------------------------------------------------------------------- #
def yearly_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows, positives, positive rate, active days and family count per year."""
    positives = frame[frame[config.TARGET] == 1]
    yearly = frame.groupby("year").agg(
        n_rows=(config.TARGET, "size"),
        n_ransomware=(config.TARGET, "sum"),
        n_days=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    )
    yearly["n_white"] = yearly["n_rows"] - yearly["n_ransomware"]
    yearly["positive_rate"] = yearly["n_ransomware"] / yearly["n_rows"]
    yearly["n_days_with_ransomware"] = positives.groupby("year")["date"].nunique()
    yearly["n_ransomware_labels"] = positives.groupby("year", observed=True)["label"].nunique()
    yearly["share_of_all_ransomware"] = yearly["n_ransomware"] / max(int(yearly["n_ransomware"].sum()), 1)
    yearly = yearly.fillna({"n_days_with_ransomware": 0, "n_ransomware_labels": 0})
    for col in ["n_days_with_ransomware", "n_ransomware_labels"]:
        yearly[col] = yearly[col].astype(int)
    for col in ["first_date", "last_date"]:
        yearly[col] = yearly[col].dt.strftime("%Y-%m-%d")
    columns = ["n_rows", "n_white", "n_ransomware", "positive_rate", "share_of_all_ransomware",
               "n_days", "n_days_with_ransomware", "n_ransomware_labels", "first_date", "last_date"]
    return yearly[columns].reset_index()


def family_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    """Row count and active period of every ransomware label."""
    positives = frame[frame[config.TARGET] == 1]
    families = positives.groupby("label", observed=True).agg(
        family_source=("family_source", "first"),
        family=("family", "first"),
        n_rows=(config.TARGET, "size"),
        n_addresses=("address_id", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    )
    families["share_of_ransomware"] = families["n_rows"] / max(len(positives), 1)
    for col in ["first_date", "last_date"]:
        families[col] = families[col].dt.strftime("%Y-%m-%d")
    return families.sort_values("n_rows", ascending=False).reset_index()


def daily_audit(frame: pd.DataFrame) -> dict:
    """Daily volume / positive statistics and the labelled-ransomware time window."""
    daily = frame.groupby("date").agg(n_rows=(config.TARGET, "size"), n_pos=(config.TARGET, "sum"))
    positive_days = daily[daily["n_pos"] > 0]
    return {
        "n_days": len(daily),
        "rows_per_day": {"min": daily["n_rows"].min(), "median": float(daily["n_rows"].median()),
                         "max": daily["n_rows"].max()},
        "n_days_with_ransomware": len(positive_days),
        "ransomware_per_positive_day": {
            "min": positive_days["n_pos"].min() if len(positive_days) else 0,
            "median": float(positive_days["n_pos"].median()) if len(positive_days) else 0.0,
            "max": positive_days["n_pos"].max() if len(positive_days) else 0,
        },
        "first_ransomware_date": positive_days.index.min() if len(positive_days) else None,
        "last_ransomware_date": positive_days.index.max() if len(positive_days) else None,
    }


def main(download: bool = False) -> pd.DataFrame:
    configure_logging()
    csv_path = ensure_dataset(download=download)
    raw = load_raw(csv_path)
    raw_memory = memory_mb(raw)

    validation = validate(raw)
    frame, cleaning = clean(raw)
    del raw

    yearly = yearly_distribution(frame)
    families = family_distribution(frame)
    daily = daily_audit(frame)

    n_pos = int(frame[config.TARGET].sum())
    summary = {
        "dataset": {"source": config.DATASET_PAGE, "file": csv_path.name,
                    "file_size_mb": round(csv_path.stat().st_size / 1024**2, 1)},
        "memory_mb": {"raw_loaded": round(raw_memory, 1), "clean": round(memory_mb(frame), 1)},
        "n_rows": len(frame),
        "n_ransomware": n_pos,
        "n_white": len(frame) - n_pos,
        "positive_rate": n_pos / len(frame),
        "imbalance_ratio_white_per_ransomware": (len(frame) - n_pos) / max(n_pos, 1),
        "year_range": [int(frame["year"].min()), int(frame["year"].max())],
        "date_range": [frame["date"].min(), frame["date"].max()],
        "n_ransomware_labels": int(families["label"].nunique()),
        "n_ransomware_families": int(families["family"].nunique()),
        "ransomware_by_study": frame.loc[frame[config.TARGET] == 1, "family_source"]
            .value_counts().loc[lambda s: s > 0].to_dict(),
        "years_without_ransomware": yearly.loc[yearly["n_ransomware"] == 0, "year"].tolist(),
        "validation": validation,
        "cleaning": cleaning,
        "daily_audit": daily,
        "notes": [
            "label is kept for post-hoc error analysis only and is never used as a feature.",
            "The UCI page states white addresses are capped at 1,000 per day and are not "
            "all verified as unrelated to ransomware (label noise in the negative class).",
        ],
    }

    save_json(summary, config.METRICS_DIR / "data_summary.json")
    save_csv(yearly, config.METRICS_DIR / "yearly_distribution.csv")
    save_csv(families, config.METRICS_DIR / "family_distribution.csv")
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with timed("Saving clean pickle"):
        frame.to_pickle(config.CLEAN_PATH)

    print("\n=== BitcoinHeist data audit ===")
    print(f"Rows: {len(frame):,} | ransomware: {n_pos:,} ({n_pos / len(frame):.3%}) | "
          f"white: {len(frame) - n_pos:,}")
    print(f"Date range: {frame['date'].min():%Y-%m-%d} -> {frame['date'].max():%Y-%m-%d}")
    print(f"Exact duplicates dropped: {cleaning['exact_duplicates_dropped']:,} | "
          f"unique addresses: {cleaning['unique_addresses']:,} | "
          f"hash collisions: {cleaning['address_hash_collisions']}")
    print(f"Labelled ransomware window: {daily['first_ransomware_date']:%Y-%m-%d} -> "
          f"{daily['last_ransomware_date']:%Y-%m-%d}")
    print(f"Ransomware labels: {summary['n_ransomware_labels']} "
          f"({summary['n_ransomware_families']} families)")
    print("\nPer-year distribution:")
    print(yearly[["year", "n_rows", "n_ransomware", "positive_rate", "n_ransomware_labels"]]
          .to_string(index=False, formatters={"positive_rate": "{:.4%}".format}))
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true",
                        help="download the UCI zip if the CSV is missing")
    main(download=parser.parse_args().download)
