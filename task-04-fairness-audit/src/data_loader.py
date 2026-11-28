"""Download, clean and cache the UCI Adult (Census Income) dataset.

Rubric constraints enforced here:
  * ``?`` is treated as a missing value (never as a category).
  * The official train/test split is preserved (no merging, no reshuffling).
  * The opening comment line of ``adult.test`` is removed.
  * The trailing ``.`` is stripped from ``adult.test`` income labels.

Run directly to download and clean everything:
    python task-04-fairness-audit\\src\\data_loader.py
"""

from __future__ import annotations

import argparse
import logging
import urllib.request
from pathlib import Path

import pandas as pd

import config
from utils import configure_logging, save_json

logger = logging.getLogger(__name__)

CLEANING_REPORT_PATH = config.METRICS_DIR / "data_cleaning_report.json"


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_file(url: str, destination: Path, force: bool = False) -> Path:
    """Download ``url`` to ``destination`` unless a non-empty cached copy exists."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        logger.info("Using cached file: %s", destination.name)
        return destination

    logger.info("Downloading %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT})
    with urllib.request.urlopen(request, timeout=config.DOWNLOAD_TIMEOUT_SECONDS) as response:
        content = response.read()

    head = content[:200].lstrip().lower()
    if not content or head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        raise RuntimeError(
            f"Download of {url} did not return a data file. "
            f"Save it manually to {destination} (right-click -> 'Save link as...')."
        )

    destination.write_bytes(content)
    logger.info("Saved %s (%.1f KB)", destination.name, len(content) / 1024)
    return destination


def download_raw_data(force: bool = False) -> dict[str, Path]:
    """Download ``adult.data``, ``adult.test`` and ``adult.names``."""
    paths: dict[str, Path] = {}
    for key, filename in config.RAW_FILENAMES.items():
        url = f"{config.UCI_BASE_URL}/{filename}"
        paths[key] = download_file(url, config.DATA_RAW_DIR / filename, force=force)
    return paths


# --------------------------------------------------------------------------- #
# Parsing & cleaning
# --------------------------------------------------------------------------- #
def count_comment_lines(path: Path) -> int:
    """Return 1 if the file opens with a ``|`` comment line (as ``adult.test`` does)."""
    with path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
    return 1 if first_line.startswith("|") else 0


def read_raw_split(path: Path) -> tuple[pd.DataFrame, int]:
    """Read one raw Adult file, skipping the opening comment line if present."""
    comment_lines = count_comment_lines(path)
    frame = pd.read_csv(
        path,
        header=None,
        names=config.RAW_COLUMNS,
        skiprows=comment_lines,
        skipinitialspace=True,
        na_values=[config.MISSING_TOKEN],
        keep_default_na=False,
    )
    return frame, comment_lines


def clean_split(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply rubric cleaning rules to one split and add a binary ``target``."""
    frame = raw.copy()

    for column in config.RAW_CATEGORICAL_COLUMNS:
        frame[column] = frame[column].str.strip().mask(lambda s: s == config.MISSING_TOKEN)

    for column in config.NUMERIC_COLUMNS_RAW:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    labels = frame[config.INCOME_COLUMN].str.strip().str.replace(r"\.$", "", regex=True)
    if labels.isna().any():
        raise ValueError("Found missing income labels; expected none in the Adult dataset.")
    unexpected = sorted(set(labels.unique()) - {config.NEGATIVE_LABEL, config.POSITIVE_LABEL})
    if unexpected:
        raise ValueError(f"Unexpected income labels after cleaning: {unexpected}")

    frame[config.INCOME_COLUMN] = labels
    frame[config.TARGET_COLUMN] = (labels == config.POSITIVE_LABEL).astype(int)
    return frame.reset_index(drop=True)


def summarize_split(
    clean: pd.DataFrame,
    comment_lines_removed: int,
    trailing_period_before: int,
) -> dict:
    """Build an auditable summary of what cleaning did to one split."""
    missing = clean.isna().sum()
    return {
        "rows": int(len(clean)),
        "columns": int(clean.shape[1]),
        "comment_lines_removed": int(comment_lines_removed),
        "labels_with_trailing_period_before_cleaning": int(trailing_period_before),
        "labels_with_trailing_period_after_cleaning": int(
            clean[config.INCOME_COLUMN].str.endswith(".").sum()
        ),
        "label_counts": {k: int(v) for k, v in clean[config.INCOME_COLUMN].value_counts().items()},
        "positive_rate": round(float(clean[config.TARGET_COLUMN].mean()), 4),
        "missing_by_column": {k: int(v) for k, v in missing.items() if v > 0},
        "rows_with_any_missing": int(clean.isna().any(axis=1).sum()),
    }


def build_clean_datasets(
    force_download: bool = False,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Download (if needed), clean and optionally persist both official splits."""
    paths = download_raw_data(force=force_download)

    cleaned: dict[str, pd.DataFrame] = {}
    report: dict = {
        "source": config.UCI_BASE_URL,
        "notes": [
            "'?' is treated as missing (NaN); imputation happens later inside the modelling pipeline.",
            "Official train/test split preserved: adult.data -> train, adult.test -> test.",
            "adult.test opening comment line removed and trailing '.' stripped from income labels.",
            "Duplicate rows are kept to respect the official files; fnlwgt/education are dropped only at the modelling stage.",
        ],
    }

    for split in ("train", "test"):
        raw, comment_lines = read_raw_split(paths[split])
        trailing_before = int(
            raw[config.INCOME_COLUMN].astype("string").str.strip().str.endswith(".").sum()
        )
        cleaned[split] = clean_split(raw)
        report[split] = summarize_split(cleaned[split], comment_lines, trailing_before)
        logger.info("Cleaned %s split: %d rows", split, len(cleaned[split]))

    if save:
        config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cleaned["train"].to_csv(config.PROCESSED_TRAIN_PATH, index=False)
        cleaned["test"].to_csv(config.PROCESSED_TEST_PATH, index=False)
        save_json(report, CLEANING_REPORT_PATH)
        logger.info("Saved cleaned data and report to %s", config.TASK_DIR)

    return cleaned["train"], cleaned["test"], report


def load_clean_datasets(force_rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the cleaned (train, test) frames, building them on first use."""
    if not force_rebuild and config.PROCESSED_TRAIN_PATH.exists() and config.PROCESSED_TEST_PATH.exists():
        read_kwargs = {"keep_default_na": False, "na_values": [""]}
        train = pd.read_csv(config.PROCESSED_TRAIN_PATH, **read_kwargs)
        test = pd.read_csv(config.PROCESSED_TEST_PATH, **read_kwargs)
        return train, test

    train, test, _ = build_clean_datasets()
    return train, test


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean the UCI Adult dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download raw files.")
    args = parser.parse_args()

    configure_logging()
    _, _, report = build_clean_datasets(force_download=args.force)

    print("\n=== Cleaning summary ===")
    for split in ("train", "test"):
        info = report[split]
        print(f"[{split}] rows={info['rows']} | positive_rate={info['positive_rate']}")
        print(f"        comment_lines_removed={info['comment_lines_removed']}")
        print(
            "        trailing '.' labels before/after = "
            f"{info['labels_with_trailing_period_before_cleaning']}/"
            f"{info['labels_with_trailing_period_after_cleaning']}"
        )
        print(f"        missing_by_column={info['missing_by_column']}")
    print(f"\nReport saved to: {CLEANING_REPORT_PATH}")


if __name__ == "__main__":
    main()