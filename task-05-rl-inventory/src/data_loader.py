"""Load the UCI weekly sales data and derive per-product demand profiles.

Method (documented in the README)
  1. Use the RAW weekly quantity columns W0..W51 (never the normalized columns).
  2. Keep products that sold in at least ``MIN_NONZERO_WEEKS`` weeks and whose mean weekly
     quantity is at least ``MIN_MEAN_WEEKLY_DEMAND``.
  3. Sort the remaining products by mean weekly quantity and take ``N_PRODUCTS`` products at
     evenly spaced quantiles from 10% to 90% (deterministic, spans low to high volume).
  4. The weekly mean demand of a product is the circular moving average (window
     ``SMOOTHING_WINDOW``) of its 52 raw weekly quantities, floored at ``MIN_DEMAND_RATE``.
     The simulator then draws Poisson demand around that mean.

Run to download the data and inspect the selection:
    python task-05-rl-inventory\\src\\data_loader.py
"""

from __future__ import annotations

import io
import logging
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from env import DemandProfile
from utils import configure_logging

logger = logging.getLogger(__name__)


def ensure_dataset(force: bool = False) -> Path:
    """Return the path of the weekly sales CSV, downloading and extracting the UCI zip if needed."""
    csv_path = config.DATASET_CSV_PATH
    if csv_path.exists() and csv_path.stat().st_size > 0 and not force:
        return csv_path

    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", config.DATASET_URL)
    request = urllib.request.Request(config.DATASET_URL, headers={"User-Agent": config.USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=config.DOWNLOAD_TIMEOUT_SECONDS) as response:
            content = response.read()
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not members:
                raise RuntimeError("The downloaded archive does not contain a CSV file.")
            csv_path.write_bytes(archive.read(members[0]))
    except (urllib.error.URLError, zipfile.BadZipFile, RuntimeError) as error:
        raise RuntimeError(
            f"Could not download the dataset ({error}). Download the ZIP from {config.DATASET_URL}, "
            f"extract Sales_Transactions_Dataset_Weekly.csv and save it as {csv_path}."
        ) from error
    logger.info("Saved %s", csv_path.name)
    return csv_path


def load_weekly_quantities(csv_path: Path | None = None) -> pd.DataFrame:
    """Raw weekly quantities (rows = products, columns W0..W51), validated."""
    path = csv_path or ensure_dataset()
    frame = pd.read_csv(path, usecols=[config.PRODUCT_COLUMN] + config.WEEK_COLUMNS)
    if frame[config.WEEK_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in the raw weekly quantity columns.")
    if (frame[config.WEEK_COLUMNS] < 0).any().any():
        raise ValueError("Negative weekly quantities found.")
    if frame[config.PRODUCT_COLUMN].duplicated().any():
        raise ValueError("Duplicate product codes found.")
    return frame.set_index(config.PRODUCT_COLUMN)


def select_products(quantities: pd.DataFrame, n_products: int = config.N_PRODUCTS) -> tuple[list[str], dict]:
    """Deterministic product subset (see module docstring)."""
    weekly = quantities[config.WEEK_COLUMNS]
    stats = pd.DataFrame({"mean_weekly": weekly.mean(axis=1), "nonzero_weeks": (weekly > 0).sum(axis=1)})
    eligible = stats[(stats["nonzero_weeks"] >= config.MIN_NONZERO_WEEKS) & (stats["mean_weekly"] >= config.MIN_MEAN_WEEKLY_DEMAND)]
    if len(eligible) < n_products:
        raise ValueError(f"Only {len(eligible)} products satisfy the selection rule; need {n_products}.")

    ordered = eligible.sort_values(["mean_weekly"], kind="stable")
    positions = np.round(np.linspace(0.1, 0.9, n_products) * (len(ordered) - 1)).astype(int)
    selected = ordered.iloc[positions]
    info = {
        "products_in_dataset": int(len(quantities)),
        "products_eligible": int(len(eligible)),
        "min_nonzero_weeks": config.MIN_NONZERO_WEEKS,
        "min_mean_weekly_demand": config.MIN_MEAN_WEEKLY_DEMAND,
        "quantiles": [round(float(q), 3) for q in np.linspace(0.1, 0.9, n_products)],
        "selected": [
            {"product": code, "mean_weekly_quantity": round(float(row.mean_weekly), 3), "nonzero_weeks": int(row.nonzero_weeks)}
            for code, row in selected.iterrows()
        ],
    }
    return list(selected.index), info


def build_profile(code: str, weekly_quantities: np.ndarray, window: int = config.SMOOTHING_WINDOW) -> DemandProfile:
    """Circular moving average of the raw weekly quantities, floored at the minimum Poisson rate."""
    values = np.asarray(weekly_quantities, dtype=float)
    if window % 2 == 0 or window < 1:
        raise ValueError("The smoothing window must be a positive odd number.")
    half = window // 2
    padded = np.concatenate([values[-half:], values, values[:half]]) if half else values
    smoothed = np.convolve(padded, np.ones(window) / window, mode="valid")
    smoothed = np.maximum(smoothed, config.MIN_DEMAND_RATE)
    return DemandProfile(name=code, weekly_mean=tuple(round(float(v), 4) for v in smoothed), source="uci_weekly_sales")


def load_demand_profiles(csv_path: Path | None = None) -> tuple[list[DemandProfile], dict]:
    """Demand profiles of the selected product subset plus a description of the selection."""
    quantities = load_weekly_quantities(csv_path)
    codes, info = select_products(quantities)
    profiles = [build_profile(code, quantities.loc[code, config.WEEK_COLUMNS].to_numpy()) for code in codes]
    info["method"] = (
        f"Raw weekly quantities W0-W51 -> circular {config.SMOOTHING_WINDOW}-week moving average "
        f"(floor {config.MIN_DEMAND_RATE}) = weekly Poisson mean; the simulator draws Poisson demand around it."
    )
    return profiles, info


def main() -> None:
    configure_logging()
    profiles, info = load_demand_profiles()
    print(f"\nProducts in dataset: {info['products_in_dataset']} | eligible: {info['products_eligible']}")
    print("Selected products (evenly spaced quantiles of mean weekly quantity):")
    for item, profile in zip(info["selected"], profiles):
        means = np.asarray(profile.weekly_mean)
        print(
            f"  {item['product']}: mean raw qty={item['mean_weekly_quantity']}, non-zero weeks={item['nonzero_weeks']}, "
            f"profile mean={profile.mean:.2f}, min={means.min():.2f}, max={means.max():.2f}"
        )
    print(f"\n{info['method']}")


if __name__ == "__main__":
    main()