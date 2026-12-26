"""Small shared helpers: logging, JSON/CSV persistence, memory reporting and timing."""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a concise, consistent console logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _json_default(value: Any) -> Any:
    """Make NumPy / pandas scalars, arrays, timestamps and Paths JSON serializable."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(payload: Any, path: Path) -> Path:
    """Write ``payload`` to ``path`` as pretty-printed UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
    logger.info("Saved %s", path.name)
    return path


def load_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> Path:
    """Write a DataFrame to CSV (creating parent folders)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)
    logger.info("Saved %s (%d rows)", path.name, len(frame))
    return path


def memory_mb(frame: pd.DataFrame) -> float:
    """Deep memory usage of a DataFrame in megabytes."""
    return float(frame.memory_usage(deep=True).sum() / 1024**2)


def require_file(path: Path, hint: str) -> Path:
    """Raise a clear FileNotFoundError with a remediation hint if ``path`` is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}\n{hint}")
    return path


@contextmanager
def timed(step: str) -> Iterator[None]:
    """Log the wall-clock duration of a block."""
    start = time.perf_counter()
    yield
    logger.info("%s finished in %.1fs", step, time.perf_counter() - start)


# --------------------------------------------------------------------------- #
# Split and score I/O shared by the modelling scripts
# --------------------------------------------------------------------------- #
SPLIT_HINT = "Run first: python task-03-ransomware-detection\\src\\prepare.py"


def load_split(path: Path) -> pd.DataFrame:
    """Load one chronological split produced by prepare.py."""
    require_file(path, SPLIT_HINT)
    return pd.read_pickle(path)


def address_disjointness(parts: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """For every pair of splits, whether their sets of Bitcoin addresses are disjoint."""
    ids = {name: part["address_id"].unique() for name, part in parts.items()}
    return {f"{a}_{b}_addresses_disjoint": len(np.intersect1d(ids[a], ids[b])) == 0
            for a, b in combinations(ids, 2)}


def load_disjoint_splits(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    """Load several splits and refuse to continue if any two of them share an address."""
    parts = {name: load_split(path) for name, path in paths.items()}
    shared = [name for name, ok in address_disjointness(parts).items() if not ok]
    if shared:
        raise AssertionError(f"Splits share Bitcoin addresses, failed: {shared}. {SPLIT_HINT}")
    return parts


def save_scores(split: str, model: str, scores: np.ndarray, paths: dict[str, Path]) -> None:
    """Add / replace one model's score column in the per-split score table."""
    path = paths[split]
    table = pd.read_parquet(path) if path.exists() else pd.DataFrame(index=range(len(scores)))
    if len(table) != len(scores):
        raise ValueError(f"Score length {len(scores)} does not match {path.name} ({len(table)} rows)")
    table[model] = np.asarray(scores, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)


def load_scores(split: str, paths: dict[str, Path]) -> pd.DataFrame:
    """Per-model score table of a split (columns = model names)."""
    require_file(paths[split], "Run train_baseline.py and train_models.py first.")
    return pd.read_parquet(paths[split])
