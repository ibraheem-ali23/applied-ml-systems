"""Small shared helpers (logging and JSON persistence)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a concise, consistent console logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _json_default(value: Any) -> Any:
    """Make NumPy scalars/arrays, Paths and timestamps JSON serializable."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(payload: Any, path: Path) -> Path:
    """Write ``payload`` to ``path`` as pretty-printed UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
    return path