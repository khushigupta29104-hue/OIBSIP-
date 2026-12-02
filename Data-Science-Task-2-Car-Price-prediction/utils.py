"""
utils.py
--------
Shared constants, file paths, formatting helpers and logging setup used by
every other module in the project.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# Paths (all relative to the project folder, so the project runs from anywhere)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
EDA_ASSETS_DIR = ASSETS_DIR / "eda"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

RAW_DATA_PATH = DATASET_DIR / "car_data.csv"                 # downloaded file
CLEAN_DATA_PATH = DATASET_DIR / "car_data_cleaned.csv"       # after preprocessing
DATASET_INFO_PATH = DATASET_DIR / "dataset_source.json"      # where it came from
CLEANING_REPORT_PATH = DATASET_DIR / "cleaning_report.json"  # what was cleaned

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
COMPARISON_PATH = MODELS_DIR / "model_comparison.pkl"
RESULTS_MD_PATH = PROJECT_ROOT / "RESULTS.md"

# --------------------------------------------------------------------------- #
# Experiment settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42     # reproducibility
TEST_SIZE = 0.20      # 80:20 split
CV_FOLDS = 3          # cross-validation folds used inside the training split

# Currency of the selected dataset (CarDekho, India): prices are in Indian Rupees.
CURRENCY_CODE = "INR"
CURRENCY_SYMBOL = "₹"

# --------------------------------------------------------------------------- #
# Colour palette shared by the dashboard and the charts
# --------------------------------------------------------------------------- #
PALETTE = {
    "primary": "#4F46E5",    # indigo
    "secondary": "#06B6D4",  # cyan
    "accent": "#F97316",     # orange
    "success": "#10B981",    # green
    "pink": "#EC4899",
    "purple": "#8B5CF6",
    "dark": "#1E1B4B",
    "light": "#F5F7FF",
    "muted": "#64748B",
}
COLOR_SEQUENCE = [
    "#4F46E5", "#06B6D4", "#F97316", "#10B981", "#EC4899",
    "#8B5CF6", "#EAB308", "#EF4444", "#14B8A6", "#3B82F6",
]


# --------------------------------------------------------------------------- #
# Housekeeping helpers
# --------------------------------------------------------------------------- #
def ensure_directories() -> None:
    """Create the project folders if they do not exist yet."""
    for folder in (DATASET_DIR, MODELS_DIR, ASSETS_DIR, EDA_ASSETS_DIR, SCREENSHOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure console logging (UTF-8 safe, so it also works on Windows terminals)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - older Python / redirected streams
            pass
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def save_json(data: Any, path: Path) -> None:
    """Write `data` to `path` as pretty JSON (numpy types are converted)."""

    def _convert(obj: Any):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return str(obj)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_convert, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path, default: Any = None) -> Any:
    """Read JSON from `path`; return `default` if the file is missing or invalid."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# --------------------------------------------------------------------------- #
# Price formatting (Indian number system)
# --------------------------------------------------------------------------- #
def indian_grouping(number: float) -> str:
    """Format an integer with Indian digit grouping, e.g. 1234567 -> '12,34,567'."""
    n = int(round(number))
    sign = "-" if n < 0 else ""
    digits = str(abs(n))
    if len(digits) <= 3:
        return sign + digits
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return sign + ",".join(parts) + "," + tail


def format_inr(value: float | None) -> str:
    """Short, readable price: '₹ 5.56 lakh', '₹ 1.20 crore' or '₹ 45,000'."""
    if value is None or not np.isfinite(value):
        return "N/A"
    v = float(value)
    if abs(v) >= 1e7:
        return f"{CURRENCY_SYMBOL} {v / 1e7:,.2f} crore"
    if abs(v) >= 1e5:
        return f"{CURRENCY_SYMBOL} {v / 1e5:,.2f} lakh"
    return f"{CURRENCY_SYMBOL} {indian_grouping(v)}"


def format_inr_full(value: float | None) -> str:
    """Full rupee amount with Indian grouping: '₹ 5,56,000'."""
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{CURRENCY_SYMBOL} {indian_grouping(value)}"
