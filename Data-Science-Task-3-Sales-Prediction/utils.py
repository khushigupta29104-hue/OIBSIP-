"""
utils.py
========
Shared constants, file paths and small helper functions used by every module
of the Sales Prediction project.

All paths are relative to the project root (the folder that contains this
file), so the project works no matter where it is copied to.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
EDA_DIR = ASSETS_DIR / "eda"
EDA_INTERACTIVE_DIR = EDA_DIR / "interactive"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_CSV = DATASET_DIR / "advertising.csv"
CLEAN_CSV = DATASET_DIR / "advertising_cleaned.csv"
SOURCE_JSON = DATASET_DIR / "dataset_source.json"
CLEANING_REPORT_JSON = DATASET_DIR / "cleaning_report.json"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
ALL_MODELS_DIR = MODELS_DIR / "all_models"
COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"
PREDICTIONS_CSV = MODELS_DIR / "test_predictions.csv"
IMPORTANCE_CSV = MODELS_DIR / "feature_importance.csv"
METADATA_JSON = MODELS_DIR / "model_metadata.json"

RESULTS_MD = PROJECT_ROOT / "RESULTS.md"
PDF_REPORT_PATH = REPORTS_DIR / "sales_prediction_report.pdf"

# --------------------------------------------------------------------------- #
# Modelling constants
# --------------------------------------------------------------------------- #
FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

MODEL_NAMES = [
    "Linear Regression",
    "Decision Tree Regressor",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
]
TREE_MODELS = [
    "Decision Tree Regressor",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
]

# --------------------------------------------------------------------------- #
# Colours (used by Streamlit app, Plotly and Matplotlib figures)
# --------------------------------------------------------------------------- #
FEATURE_COLORS = {
    "TV": "#6C5CE7",
    "Radio": "#00B894",
    "Newspaper": "#FD9644",
    "Sales": "#0984E3",
}
MODEL_COLORS = {
    "Linear Regression": "#0984E3",
    "Decision Tree Regressor": "#FD9644",
    "Random Forest Regressor": "#00B894",
    "Gradient Boosting Regressor": "#6C5CE7",
}

# --------------------------------------------------------------------------- #
# Units note (shown in the dashboard, README and report)
# --------------------------------------------------------------------------- #
UNIT_NOTE = (
    "The original CSV file contains only numbers: it has no unit or currency "
    "metadata. Secondary descriptions of this classic 'Advertising' data set "
    "(for example tutorials based on the book 'An Introduction to Statistical "
    "Learning') describe the advertising budgets and sales as figures in "
    "thousands, but the file itself does not define a currency. For that "
    "reason this project uses neutral labels such as 'budget units' and "
    "'sales units' and never shows a currency symbol."
)
BUDGET_UNIT = "budget units"
SALES_UNIT = "sales units"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def setup_console() -> None:
    """Make console output safe on Windows (avoid cp1252 encoding errors)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - very old Python / odd streams
            pass


def ensure_dirs() -> None:
    """Create every output folder the project writes to."""
    for folder in (DATASET_DIR, MODELS_DIR, ALL_MODELS_DIR, EDA_DIR,
                   EDA_INTERACTIVE_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that understands NumPy scalars and arrays."""

    def default(self, o: Any) -> Any:  # noqa: D102
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (datetime, Path)):
            return str(o)
        return super().default(o)


def save_json(data: Any, path: Path) -> None:
    """Write ``data`` to ``path`` as pretty UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, cls=_NumpyEncoder)


def load_json(path: Path) -> Any:
    """Read a JSON file. Raises FileNotFoundError / ValueError with context."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"File is not valid JSON: {path} ({exc})") from exc


def now_iso() -> str:
    """Current local time as an ISO-8601 string (seconds precision)."""
    return datetime.now().replace(microsecond=0).isoformat()


def required_artifacts() -> list[Path]:
    """Files that must exist before the dashboard can run."""
    return [RAW_CSV, CLEAN_CSV, SOURCE_JSON, CLEANING_REPORT_JSON,
            BEST_MODEL_PATH, COMPARISON_CSV, PREDICTIONS_CSV,
            IMPORTANCE_CSV, METADATA_JSON]


def missing_artifacts() -> list[str]:
    """Names of required files that are missing (empty list = all present)."""
    return [str(p.relative_to(PROJECT_ROOT)) for p in required_artifacts()
            if not p.exists()]


def sklearn_version_matches() -> bool:
    """True if saved models were trained with the installed scikit-learn.

    Pickled scikit-learn models are only guaranteed to load with the same
    version they were trained with, so the app retrains automatically when
    the versions differ.
    """
    try:
        import sklearn

        meta = load_json(METADATA_JSON)
        return meta.get("sklearn_version") == sklearn.__version__
    except Exception:
        return False
