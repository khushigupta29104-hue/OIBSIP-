"""
utils.py
--------
Shared constants, file paths and small helper functions used by every module
of the Iris Flower Classification project.
"""

from pathlib import Path

import joblib

# ----------------------------------------------------------------------------
# Paths (pathlib keeps everything Windows / macOS / Linux friendly)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

DATASET_PATH = DATASET_DIR / "iris.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
COMPARISON_PATH = MODELS_DIR / "model_comparison.pkl"

# ----------------------------------------------------------------------------
# Dataset constants
# ----------------------------------------------------------------------------
FEATURES = [
    "Sepal Length (cm)",
    "Sepal Width (cm)",
    "Petal Length (cm)",
    "Petal Width (cm)",
]
TARGET = "Species"
SPECIES = ["Setosa", "Versicolor", "Virginica"]

# ----------------------------------------------------------------------------
# Colours / look and feel
# ----------------------------------------------------------------------------
SPECIES_COLORS = {
    "Setosa": "#FF6B9D",      # pink
    "Versicolor": "#4D96FF",  # blue
    "Virginica": "#2ECC71",   # green
}
SPECIES_EMOJI = {"Setosa": "🌸", "Versicolor": "🌺", "Virginica": "🌷"}
PRIMARY = "#6C5CE7"
ACCENT = "#00B8D9"

SPECIES_INFO = {
    "Setosa": (
        "Iris setosa is the smallest of the three species. It has very short, "
        "narrow petals and is easily separated from the other two species."
    ),
    "Versicolor": (
        "Iris versicolor (the 'blue flag') has medium-sized petals. Its "
        "measurements sit between Setosa and Virginica and partly overlap "
        "with Virginica."
    ),
    "Virginica": (
        "Iris virginica is usually the largest species, with long and wide "
        "petals. Its measurements overlap slightly with Versicolor."
    ),
}


def ensure_dirs() -> None:
    """Create project folders if they do not exist yet."""
    for folder in (DATASET_DIR, MODELS_DIR, ASSETS_DIR, SCREENSHOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def save_artifact(obj, path: Path) -> None:
    """Save any Python object with Joblib."""
    ensure_dirs()
    joblib.dump(obj, path)


def load_artifact(path: Path):
    """Load a Joblib artifact, raising a clear error if it is missing."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"'{Path(path).name}' was not found. Run `python train.py` first."
        )
    return joblib.load(path)


def slugify(text: str) -> str:
    """'K-Nearest Neighbors' -> 'k_nearest_neighbors' (used for file names)."""
    return "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_")
