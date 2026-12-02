"""
data_loader.py
--------------
Loads the official Iris dataset from Scikit-learn automatically, validates it
and stores a local CSV copy in the `dataset/` folder.
"""

import pandas as pd
from sklearn.datasets import load_iris

from utils import DATASET_PATH, FEATURES, SPECIES, TARGET, ensure_dirs


class DatasetLoadError(RuntimeError):
    """Raised when the dataset cannot be loaded or is invalid."""


def load_iris_from_sklearn() -> pd.DataFrame:
    """Load the Iris dataset with sklearn.datasets.load_iris()."""
    try:
        raw = load_iris()
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetLoadError(f"Could not load Iris from scikit-learn: {exc}") from exc

    df = pd.DataFrame(raw.data, columns=FEATURES)
    label_map = {i: name.capitalize() for i, name in enumerate(raw.target_names)}
    df[TARGET] = pd.Series(raw.target).map(label_map)
    return df


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Check that a DataFrame looks like the expected Iris dataset."""
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise DatasetLoadError(f"Dataset is missing columns: {missing_cols}")
    if df.empty:
        raise DatasetLoadError("Dataset is empty.")
    if set(df[TARGET].unique()) != set(SPECIES):
        raise DatasetLoadError("Unexpected species labels in dataset.")
    return df[FEATURES + [TARGET]]


def save_dataset(df: pd.DataFrame) -> None:
    """Write the local CSV copy."""
    ensure_dirs()
    try:
        df.to_csv(DATASET_PATH, index=False)
    except OSError as exc:
        raise DatasetLoadError(f"Could not save dataset to {DATASET_PATH}: {exc}") from exc


def get_dataset(force_refresh: bool = False) -> pd.DataFrame:
    """
    Return the Iris dataset.

    - Uses the local CSV (dataset/iris.csv) if it exists and is valid.
    - Otherwise (or if `force_refresh` is True) loads from scikit-learn and
      writes a fresh local copy.
    """
    if DATASET_PATH.exists() and not force_refresh:
        try:
            return validate_dataset(pd.read_csv(DATASET_PATH))
        except Exception:
            pass  # corrupted / edited file -> rebuild from scikit-learn

    df = validate_dataset(load_iris_from_sklearn())
    save_dataset(df)
    return df


if __name__ == "__main__":
    data = get_dataset(force_refresh=True)
    print(f"Dataset loaded: {data.shape[0]} rows x {data.shape[1]} columns")
    print(f"Saved to: {DATASET_PATH}")
    print(data.head())
