"""
preprocessing.py
================
Data inspection, cleaning, validation and train/test splitting.

Leakage policy
--------------
Anything that *learns* from the data (median imputation, feature scaling) is
done inside scikit-learn Pipelines in ``model.py`` so it is fitted on the
training split only. The cleaning step here only performs row-level
operations that do not depend on statistics of other rows (type conversion,
duplicate and invalid-row removal).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils import (CLEAN_CSV, CLEANING_REPORT_JSON, FEATURES, RANDOM_STATE,
                   TARGET, TEST_SIZE, ensure_dirs, save_json)


def inspect_dataframe(df: pd.DataFrame) -> dict:
    """Return basic information about a DataFrame (shape, dtypes, NaNs)."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }


def detect_outliers_iqr(df: pd.DataFrame, factor: float = 1.5) -> dict:
    """Detect outliers per column with the 1.5 x IQR rule (detection only)."""
    result = {}
    for col in FEATURES + [TARGET]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - factor * iqr, q3 + factor * iqr
        mask = (df[col] < low) | (df[col] > high)
        result[col] = {
            "lower_bound": round(float(low), 4),
            "upper_bound": round(float(high), 4),
            "outlier_count": int(mask.sum()),
            "outlier_values": [round(float(v), 4) for v in df.loc[mask, col]],
        }
    return result


def clean_dataset(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean the raw data and document every step.

    Steps: standardise column names -> convert to numeric -> drop rows with
    missing target -> drop duplicates -> drop impossible (negative) values ->
    detect (but keep) statistical outliers.

    Returns the cleaned DataFrame and a cleaning report dictionary. When
    ``save`` is True the cleaned CSV and ``cleaning_report.json`` are written.
    """
    ensure_dirs()
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    report: dict = {"before": inspect_dataframe(df), "steps": []}

    # 1. Incorrect data types -> numeric
    coerced = {}
    for col in FEATURES + [TARGET]:
        na_before = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coerced[col] = int(df[col].isna().sum()) - na_before
    report["steps"].append({
        "step": "Convert columns to numeric",
        "values_that_could_not_be_converted": coerced,
    })

    # 2. Missing values
    missing = {c: int(v) for c, v in df.isna().sum().items()}
    n = len(df)
    df = df.dropna(subset=[TARGET])
    dropped_missing_target = n - len(df)
    feature_missing_left = int(df[FEATURES].isna().sum().sum())
    report["steps"].append({
        "step": "Handle missing values",
        "missing_per_column": missing,
        "rows_dropped_missing_target": dropped_missing_target,
        "missing_feature_values_remaining": feature_missing_left,
        "strategy": ("Rows without a Sales value are dropped. Any missing "
                     "feature values would be imputed with the TRAINING-set "
                     "median inside the model pipeline (prevents leakage)."),
    })

    # 3. Duplicates
    n = len(df)
    df = df.drop_duplicates()
    report["steps"].append({"step": "Remove duplicate rows",
                            "duplicates_removed": n - len(df)})

    # 4. Invalid values (advertising budgets and sales cannot be negative)
    n = len(df)
    invalid = (df[FEATURES + [TARGET]] < 0).any(axis=1)
    df = df.loc[~invalid]
    report["steps"].append({"step": "Remove impossible negative values",
                            "rows_removed": n - len(df)})

    df = df.reset_index(drop=True)

    # 5. Outliers: detect and report; keep them
    outliers = detect_outliers_iqr(df)
    report["steps"].append({
        "step": "Outlier analysis (1.5 x IQR rule)",
        "details": outliers,
        "decision": ("Outliers are reported but KEPT: they are plausible "
                     "real-world values (not data errors), and with only "
                     "~200 rows removing them would discard information."),
    })

    report["after"] = inspect_dataframe(df)
    report["rows_removed_total"] = report["before"]["rows"] - len(df)

    if save:
        df.to_csv(CLEAN_CSV, index=False)
        save_json(report, CLEANING_REPORT_JSON)
    return df, report


def validate_dataframe(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the cleaned data is not fit for modelling."""
    needed = FEATURES + [TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) < 30:
        raise ValueError(f"Too few rows to model reliably: {len(df)}")
    for col in needed:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' is not numeric.")
        if df[col].isna().all():
            raise ValueError(f"Column '{col}' contains only missing values.")
        if not np.isfinite(df[col].dropna()).all():
            raise ValueError(f"Column '{col}' contains infinite values.")
        if (df[col] < 0).any():
            raise ValueError(f"Column '{col}' contains negative values.")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")


def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE,
               random_state: int = RANDOM_STATE):
    """Separate features/target and make one reproducible train/test split.

    Returns ``X_train, X_test, y_train, y_test``. The same split is used to
    evaluate every model, which guarantees a fair comparison.
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
