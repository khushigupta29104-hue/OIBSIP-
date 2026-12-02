"""
preprocessing.py
----------------
Data cleaning, validation, feature engineering and the scikit-learn
preprocessing pipeline (imputation + encoding + scaling).

Leakage policy
    * Cleaning here only uses rules that look at a row on its own (invalid values,
      duplicates, spelling) - nothing is learned from the target.
    * Everything that *learns* from data (imputation values, scaling statistics,
      category lists) lives inside the scikit-learn pipeline, so it is fitted on
      the training split only.

Run on its own:   python preprocessing.py
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_loader import load_raw_dataset
from utils import (
    CLEAN_DATA_PATH,
    CLEANING_REPORT_PATH,
    ensure_directories,
    save_json,
    setup_logging,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Column definitions
# --------------------------------------------------------------------------- #
# Raw CarDekho column -> standard project column name.
# The raw 'model' column is dropped because 'car_name' == brand + model in every
# row (checked at run time), and 'Unnamed: 0' is only a row index.
RAW_TO_STANDARD = {
    "car_name": "Model",
    "brand": "Brand",
    "vehicle_age": "Vehicle_Age",
    "km_driven": "Km_Driven",
    "seller_type": "Seller_Type",
    "fuel_type": "Fuel_Type",
    "transmission_type": "Transmission",
    "mileage": "Mileage_kmpl",
    "engine": "Engine_cc",
    "max_power": "Max_Power_bhp",
    "seats": "Seats",
    "selling_price": "Selling_Price",
}

TARGET = "Selling_Price"                 # in Indian Rupees
DISPLAY_PRICE_COLUMN = "Selling_Price_Lakh"  # for charts only (NOT a model feature)

NUMERIC_FEATURES = [
    "Vehicle_Age", "Km_Driven", "Km_Per_Year", "Mileage_kmpl",
    "Engine_cc", "Max_Power_bhp", "Seats",
]
LOG_FEATURES = ["Km_Driven", "Km_Per_Year"]  # right-skewed -> log1p before scaling
PLAIN_NUMERIC_FEATURES = [c for c in NUMERIC_FEATURES if c not in LOG_FEATURES]
CATEGORICAL_FEATURES = ["Brand", "Model", "Fuel_Type", "Seller_Type", "Transmission"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Features a user types in on the dashboard (Km_Per_Year is derived automatically).
USER_INPUT_FEATURES = [f for f in FEATURES if f != "Km_Per_Year"]

FEATURE_LABELS = {
    "Brand": "Brand",
    "Model": "Car model",
    "Fuel_Type": "Fuel type",
    "Seller_Type": "Seller type",
    "Transmission": "Transmission",
    "Vehicle_Age": "Car age (years)",
    "Km_Driven": "Kilometres driven",
    "Km_Per_Year": "Kilometres per year",
    "Mileage_kmpl": "Mileage (km/l)",
    "Engine_cc": "Engine size (cc)",
    "Max_Power_bhp": "Maximum power (bhp)",
    "Seats": "Seats",
}

# Rules for rows that are physically impossible / implausible and therefore invalid.
# (Merely *extreme* values, e.g. a Ferrari's price, are real and are KEPT.)
VALIDATION_RULES: dict[str, tuple[str, Any]] = {
    "Selling price must be > 0": ("Selling_Price", lambda s: s <= 0),
    "Vehicle age must be >= 0": ("Vehicle_Age", lambda s: s < 0),
    "Kilometres driven must be between 0 and 1,000,000": ("Km_Driven", lambda s: (s < 0) | (s > 1_000_000)),
    "Seats must be between 2 and 14": ("Seats", lambda s: (s < 2) | (s > 14)),
    "Engine size must be > 0 cc": ("Engine_cc", lambda s: s <= 0),
    "Maximum power must be > 0 bhp": ("Max_Power_bhp", lambda s: s <= 0),
    "Mileage must be > 0 km/l": ("Mileage_kmpl", lambda s: s <= 0),
}

# Scope rule: a brand with fewer than this many listings (e.g. a single Ferrari) cannot be learned from,
# and one such record can dominate the test error. They are removed and listed in the cleaning report.
MIN_BRAND_RECORDS = 5

FUEL_CANONICAL = {"cng": "CNG", "lpg": "LPG", "petrol": "Petrol", "diesel": "Diesel", "electric": "Electric"}


# --------------------------------------------------------------------------- #
# Cleaning helpers
# --------------------------------------------------------------------------- #
def _clean_text(series: pd.Series) -> pd.Series:
    """Trim, collapse repeated spaces and turn blank-like strings into NaN."""
    out = series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    blank = series.isna() | out.str.lower().isin(["", "nan", "none", "null", "n/a"])
    return out.mask(blank)


def _harmonise_case(series: pd.Series) -> pd.Series:
    """Map spellings that differ only by letter case (e.g. 'ISUZU'/'Isuzu') to the most frequent one."""
    lowered = series.str.lower()
    canonical = series.groupby(lowered).agg(lambda s: s.value_counts().idxmax())
    return lowered.map(canonical)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features computed from other columns (used in training AND prediction)."""
    out = df.copy()
    age = pd.to_numeric(out["Vehicle_Age"], errors="coerce").clip(lower=1)  # avoid /0 for brand-new cars
    out["Km_Per_Year"] = pd.to_numeric(out["Km_Driven"], errors="coerce") / age
    return out


def _iqr_outlier_summary(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Investigate outliers with the 1.5 x IQR rule (reported, not blindly removed)."""
    summary: dict[str, dict[str, float]] = {}
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < low) | (df[col] > high)).sum())
        summary[col] = {
            "q1": float(q1), "q3": float(q3), "lower_fence": float(low), "upper_fence": float(high),
            "n_outliers": n_out, "pct_outliers": round(100 * n_out / len(df), 2),
            "min": float(df[col].min()), "max": float(df[col].max()),
        }
    return summary


# --------------------------------------------------------------------------- #
# Main cleaning function
# --------------------------------------------------------------------------- #
def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean the raw CarDekho data.

    Steps: inspect -> rename/select columns -> fix text inconsistencies ->
    handle missing values -> remove duplicates -> validate values ->
    investigate outliers -> engineer features.

    Returns (clean_dataframe, report_dictionary).
    """
    report: dict[str, Any] = {"raw_rows": int(len(raw)), "raw_columns": list(map(str, raw.columns))}
    report["raw_dtypes"] = {c: str(t) for c, t in raw.dtypes.items()}
    report["raw_missing_values"] = {c: int(v) for c, v in raw.isna().sum().items()}

    # --- sanity check on the redundant 'model' column ------------------------
    if {"car_name", "brand", "model"}.issubset(raw.columns):
        same = (raw["car_name"].astype(str).str.strip() == (raw["brand"].astype(str).str.strip() + " " + raw["model"].astype(str).str.strip()))
        report["car_name_equals_brand_plus_model_pct"] = round(100 * float(same.mean()), 2)

    # --- select + rename columns -------------------------------------------
    df = raw[list(RAW_TO_STANDARD)].rename(columns=RAW_TO_STANDARD).copy()
    report["columns_dropped"] = {
        "Unnamed: 0": "row index only - carries no information",
        "model": "redundant: 'car_name' already equals brand + model",
    }

    # --- inconsistent categories --------------------------------------------
    before = {c: int(df[c].nunique()) for c in ["Brand", "Model", "Fuel_Type", "Seller_Type", "Transmission"]}
    for col in ["Brand", "Model", "Fuel_Type", "Seller_Type", "Transmission"]:
        df[col] = _clean_text(df[col])
    df["Fuel_Type"] = df["Fuel_Type"].str.lower().map(FUEL_CANONICAL).fillna(df["Fuel_Type"])
    df["Seller_Type"] = df["Seller_Type"].str.title()
    df["Transmission"] = df["Transmission"].str.title()
    df["Brand"] = _harmonise_case(df["Brand"])
    # make sure the model name starts with the harmonised brand spelling
    df["Model"] = [
        (b + m[len(b):]) if isinstance(b, str) and isinstance(m, str) and m.lower().startswith(b.lower()) else m
        for b, m in zip(df["Brand"], df["Model"])
    ]
    df["Model"] = _harmonise_case(df["Model"])
    after = {c: int(df[c].nunique()) for c in before}
    report["category_counts_before_after_harmonising"] = {c: [before[c], after[c]] for c in before}

    # --- numeric types --------------------------------------------------------
    for col in NUMERIC_FEATURES + [TARGET]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- missing values -------------------------------------------------------
    report["missing_values_after_text_cleaning"] = {c: int(v) for c, v in df.isna().sum().items()}
    n_missing_target = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET])
    report["rows_removed_missing_target"] = n_missing_target
    report["missing_value_strategy"] = (
        "Rows without a selling price are removed (nothing to learn from). Missing feature values, if any, "
        "are NOT filled here: the model pipeline imputes them (median for numbers, most frequent for "
        "categories) using training data only, which avoids data leakage."
    )

    # --- duplicates -----------------------------------------------------------
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicate_rows_removed"] = n_dup

    # --- validation -----------------------------------------------------------
    invalid_removed: dict[str, int] = {}
    for rule_name, (col, bad) in VALIDATION_RULES.items():
        mask = bad(df[col]).fillna(False)
        invalid_removed[rule_name] = int(mask.sum())
        df = df.loc[~mask].reset_index(drop=True)
    report["invalid_rows_removed"] = invalid_removed

    # --- scope rule: very rare brands -----------------------------------------
    brand_counts = df["Brand"].value_counts()
    rare_brands = brand_counts[brand_counts < MIN_BRAND_RECORDS]
    report["rare_brands_removed"] = {str(b): int(n) for b, n in rare_brands.items()}
    report["rare_brand_rule"] = (
        f"Brands with fewer than {MIN_BRAND_RECORDS} listings are excluded: a model cannot learn a brand "
        "from 1-4 examples, and a single ultra-luxury record can dominate the error metrics. "
        "Change MIN_BRAND_RECORDS in preprocessing.py to alter this."
    )
    df = df[~df["Brand"].isin(rare_brands.index)].reset_index(drop=True)

    # --- outlier investigation (after invalid rows are gone) ---------------
    report["outlier_summary_iqr"] = _iqr_outlier_summary(
        df, ["Selling_Price", "Vehicle_Age", "Km_Driven", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp"]
    )
    report["outlier_policy"] = (
        "Extreme but genuine values (e.g. luxury-car prices, high power) are kept because they are real "
        "market observations; implausible values are removed by the validation rules above. Skewness is "
        "handled by log-transforming the target and kilometre features inside the model pipeline."
    )

    # --- feature engineering --------------------------------------------------
    df = add_derived_features(df)
    df[DISPLAY_PRICE_COLUMN] = df[TARGET] / 1e5
    report["features_engineered"] = {
        "Km_Per_Year": "Km_Driven / max(Vehicle_Age, 1) - how intensively the car was used",
        "Brand / Model": "taken from the dataset's brand and car_name columns (high-cardinality 'Model' is grouped by the encoder, see build_preprocessor)",
        "Selling_Price_Lakh": "price / 100,000 - for readable charts only, never used as a feature",
        "Vehicle_Age": "provided directly by the dataset (manufacturing year is not available)",
    }

    ordered = ["Brand", "Model", "Vehicle_Age", "Km_Driven", "Km_Per_Year", "Fuel_Type", "Transmission",
               "Seller_Type", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Seats", TARGET, DISPLAY_PRICE_COLUMN]
    df = df[ordered]
    df["Seats"] = df["Seats"].astype(int)

    report["final_rows"] = int(len(df))
    report["final_columns"] = list(df.columns)
    report["rows_removed_total"] = report["raw_rows"] - report["final_rows"]
    report["cardinality"] = {c: int(df[c].nunique()) for c in CATEGORICAL_FEATURES}
    logger.info(
        "Cleaning done: %d -> %d rows (duplicates: %d, invalid: %d, rare-brand rows: %d).",
        report["raw_rows"], report["final_rows"], n_dup, sum(invalid_removed.values()),
        sum(report["rare_brands_removed"].values()),
    )
    return df, report


def run_preprocessing() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw data, clean it, and save the cleaned CSV + cleaning report."""
    ensure_directories()
    raw = load_raw_dataset()
    logger.info("Raw dataset: shape=%s", raw.shape)
    clean, report = clean_dataset(raw)
    clean.to_csv(CLEAN_DATA_PATH, index=False, encoding="utf-8")
    save_json(report, CLEANING_REPORT_PATH)
    logger.info("Saved cleaned dataset -> %s", CLEAN_DATA_PATH)
    logger.info("Saved cleaning report -> %s", CLEANING_REPORT_PATH)
    return clean, report


# --------------------------------------------------------------------------- #
# Model-ready data + sklearn preprocessing pipeline
# --------------------------------------------------------------------------- #
def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into the feature matrix X and the target y (price in INR)."""
    return df[FEATURES].copy(), df[TARGET].copy()


def build_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessing step that is placed *inside* every model pipeline.

    * Skewed numeric features -> median impute -> log1p -> standard scale
    * Other numeric features  -> median impute -> standard scale
    * Brand / Model           -> most-frequent impute -> one-hot; rare categories are pooled into an
                                 'infrequent' bucket (keeps the high-cardinality 'Model' column manageable)
    * Fuel / Seller / Gearbox -> most-frequent impute -> one-hot
    Unknown categories seen at prediction time are mapped to the 'infrequent' bucket (never crash).
    """
    log_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    def one_hot(min_freq: int) -> Pipeline:
        return Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq, sparse_output=False)),
        ])

    return ColumnTransformer(
        transformers=[
            ("log_num", log_numeric, LOG_FEATURES),
            ("num", plain_numeric, PLAIN_NUMERIC_FEATURES),
            ("brand", one_hot(20), ["Brand"]),
            ("model", one_hot(15), ["Model"]),
            ("cat", one_hot(1), ["Fuel_Type", "Seller_Type", "Transmission"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------- #
# Helpers for the dashboard / prediction
# --------------------------------------------------------------------------- #
def get_input_bounds(df: pd.DataFrame) -> dict[str, Any]:
    """Valid ranges and category lists learned from the cleaned data (saved with the model)."""
    numeric = {}
    for col in ["Vehicle_Age", "Km_Driven", "Mileage_kmpl", "Engine_cc", "Max_Power_bhp", "Seats"]:
        numeric[col] = {
            "min": float(df[col].min()), "max": float(df[col].max()),
            "p01": float(df[col].quantile(0.01)), "p99": float(df[col].quantile(0.99)),
            "median": float(df[col].median()),
        }
    return {
        "numeric": numeric,
        "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "brand_to_models": {b: sorted(g["Model"].unique().tolist()) for b, g in df.groupby("Brand")},
    }


def build_model_defaults(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Typical specification of each model (median numbers, most common categories) used to pre-fill the form."""
    defaults: dict[str, dict[str, Any]] = {}
    for model, g in df.groupby("Model"):
        defaults[model] = {
            "Brand": g["Brand"].iloc[0],
            "Vehicle_Age": float(g["Vehicle_Age"].median()),
            "Km_Driven": float(g["Km_Driven"].median()),
            "Mileage_kmpl": float(round(g["Mileage_kmpl"].median(), 1)),
            "Engine_cc": float(g["Engine_cc"].median()),
            "Max_Power_bhp": float(round(g["Max_Power_bhp"].median(), 1)),
            "Seats": int(g["Seats"].mode().iloc[0]),
            "Fuel_Type": g["Fuel_Type"].mode().iloc[0],
            "Transmission": g["Transmission"].mode().iloc[0],
            "Seller_Type": g["Seller_Type"].mode().iloc[0],
            "n_records": int(len(g)),
        }
    return defaults


def validate_user_input(inputs: dict[str, Any], bounds: dict[str, Any]) -> tuple[list[str], list[str]]:
    """
    Check user-supplied car details.

    Returns (errors, warnings):
      * errors   -> impossible / missing values; prediction must NOT run
      * warnings -> values outside the range seen in training data; the estimate is an extrapolation
    """
    errors: list[str] = []
    warnings: list[str] = []

    for feat in USER_INPUT_FEATURES:
        if feat not in inputs or inputs[feat] is None or (isinstance(inputs[feat], str) and not inputs[feat].strip()):
            errors.append(f"Please provide a value for '{FEATURE_LABELS[feat]}'.")
    if errors:
        return errors, warnings

    # numeric checks
    positive_only = {"Engine_cc", "Max_Power_bhp", "Mileage_kmpl"}
    for col, limits in bounds["numeric"].items():
        try:
            value = float(inputs[col])
        except (TypeError, ValueError):
            errors.append(f"'{FEATURE_LABELS[col]}' must be a number.")
            continue
        if not np.isfinite(value):
            errors.append(f"'{FEATURE_LABELS[col]}' must be a finite number.")
        elif value < 0:
            errors.append(f"'{FEATURE_LABELS[col]}' cannot be negative.")
        elif col in positive_only and value <= 0:
            errors.append(f"'{FEATURE_LABELS[col]}' must be greater than zero.")
        elif col == "Seats" and not 2 <= value <= 14:
            errors.append("'Seats' must be between 2 and 14.")
        elif value < limits["min"] or value > limits["max"]:
            warnings.append(
                f"{FEATURE_LABELS[col]} = {value:g} is outside the range seen in the data "
                f"({limits['min']:g} - {limits['max']:g}); the estimate may be unreliable."
            )

    # categorical checks
    for col, allowed in bounds["categories"].items():
        if inputs[col] not in allowed:
            errors.append(f"'{inputs[col]}' is not a known value for '{FEATURE_LABELS[col]}'.")

    # brand / model consistency
    if not errors:
        models = bounds["brand_to_models"].get(inputs["Brand"], [])
        if inputs["Model"] not in models:
            errors.append(f"'{inputs['Model']}' is not a {inputs['Brand']} model in the dataset.")
    return errors, warnings


def build_input_frame(inputs: dict[str, Any]) -> pd.DataFrame:
    """Turn the user's inputs into a one-row dataframe with exactly the training features."""
    row = {feat: inputs[feat] for feat in USER_INPUT_FEATURES}
    return add_derived_features(pd.DataFrame([row]))[FEATURES]


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    setup_logging()
    clean_df, rep = run_preprocessing()
    print("\nCleaned dataset shape:", clean_df.shape)
    print(clean_df.head())
    print("\nRows removed:", rep["rows_removed_total"], "| duplicates:", rep["duplicate_rows_removed"])
