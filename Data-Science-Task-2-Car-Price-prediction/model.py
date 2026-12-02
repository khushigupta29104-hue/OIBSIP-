"""
model.py
--------
Model definitions, training, evaluation, interpretation, saving/loading and
prediction.

All four required regression algorithms are trained inside the same pipeline:

    TransformedTargetRegressor( Pipeline[ preprocessing -> regressor ],  log1p / expm1 )

* The preprocessing is part of the saved pipeline, so predictions use exactly the
  same encoding/scaling as training.
* Prices are right-skewed (a Maruti Alto vs. a Ferrari), so models learn
  log(price) and predictions are converted back to rupees automatically.
"""
from __future__ import annotations

import logging
import platform
import time
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from preprocessing import (
    FEATURE_LABELS,
    FEATURES,
    add_derived_features,
    build_input_frame,
    build_preprocessor,
    get_input_bounds,
    prepare_xy,
    validate_user_input,
)
from utils import (
    BEST_MODEL_PATH,
    COMPARISON_PATH,
    CV_FOLDS,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_directories,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Candidate models
# --------------------------------------------------------------------------- #
def get_candidate_models(fast: bool = False) -> dict[str, tuple[Any, dict[str, list]]]:
    """
    The four required regression algorithms with small, sensible hyper-parameter grids.
    Grid keys are prefixed with 'regressor__model__' because the estimator sits inside the pipeline.
    `fast=True` shrinks the grids for a quick smoke test.
    """
    p = "regressor__model__"
    models: dict[str, tuple[Any, dict[str, list]]] = {
        "Linear Regression": (LinearRegression(), {}),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {p + "max_depth": [12] if fast else [8, 12, 16], p + "min_samples_leaf": [3] if fast else [2, 5]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {p + "n_estimators": [60] if fast else [250], p + "min_samples_leaf": [1] if fast else [1, 2]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {p + "n_estimators": [100] if fast else [300], p + "max_depth": [3] if fast else [3, 5],
             p + "learning_rate": [0.1]},
        ),
    }
    return models


def build_pipeline(estimator: Any) -> TransformedTargetRegressor:
    """Preprocessing + estimator, wrapped so the model learns log(price)."""
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, MSE, RMSE and R2 (all computed on the original rupee scale)."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def split_data(df: pd.DataFrame):
    """80:20 train/test split with a fixed random_state."""
    X, y = prepare_xy(df)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def train_all_models(X_train, X_test, y_train, y_test, fast: bool = False):
    """
    Train every candidate model (grid-searched with K-fold CV on the TRAINING data only) and
    evaluate on the held-out test set.

    Returns (results_df, fitted_models, test_predictions, best_params).
    """
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

    rows, fitted, predictions, best_params = [], {}, {}, {}
    for name, (estimator, grid) in get_candidate_models(fast).items():
        logger.info("Training %-18s ...", name)
        start = time.time()
        search = GridSearchCV(build_pipeline(estimator), param_grid=grid, cv=cv, scoring=scoring,
                              refit="rmse", n_jobs=1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        elapsed = time.time() - start

        pred_test = best.predict(X_test)
        pred_train = best.predict(X_train)
        test_metrics = evaluate(y_test, pred_test)
        idx = search.best_index_
        rows.append({
            "Model": name,
            "MAE": test_metrics["MAE"], "MSE": test_metrics["MSE"],
            "RMSE": test_metrics["RMSE"], "R2": test_metrics["R2"],
            "Train_R2": float(r2_score(y_train, pred_train)),
            "CV_RMSE": float(-search.cv_results_["mean_test_rmse"][idx]),
            "CV_R2": float(search.cv_results_["mean_test_r2"][idx]),
            "Train_Time_s": round(elapsed, 1),
        })
        fitted[name] = best
        predictions[name] = np.asarray(pred_test)
        best_params[name] = {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()}
        logger.info("  -> test R2=%.4f  RMSE=%.0f  MAE=%.0f  (%.1fs)", test_metrics["R2"],
                    test_metrics["RMSE"], test_metrics["MAE"], elapsed)

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return results, fitted, predictions, best_params


def select_best_model(results: pd.DataFrame) -> str:
    """Best model = lowest test RMSE (ties are broken by higher R2)."""
    ordered = results.sort_values(["RMSE", "R2"], ascending=[True, False])
    return str(ordered.iloc[0]["Model"])


# --------------------------------------------------------------------------- #
# Interpretation
# --------------------------------------------------------------------------- #
def compute_feature_importance(model, X_test: pd.DataFrame, y_test: pd.Series, n_repeats: int = 10) -> pd.DataFrame:
    """
    Permutation importance on the held-out test set.

    Each ORIGINAL feature (not each one-hot column) is shuffled; the importance is how much the test R2 drops.
    It works for every model type and is easy to explain: 'if we scramble this column, how much worse
    do the predictions get?'
    """
    result = permutation_importance(model, X_test, y_test, scoring="r2", n_repeats=n_repeats,
                                    random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({
        "Feature": X_test.columns,
        "Label": [FEATURE_LABELS.get(c, c) for c in X_test.columns],
        "Importance": result.importances_mean,
        "Std": result.importances_std,
    })
    positive = imp["Importance"].clip(lower=0)
    imp["Share_%"] = 100 * positive / positive.sum() if positive.sum() > 0 else 0.0
    return imp.sort_values("Importance", ascending=False).reset_index(drop=True)


def _predict_with_override(model, X_ref: pd.DataFrame, feature: str, value) -> float:
    """Average predicted price if every car in X_ref had `feature` = `value` (derived features kept consistent)."""
    X = X_ref.copy()
    X[feature] = value
    X = add_derived_features(X)[FEATURES]
    return float(np.mean(model.predict(X)))


def effect_curve(model, X_ref: pd.DataFrame, feature: str, values) -> pd.DataFrame:
    """Model-estimated average price for a range of `values` of one feature (others as in the data)."""
    return pd.DataFrame({feature: list(values),
                         "Predicted_Price": [_predict_with_override(model, X_ref, feature, v) for v in values]})


def error_statistics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Percentage-error statistics used to show an honest uncertainty range on predictions."""
    ape = np.abs(np.asarray(y_true) - np.asarray(y_pred)) / np.asarray(y_true)
    return {
        "median_abs_pct_error": float(np.median(ape)),
        "p80_abs_pct_error": float(np.quantile(ape, 0.80)),
        "share_within_20pct": float(np.mean(ape <= 0.20)),
    }


# --------------------------------------------------------------------------- #
# Saving / loading
# --------------------------------------------------------------------------- #
def save_artifacts(bundle: dict[str, Any], comparison: dict[str, Any]) -> None:
    """Save the best model bundle and the model-comparison data with Joblib."""
    ensure_directories()
    joblib.dump(bundle, BEST_MODEL_PATH)
    joblib.dump(comparison, COMPARISON_PATH)
    logger.info("Saved best model       -> %s", BEST_MODEL_PATH)
    logger.info("Saved model comparison -> %s", COMPARISON_PATH)


def build_bundle(best_name: str, best_model, results: pd.DataFrame, best_params: dict, df: pd.DataFrame,
                 X_train, X_test, y_test, y_pred_best) -> dict[str, Any]:
    """Everything needed to make and explain a prediction later (pipeline + metadata)."""
    row = results.loc[results["Model"] == best_name].iloc[0]
    return {
        "pipeline": best_model,                      # preprocessing + model in one object
        "model_name": best_name,
        "best_params": best_params.get(best_name, {}),
        "features": FEATURES,
        "metrics": {k: float(row[k]) for k in ["MAE", "MSE", "RMSE", "R2", "CV_RMSE", "CV_R2", "Train_R2"]},
        "error_stats": error_statistics(y_test.values, y_pred_best),
        "bounds": get_input_bounds(df),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "dataset_rows": int(len(df)),
        "random_state": RANDOM_STATE,
        "currency": "INR",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }


def load_best_model() -> dict[str, Any]:
    """Load the saved best-model bundle (raises a helpful error if it has not been trained yet)."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"{BEST_MODEL_PATH.name} not found. Run `python train.py` first.")
    try:
        return joblib.load(BEST_MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {BEST_MODEL_PATH.name} ({exc}). It may have been saved with a different "
            "scikit-learn version - run `python train.py` again."
        ) from exc


def load_comparison() -> dict[str, Any]:
    """Load the saved model-comparison data."""
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(f"{COMPARISON_PATH.name} not found. Run `python train.py` first.")
    try:
        return joblib.load(COMPARISON_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load {COMPARISON_PATH.name} ({exc}). Run `python train.py` again.") from exc


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict_price(bundle: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """
    Validate the inputs, apply the saved pipeline and return the estimated price (INR).

    Raises ValueError with a readable message if the inputs are invalid.
    The returned dict has: price, low, high (typical-error range), warnings.
    """
    errors, warnings = validate_user_input(inputs, bundle["bounds"])
    if errors:
        raise ValueError(" ".join(errors))
    frame = build_input_frame(inputs)
    price = float(max(bundle["pipeline"].predict(frame)[0], 0.0))
    pct = bundle["error_stats"]["p80_abs_pct_error"]
    return {"price": price, "low": price * (1 - pct), "high": price * (1 + pct), "pct": pct, "warnings": warnings}


def predict_many(bundle: dict[str, Any], frames: pd.DataFrame) -> np.ndarray:
    """Predict prices for a dataframe that already contains the training features."""
    return bundle["pipeline"].predict(frames[FEATURES])
