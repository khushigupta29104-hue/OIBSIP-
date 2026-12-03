"""
model.py
========
Model definitions, training, evaluation, persistence and prediction for the
four regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

Every model is a scikit-learn Pipeline (median imputer -> optional scaler ->
estimator). Hyper-parameters of the three non-linear models are tuned with a
small grid search using 5-fold cross-validation on the TRAINING split only.
The untouched test split is used once, to compare the final models.
"""

from __future__ import annotations

import platform
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils import (ALL_MODELS_DIR, BEST_MODEL_PATH, COMPARISON_CSV, CV_FOLDS,
                   FEATURES, IMPORTANCE_CSV, METADATA_JSON, MODELS_DIR,
                   PREDICTIONS_CSV, RANDOM_STATE, TARGET, TREE_MODELS,
                   ensure_dirs, load_json, now_iso, save_json)


# --------------------------------------------------------------------------- #
# Definitions
# --------------------------------------------------------------------------- #
def _steps(scale: bool) -> list:
    """Preprocessing steps shared by all models (fitted on training data)."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def get_model_definitions(random_state: int = RANDOM_STATE) -> dict:
    """Return ``{name: (pipeline, param_grid)}`` for the four algorithms."""
    return {
        "Linear Regression": (
            Pipeline(_steps(scale=True) + [("model", LinearRegression())]),
            {},
        ),
        "Decision Tree Regressor": (
            Pipeline(_steps(scale=False) + [
                ("model", DecisionTreeRegressor(random_state=random_state))]),
            {"model__max_depth": [2, 3, 4, 5, 6, 8, None],
             "model__min_samples_leaf": [1, 2, 4, 8]},
        ),
        "Random Forest Regressor": (
            Pipeline(_steps(scale=False) + [
                ("model", RandomForestRegressor(random_state=random_state))]),
            {"model__n_estimators": [100, 300],
             "model__max_depth": [3, 5, 8, None],
             "model__min_samples_leaf": [1, 2, 4]},
        ),
        "Gradient Boosting Regressor": (
            Pipeline(_steps(scale=False) + [
                ("model", GradientBoostingRegressor(random_state=random_state))]),
            {"model__n_estimators": [100, 200, 300],
             "model__learning_rate": [0.03, 0.1],
             "model__max_depth": [2, 3],
             "model__subsample": [1.0, 0.8]},
        ),
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_model(model, X, y) -> dict:
    """Return MAE, MSE, RMSE and R2 of ``model`` on ``(X, y)``."""
    pred = model.predict(X)
    mse = mean_squared_error(y, pred)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y, pred)),
    }


def select_best_model(results: pd.DataFrame) -> str:
    """Pick the best model: lowest test RMSE, ties broken by highest R2."""
    ordered = results.sort_values(["RMSE", "R2"], ascending=[True, False])
    return str(ordered.iloc[0]["Model"])


def train_and_evaluate(X_train, X_test, y_train, y_test,
                       random_state: int = RANDOM_STATE, verbose: bool = True):
    """Train all four models and evaluate them on the same test set.

    Returns
    -------
    models : dict[str, Pipeline]       fitted pipelines
    results : pd.DataFrame             one row per model (sorted best first)
    predictions : pd.DataFrame         test-set features, actuals, predictions
    best_name : str                    name of the selected model
    """
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    models: dict = {}
    rows: list = []

    for name, (pipe, grid) in get_model_definitions(random_state).items():
        start = time.time()
        if grid:
            search = GridSearchCV(pipe, grid, cv=cv,
                                  scoring="neg_root_mean_squared_error",
                                  n_jobs=1)
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
            cv_rmse = float(-search.best_score_)
            params = {k.replace("model__", ""): v
                      for k, v in search.best_params_.items()}
        else:
            fitted = pipe.fit(X_train, y_train)
            cv_rmse = float(-cross_val_score(
                pipe, X_train, y_train, cv=cv,
                scoring="neg_root_mean_squared_error").mean())
            params = {}
        elapsed = time.time() - start

        test = evaluate_model(fitted, X_test, y_test)
        train_r2 = float(r2_score(y_train, fitted.predict(X_train)))
        models[name] = fitted
        rows.append({
            "Model": name,
            **test,
            "CV_RMSE_train": cv_rmse,
            "Train_R2": train_r2,
            "Best_Params": str(params) if params else "none (no tuning)",
            "Training_Seconds": round(elapsed, 2),
        })
        if verbose:
            print(f"[model] {name:<28} RMSE={test['RMSE']:.4f}  "
                  f"R2={test['R2']:.4f}  ({elapsed:.1f}s)")

    results = pd.DataFrame(rows)
    best_name = select_best_model(results)
    results = results.sort_values(["RMSE", "R2"], ascending=[True, False]
                                  ).reset_index(drop=True)
    results.insert(0, "Rank", range(1, len(results) + 1))
    results["Best"] = results["Model"] == best_name

    predictions = X_test.copy()
    predictions[f"Actual_{TARGET}"] = y_test.values
    for name, fitted in models.items():
        predictions[f"Predicted_{name}"] = fitted.predict(X_test)
    return models, results, predictions.reset_index(drop=True), best_name


# --------------------------------------------------------------------------- #
# Feature importance
# --------------------------------------------------------------------------- #
def compute_feature_importance(models: dict, X_test, y_test,
                               random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Impurity importance (tree models) and permutation importance (all)."""
    rows = []
    for name, fitted in models.items():
        if name in TREE_MODELS:
            imp = fitted.named_steps["model"].feature_importances_
            for feat, val in zip(FEATURES, imp):
                rows.append({"Model": name, "Feature": feat,
                             "Importance": float(val), "Type": "impurity"})
        perm = permutation_importance(fitted, X_test, y_test, n_repeats=30,
                                      random_state=random_state,
                                      scoring="neg_root_mean_squared_error")
        for feat, val in zip(FEATURES, perm.importances_mean):
            rows.append({"Model": name, "Feature": feat,
                         "Importance": float(val), "Type": "permutation"})
    return pd.DataFrame(rows)


def linear_coefficients(fitted_linear: Pipeline) -> dict:
    """Coefficients of the Linear Regression pipeline in ORIGINAL units."""
    reg = fitted_linear.named_steps["model"]
    scaler = fitted_linear.named_steps["scaler"]
    coefs = reg.coef_ / scaler.scale_
    intercept = float(reg.intercept_ - np.sum(coefs * scaler.mean_))
    return {"intercept": intercept,
            "coefficients": {f: float(c) for f, c in zip(FEATURES, coefs)}}


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def save_artifacts(models: dict, results: pd.DataFrame,
                   predictions: pd.DataFrame, importance: pd.DataFrame,
                   best_name: str, clean_df: pd.DataFrame,
                   split_info: dict) -> dict:
    """Save models (Joblib), result tables and a metadata JSON file."""
    ensure_dirs()
    for name, fitted in models.items():
        joblib.dump(fitted, ALL_MODELS_DIR / f"{_slug(name)}.pkl")
    joblib.dump(models[best_name], BEST_MODEL_PATH)

    results.to_csv(COMPARISON_CSV, index=False)
    predictions.to_csv(PREDICTIONS_CSV, index=False)
    importance.to_csv(IMPORTANCE_CSV, index=False)

    ranges = {c: {"min": float(clean_df[c].min()), "max": float(clean_df[c].max()),
                  "mean": float(clean_df[c].mean()),
                  "median": float(clean_df[c].median())}
              for c in FEATURES + [TARGET]}
    metadata = {
        "best_model": best_name,
        "selection_criterion": ("Lowest RMSE on the held-out test set "
                                "(ties broken by highest R2)."),
        "features": FEATURES,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        **split_info,
        "data_ranges": ranges,
        "best_model_params": results.loc[results["Best"], "Best_Params"].iloc[0],
        "linear_regression_original_units": linear_coefficients(
            models["Linear Regression"]),
        "trained_at": now_iso(),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    save_json(metadata, METADATA_JSON)
    return metadata


def load_best_model():
    """Load the saved best model. Raises a clear error if it is missing."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{BEST_MODEL_PATH.name} not found. Run `python train.py` first.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(BEST_MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Could not load the saved model: {exc}") from exc


def load_metadata() -> dict:
    """Load ``models/model_metadata.json``."""
    return load_json(METADATA_JSON)


def load_comparison() -> pd.DataFrame:
    """Load ``models/model_comparison.csv``."""
    if not COMPARISON_CSV.exists():
        raise FileNotFoundError(f"{COMPARISON_CSV.name} not found.")
    return pd.read_csv(COMPARISON_CSV)


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def validate_inputs(tv: float, radio: float, newspaper: float) -> None:
    """Raise ``ValueError`` for missing, non-numeric, infinite or negative input."""
    for label, value in (("TV", tv), ("Radio", radio), ("Newspaper", newspaper)):
        if value is None:
            raise ValueError(f"{label} budget is required.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} budget must be a number.") from exc
        if not np.isfinite(number):
            raise ValueError(f"{label} budget must be a finite number.")
        if number < 0:
            raise ValueError(f"{label} budget cannot be negative.")


def predict_sales(model, tv: float, radio: float, newspaper: float) -> float:
    """Predict sales for one set of advertising budgets."""
    validate_inputs(tv, radio, newspaper)
    frame = pd.DataFrame([[tv, radio, newspaper]], columns=FEATURES)
    return float(model.predict(frame)[0])


def predict_dataframe(model, df: pd.DataFrame) -> pd.DataFrame:
    """Predict sales for many rows (columns TV, Radio, Newspaper required)."""
    cols = {c.lower(): c for c in df.columns}
    missing = [f for f in FEATURES if f.lower() not in cols]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}. "
                         f"Required columns: {', '.join(FEATURES)}.")
    data = df[[cols[f.lower()] for f in FEATURES]].copy()
    data.columns = FEATURES
    data = data.apply(pd.to_numeric, errors="coerce")
    if data.isna().any().any():
        raise ValueError("All values must be numeric and non-empty.")
    if (data < 0).any().any() or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Budgets must be finite and non-negative.")
    data["Predicted_Sales"] = model.predict(data[FEATURES])
    return data
