"""
model.py
--------
Model definitions, training, evaluation and prediction.

Data-leakage protection
-----------------------
* The dataset is split (80:20, stratified) BEFORE any fitting happens.
* Scaling lives inside a scikit-learn `Pipeline`, so the `StandardScaler` is
  fitted on the training data only and merely *applied* to the test data.
* Cross-validation is run on the training set only; the test set is used once
  for the final comparison.
"""

from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils import (
    BEST_MODEL_PATH,
    COMPARISON_PATH,
    FEATURES,
    MODELS_DIR,
    SPECIES,
    TARGET,
    save_artifact,
    slugify,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def get_models() -> dict:
    """
    Return the four classifiers as pipelines.

    Scaling is used for Logistic Regression and KNN (they are sensitive to
    feature scale). Tree-based models do not need scaling.
    """
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": Pipeline(
            [("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))]
        ),
    }


def split_data(df: pd.DataFrame):
    """80:20 stratified train/test split with a fixed random_state."""
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute every metric on the held-out test set."""
    y_pred = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=SPECIES),
        "report_dict": classification_report(
            y_test, y_pred, labels=SPECIES, output_dict=True, zero_division=0
        ),
        "report_text": classification_report(
            y_test, y_pred, labels=SPECIES, zero_division=0
        ),
    }


def train_and_compare(df: pd.DataFrame) -> dict:
    """Train all models, evaluate them and pick the best one."""
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fitted, details, rows = {}, {}, []
    for name, pipeline in get_models().items():
        # Cross-validation uses TRAINING data only (no test-set leakage)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        pipeline.fit(X_train, y_train)
        result = evaluate_model(pipeline, X_test, y_test)

        fitted[name] = pipeline
        details[name] = {
            "confusion_matrix": result.pop("confusion_matrix"),
            "report_dict": result.pop("report_dict"),
            "report_text": result.pop("report_text"),
        }
        rows.append(
            {
                "Model": name,
                **result,
                "CV Accuracy (mean)": float(cv_scores.mean()),
                "CV Accuracy (std)": float(cv_scores.std()),
            }
        )

    metrics = pd.DataFrame(rows)
    # Best model = highest test F1; ties are broken by accuracy, then CV accuracy
    metrics = metrics.sort_values(
        ["F1-Score", "Accuracy", "CV Accuracy (mean)"], ascending=False
    ).reset_index(drop=True)
    best_name = metrics.loc[0, "Model"]

    return {
        "metrics": metrics,
        "details": details,
        "models": fitted,
        "best_model_name": best_name,
        "split": {
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_fraction": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "test_class_counts": y_test.value_counts().reindex(SPECIES).to_dict(),
        },
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def train_pipeline(df: pd.DataFrame) -> dict:
    """Train everything and save all artifacts with Joblib."""
    results = train_and_compare(df)
    best_name = results["best_model_name"]
    best_row = results["metrics"].iloc[0].to_dict()

    # Every model on its own + the comparison bundle + the best model bundle
    for name, pipeline in results["models"].items():
        save_artifact(pipeline, MODELS_DIR / f"{slugify(name)}.pkl")
    save_artifact(results, COMPARISON_PATH)
    save_artifact(
        {
            "model": results["models"][best_name],
            "name": best_name,
            "features": FEATURES,
            "classes": SPECIES,
            "metrics": best_row,
            "trained_at": results["trained_at"],
        },
        BEST_MODEL_PATH,
    )
    return results


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def validate_inputs(values: dict) -> list:
    """Return a list of problems with the user's measurements (empty = valid)."""
    problems = []
    for feat in FEATURES:
        v = values.get(feat)
        if v is None or not isinstance(v, (int, float, np.floating)) or not np.isfinite(v):
            problems.append(f"{feat}: please enter a valid number.")
        elif v <= 0:
            problems.append(f"{feat}: must be greater than 0.")
        elif v > 20:
            problems.append(f"{feat}: {v} cm is not realistic for an iris flower.")
    return problems


def predict_species(model, values: dict) -> tuple:
    """Return (predicted species, {species: probability})."""
    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    prediction = model.predict(row)[0]
    proba = model.predict_proba(row)[0]
    classes = list(model.classes_)
    return prediction, {c: float(p) for c, p in zip(classes, proba)}
