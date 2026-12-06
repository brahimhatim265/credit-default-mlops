"""Model pipelines: ALL preprocessing lives inside one scikit-learn Pipeline.

    clean_education  ->  select the 21 columns BY NAME (+ scaling for the logistic regression)
                     ->  model  [->  calibration, only if needed (see pipelines/train.py)]

Because everything is in the Pipeline, cross-validation re-fits the preprocessing in every
fold on that fold's training part only (no leakage), and the registered model carries its own
preprocessing (the API never re-implements it, decision #41).

Rules: no `class_weight` (decision #14), no lambda (named function imported from
common/preprocessing.py, never redefined here), seed 42.
"""

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common.preprocessing import clean_education
from pipelines.schemas import FEATURE_COLUMNS, FLOAT_COLUMNS, INT_COLUMNS

SEED = 42
MODEL_TYPES = ("logistic_regression", "hist_gradient_boosting")
CALIBRATION_METHODS = ("sigmoid", "isotonic")

# Explicit defaults (so that they can be logged as MLflow params). `class_weight` is absent
# on purpose; build_pipeline refuses it.
DEFAULT_HYPERPARAMS = {
    "logistic_regression": {"C": 1.0, "max_iter": 1000},
    # Combination #1 of the grid of pipelines/compare_models.py, retained on 2026-12-06 by the rule
    # written before the results (reports/model_comparison.md, decision #5).
    "hist_gradient_boosting": {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15},
}


def typed_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 21 model inputs, in canonical order, with the contract dtypes (int64 / float64)."""
    X = df[FEATURE_COLUMNS].copy()
    for column in FEATURE_COLUMNS:
        if column in INT_COLUMNS:
            X[column] = X[column].astype("int64")
        elif column in FLOAT_COLUMNS:
            X[column] = X[column].astype("float64")
    return X


def _model(model_type: str, seed: int, hyperparams: dict):
    if model_type == "logistic_regression":
        return LogisticRegression(random_state=seed, **hyperparams)
    return HistGradientBoostingClassifier(random_state=seed, **hyperparams)


def build_pipeline(
    model_type: str = "logistic_regression",
    seed: int = SEED,
    calibration: str | None = None,
    **hyperparams,
) -> Pipeline:
    """Return ONE Pipeline: clean_education -> columns by name (+ scaling) -> model.

    calibration: None (default) or "sigmoid" / "isotonic". When set, the model is wrapped in
    CalibratedClassifierCV (5-fold cross-validation INSIDE the data it is fitted on, so on
    the training data only) and stays the last step of the Pipeline.
    """
    if model_type not in MODEL_TYPES:
        raise ValueError(f"unknown model_type {model_type!r}, expected one of {MODEL_TYPES}")
    if "class_weight" in hyperparams:
        raise ValueError("class_weight is forbidden (decision #14)")
    if calibration is not None and calibration not in CALIBRATION_METHODS:
        raise ValueError(f"unknown calibration {calibration!r}, expected {CALIBRATION_METHODS}")

    params = {**DEFAULT_HYPERPARAMS[model_type], **hyperparams}
    if model_type == "logistic_regression":
        # Columns are selected by NAME; anything else is dropped. Scaling: fitted in the Pipeline.
        preprocess = ColumnTransformer(
            [("scale", StandardScaler(), FEATURE_COLUMNS)], remainder="drop"
        )
    else:
        # Trees do not need scaling: select the columns by name only.
        preprocess = ColumnTransformer(
            [("select", "passthrough", FEATURE_COLUMNS)], remainder="drop"
        )

    model = _model(model_type, seed, params)
    if calibration is not None:
        model = CalibratedClassifierCV(model, method=calibration, cv=5)
    return Pipeline(
        [
            # Named function (no lambda): the pickle only stores its import path.
            ("clean_education", FunctionTransformer(clean_education, validate=False)),
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def model_hyperparams(model_type: str, **hyperparams) -> dict:
    """The hyperparameters actually used (defaults + overrides), for MLflow params."""
    return {**DEFAULT_HYPERPARAMS[model_type], **hyperparams}
