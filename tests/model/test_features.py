"""Tests of pipelines/features.py. No MLflow server and no data/processed/ needed (CI-safe)."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from common.preprocessing import clean_education
from pipelines.features import MODEL_TYPES, build_pipeline
from pipelines.schemas import FEATURE_COLUMNS, TARGET_COLUMN

ALL_TYPES = pytest.mark.parametrize("model_type", MODEL_TYPES)


def _contains_lambda(obj) -> bool:
    """True if any parameter, at any depth of the Pipeline, is a lambda."""
    if callable(obj) and getattr(obj, "__name__", "") == "<lambda>":
        return True
    if hasattr(obj, "get_params"):
        return any(_contains_lambda(value) for value in obj.get_params(deep=False).values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_lambda(item) for item in obj)
    return False


def _final_estimator(pipeline):
    model = pipeline.steps[-1][1]
    return model.estimator if isinstance(model, CalibratedClassifierCV) else model


@ALL_TYPES
def test_build_pipeline_is_one_pipeline_without_lambda(model_type):
    pipeline = build_pipeline(model_type)
    assert isinstance(pipeline, Pipeline)
    first = pipeline.steps[0][1]
    assert first.func is clean_education  # imported, never redefined
    assert first.func.__module__ == "common.preprocessing"
    assert not _contains_lambda(pipeline)


@ALL_TYPES
def test_no_class_weight_anywhere(model_type):  # decision #14
    assert _final_estimator(build_pipeline(model_type)).get_params().get("class_weight") is None
    assert (
        _final_estimator(build_pipeline(model_type, calibration="isotonic"))
        .get_params()
        .get("class_weight")
        is None
    )
    with pytest.raises(ValueError, match="class_weight"):
        build_pipeline(model_type, class_weight="balanced")


def test_unknown_model_type_or_calibration_is_refused():
    with pytest.raises(ValueError, match="model_type"):
        build_pipeline("random_forest")
    with pytest.raises(ValueError, match="calibration"):
        build_pipeline("logistic_regression", calibration="magic")


def test_seed_is_42_by_default():
    assert build_pipeline("logistic_regression").steps[-1][1].random_state == 42
    assert build_pipeline("hist_gradient_boosting").steps[-1][1].random_state == 42


@ALL_TYPES
def test_inputs_are_exactly_the_21_columns_chosen_by_name(model_type, X, sample):
    pipeline = build_pipeline(model_type).fit(X, sample[TARGET_COLUMN])
    selected = pipeline.named_steps["preprocess"].transformers[0][2]
    assert selected == FEATURE_COLUMNS and len(selected) == 21
    assert list(pipeline.named_steps["preprocess"].feature_names_in_) == FEATURE_COLUMNS
    assert "ID" not in FEATURE_COLUMNS and "SEX" not in FEATURE_COLUMNS
    assert "MARRIAGE" not in FEATURE_COLUMNS


@ALL_TYPES
def test_both_model_types_share_the_same_interface(model_type, X, sample):
    pipeline = build_pipeline(model_type).fit(X, sample[TARGET_COLUMN])
    proba = pipeline.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert not np.isnan(proba).any()
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


@ALL_TYPES
@pytest.mark.parametrize("raw_value", [0, 5, 6])
def test_undocumented_education_scores_exactly_like_4(model_type, raw_value, X, sample):
    pipeline = build_pipeline(model_type).fit(X, sample[TARGET_COLUMN])
    raw, reference = X.copy(), X.copy()
    raw["EDUCATION"] = np.int64(raw_value)
    reference["EDUCATION"] = np.int64(4)
    assert np.array_equal(pipeline.predict_proba(raw), pipeline.predict_proba(reference))


def test_calibration_is_the_last_step_of_the_same_pipeline():
    pipeline = build_pipeline("logistic_regression", calibration="isotonic")
    assert isinstance(pipeline, Pipeline)
    assert isinstance(pipeline.steps[-1][1], CalibratedClassifierCV)
    assert not _contains_lambda(pipeline)


# --- no leakage through the preprocessing -------------------------------------------------------


def test_scaler_is_fitted_on_the_training_subset_only(X, sample):
    subset = X.iloc[:100]
    pipeline = build_pipeline("logistic_regression").fit(subset, sample[TARGET_COLUMN].iloc[:100])
    scaler = pipeline.named_steps["preprocess"].named_transformers_["scale"]

    assert scaler.n_samples_seen_ == 100  # not the 500 rows of the sample
    expected_mean = clean_education(subset)[FEATURE_COLUMNS].mean().to_numpy()
    assert np.allclose(scaler.mean_, expected_mean)
    full_mean = clean_education(X)[FEATURE_COLUMNS].mean().to_numpy()
    assert not np.allclose(scaler.mean_, full_mean)  # the statistics did not see the other rows


def test_cross_validation_refits_the_preprocessing_in_each_fold(X, sample):
    y = sample[TARGET_COLUMN]
    pipeline = build_pipeline("logistic_regression")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    out = cross_validate(pipeline, X, y, cv=cv, return_estimator=True, scoring="roc_auc")

    sizes = []
    for estimator, (train_index, _) in zip(out["estimator"], cv.split(X, y), strict=True):
        scaler = estimator.named_steps["preprocess"].named_transformers_["scale"]
        assert scaler.n_samples_seen_ == len(train_index) < len(X)
        expected = clean_education(X.iloc[train_index])[FEATURE_COLUMNS].mean().to_numpy()
        assert np.allclose(scaler.mean_, expected)  # fold statistics = fold training part only
        sizes.append(scaler.n_samples_seen_)
    assert len(set(map(id, out["estimator"]))) == 5  # five distinct clones
    # the pipeline given to the CV is cloned, never fitted itself
    with pytest.raises(NotFittedError):
        check_is_fitted(pipeline)
    assert clone(pipeline) is not pipeline
