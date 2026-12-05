"""Contract section 11: the dummy model respects the SAME interface as the real model.

No MLflow server, no data/processed/ (CI-safe): the real model is built with build_pipeline and
fitted on the 500-row sample.
"""

import numpy as np
import pytest

from pipelines.features import build_pipeline
from pipelines.schemas import FEATURE_COLUMNS, TARGET_COLUMN


@pytest.fixture(scope="module")
def real_pipeline(sample, X):
    return build_pipeline("logistic_regression", 42).fit(X, sample[TARGET_COLUMN])


def test_dummy_and_real_models_expect_the_same_21_columns(model, real_pipeline):
    assert list(model.named_steps["preprocess"].feature_names_in_) == FEATURE_COLUMNS
    assert list(real_pipeline.named_steps["preprocess"].feature_names_in_) == FEATURE_COLUMNS


def test_dummy_and_real_models_give_the_same_kind_of_output(model, real_pipeline, X):
    for pipeline in (model, real_pipeline):
        proba = pipeline.predict_proba(X)
        assert proba.shape == (len(X), 2) and proba.dtype == np.float64
        assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert list(pipeline.classes_) == [0, 1]  # column 1 = default, for both


def test_dummy_and_real_models_share_the_pipeline_structure(model, real_pipeline):
    assert [name for name, _ in model.steps] == [name for name, _ in real_pipeline.steps]
    assert model.steps[0][1].func is real_pipeline.steps[0][1].func  # same named function


def test_dummy_and_real_models_both_treat_undocumented_education_as_4(model, real_pipeline, X):
    for pipeline in (model, real_pipeline):
        for raw in (0, 5, 6):
            changed, reference = X.copy(), X.copy()
            changed["EDUCATION"], reference["EDUCATION"] = np.int64(raw), np.int64(4)
            assert np.array_equal(pipeline.predict_proba(changed), pipeline.predict_proba(reference))
