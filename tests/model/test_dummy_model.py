"""Tests of the dummy model. No MLflow server needed (they must pass in CI)."""

import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

from common.preprocessing import clean_education
from pipelines.schemas import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN


def test_sample_has_the_prepared_columns_and_no_sensitive_column(sample):
    assert list(sample.columns) == [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
    assert "SEX" not in sample.columns and "MARRIAGE" not in sample.columns
    assert len(FEATURE_COLUMNS) == 21


def test_sample_is_stratified_around_the_real_default_rate(sample):
    assert 450 <= len(sample) <= 550
    assert sample[TARGET_COLUMN].mean() == pytest.approx(0.22, abs=0.02)


def test_sample_keeps_raw_education(sample):
    assert set(sample["EDUCATION"]) <= set(range(7))


def test_pipeline_is_a_single_pipeline_with_the_named_cleaning_function(model):
    from sklearn.pipeline import Pipeline

    assert isinstance(model, Pipeline)
    first = model.steps[0][1]
    assert first.func is clean_education
    assert first.func.__name__ == "clean_education"  # never "<lambda>"
    assert first.func.__module__ == "common.preprocessing"
    assert model.steps[-1][1].get_params().get("class_weight") is None  # decision #14


def test_pipeline_expects_the_21_canonical_columns(model):
    assert list(model.named_steps["preprocess"].feature_names_in_) == FEATURE_COLUMNS


def test_predict_proba_shape_range_and_sum(model, X):
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert not np.isnan(proba).any()
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_contract_api_example_gives_a_probability(model, contract_example):
    proba = model.predict_proba(contract_example)[:, 1]
    assert proba.shape == (1,)
    assert 0.0 <= proba[0] <= 1.0


@pytest.mark.parametrize("raw_value", [0, 5, 6])
def test_undocumented_education_scores_exactly_like_4(model, X, raw_value):
    raw, reference = X.copy(), X.copy()
    raw["EDUCATION"] = np.int64(raw_value)
    reference["EDUCATION"] = np.int64(4)
    assert np.array_equal(model.predict_proba(raw), model.predict_proba(reference))


def test_columns_in_another_order_are_selected_by_name(model, X):
    """Observed behaviour: the ColumnTransformer picks columns by NAME, so a shuffled
    DataFrame gives exactly the same scores (no error, no warning)."""
    shuffled = X[list(reversed(FEATURE_COLUMNS))]
    assert np.array_equal(model.predict_proba(shuffled), model.predict_proba(X))


def test_missing_column_fails(model, X):
    with pytest.raises(ValueError, match="AGE"):
        model.predict_proba(X.drop(columns=["AGE"]))


def test_extra_column_is_silently_ignored(model, X):
    """Observed behaviour: an extra column (e.g. SEX) is dropped by the ColumnTransformer
    and does not change the scores. Rejecting unknown fields is the job of the API
    (Pydantic, extra = forbid, contract_api.md section 2)."""
    with_extra = X.assign(SEX=1)
    assert np.array_equal(model.predict_proba(with_extra), model.predict_proba(X))


def test_pipeline_loads_in_a_fresh_process_where_only_common_is_importable(
    tmp_path, repo_root, joblib_path, sample_path
):
    """Copy ONLY common/ into an empty folder, run a new Python there, load and predict.

    Fails if the pickled Pipeline depends on anything else from the repository
    (pipelines/, scripts/, a function defined in a script, a lambda...).
    """
    shutil.copytree(repo_root / "common", tmp_path / "common")
    script = textwrap.dedent(
        f"""
        import sys
        import joblib
        import pandas as pd
        import common
        assert str(common.__file__).startswith({str(tmp_path)!r}), common.__file__
        for forbidden in ("pipelines", "scripts"):
            try:
                __import__(forbidden)
            except ImportError:
                pass
            else:
                sys.exit("repository module importable: " + forbidden)
        model = joblib.load({str(joblib_path)!r})
        X = pd.read_csv({str(sample_path)!r}).drop(columns=["ID", "default"]).head(20)
        proba = model.predict_proba(X)
        assert proba.shape == (20, 2)
        print("fresh-process-ok")
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "fresh-process-ok" in result.stdout


def test_joblib_file_is_small(joblib_path):
    assert joblib_path.stat().st_size < 100_000


def test_dummy_model_input_frame_builder_keeps_dtypes(X):
    assert all(str(X[c].dtype) == "int64" for c in ["AGE", "EDUCATION", "PAY_1", "PAY_6"])
    assert all(str(X[c].dtype) == "float64" for c in ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT6"])
    assert isinstance(X, pd.DataFrame)
