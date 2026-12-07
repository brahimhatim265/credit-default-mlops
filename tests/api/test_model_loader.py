"""Tests de l'interface du modèle de prédiction."""

from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest

from pipelines.schemas import FEATURE_COLUMNS as TRAIN_FEATURES
from serving.config import load_settings
from serving.model_loader import (
    FEATURE_COLUMNS,
    FEATURE_DTYPES,
    LoadedModel,
    build_dataframe,
    load_registered_model,
    predict_probability,
    validate_model_inference,
)
from serving.schemas import PredictionRequest

FIXTURES = Path("tests/fixtures")


@pytest.fixture
def valid_request():
    dataframe = pd.read_csv(FIXTURES / "sample_credit.csv")

    payload = dataframe[FEATURE_COLUMNS].iloc[0].to_dict()

    payload = {
        name: (int(value) if FEATURE_DTYPES[name] == "int64" else float(value))
        for name, value in payload.items()
    }

    return PredictionRequest(**payload)


@pytest.fixture
def dummy_model():
    pipeline = joblib.load(FIXTURES / "dummy_model.joblib")

    return LoadedModel(
        model=pipeline,
        name="credit_default_model",
        version="test",
        alias="production",
    )


def test_feature_order_matches_training():
    assert FEATURE_COLUMNS == TRAIN_FEATURES
    assert len(FEATURE_COLUMNS) == 21


def test_dataframe_structure(valid_request):
    dataframe = build_dataframe(valid_request)

    assert dataframe.shape == (1, 21)
    assert list(dataframe.columns) == FEATURE_COLUMNS

    for column, dtype in FEATURE_DTYPES.items():
        assert str(dataframe[column].dtype) == dtype


def test_raw_values_preserved(valid_request):
    request = valid_request.model_copy(
        update={
            "EDUCATION": 0,
            "BILL_AMT1": -1500.0,
        }
    )

    dataframe = build_dataframe(request)

    assert dataframe.iloc[0]["EDUCATION"] == 0
    assert dataframe.iloc[0]["BILL_AMT1"] == -1500


def test_dummy_model_prediction(
    dummy_model,
    valid_request,
):
    probability = predict_probability(
        dummy_model,
        valid_request,
    )

    assert isinstance(probability, float)
    assert 0 <= probability <= 1


def test_prediction_is_deterministic(
    dummy_model,
    valid_request,
):
    first = predict_probability(
        dummy_model,
        valid_request,
    )

    second = predict_probability(
        dummy_model,
        valid_request,
    )

    assert first == second


@pytest.mark.parametrize(
    "probabilities",
    [
        [[0.1, 0.2, 0.7]],
        [[float("nan"), 0.5]],
        [[-0.2, 1.2]],
        [[0.3, 0.3]],
    ],
)
def test_invalid_model_output(
    valid_request,
    probabilities,
):
    pipeline = Mock()

    pipeline.predict_proba.return_value = np.array(probabilities)

    loaded_model = LoadedModel(
        model=pipeline,
        name="credit_default_model",
        version="test",
        alias="production",
    )

    with pytest.raises(ValueError):
        predict_probability(
            loaded_model,
            valid_request,
        )


def test_load_exact_registered_version(
    monkeypatch,
    dummy_model,
):
    monkeypatch.setenv("MODEL_ALIAS", "staging")

    client = Mock()

    client.get_model_version_by_alias.return_value.version = "3"

    signature_check = Mock()
    load_model = Mock(return_value=dummy_model.model)

    monkeypatch.setattr(
        "serving.model_loader.MlflowClient",
        Mock(return_value=client),
    )

    monkeypatch.setattr(
        "serving.model_loader.mlflow.set_tracking_uri",
        Mock(),
    )

    monkeypatch.setattr(
        "serving.model_loader.validate_model_signature",
        signature_check,
    )

    monkeypatch.setattr(
        "serving.model_loader.mlflow.sklearn.load_model",
        load_model,
    )

    loaded = load_registered_model(load_settings())

    client.get_model_version_by_alias.assert_called_once_with(
        "credit_default_model",
        "staging",
    )

    signature_check.assert_called_once_with("models:/credit_default_model/3")

    load_model.assert_called_once_with("models:/credit_default_model/3")

    assert loaded.version == "3"
    assert loaded.alias == "staging"


def test_model_inference_validation(dummy_model):
    validate_model_inference(dummy_model)


def test_model_inference_validation_failure():
    pipeline = Mock()

    pipeline.predict_proba.return_value = np.array([[float("nan"), float("nan")]])

    loaded_model = LoadedModel(
        model=pipeline,
        name="credit_default_model",
        version="test",
        alias="production",
    )

    with pytest.raises(ValueError):
        validate_model_inference(loaded_model)
