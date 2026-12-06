"""Tests unitaires des schémas de validation de l'API."""

from datetime import UTC
from uuid import uuid4

import pytest
from pydantic import ValidationError

from serving.schemas import (
    DecisionThresholds,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    UnavailableHealthResponse,
)


@pytest.fixture
def valid_payload():
    """Exemple valide conforme au contrat d'interface."""

    return {
        "LIMIT_BAL": 50000,
        "AGE": 35,
        "EDUCATION": 2,
        "PAY_1": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 12000,
        "BILL_AMT2": 11500,
        "BILL_AMT3": 11000,
        "BILL_AMT4": 10500,
        "BILL_AMT5": 10000,
        "BILL_AMT6": 9500,
        "PAY_AMT1": 1500,
        "PAY_AMT2": 1500,
        "PAY_AMT3": 1400,
        "PAY_AMT4": 1400,
        "PAY_AMT5": 1300,
        "PAY_AMT6": 1200,
    }


# Tests du schéma de prédiction


def test_valid_prediction_request(valid_payload):
    """Une requête nominale doit être acceptée."""

    request = PredictionRequest(**valid_payload)

    assert request.AGE == 35
    assert request.LIMIT_BAL == 50000
    assert len(request.model_dump()) == 21


def test_canonical_feature_order(valid_payload):
    """L'ordre des variables respecte le contrat."""

    request = PredictionRequest(**valid_payload)

    assert list(request.model_dump()) == list(valid_payload)


def test_missing_field(valid_payload):
    """Un champ obligatoire manquant doit être rejeté."""

    del valid_payload["AGE"]

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


@pytest.mark.parametrize("field", ["SEX", "MARRIAGE", "ID"])
def test_unknown_field(valid_payload, field):
    """Les variables exclues du modèle sont interdites."""

    valid_payload[field] = 1

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("AGE", 17),
        ("AGE", 101),
        ("AGE", "35"),
        ("AGE", 35.5),
        ("AGE", True),
        ("AGE", None),
        ("LIMIT_BAL", 0),
        ("LIMIT_BAL", -100),
        ("LIMIT_BAL", "50000"),
        ("LIMIT_BAL", float("inf")),
        ("LIMIT_BAL", float("nan")),
        ("EDUCATION", -1),
        ("EDUCATION", 7),
        ("PAY_1", -3),
        ("PAY_1", 9),
        ("BILL_AMT1", 10000001),
        ("BILL_AMT1", -10000001),
        ("PAY_AMT1", -100),
    ],
)
def test_invalid_feature_values(valid_payload, field, value):
    """Les valeurs non conformes doivent être rejetées."""

    valid_payload[field] = value

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


@pytest.mark.parametrize("field", list(PredictionRequest.model_fields))
def test_required_features(valid_payload, field):
    """Chacune des 21 variables est obligatoire."""

    del valid_payload[field]

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


@pytest.mark.parametrize("education", [0, 1, 2, 3, 4, 5, 6])
def test_valid_education_values(valid_payload, education):
    """La valeur EDUCATION brute doit être conservée."""

    valid_payload["EDUCATION"] = education

    request = PredictionRequest(**valid_payload)

    assert request.EDUCATION == education


def test_negative_bill_is_valid(valid_payload):
    """Une facture négative est autorisée par le contrat."""

    valid_payload["BILL_AMT1"] = -1500

    request = PredictionRequest(**valid_payload)

    assert request.BILL_AMT1 == -1500


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("AGE", 18),
        ("AGE", 100),
        ("PAY_1", -2),
        ("PAY_1", 8),
        ("PAY_AMT1", 0),
        ("BILL_AMT1", -10000000),
        ("BILL_AMT1", 10000000),
    ],
)
def test_valid_boundary_values(valid_payload, field, value):
    """Les valeurs aux limites autorisées sont acceptées."""

    valid_payload[field] = value

    request = PredictionRequest(**valid_payload)

    assert getattr(request, field) == value


# Tests des seuils de décision


def test_valid_thresholds():
    thresholds = DecisionThresholds(
        accept_below=0.18,
        reject_from=0.40,
    )

    assert thresholds.accept_below == 0.18
    assert thresholds.reject_from == 0.40


@pytest.mark.parametrize(
    ("accept_below", "reject_from"),
    [
        (0.60, 0.30),
        (0.40, 0.40),
        (0.00, 0.40),
        (0.18, 1.00),
        (-0.10, 0.40),
        (0.18, 1.50),
    ],
)
def test_invalid_thresholds(accept_below, reject_from):
    with pytest.raises(ValidationError):
        DecisionThresholds(
            accept_below=accept_below,
            reject_from=reject_from,
        )


# Tests du feedback


@pytest.mark.parametrize("label", [0, 1])
def test_valid_feedback(label):
    request_id = uuid4()

    feedback = FeedbackRequest(
        request_id=str(request_id),
        true_label=label,
    )

    assert feedback.request_id == request_id
    assert feedback.true_label == label
    assert feedback.timestamp.tzinfo == UTC


@pytest.mark.parametrize("label", [-1, 2, "1", None, True])
def test_invalid_feedback_label(label):
    with pytest.raises(ValidationError):
        FeedbackRequest(
            request_id=str(uuid4()),
            true_label=label,
        )


def test_invalid_request_id():
    with pytest.raises(ValidationError):
        FeedbackRequest(
            request_id="invalid-uuid",
            true_label=1,
        )


def test_explicit_feedback_timestamp():
    feedback = FeedbackRequest(
        request_id=str(uuid4()),
        true_label=1,
        timestamp="2026-12-01T10:00:00Z",
    )

    assert feedback.timestamp.tzinfo == UTC
    assert feedback.timestamp.hour == 10


def test_feedback_timestamp_normalization():
    feedback = FeedbackRequest(
        request_id=str(uuid4()),
        true_label=1,
        timestamp="2026-12-01T11:00:00+01:00",
    )

    assert feedback.timestamp.hour == 10
    assert feedback.timestamp.tzinfo == UTC


@pytest.mark.parametrize(
    "timestamp",
    [
        "invalid-date",
        "2026-12-01T10:00:00",
        1760000000,
        None,
    ],
)
def test_invalid_timestamp(timestamp):
    with pytest.raises(ValidationError):
        FeedbackRequest(
            request_id=str(uuid4()),
            true_label=1,
            timestamp=timestamp,
        )


# Tests des réponses de l'API


def test_valid_prediction_response():
    response = PredictionResponse(
        request_id=uuid4(),
        default_probability=0.25,
        decision="review",
        model_name="credit_default_model",
        model_version="1",
        thresholds=DecisionThresholds(
            accept_below=0.18,
            reject_from=0.40,
        ),
    )

    assert response.decision == "review"
    assert response.model_version == "1"
    assert response.default_probability == 0.25


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
def test_invalid_response_probability(probability):
    with pytest.raises(ValidationError):
        PredictionResponse(
            request_id=uuid4(),
            default_probability=probability,
            decision="review",
            model_name="credit_default_model",
            model_version="1",
            thresholds=DecisionThresholds(
                accept_below=0.18,
                reject_from=0.40,
            ),
        )


def test_feedback_response():
    assert FeedbackResponse().model_dump() == {"status": "stored"}


def test_health_response():
    response = HealthResponse(
        model_alias="production",
        model_name="credit_default_model",
        model_version="1",
    )

    assert response.status == "ok"
    assert response.model_loaded is True


def test_unavailable_health_response():
    assert UnavailableHealthResponse().model_dump() == {
        "status": "unavailable",
        "model_loaded": False,
    }


def test_error_response():
    response = ErrorResponse(
        error={
            "code": "validation_error",
            "message": "Invalid input",
            "details": [
                {
                    "field": "AGE",
                    "problem": "Invalid value",
                }
            ],
        }
    )

    assert response.error.code == "validation_error"
    assert response.error.details[0].field == "AGE"
