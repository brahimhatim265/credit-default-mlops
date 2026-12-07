"""Tests de contrat de la route /predict."""

import sqlite3
from dataclasses import replace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from serving.database import get_connection, init_db
from serving.decision import make_decision
from serving.main import app
from serving.schemas import DecisionThresholds


def test_predict_success(client, api_payload):
    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert UUID(data["request_id"]).version == 4
    assert 0 <= data["default_probability"] <= 1

    assert data["decision"] in {
        "accept",
        "review",
        "reject",
    }

    assert data["model_name"] == "credit_default_model"
    assert data["model_version"] == "1"

    thresholds = DecisionThresholds(**data["thresholds"])

    expected_decision = make_decision(
        data["default_probability"],
        thresholds,
    )

    assert data["decision"] == expected_decision


def test_request_id_is_unique(client, api_payload):
    first = client.post(
        "/predict",
        json=api_payload,
    )

    second = client.post(
        "/predict",
        json=api_payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["request_id"] != second.json()["request_id"]


def test_prediction_is_persisted(
    client,
    api_payload,
    api_database,
):
    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 200

    data = response.json()

    with get_connection(api_database) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM predictions
            WHERE request_id = ?
            """,
            (data["request_id"],),
        ).fetchone()

    assert row is not None

    assert row["model_version"] == data["model_version"]

    assert row["default_probability"] == data["default_probability"]

    assert row["decision"] == data["decision"]

    for column, value in api_payload.items():
        assert row[column] == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("AGE", 17),
        ("AGE", 101),
        ("AGE", "35"),
        ("AGE", None),
        ("LIMIT_BAL", 0),
        ("LIMIT_BAL", -50000),
        ("EDUCATION", 7),
        ("PAY_1", 9),
        ("PAY_AMT1", -100),
        ("BILL_AMT1", 10000001),
        ("SEX", 1),
        ("MARRIAGE", 2),
        ("ID", 100),
    ],
)
def test_invalid_payload(
    client,
    api_payload,
    field,
    value,
):
    api_payload[field] = value

    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 422

    data = response.json()

    assert "detail" not in data

    error = data["error"]

    assert error["code"] == "validation_error"
    assert error["message"] == "Invalid input"
    assert isinstance(error["details"], list)

    assert any(detail["field"] == field for detail in error["details"])


@pytest.mark.parametrize(
    "field",
    ["AGE", "LIMIT_BAL", "PAY_1", "PAY_AMT6"],
)
def test_missing_field(
    client,
    api_payload,
    field,
):
    del api_payload[field]

    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == "validation_error"


def test_invalid_prediction_not_stored(
    client,
    api_payload,
    api_database,
):
    api_payload["AGE"] = -1

    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 422

    with get_connection(api_database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    assert count == 0


def test_persistence_failure(
    client,
    api_payload,
    api_database,
    monkeypatch,
):
    def failed_insert(*args, **kwargs):
        raise sqlite3.OperationalError("Simulated database failure")

    monkeypatch.setattr(
        "serving.main.insert_prediction",
        failed_insert,
    )

    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 500

    assert response.json()["error"]["code"] == "internal_error"

    assert "request_id" not in response.json()

    with get_connection(api_database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    assert count == 0


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.179, "accept"),
        (0.18, "review"),
        (0.399, "review"),
        (0.40, "reject"),
    ],
)
def test_decision_boundaries(
    client,
    api_payload,
    monkeypatch,
    probability,
    expected,
):
    monkeypatch.setattr(
        app.state,
        "thresholds",
        DecisionThresholds(
            accept_below=0.18,
            reject_from=0.40,
        ),
    )

    monkeypatch.setattr(
        "serving.main.predict_probability",
        lambda *args: probability,
    )

    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 200
    assert response.json()["decision"] == expected


def test_staging_does_not_write(
    api_environment,
    api_database,
    api_model,
    api_payload,
    monkeypatch,
):
    # Une base existante simule la base de production.
    init_db(api_database)

    monkeypatch.setenv("MODEL_ALIAS", "staging")
    monkeypatch.setenv("LOG_PREDICTIONS", "false")

    staging_model = replace(
        api_model,
        version="4",
        alias="staging",
    )

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        lambda settings: staging_model,
    )

    with TestClient(app) as client:
        health = client.get("/health")

        assert health.status_code == 200
        assert health.json()["model_alias"] == "staging"
        assert health.json()["model_version"] == "4"

        prediction = client.post(
            "/predict",
            json=api_payload,
        )

        assert prediction.status_code == 200
        assert prediction.json()["model_version"] == "4"

    with get_connection(api_database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    assert count == 0
