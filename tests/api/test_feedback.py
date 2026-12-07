"""Tests de contrat de la route /feedback."""

import sqlite3
from uuid import uuid4

import pytest

from serving.database import get_connection


@pytest.fixture
def prediction_id(client, api_payload):
    response = client.post(
        "/predict",
        json=api_payload,
    )

    assert response.status_code == 200

    return response.json()["request_id"]


def test_feedback_success(
    client,
    prediction_id,
    api_database,
):
    response = client.post(
        "/feedback",
        json={
            "request_id": prediction_id,
            "true_label": 1,
        },
    )

    assert response.status_code == 201
    assert response.json() == {"status": "stored"}

    with get_connection(api_database) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM feedback
            WHERE request_id = ?
            """,
            (prediction_id,),
        ).fetchone()

    assert row is not None
    assert row["true_label"] == 1
    assert row["timestamp"].endswith("Z")


def test_feedback_duplicate(
    client,
    prediction_id,
):
    payload = {
        "request_id": prediction_id,
        "true_label": 1,
    }

    first = client.post(
        "/feedback",
        json=payload,
    )

    assert first.status_code == 201

    second = client.post(
        "/feedback",
        json=payload,
    )

    assert second.status_code == 409

    assert second.json()["error"]["code"] == "feedback_already_received"


def test_feedback_unknown_id(client):
    response = client.post(
        "/feedback",
        json={
            "request_id": str(uuid4()),
            "true_label": 0,
        },
    )

    assert response.status_code == 404

    assert response.json()["error"]["code"] == "request_id_not_found"


@pytest.mark.parametrize(
    "label",
    [-1, 2, "1", None, True],
)
def test_invalid_feedback_label(
    client,
    prediction_id,
    label,
):
    response = client.post(
        "/feedback",
        json={
            "request_id": prediction_id,
            "true_label": label,
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == "validation_error"


def test_invalid_feedback_uuid(client):
    response = client.post(
        "/feedback",
        json={
            "request_id": "invalid-uuid",
            "true_label": 1,
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == "validation_error"


def test_feedback_timestamp(
    client,
    prediction_id,
    api_database,
):
    response = client.post(
        "/feedback",
        json={
            "request_id": prediction_id,
            "true_label": 1,
            "timestamp": "2026-12-01T11:00:00+01:00",
        },
    )

    assert response.status_code == 201

    with get_connection(api_database) as connection:
        row = connection.execute(
            """
            SELECT timestamp
            FROM feedback
            WHERE request_id = ?
            """,
            (prediction_id,),
        ).fetchone()

    assert row["timestamp"] == "2026-12-01T10:00:00Z"


def test_feedback_persistence_failure(
    client,
    prediction_id,
    monkeypatch,
):
    def failed_insert(*args, **kwargs):
        raise sqlite3.OperationalError("Simulated database failure")

    monkeypatch.setattr(
        "serving.main.insert_feedback",
        failed_insert,
    )

    response = client.post(
        "/feedback",
        json={
            "request_id": prediction_id,
            "true_label": 1,
        },
    )

    assert response.status_code == 500

    assert response.json()["error"]["code"] == "internal_error"
