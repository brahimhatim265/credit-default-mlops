"""Tests du webhook de décision."""

import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from monitoring.webhook.main import create_app

TOKEN = "test-webhook-token"

HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
}


@pytest.fixture
def database_path(tmp_path):
    """Base SQLite isolée pour chaque test."""

    return tmp_path / "decisions.db"


@pytest.fixture
def client(database_path):
    """Client de test du webhook."""

    app = create_app(
        database_path=database_path,
        token=TOKEN,
    )

    with TestClient(app) as test_client:
        yield test_client


def make_notification(
    alert_name="HighDataDrift",
    job="credit-default-simulation",
    status="firing",
    fingerprint="test-alert-001",
    starts_at="2026-12-01T10:00:00Z",
    model_version="2",
):
    """Construit une notification Alertmanager de test."""

    return {
        "version": "4",
        "truncatedAlerts": 0,
        "alerts": [
            {
                "status": status,
                "fingerprint": fingerprint,
                "startsAt": starts_at,
                "labels": {
                    "alertname": alert_name,
                    "job": job,
                    "instance": "test:8000",
                    "model_version": model_version,
                    "feature": "AGE",
                },
                "annotations": {},
            }
        ],
    }


def count_decisions(database_path):
    """Compte les décisions enregistrées."""

    with closing(
        sqlite3.connect(database_path)
    ) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM decisions"
        ).fetchone()[0]


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["automatic_rollback"] is False


def test_unauthorized_notification(client, database_path):
    response = client.post(
        "/alerts",
        json=make_notification(),
    )

    assert response.status_code == 401
    assert count_decisions(database_path) == 0


def test_invalid_token(client):
    response = client.post(
        "/alerts",
        json=make_notification(),
        headers={
            "Authorization": "Bearer incorrect-token",
        },
    )

    assert response.status_code == 401


def test_data_drift_decision(client, database_path):
    response = client.post(
        "/alerts",
        json=make_notification(),
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert (
        response.json()["results"][0]["decision"]
        == "INVESTIGATE_DRIFT"
    )

    assert count_decisions(database_path) == 1


def test_service_unavailable(client):
    payload = make_notification(
        alert_name="ServiceUnavailable",
        job="credit-default-api",
    )

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert (
        response.json()["results"][0]["decision"]
        == "INVESTIGATE_SERVICE"
    )


def test_simulation_cannot_trigger_rollback(client):
    payload = make_notification(
        alert_name="ModelPerformanceDegraded",
        job="credit-default-simulation",
    )

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert (
        response.json()["results"][0]["decision"]
        == "ROLLBACK_REFUSED_SIMULATION"
    )

def test_production_rollback_disabled(
    client,
    monkeypatch,
):
    monkeypatch.setenv(
        "AUTO_ROLLBACK_ENABLED",
        "false",
    )

    payload = make_notification(
        alert_name="ModelPerformanceDegraded",
        job="credit-default-api",
    )

    payload["alerts"][0]["labels"]["instance"] = "api:8000"

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert (
        response.json()["results"][0]["decision"]
        == "ROLLBACK_DISABLED"
    )

def test_invalid_model_version(client):
    payload = make_notification(
        alert_name="ModelPerformanceDegraded",
        job="credit-default-api",
        model_version="",
    )

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert (
        response.json()["results"][0]["decision"]
        == "ROLLBACK_REFUSED"
    )


def test_duplicate_alert(client, database_path):
    payload = make_notification()

    first = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    second = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["results"][0]["decision"]
        == "INVESTIGATE_DRIFT"
    )

    assert (
        second.json()["results"][0]["decision"]
        == "DUPLICATE_IGNORED"
    )

    assert count_decisions(database_path) == 1


def test_resolved_alert(client, database_path):
    firing = make_notification(status="firing")
    resolved = make_notification(status="resolved")

    client.post(
        "/alerts",
        json=firing,
        headers=HEADERS,
    )

    response = client.post(
        "/alerts",
        json=resolved,
        headers=HEADERS,
    )

    assert response.status_code == 200

    assert (
        response.json()["results"][0]["decision"]
        == "ALERT_RESOLVED"
    )

    assert count_decisions(database_path) == 2


def test_new_incident_is_not_duplicate(
    client,
    database_path,
):
    first = make_notification(
        starts_at="2026-12-01T10:00:00Z",
    )

    second = make_notification(
        starts_at="2026-12-01T11:00:00Z",
    )

    client.post(
        "/alerts",
        json=first,
        headers=HEADERS,
    )

    response = client.post(
        "/alerts",
        json=second,
        headers=HEADERS,
    )

    assert (
        response.json()["results"][0]["decision"]
        == "INVESTIGATE_DRIFT"
    )

    assert count_decisions(database_path) == 2


def test_unknown_alert(client):
    payload = make_notification(
        alert_name="UnknownAlert",
    )

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert (
        response.json()["results"][0]["decision"]
        == "IGNORED"
    )


def test_unknown_environment(client):
    payload = make_notification(
        job="unknown-environment",
    )

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert (
        response.json()["results"][0]["decision"]
        == "IGNORED"
    )


def test_invalid_payload(client):
    response = client.post(
        "/alerts",
        json={"invalid": True},
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_truncated_notification(client):
    payload = make_notification()
    payload["truncatedAlerts"] = 5

    response = client.post(
        "/alerts",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 422


def test_duplicate_protection_survives_restart(
    database_path,
):
    payload = make_notification()

    with TestClient(
        create_app(database_path, TOKEN)
    ) as first_client:
        first_client.post(
            "/alerts",
            json=payload,
            headers=HEADERS,
        )

    with TestClient(
        create_app(database_path, TOKEN)
    ) as second_client:
        response = second_client.post(
            "/alerts",
            json=payload,
            headers=HEADERS,
        )

    assert (
        response.json()["results"][0]["decision"]
        == "DUPLICATE_IGNORED"
    )

    assert count_decisions(database_path) == 1