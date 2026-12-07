"""Tests du rechargement atomique du modèle."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from serving.main import app


def test_reload_without_token(client):
    response = client.post("/admin/reload")

    assert response.status_code == 401

    assert response.json()["error"]["code"] == "unauthorized"


def test_reload_with_wrong_token(client):
    response = client.post(
        "/admin/reload",
        headers={
            "X-Admin-Token": "wrong-token",
        },
    )

    assert response.status_code == 401

    assert response.json()["error"]["code"] == "unauthorized"


@pytest.mark.parametrize(
    "configured_token",
    [None, ""],
)
def test_reload_without_configured_token(
    api_environment,
    monkeypatch,
    configured_token,
):
    if configured_token is None:
        monkeypatch.delenv(
            "ADMIN_TOKEN",
            raising=False,
        )
    else:
        monkeypatch.setenv(
            "ADMIN_TOKEN",
            configured_token,
        )

    with TestClient(app) as client:
        for headers in (
            {},
            {"X-Admin-Token": ""},
            {"X-Admin-Token": "test-admin-token"},
        ):
            response = client.post(
                "/admin/reload",
                headers=headers,
            )

            assert response.status_code == 401


def test_unauthorized_reload_does_not_load_model(
    client,
    monkeypatch,
):
    loader = Mock()

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        loader,
    )

    response = client.post(
        "/admin/reload",
        headers={
            "X-Admin-Token": "wrong-token",
        },
    )

    assert response.status_code == 401

    loader.assert_not_called()


def test_reload_success(
    client,
    api_model,
    admin_headers,
    api_payload,
    monkeypatch,
):
    candidate = replace(
        api_model,
        version="4",
    )

    loader = Mock(return_value=candidate)

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        loader,
    )

    before = client.get("/health")

    assert before.json()["model_version"] == "1"

    response = client.post(
        "/admin/reload",
        headers=admin_headers,
    )

    assert response.status_code == 200

    assert response.json() == {
        "status": "reloaded",
        "previous_version": "1",
        "model_version": "4",
    }

    loader.assert_called_once()

    after = client.get("/health")

    assert after.json()["model_version"] == "4"

    prediction = client.post(
        "/predict",
        json=api_payload,
    )

    assert prediction.status_code == 200
    assert prediction.json()["model_version"] == "4"


def test_reload_failure_preserves_old_model(
    client,
    admin_headers,
    api_payload,
    monkeypatch,
):
    previous_model = app.state.loaded_model

    def failed_loading(settings):
        raise RuntimeError("Simulated model loading failure")

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        failed_loading,
    )

    response = client.post(
        "/admin/reload",
        headers=admin_headers,
    )

    assert response.status_code == 500

    assert response.json()["error"]["code"] == "reload_failed"

    # L'objet précédemment chargé reste en mémoire.
    assert app.state.loaded_model is previous_model

    health = client.get("/health")

    assert health.status_code == 200
    assert health.json()["model_version"] == "1"

    prediction = client.post(
        "/predict",
        json=api_payload,
    )

    assert prediction.status_code == 200
    assert prediction.json()["model_version"] == "1"


def test_reload_incompatible_model(
    client,
    admin_headers,
    monkeypatch,
):
    def incompatible_model(settings):
        raise ValueError("Signature MLflow incompatible")

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        incompatible_model,
    )

    response = client.post(
        "/admin/reload",
        headers=admin_headers,
    )

    assert response.status_code == 500

    assert response.json()["error"]["code"] == "reload_failed"

    health = client.get("/health")

    assert health.status_code == 200
    assert health.json()["model_version"] == "1"


def test_reload_recovers_unavailable_service(
    api_environment,
    api_model,
    admin_headers,
    monkeypatch,
):
    loader = Mock(
        side_effect=[
            RuntimeError("Initial loading failed"),
            api_model,
        ]
    )

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        loader,
    )

    with TestClient(app) as client:
        before = client.get("/health")

        assert before.status_code == 503

        reload_response = client.post(
            "/admin/reload",
            headers=admin_headers,
        )

        assert reload_response.status_code == 200

        assert reload_response.json() == {
            "status": "reloaded",
            "previous_version": None,
            "model_version": "1",
        }

        after = client.get("/health")

        assert after.status_code == 200
        assert after.json()["model_version"] == "1"
