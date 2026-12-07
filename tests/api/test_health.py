"""Tests de contrat de la route /health."""

from fastapi.testclient import TestClient

from serving.main import app


def test_health_success(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_alias": "production",
        "model_name": "credit_default_model",
        "model_version": "1",
    }


def test_health_unavailable(
    api_environment,
    monkeypatch,
):
    def unavailable_model(settings):
        raise RuntimeError("MLflow indisponible")

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        unavailable_model,
    )

    with TestClient(app) as client:
        response = client.get("/health")

        assert response.status_code == 503

        assert response.json() == {
            "status": "unavailable",
            "model_loaded": False,
        }


def test_predict_without_model(
    api_environment,
    monkeypatch,
    api_payload,
):
    def unavailable_model(settings):
        raise RuntimeError("Modèle indisponible")

    monkeypatch.setattr(
        "serving.main.load_registered_model",
        unavailable_model,
    )

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=api_payload,
        )

        assert response.status_code == 503

        assert response.json()["error"]["code"] == "model_unavailable"
