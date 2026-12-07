"""Fixtures communes aux tests de contrat de l'API."""

from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from serving.main import app
from serving.model_loader import LoadedModel

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"

TEST_ADMIN_TOKEN = "test-admin-token"


@pytest.fixture
def api_payload():
    """Requête de prédiction nominale."""

    return {
        "LIMIT_BAL": 50000,
        "AGE": 35,
        "EDUCATION": 0,
        "PAY_1": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": -1200,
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


@pytest.fixture
def api_database(tmp_path):
    """Chemin isolé de la base SQLite de test."""

    return tmp_path / "serving.db"


@pytest.fixture
def api_model():
    """Charge le modèle factice sans serveur MLflow."""

    pipeline = joblib.load(FIXTURES_DIR / "dummy_model.joblib")

    return LoadedModel(
        model=pipeline,
        name="credit_default_model",
        version="1",
        alias="production",
    )


@pytest.fixture
def admin_headers():
    """En-tête d'authentification réservé aux tests."""

    return {
        "X-Admin-Token": TEST_ADMIN_TOKEN,
    }


@pytest.fixture
def api_environment(
    monkeypatch,
    api_database,
    api_model,
):
    """Configure une instance API indépendante."""

    monkeypatch.setenv(
        "DATABASE_PATH",
        str(api_database),
    )

    monkeypatch.setenv(
        "MODEL_ALIAS",
        "production",
    )

    monkeypatch.setenv(
        "LOG_PREDICTIONS",
        "true",
    )

    monkeypatch.setenv(
        "ADMIN_TOKEN",
        TEST_ADMIN_TOKEN,
    )

    monkeypatch.delenv(
        "THRESHOLDS_PATH",
        raising=False,
    )

    # Remplace le chargement MLflow par le modèle local.
    monkeypatch.setattr(
        "serving.main.load_registered_model",
        lambda settings: api_model,
    )


@pytest.fixture
def client(api_environment):
    """Client HTTP déclenchant le lifespan de FastAPI."""

    with TestClient(app) as test_client:
        yield test_client
