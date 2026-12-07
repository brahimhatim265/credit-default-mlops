"""Tests de la configuration du service."""

import pytest

from serving.config import load_settings, load_thresholds


def test_default_settings(monkeypatch):
    for variable in (
        "MODEL_ALIAS",
        "MLFLOW_TRACKING_URI",
        "LOG_PREDICTIONS",
        "ADMIN_TOKEN",
        "THRESHOLDS_PATH",
        "DATABASE_PATH",
    ):
        monkeypatch.delenv(variable, raising=False)

    settings = load_settings()

    assert settings.model_name == "credit_default_model"
    assert settings.model_alias == "production"
    assert settings.tracking_uri == "http://localhost:5000"
    assert settings.log_predictions is True
    assert settings.admin_token == ""
    assert settings.database_path.name == "serving.db"


def test_staging_settings(monkeypatch):
    monkeypatch.setenv("MODEL_ALIAS", "staging")
    monkeypatch.setenv("LOG_PREDICTIONS", "false")

    settings = load_settings()

    assert settings.model_alias == "staging"
    assert settings.log_predictions is False


def test_invalid_boolean(monkeypatch):
    monkeypatch.setenv("LOG_PREDICTIONS", "invalid")

    with pytest.raises(ValueError):
        load_settings()


def test_load_thresholds(tmp_path):
    config = tmp_path / "thresholds.yaml"

    config.write_text(
        "version: 1\naccept_below: 0.18\nreject_from: 0.40\n",
        encoding="utf-8",
    )

    thresholds = load_thresholds(config)

    assert thresholds.accept_below == 0.18
    assert thresholds.reject_from == 0.40


def test_invalid_thresholds(tmp_path):
    config = tmp_path / "thresholds.yaml"

    config.write_text(
        "accept_below: 0.60\nreject_from: 0.30\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_thresholds(config)


def test_missing_thresholds_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_thresholds(tmp_path / "missing.yaml")


def test_custom_database_path(monkeypatch, tmp_path):
    database_path = tmp_path / "custom.db"

    monkeypatch.setenv(
        "DATABASE_PATH",
        str(database_path),
    )

    settings = load_settings()

    assert settings.database_path == database_path
