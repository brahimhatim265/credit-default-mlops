"""Tests du mécanisme de rollback du modèle."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import requests

from scripts import release, rollback


@pytest.fixture
def registry():
    """Simule les versions du registre MLflow."""
    client = Mock()

    production = SimpleNamespace(
        version="4",
        tags={"previous_production_version": "1"},
    )

    previous = SimpleNamespace(
        version="1",
        tags={"dummy": "true"},
    )

    client.get_model_version_by_alias.return_value = production
    client.get_model_version.return_value = previous

    return client, production


@pytest.fixture
def dependencies(monkeypatch, tmp_path):
    """Isole les appels HTTP et le journal."""
    reload = Mock()

    health_response = Mock()
    health_response.json.return_value = {
        "status": "ok",
        "model_loaded": True,
        "model_name": rollback.MODEL_NAME,
        "model_alias": "production",
        "model_version": "4",
    }

    health = Mock(return_value=health_response)

    monkeypatch.setattr(rollback, "reload_model", reload)
    monkeypatch.setattr(rollback.requests, "get", health)

    monkeypatch.setattr(
        release,
        "RELEASE_LOG",
        tmp_path / "release_log.md",
    )

    return reload, health


def execute_rollback(
    client,
    token="test-token",
    reason="Dégradation simulée",
    expected_current=None,
    dry_run=False,
):
    """Exécute le rollback avec des paramètres de test."""
    return rollback.rollback_model(
        client=client,
        production_url="http://localhost:8000",
        admin_token=token,
        reason=reason,
        expected_current=expected_current,
        dry_run=dry_run,
    )


def test_rollback_success(registry, dependencies):
    client, _ = registry
    reload, _ = dependencies

    assert execute_rollback(client) is True

    client.set_registered_model_alias.assert_called_once_with(
        rollback.MODEL_NAME,
        "production",
        "1",
    )

    reload.assert_called_once_with(
        "http://localhost:8000",
        "test-token",
        "1",
    )

    client.set_model_version_tag.assert_not_called()

    assert "ROLLBACK_SUCCESS" in release.RELEASE_LOG.read_text(encoding="utf-8")


def test_rollback_missing_previous_version(registry, dependencies):
    client, production = registry

    production.tags.clear()

    assert execute_rollback(client) is False

    client.set_registered_model_alias.assert_not_called()


def test_rollback_same_version(registry, dependencies):
    client, production = registry

    production.tags["previous_production_version"] = "4"

    assert execute_rollback(client) is False

    client.set_registered_model_alias.assert_not_called()


@pytest.mark.parametrize("version", ["abc", "-1", "0"])
def test_rollback_invalid_previous_version(
    registry,
    dependencies,
    version,
):
    client, production = registry

    production.tags["previous_production_version"] = version

    assert execute_rollback(client) is False

    client.set_registered_model_alias.assert_not_called()


def test_rollback_previous_model_not_found(
    registry,
    dependencies,
):
    client, _ = registry

    client.get_model_version.side_effect = RuntimeError("Version introuvable")

    assert execute_rollback(client) is False

    client.set_registered_model_alias.assert_not_called()


def test_rollback_missing_production(registry, dependencies):
    client, _ = registry

    client.get_model_version_by_alias.side_effect = RuntimeError("Alias production introuvable")

    assert execute_rollback(client) is False

    client.set_registered_model_alias.assert_not_called()


def test_rollback_missing_admin_token(registry, dependencies):
    client, _ = registry

    assert execute_rollback(client, token="") is False

    client.set_registered_model_alias.assert_not_called()


def test_rollback_empty_reason(registry, dependencies):
    client, _ = registry

    assert execute_rollback(client, reason="") is False

    client.set_registered_model_alias.assert_not_called()


def test_rollback_stale_expected_version(registry, dependencies):
    client, _ = registry

    assert (
        execute_rollback(
            client,
            expected_current="3",
        )
        is False
    )

    client.set_registered_model_alias.assert_not_called()


def test_rollback_inconsistent_api_version(registry, dependencies):
    client, _ = registry
    reload, health = dependencies

    health.return_value.json.return_value["model_version"] = "3"

    assert execute_rollback(client) is False

    client.set_registered_model_alias.assert_not_called()
    reload.assert_not_called()


def test_rollback_dry_run(registry, dependencies):
    client, _ = registry
    reload, health = dependencies

    assert (
        execute_rollback(
            client,
            token="",
            dry_run=True,
        )
        is True
    )

    client.set_registered_model_alias.assert_not_called()
    reload.assert_not_called()
    health.assert_not_called()

    assert not release.RELEASE_LOG.exists()


def test_rollback_failed_reload(registry, dependencies):
    client, _ = registry
    reload, _ = dependencies

    reload.side_effect = [
        RuntimeError("Rechargement impossible"),
        None,
    ]

    assert execute_rollback(client) is False

    assert client.set_registered_model_alias.call_args_list == [
        call(rollback.MODEL_NAME, "production", "1"),
        call(rollback.MODEL_NAME, "production", "4"),
    ]

    assert reload.call_args_list == [
        call("http://localhost:8000", "test-token", "1"),
        call("http://localhost:8000", "test-token", "4"),
    ]

    assert "ROLLBACK_RECOVERED" in release.RELEASE_LOG.read_text(encoding="utf-8")


def test_rollback_recovery_failed(registry, dependencies):
    client, _ = registry
    reload, _ = dependencies

    reload.side_effect = requests.Timeout("API indisponible")

    assert execute_rollback(client) is False

    assert "ROLLBACK_RECOVERY_FAILED" in release.RELEASE_LOG.read_text(encoding="utf-8")
