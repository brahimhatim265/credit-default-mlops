"""Tests de la mise en production contrôlée."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import requests

from scripts import release


@pytest.fixture
def registry():
    """Simule le registre MLflow."""
    client = Mock()

    versions = {
        "staging": SimpleNamespace(
            version="4",
            tags={"gate_status": "passed"},
        ),
        "production": SimpleNamespace(
            version="1",
            tags={"dummy": "true"},
        ),
    }

    client.get_model_version_by_alias.side_effect = lambda name, alias: versions[alias]

    return client, versions


@pytest.fixture
def dependencies(monkeypatch, tmp_path):
    """Isole les appels HTTP et le journal des releases."""
    smoke = Mock(return_value="4")
    reload = Mock()

    monkeypatch.setattr(release, "run_smoke_test", smoke)
    monkeypatch.setattr(release, "reload_model", reload)
    monkeypatch.setattr(
        release,
        "RELEASE_LOG",
        tmp_path / "release_log.md",
    )

    return smoke, reload


def deploy(client, token="test-token"):
    return release.release_model(
        client=client,
        staging_url="http://localhost:8001",
        production_url="http://localhost:8000",
        admin_token=token,
    )


def test_release_success(registry, dependencies):
    client, _ = registry
    smoke, reload = dependencies

    assert deploy(client) is True

    smoke.assert_called_once_with(
        "http://localhost:8001",
        expected_alias="staging",
        expected_version="4",
    )

    client.set_model_version_tag.assert_called_once_with(
        release.MODEL_NAME,
        "4",
        "previous_production_version",
        "1",
    )

    client.set_registered_model_alias.assert_called_once_with(
        release.MODEL_NAME,
        "production",
        "4",
    )

    reload.assert_called_once_with(
        "http://localhost:8000",
        "test-token",
        "4",
    )

    assert "SUCCESS" in release.RELEASE_LOG.read_text()


def test_release_rejected_gate(registry, dependencies):
    client, versions = registry
    smoke, reload = dependencies

    versions["staging"].tags["gate_status"] = "rejected"

    assert deploy(client) is False

    smoke.assert_not_called()
    reload.assert_not_called()
    client.set_registered_model_alias.assert_not_called()

    assert "REFUSED" in release.RELEASE_LOG.read_text()


def test_release_missing_gate(registry, dependencies):
    client, versions = registry

    versions["staging"].tags.clear()

    assert deploy(client) is False

    client.set_registered_model_alias.assert_not_called()


def test_release_failed_smoke_test(registry, dependencies):
    client, _ = registry
    smoke, reload = dependencies

    smoke.side_effect = RuntimeError("Smoke test invalide")

    assert deploy(client) is False

    client.set_model_version_tag.assert_not_called()
    client.set_registered_model_alias.assert_not_called()
    reload.assert_not_called()


def test_release_failed_reload(registry, dependencies):
    client, _ = registry
    _, reload = dependencies

    reload.side_effect = [
        RuntimeError("Rechargement impossible"),
        None,
    ]

    assert deploy(client) is False

    assert client.set_registered_model_alias.call_args_list == [
        call(release.MODEL_NAME, "production", "4"),
        call(release.MODEL_NAME, "production", "1"),
    ]

    assert reload.call_args_list == [
        call("http://localhost:8000", "test-token", "4"),
        call("http://localhost:8000", "test-token", "1"),
    ]

    assert "RECOVERED" in release.RELEASE_LOG.read_text()


def test_release_recovery_failure(registry, dependencies):
    client, _ = registry
    _, reload = dependencies

    reload.side_effect = requests.Timeout("API indisponible")

    assert deploy(client) is False

    assert "RECOVERY_FAILED" in release.RELEASE_LOG.read_text()


def test_release_already_deployed(registry, dependencies):
    client, versions = registry
    smoke, reload = dependencies

    versions["production"] = versions["staging"]

    assert deploy(client) is True

    smoke.assert_not_called()
    reload.assert_not_called()
    client.set_model_version_tag.assert_not_called()
    client.set_registered_model_alias.assert_not_called()

    assert "NOOP" in release.RELEASE_LOG.read_text()


def test_release_missing_admin_token(registry, dependencies):
    client, _ = registry

    assert deploy(client, token="") is False

    client.set_registered_model_alias.assert_not_called()


def test_release_missing_staging(registry, dependencies):
    client, _ = registry

    client.get_model_version_by_alias.side_effect = RuntimeError("Alias staging introuvable")

    assert deploy(client) is False

    client.set_registered_model_alias.assert_not_called()

def test_release_rolled_back_candidate(
    registry,
    dependencies,
):
    client, versions = registry
    smoke, reload = dependencies

    versions["staging"].tags["rolled_back"] = "true"

    assert deploy(client) is False

    smoke.assert_not_called()
    reload.assert_not_called()

    client.set_model_version_tag.assert_not_called()
    client.set_registered_model_alias.assert_not_called()

    assert "REFUSED" in release.RELEASE_LOG.read_text()


def test_release_without_staging(
    registry,
    dependencies,
):
    client, _ = registry
    smoke, reload = dependencies

    client.get_model_version_by_alias.side_effect = (
        release.MlflowException(
            "Alias staging introuvable"
        )
    )

    assert deploy(client) is False

    smoke.assert_not_called()
    reload.assert_not_called()

    client.set_registered_model_alias.assert_not_called()

    assert "REFUSED" in release.RELEASE_LOG.read_text()


def test_release_candidate_rolled_back_after_smoke(
    registry,
    dependencies,
):
    client, versions = registry
    smoke, reload = dependencies

    def simulate_rollback(*args, **kwargs):
        versions["staging"].tags["rolled_back"] = "true"
        return "4"

    smoke.side_effect = simulate_rollback

    assert deploy(client) is False

    smoke.assert_called_once()
    reload.assert_not_called()

    client.set_model_version_tag.assert_not_called()
    client.set_registered_model_alias.assert_not_called()

    assert "REFUSED" in release.RELEASE_LOG.read_text()
