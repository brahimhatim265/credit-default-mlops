"""Tests du démarrage reproductible et contrôlé."""

import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    RESOURCE_DOES_NOT_EXIST,
)

from scripts import start_project


@pytest.fixture
def valid_model():
    """Version réelle ayant passé la quality gate."""

    return SimpleNamespace(
        version="4",
        status="READY",
        run_id="validated-run",
        tags={
            "gate_status": "passed",
        },
    )


@pytest.fixture
def dummy_model():
    """Version factice utilisée pour l'initialisation."""

    return SimpleNamespace(
        version="1",
        status="READY",
        tags={
            "dummy": "true",
        },
    )


def test_empty_registry():
    assert (
        start_project.startup_action(
            None,
            has_versions=False,
        )
        == "INITIALIZE"
    )


def test_existing_valid_production(valid_model):
    assert (
        start_project.startup_action(
            valid_model,
            has_versions=True,
        )
        == "REUSE"
    )


def test_dummy_production(dummy_model):
    assert (
        start_project.startup_action(
            dummy_model,
            has_versions=True,
        )
        == "TRAIN"
    )


def test_existing_registry_without_production():
    with pytest.raises(
        RuntimeError,
        match="sans alias production",
    ):
        start_project.startup_action(
            None,
            has_versions=True,
        )


def test_rejected_production(valid_model):
    valid_model.tags["gate_status"] = "rejected"

    with pytest.raises(
        RuntimeError,
        match="n'est pas validée",
    ):
        start_project.startup_action(
            valid_model,
            has_versions=True,
        )


def test_rolled_back_model(valid_model):
    valid_model.tags["rolled_back"] = "true"

    assert (
        start_project.is_validated_model(
            valid_model
        )
        is False
    )


def test_model_not_ready(valid_model):
    valid_model.status = "PENDING_REGISTRATION"

    assert (
        start_project.is_validated_model(
            valid_model
        )
        is False
    )


def test_dummy_is_not_validated(dummy_model):
    assert (
        start_project.is_validated_model(
            dummy_model
        )
        is False
    )


def test_missing_staging_alias():
    client = Mock()

    client.get_registered_model.return_value = (
        SimpleNamespace(
            aliases={"production": "4"},
        )
    )

    assert (
        start_project.get_alias(
            client,
            "staging",
        )
        is None
    )

    client.get_model_version.assert_not_called()


def test_missing_registry():
    client = Mock()

    client.get_registered_model.side_effect = (
        MlflowException(
            "Modèle inexistant",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    )

    assert (
        start_project.get_registry(client)
        is None
    )


def test_registry_failure_is_not_treated_as_empty():
    client = Mock()

    client.get_registered_model.side_effect = (
        MlflowException(
            "Serveur indisponible",
            error_code=INTERNAL_ERROR,
        )
    )

    with pytest.raises(MlflowException):
        start_project.get_registry(client)


def test_gate_failure_prevents_promotion(monkeypatch):
    monkeypatch.setattr(
        start_project,
        "get_alias",
        Mock(return_value=None),
    )

    make = Mock(
        side_effect=subprocess.CalledProcessError(
            1,
            ["make", "pipeline-force"],
        )
    )

    monkeypatch.setattr(
        start_project,
        "run_make",
        make,
    )

    with pytest.raises(subprocess.CalledProcessError):
        start_project.prepare_candidate(Mock())

    make.assert_called_once_with("pipeline-force")


def test_valid_production_starts_without_retraining(
    monkeypatch,
    valid_model,
):
    monkeypatch.setattr(
        start_project,
        "dotenv_values",
        Mock(
            return_value={
                "ADMIN_TOKEN": "test-token",
                "MODEL_ALIAS": "production",
                "LOG_PREDICTIONS": "true",
            }
        ),
    )

    monkeypatch.setattr(
        start_project,
        "verify_dataset",
        Mock(),
    )

    monkeypatch.setattr(
        start_project,
        "run_command",
        Mock(),
    )

    monkeypatch.setattr(
        start_project,
        "MlflowClient",
        Mock(),
    )

    monkeypatch.setattr(
        start_project,
        "get_registry",
        Mock(),
    )

    get_alias = Mock(return_value=valid_model)

    monkeypatch.setattr(
        start_project,
        "get_alias",
        get_alias,
    )

    make = Mock()

    monkeypatch.setattr(
        start_project,
        "run_make",
        make,
    )

    prepare = Mock()
    release = Mock()

    monkeypatch.setattr(
        start_project,
        "prepare_candidate",
        prepare,
    )

    monkeypatch.setattr(
        start_project,
        "release_candidate",
        release,
    )

    monkeypatch.setattr(
        start_project,
        "wait_for_http",
        Mock(),
    )

    monkeypatch.setattr(
        start_project,
        "verify_api",
        Mock(),
    )

    start_project.start_project()

    prepare.assert_not_called()
    release.assert_not_called()

    assert make.call_args_list == [
        call("mlflow-up"),
        call("monitoring-up"),
    ]

    assert all(
        args.args[1] == "production"
        for args in get_alias.call_args_list
    )