"""Tests des protections du rollback automatique."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from monitoring.webhook import rollback_controller as controller
from monitoring.webhook.decision_engine import Alert


def make_alert(
    job="credit-default-api",
    version="2",
    status="firing",
    age_seconds=0,
    instance="api:8000",
    fingerprint="performance-test",
):
    """Construit une alerte de performance."""

    return Alert.model_validate({
        "status": status,
        "startsAt": (
            datetime.now(UTC)
            - timedelta(seconds=age_seconds)
        ).isoformat(),
        "fingerprint": fingerprint,
        "labels": {
            "alertname": "ModelPerformanceDegraded",
            "job": job,
            "instance": instance,
            "model_version": version,
        },
    })


@pytest.fixture
def database_path(tmp_path):
    path = tmp_path / "decisions.db"

    controller.init_attempts(path)

    return path


@pytest.fixture
def configured_controller(monkeypatch):
    """Simule un environnement autorisé et des services disponibles."""

    monkeypatch.setenv(
        "AUTO_ROLLBACK_ENABLED",
        "true",
    )

    monkeypatch.setenv(
        "TRUSTED_PRODUCTION_FEEDBACK",
        "true",
    )

    monkeypatch.setenv(
        "ADMIN_TOKEN",
        "test-admin-token",
    )

    client_factory = MagicMock()
    registry = MagicMock(return_value="1")
    live_signal = MagicMock()
    rollback = MagicMock(return_value=True)

    monkeypatch.setattr(
        controller,
        "MlflowClient",
        client_factory,
    )

    monkeypatch.setattr(
        controller,
        "validate_registry",
        registry,
    )

    monkeypatch.setattr(
        controller,
        "validate_live_signal",
        live_signal,
    )

    monkeypatch.setattr(
        controller,
        "rollback_model",
        rollback,
    )

    return {
        "registry": registry,
        "signal": live_signal,
        "rollback": rollback,
    }


def read_attempts(database_path):
    with closing(
        sqlite3.connect(database_path)
    ) as connection:
        return connection.execute("""
            SELECT model_version, target_version, status
            FROM rollback_attempts
            ORDER BY model_version
        """).fetchall()


def test_automatic_rollback_disabled(
    database_path,
    configured_controller,
    monkeypatch,
):
    monkeypatch.setenv(
        "AUTO_ROLLBACK_ENABLED",
        "false",
    )

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_DISABLED"

    configured_controller["rollback"].assert_not_called()


def test_untrusted_feedback(
    database_path,
    configured_controller,
    monkeypatch,
):
    monkeypatch.setenv(
        "TRUSTED_PRODUCTION_FEEDBACK",
        "false",
    )

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_simulated_alert_refused(
    database_path,
    configured_controller,
):
    alert = make_alert(
        job="credit-default-simulation",
        instance="api-feedback-simulation:8000",
    )

    decision, _ = controller.run_automatic_rollback(
        database_path,
        alert,
    )

    assert decision == "ROLLBACK_REFUSED_SIMULATION"

    configured_controller["rollback"].assert_not_called()


def test_resolved_alert_refused(
    database_path,
    configured_controller,
):
    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(status="resolved"),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_stale_alert_refused(
    database_path,
    configured_controller,
):
    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(age_seconds=600),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_wrong_instance_refused(
    database_path,
    configured_controller,
):
    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(instance="unknown:8000"),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_obsolete_version_refused(
    database_path,
    configured_controller,
):
    configured_controller["registry"].side_effect = (
        RuntimeError("Version de production différente")
    )

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_rollback_requires_live_alert(
    database_path,
    configured_controller,
):
    configured_controller["signal"].side_effect = (
        RuntimeError("Alerte non confirmée")
    )

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_successful_automatic_rollback(
    database_path,
    configured_controller,
):
    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_SUCCESS"

    configured_controller["rollback"].assert_called_once()

    arguments = (
        configured_controller["rollback"]
        .call_args.kwargs
    )

    assert arguments["expected_current"] == "2"
    assert arguments["expected_target"] == "1"

    assert read_attempts(database_path) == [
        ("2", "1", "SUCCESS"),
    ]


def test_repeated_rollback_refused(
    database_path,
    configured_controller,
):
    controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(fingerprint="another-alert"),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_called_once()


def test_failed_rollback_is_persisted(
    database_path,
    configured_controller,
):
    configured_controller["rollback"].return_value = False

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_FAILED"

    assert read_attempts(database_path) == [
        ("2", "1", "FAILED"),
    ]


def test_unfinished_attempt_blocks_new_execution(
    database_path,
    configured_controller,
):
    reserved = controller.claim_attempt(
        database_path,
        version="3",
        target="2",
        fingerprint="unfinished-attempt",
    )

    assert reserved is True

    decision, _ = controller.run_automatic_rollback(
        database_path,
        make_alert(),
    )

    assert decision == "ROLLBACK_REFUSED"

    configured_controller["rollback"].assert_not_called()


def test_dummy_target_refused(monkeypatch):
    monkeypatch.setattr(
        controller,
        "get_rollback_target",
        MagicMock(return_value=("2", "1")),
    )

    client = MagicMock()

    client.get_model_version.side_effect = [
        SimpleNamespace(
            tags={"gate_status": "passed"},
            status="READY",
        ),
        SimpleNamespace(
            tags={"dummy": "true"},
            status="READY",
        ),
    ]

    with pytest.raises(
        RuntimeError,
        match="modèle factice",
    ):
        controller.validate_registry(client, "2")


def test_unvalidated_target_refused(monkeypatch):
    monkeypatch.setattr(
        controller,
        "get_rollback_target",
        MagicMock(return_value=("2", "1")),
    )

    client = MagicMock()

    client.get_model_version.side_effect = [
        SimpleNamespace(
            tags={"gate_status": "passed"},
            status="READY",
        ),
        SimpleNamespace(
            tags={"gate_status": "rejected"},
            status="READY",
        ),
    ]

    with pytest.raises(
        RuntimeError,
        match="quality gate",
    ):
        controller.validate_registry(client, "2")


def test_validated_target_accepted(monkeypatch):
    monkeypatch.setattr(
        controller,
        "get_rollback_target",
        MagicMock(return_value=("2", "1")),
    )

    client = MagicMock()

    client.get_model_version.side_effect = [
        SimpleNamespace(
            tags={"gate_status": "passed"},
            status="READY",
        ),
        SimpleNamespace(
            tags={
                "gate_status": "passed",
                "dummy": "false",
            },
            status="READY",
        ),
    ]

    assert controller.validate_registry(
        client,
        "2",
    ) == "1"


@pytest.mark.parametrize(
    ("metric", "value", "message"),
    [
        (
            "model_feedback_count",
            100.0,
            "Volume de feedback insuffisant",
        ),
        (
            "model_feedback_positive_count",
            10.0,
            "Nombre de labels positifs insuffisant",
        ),
        (
            "model_feedback_positive_count",
            490.0,
            "Nombre de labels négatifs insuffisant",
        ),
        (
            "model_recall_feedback",
            0.70,
            "Dégradation insuffisante",
        ),
        (
            "model_brier_feedback",
            0.14,
            "Dégradation insuffisante",
        ),
    ],
)
def test_live_signal_protections(
    monkeypatch,
    metric,
    value,
    message,
):
    values = {
        "up": 1.0,
        "model_info": 1.0,
        "model_feedback_metrics_available": 1.0,
        "model_feedback_count": 500.0,
        "model_feedback_positive_count": 100.0,
        "model_recall_feedback": 0.35,
        "model_brier_feedback": 0.35,
    }

    values[metric] = value

    if metric == "model_feedback_count":
        values["model_feedback_positive_count"] = 30.0

    monkeypatch.setattr(
        controller,
        "read_metric",
        lambda name, version=None: values[name],
    )

    monkeypatch.setattr(
        controller,
        "read_prometheus_value",
        MagicMock(return_value=1.0),
    )

    with pytest.raises(
        RuntimeError,
        match=message,
    ):
        controller.validate_live_signal("2")


def test_live_signal_confirmed(monkeypatch):
    values = {
        "up": 1.0,
        "model_info": 1.0,
        "model_feedback_metrics_available": 1.0,
        "model_feedback_count": 500.0,
        "model_feedback_positive_count": 100.0,
        "model_recall_feedback": 0.35,
        "model_brier_feedback": 0.35,
    }

    monkeypatch.setattr(
        controller,
        "read_metric",
        lambda name, version=None: values[name],
    )

    monkeypatch.setattr(
        controller,
        "read_prometheus_value",
        MagicMock(return_value=1.0),
    )

    controller.validate_live_signal("2")