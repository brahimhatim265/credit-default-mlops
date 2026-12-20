"""Tests des métriques opérationnelles et du modèle."""

import math
import sqlite3
from contextlib import closing

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import generate_latest

from serving.metrics import ServiceMetrics, metrics_middleware
from serving.model_metrics import (
    calculate_feedback_metrics,
    refresh_feedback_metrics,
)


@pytest.fixture
def metrics():
    return ServiceMetrics()


@pytest.fixture
def monitoring_database(tmp_path):
    """Crée une base minimale pour tester les agrégations."""
    database = tmp_path / "monitoring.db"

    with closing(sqlite3.connect(database)) as connection:
        connection.executescript("""
            CREATE TABLE predictions (
                request_id TEXT PRIMARY KEY,
                model_version TEXT,
                default_probability REAL,
                decision TEXT
            );

            CREATE TABLE feedback (
                request_id TEXT PRIMARY KEY,
                true_label INTEGER
            );

            INSERT INTO predictions VALUES
                ('p1', '4', 0.8, 'reject'),
                ('p2', '4', 0.1, 'accept'),
                ('p3', '4', 0.3, 'review'),
                ('p4', '4', 0.9, 'reject'),
                ('p5', '1', 0.2, 'review');

            INSERT INTO feedback VALUES
                ('p1', 1),
                ('p2', 1),
                ('p3', 0),
                ('p5', 0);
        """)

        connection.commit()

    return database


def test_prediction_metrics(metrics):
    metrics.observe_prediction(
        probability=0.4,
        decision="reject",
        version="4",
    )

    assert (
        metrics.registry.get_sample_value(
            "model_decisions_total",
            {
                "decision": "reject",
                "model_version": "4",
            },
        )
        == 1
    )

    assert (
        metrics.registry.get_sample_value(
            "model_score_count",
            {"model_version": "4"},
        )
        == 1
    )


def test_feedback_counter(metrics):
    metrics.observe_feedback(1)

    assert (
        metrics.registry.get_sample_value(
            "feedback_received_total",
            {"label": "1"},
        )
        == 1
    )

def test_positive_feedback_count(
    metrics,
    monitoring_database,
):
    refresh_feedback_metrics(
        metrics,
        monitoring_database,
        enabled=True,
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_positive_count",
            {"model_version": "4"},
        )
        == 2
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_positive_count",
            {"model_version": "1"},
        )
        == 0
    )

def test_positive_feedback_count_disabled(
    metrics,
    monitoring_database,
):
    refresh_feedback_metrics(
        metrics,
        monitoring_database,
        enabled=True,
    )

    refresh_feedback_metrics(
        metrics,
        monitoring_database,
        enabled=False,
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_positive_count",
            {"model_version": "4"},
        )
        is None
    )

def test_model_version_update(metrics):
    metrics.set_model_version("1")
    metrics.set_model_version("4")

    assert (
        metrics.registry.get_sample_value(
            "model_info",
            {"model_version": "1"},
        )
        is None
    )

    assert (
        metrics.registry.get_sample_value(
            "model_info",
            {"model_version": "4"},
        )
        == 1
    )


def test_model_unavailable(metrics):
    metrics.set_model_version("4")
    metrics.set_model_version(None)

    assert (
        metrics.registry.get_sample_value(
            "model_info",
            {"model_version": "4"},
        )
        is None
    )


def test_independent_registries():
    first = ServiceMetrics()
    second = ServiceMetrics()

    first.observe_feedback(1)

    assert (
        second.registry.get_sample_value(
            "feedback_received_total",
            {"label": "1"},
        )
        == 0
    )


def test_feedback_performance(monitoring_database):
    results = calculate_feedback_metrics(monitoring_database)

    assert results["4"]["count"] == 3
    assert results["4"]["recall"] == pytest.approx(0.5)

    expected_brier = ((0.8 - 1) ** 2 + (0.1 - 1) ** 2 + (0.3 - 0) ** 2) / 3

    assert results["4"]["brier"] == pytest.approx(expected_brier)


def test_missing_positive_labels(monitoring_database):
    results = calculate_feedback_metrics(monitoring_database)

    assert results["1"]["count"] == 1
    assert math.isnan(results["1"]["recall"])


def test_feedback_metrics_refresh(
    metrics,
    monitoring_database,
):
    refresh_feedback_metrics(
        metrics,
        monitoring_database,
        enabled=True,
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_count",
            {"model_version": "4"},
        )
        == 3
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_metrics_available",
        )
        == 1
    )


def test_monitoring_disabled(
    metrics,
    monitoring_database,
):
    refresh_feedback_metrics(
        metrics,
        monitoring_database,
        enabled=True,
    )

    refresh_feedback_metrics(
        metrics,
        monitoring_database,
        enabled=False,
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_count",
            {"model_version": "4"},
        )
        is None
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_metrics_available",
        )
        == 0
    )


def test_missing_database(metrics, tmp_path):
    database = tmp_path / "missing.db"

    refresh_feedback_metrics(
        metrics,
        database,
        enabled=True,
    )

    assert not database.exists()

    assert (
        metrics.registry.get_sample_value(
            "model_feedback_metrics_available",
        )
        == 0
    )


def test_metrics_exposition(metrics):
    metrics.set_model_version("4")

    output = generate_latest(metrics.registry).decode()

    assert 'model_info{model_version="4"} 1.0' in output
    assert "# TYPE api_requests_total counter" in output
    assert "# TYPE model_score histogram" in output


def test_request_middleware(metrics):
    app = FastAPI()

    app.state.metrics = metrics
    app.middleware("http")(metrics_middleware)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    assert (
        metrics.registry.get_sample_value(
            "api_requests_total",
            {
                "route": "/health",
                "status": "200",
            },
        )
        == 1
    )


def test_invalid_request_metrics(metrics):
    app = FastAPI()

    app.state.metrics = metrics
    app.middleware("http")(metrics_middleware)

    @app.get("/predict")
    def predict(age: int):
        return {"age": age}

    with TestClient(app) as client:
        response = client.get("/predict?age=invalid")

    assert response.status_code == 422

    assert (
        metrics.registry.get_sample_value(
            "api_errors_total",
            {
                "route": "/predict",
                "error_type": "http_422",
            },
        )
        == 1
    )
