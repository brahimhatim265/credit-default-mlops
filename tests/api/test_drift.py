"""Tests du PSI et des scénarios de dérive."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from scripts.simulate_drift import apply_data_drift
from scripts.smoke_test import VALID_PAYLOAD
from serving.drift import (
    FEATURES,
    binned_proportions,
    calculate_feature_drift,
    categorical_proportions,
    load_reference,
    population_stability_index,
    read_recent_predictions,
    refresh_drift_metrics,
)
from serving.metrics import ServiceMetrics

ROOT = Path(__file__).resolve().parents[2]

REFERENCE_PATH = ROOT / "tests" / "fixtures" / "reference_distribution_sample.json"


def test_identical_distributions():
    score = population_stability_index(
        [0.2, 0.3, 0.5],
        [0.2, 0.3, 0.5],
    )

    assert score == pytest.approx(0.0)


def test_moderate_change():
    score = population_stability_index(
        [0.5, 0.5],
        [0.7, 0.3],
    )

    assert score == pytest.approx(
        0.169459572,
        abs=1e-6,
    )


def test_significant_drift():
    score = population_stability_index(
        [0.9, 0.1],
        [0.1, 0.9],
    )

    assert score >= 0.25


def test_zero_proportions():
    score = population_stability_index(
        [1.0, 0.0],
        [0.0, 1.0],
    )

    assert np.isfinite(score)
    assert score > 0


def test_reference_not_modified():
    reference = np.array([1.0, 0.0])

    population_stability_index(
        reference,
        [0.5, 0.5],
    )

    np.testing.assert_array_equal(
        reference,
        [1.0, 0.0],
    )


def test_invalid_distributions():
    with pytest.raises(ValueError):
        population_stability_index(
            [0.5, 0.5],
            [1.0],
        )


def test_invalid_proportions():
    with pytest.raises(ValueError):
        population_stability_index(
            [0.5, 0.4],
            [0.5, 0.5],
        )


def test_binning_boundaries():
    result = binned_proportions(
        values=[50, 100, 150, 200, 250],
        edges=[100, 200],
    )

    np.testing.assert_allclose(
        result,
        [0.4, 0.4, 0.2],
    )


def test_binning_outside_reference_range():
    result = binned_proportions(
        values=[-1000, 1000],
        edges=[100, 200],
    )

    np.testing.assert_allclose(
        result,
        [0.5, 0.0, 0.5],
    )


def test_duplicate_edges_rejected():
    with pytest.raises(ValueError):
        binned_proportions(
            values=[100, 200],
            edges=[100, 100],
        )


def test_categorical_empty_classes():
    result = categorical_proportions(
        values=[-2, -2, 0, 8],
        categories=list(range(-2, 9)),
    )

    assert result[0] == pytest.approx(0.5)
    assert result[2] == pytest.approx(0.25)
    assert result[-1] == pytest.approx(0.25)
    assert result.sum() == pytest.approx(1.0)


def test_unknown_category():
    with pytest.raises(ValueError):
        categorical_proportions(
            values=[0, 9],
            categories=list(range(-2, 9)),
        )


def test_reference_fixture():
    reference = load_reference(REFERENCE_PATH)

    assert set(reference) == set(FEATURES)
    assert len(reference) == 21

    assert reference["LIMIT_BAL"]["kind"] == "binned"

    assert reference["PAY_1"]["kind"] == "categorical"

    assert reference["EDUCATION"]["kind"] == "categorical"


def test_invalid_reference(tmp_path):
    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps({"features": {}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_reference(path)


def test_all_features_psi():
    reference = load_reference(REFERENCE_PATH)

    observations = {feature: [VALID_PAYLOAD[feature]] * 100 for feature in FEATURES}

    result = calculate_feature_drift(
        observations,
        reference,
    )

    assert len(result) == 21

    assert all(np.isfinite(value) and value >= 0 for value in result.values())


def test_data_drift_transformation():
    records = [
        (1, VALID_PAYLOAD.copy(), 0),
    ]

    modified = apply_data_drift(records)

    payload = modified[0][1]

    assert payload["LIMIT_BAL"] == (VALID_PAYLOAD["LIMIT_BAL"] * 10)

    assert payload["AGE"] == 70
    assert payload["PAY_1"] == 8

    assert records[0][1] == VALID_PAYLOAD


@pytest.fixture
def drift_database(tmp_path):
    """Crée une base SQLite isolée pour vérifier la fenêtre."""
    path = tmp_path / "drift_test.db"

    with closing(sqlite3.connect(path)) as connection:
        columns = ", ".join(f'"{feature}" REAL' for feature in FEATURES)

        connection.execute(
            f"""
            CREATE TABLE predictions (
                timestamp TEXT,
                model_version TEXT,
                {columns}
            )
            """
        )

        placeholders = ", ".join("?" for _ in range(len(FEATURES) + 2))

        query = f"INSERT INTO predictions VALUES ({placeholders})"

        for index in range(120):
            connection.execute(
                query,
                (
                    f"{index:06d}",
                    "4",
                    *[VALID_PAYLOAD[feature] for feature in FEATURES],
                ),
            )

        connection.execute(
            query,
            (
                "999999",
                "1",
                *[VALID_PAYLOAD[feature] for feature in FEATURES],
            ),
        )

        connection.commit()

    return path


def test_window_size(drift_database):
    observations = read_recent_predictions(
        drift_database,
        model_version="4",
        window_size=100,
    )

    assert len(observations["AGE"]) == 100


def test_version_isolation(drift_database):
    observations = read_recent_predictions(
        drift_database,
        model_version="1",
    )

    assert len(observations["AGE"]) == 1


def test_insufficient_samples(drift_database):
    metrics = ServiceMetrics()

    refresh_drift_metrics(
        metrics,
        drift_database,
        model_version="1",
        reference=load_reference(REFERENCE_PATH),
    )

    assert metrics.registry.get_sample_value("model_drift_sample_count") == 1

    assert metrics.registry.get_sample_value("model_drift_metrics_available") == 0

    assert (
        metrics.registry.get_sample_value(
            "model_feature_drift",
            {"feature": "AGE"},
        )
        is None
    )


def test_missing_reference(drift_database):
    metrics = ServiceMetrics()

    refresh_drift_metrics(
        metrics,
        drift_database,
        model_version="4",
        reference=None,
    )

    assert metrics.registry.get_sample_value("model_drift_reference_available") == 0

    assert metrics.registry.get_sample_value("model_drift_metrics_available") == 0


def test_publish_psi(drift_database):
    metrics = ServiceMetrics()

    refresh_drift_metrics(
        metrics,
        drift_database,
        model_version="4",
        reference=load_reference(REFERENCE_PATH),
    )

    assert metrics.registry.get_sample_value("model_drift_sample_count") == 120

    assert metrics.registry.get_sample_value("model_drift_metrics_available") == 1

    for feature in FEATURES:
        assert (
            metrics.registry.get_sample_value(
                "model_feature_drift",
                {"feature": feature},
            )
            is not None
        )


def test_clear_stale_drift_metrics(drift_database):
    metrics = ServiceMetrics()

    refresh_drift_metrics(
        metrics,
        drift_database,
        model_version="4",
        reference=load_reference(REFERENCE_PATH),
    )

    refresh_drift_metrics(
        metrics,
        drift_database,
        model_version="1",
        reference=None,
    )

    assert (
        metrics.registry.get_sample_value(
            "model_feature_drift",
            {"feature": "AGE"},
        )
        is None
    )

    assert metrics.registry.get_sample_value("model_drift_metrics_available") == 0
