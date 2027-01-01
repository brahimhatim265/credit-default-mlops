"""Tests du rejeu, du concept drift et de l'export SQLite."""

import csv
import io
import sqlite3

import pandas as pd
import pytest

from scripts.export_feedback import EXPORT_COLUMNS, export_feedback
from scripts.replay_feedback import load_batch, normalize_batch
from scripts.simulate_drift import invert_labels
from scripts.smoke_test import VALID_PAYLOAD


@pytest.fixture
def sample_batch(tmp_path):
    """Crée un petit lot de feedback valide."""
    path = tmp_path / "feedback.csv"

    dataframe = pd.DataFrame(
        [
            {
                **VALID_PAYLOAD,
                "ID": index,
                "default": index % 2,
            }
            for index in range(10)
        ]
    )

    dataframe.to_csv(path, index=False)

    return path


def test_load_valid_batch(sample_batch):
    records = load_batch(sample_batch)

    assert len(records) == 10
    assert len(records[0][1]) == 21
    assert "ID" not in records[0][1]
    assert "default" not in records[0][1]


def test_reject_duplicate_ids(sample_batch):
    dataframe = pd.read_csv(sample_batch)

    dataframe.loc[1, "ID"] = dataframe.loc[0, "ID"]

    dataframe.to_csv(sample_batch, index=False)

    with pytest.raises(ValueError, match="dupliqués"):
        load_batch(sample_batch)


def test_reject_missing_feature(sample_batch):
    dataframe = pd.read_csv(sample_batch)

    dataframe = dataframe.drop(columns=["AGE"])

    dataframe.to_csv(sample_batch, index=False)

    with pytest.raises(ValueError, match="manquantes"):
        load_batch(sample_batch)


def test_reject_invalid_label(sample_batch):
    dataframe = pd.read_csv(sample_batch)

    dataframe.loc[0, "default"] = 3

    dataframe.to_csv(sample_batch, index=False)

    with pytest.raises(ValueError):
        load_batch(sample_batch)


def test_concept_drift_fraction(sample_batch):
    records = load_batch(sample_batch)

    modified, count = invert_labels(
        records,
        fraction=0.40,
        seed=42,
    )

    differences = sum(
        original[2] != changed[2]
        for original, changed in zip(
            records,
            modified,
            strict=True,
        )
    )

    assert count == 4
    assert differences == 4


def test_concept_drift_preserves_features(sample_batch):
    records = load_batch(sample_batch)

    modified, _ = invert_labels(
        records,
        fraction=0.40,
        seed=42,
    )

    for original, changed in zip(
        records,
        modified,
        strict=True,
    ):
        assert original[0] == changed[0]
        assert original[1] == changed[1]


def test_concept_drift_reproducibility(sample_batch):
    records = load_batch(sample_batch)

    first, _ = invert_labels(records, 0.40, 42)
    second, _ = invert_labels(records, 0.40, 42)

    assert first == second


def test_stable_scenario(sample_batch):
    records = load_batch(sample_batch)

    modified, count = invert_labels(
        records,
        fraction=0.0,
        seed=42,
    )

    assert count == 0
    assert records == modified


def test_full_label_inversion(sample_batch):
    records = load_batch(sample_batch)

    modified, count = invert_labels(
        records,
        fraction=1.0,
        seed=42,
    )

    assert count == len(records)

    for original, changed in zip(
        records,
        modified,
        strict=True,
    ):
        assert changed[2] == 1 - original[2]


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan")])
def test_invalid_fraction(sample_batch, fraction):
    records = load_batch(sample_batch)

    with pytest.raises(ValueError):
        invert_labels(records, fraction, 42)


def test_export_joined_feedback(tmp_path):
    database_path = tmp_path / "serving.db"

    with sqlite3.connect(database_path) as connection:
        feature_columns = ", ".join(f'"{feature}" REAL' for feature in VALID_PAYLOAD)

        connection.execute(
            f"""
            CREATE TABLE predictions (
                request_id TEXT PRIMARY KEY,
                {feature_columns},
                model_version TEXT
            )
            """
        )

        connection.execute("""
            CREATE TABLE feedback (
                request_id TEXT PRIMARY KEY,
                true_label INTEGER,
                timestamp TEXT
            )
        """)

        placeholders = ", ".join("?" for _ in range(len(VALID_PAYLOAD) + 2))

        connection.execute(
            f"INSERT INTO predictions VALUES ({placeholders})",
            (
                "request-1",
                *VALID_PAYLOAD.values(),
                "4",
            ),
        )

        connection.execute(
            f"INSERT INTO predictions VALUES ({placeholders})",
            (
                "request-without-feedback",
                *VALID_PAYLOAD.values(),
                "4",
            ),
        )

        connection.execute(
            """
            INSERT INTO feedback VALUES (?, ?, ?)
            """,
            (
                "request-1",
                1,
                "2026-12-11T10:00:00Z",
            ),
        )

    output = io.StringIO()

    count = export_feedback(database_path, output)

    output.seek(0)

    reader = csv.DictReader(output)
    rows = list(reader)

    assert count == 1
    assert len(rows) == 1
    assert tuple(reader.fieldnames) == EXPORT_COLUMNS
    assert rows[0]["request_id"] == "request-1"
    assert rows[0]["model_version"] == "4"
    assert rows[0]["default"] == "1"


def test_export_missing_database(tmp_path):
    database_path = tmp_path / "missing.db"

    with pytest.raises(sqlite3.Error):
        export_feedback(database_path, io.StringIO())

    assert not database_path.exists()

@pytest.mark.parametrize(
    ("batch", "expected"),
    [
        ("feedback_retrain", "feedback_retrain"),
        ("feedback_train", "feedback_retrain"),
        ("feedback_monitor", "feedback_monitor"),
    ],
)
def test_normalize_batch(batch, expected):
    assert normalize_batch(batch) == expected


def test_normalize_invalid_batch():
    with pytest.raises(ValueError, match="Lot inconnu"):
        normalize_batch("unknown_batch")
