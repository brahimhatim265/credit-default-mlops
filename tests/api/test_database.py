"""Tests de la persistance SQLite."""

import csv
import sqlite3
from io import StringIO
from uuid import uuid4

import pytest

from scripts.export_feedback import (
    export_feedback as export_feedback_to_stream,
)
from serving.database import (
    DuplicateFeedbackError,
    PredictionNotFoundError,
    get_connection,
    init_db,
    insert_feedback,
    insert_prediction,
)
from serving.export_feedback import (
    EXPORT_COLUMNS,
    export_feedback,
)
from serving.schemas import (
    DecisionThresholds,
    FeedbackRequest,
    PredictionRequest,
    PredictionResponse,
)


@pytest.fixture
def database(tmp_path):
    """Base SQLite temporaire, isolée pour chaque test."""

    path = tmp_path / "serving.db"
    init_db(path)

    return path


@pytest.fixture
def payload():
    """Données brutes conformes au contrat."""

    return PredictionRequest(
        LIMIT_BAL=50000,
        AGE=35,
        EDUCATION=0,
        PAY_1=0,
        PAY_2=0,
        PAY_3=0,
        PAY_4=0,
        PAY_5=0,
        PAY_6=0,
        BILL_AMT1=-1500,
        BILL_AMT2=11500,
        BILL_AMT3=11000,
        BILL_AMT4=10500,
        BILL_AMT5=10000,
        BILL_AMT6=9500,
        PAY_AMT1=1500,
        PAY_AMT2=1500,
        PAY_AMT3=1400,
        PAY_AMT4=1400,
        PAY_AMT5=1300,
        PAY_AMT6=1200,
    )


@pytest.fixture
def prediction():
    """Exemple de réponse du service."""

    return PredictionResponse(
        request_id=uuid4(),
        default_probability=0.25,
        decision="review",
        model_name="credit_default_model",
        model_version="1",
        thresholds=DecisionThresholds(
            accept_below=0.18,
            reject_from=0.40,
        ),
    )


@pytest.fixture
def stored_prediction(
    database,
    payload,
    prediction,
):
    insert_prediction(
        database,
        payload,
        prediction,
    )

    return prediction


def test_database_created(database):
    assert database.exists()


def test_database_tables(database):
    with get_connection(database) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

    names = {row["name"] for row in rows}

    assert names == {"predictions", "feedback"}


def test_database_pragmas(database):
    with get_connection(database) as connection:
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]

        foreign_keys = connection.execute("PRAGMA foreign_keys").fetchone()[0]

        busy_timeout = connection.execute("PRAGMA busy_timeout").fetchone()[0]

    assert journal_mode == "wal"
    assert foreign_keys == 1
    assert busy_timeout == 5000


def test_prediction_schema(database):
    with get_connection(database) as connection:
        columns = connection.execute("PRAGMA table_info(predictions)").fetchall()

    expected_columns = [
        "request_id",
        "timestamp",
        *PredictionRequest.model_fields,
        "default_probability",
        "decision",
        "model_version",
    ]

    actual_columns = [row["name"] for row in columns]

    assert actual_columns == expected_columns
    assert len(actual_columns) == 26

    assert "SEX" not in actual_columns
    assert "MARRIAGE" not in actual_columns
    assert "ID" not in actual_columns


def test_feedback_schema(database):
    with get_connection(database) as connection:
        columns = connection.execute("PRAGMA table_info(feedback)").fetchall()

        foreign_keys = connection.execute("PRAGMA foreign_key_list(feedback)").fetchall()

    assert [row["name"] for row in columns] == [
        "request_id",
        "true_label",
        "timestamp",
    ]

    assert len(foreign_keys) == 1
    assert foreign_keys[0]["table"] == "predictions"
    assert foreign_keys[0]["from"] == "request_id"
    assert foreign_keys[0]["to"] == "request_id"


def test_insert_prediction(
    database,
    stored_prediction,
):
    with get_connection(database) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM predictions
            WHERE request_id = ?
            """,
            (str(stored_prediction.request_id),),
        ).fetchone()

    assert row is not None
    assert row["default_probability"] == 0.25
    assert row["decision"] == "review"
    assert row["model_version"] == "1"
    assert row["timestamp"].endswith("Z")


def test_raw_features_preserved(
    database,
    stored_prediction,
    payload,
):
    with get_connection(database) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM predictions
            WHERE request_id = ?
            """,
            (str(stored_prediction.request_id),),
        ).fetchone()

    for column, value in payload.model_dump().items():
        assert row[column] == value

    assert row["EDUCATION"] == 0
    assert row["BILL_AMT1"] == -1500


def test_duplicate_prediction(
    database,
    payload,
    stored_prediction,
):
    with pytest.raises(sqlite3.IntegrityError):
        insert_prediction(
            database,
            payload,
            stored_prediction,
        )


def test_init_db_preserves_existing_data(
    database,
    stored_prediction,
):
    init_db(database)

    with get_connection(database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    assert count == 1


def test_insert_feedback(
    database,
    stored_prediction,
):
    feedback = FeedbackRequest(
        request_id=stored_prediction.request_id,
        true_label=1,
    )

    insert_feedback(database, feedback)

    with get_connection(database) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM feedback
            WHERE request_id = ?
            """,
            (str(feedback.request_id),),
        ).fetchone()

    assert row is not None
    assert row["true_label"] == 1
    assert row["timestamp"].endswith("Z")


def test_unknown_prediction(database):
    feedback = FeedbackRequest(
        request_id=uuid4(),
        true_label=1,
    )

    with pytest.raises(PredictionNotFoundError):
        insert_feedback(database, feedback)


def test_duplicate_feedback(
    database,
    stored_prediction,
):
    feedback = FeedbackRequest(
        request_id=stored_prediction.request_id,
        true_label=1,
    )

    insert_feedback(database, feedback)

    with pytest.raises(DuplicateFeedbackError):
        insert_feedback(database, feedback)

    with get_connection(database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]

    assert count == 1


def test_foreign_key_protection(database):
    with pytest.raises(sqlite3.IntegrityError), get_connection(database) as connection:
        connection.execute(
            """
                INSERT INTO feedback (
                    request_id,
                    true_label,
                    timestamp
                )
                VALUES (?, ?, ?)
                """,
            (
                str(uuid4()),
                1,
                "2026-12-06T10:00:00Z",
            ),
        )


def test_database_rejects_invalid_label(
    database,
    stored_prediction,
):
    with pytest.raises(sqlite3.IntegrityError), get_connection(database) as connection:
        connection.execute(
            """
                INSERT INTO feedback (
                    request_id,
                    true_label,
                    timestamp
                )
                VALUES (?, ?, ?)
                """,
            (
                str(stored_prediction.request_id),
                2,
                "2026-12-06T10:00:00Z",
            ),
        )


def test_export_feedback(
    database,
    stored_prediction,
    tmp_path,
):
    feedback = FeedbackRequest(
        request_id=stored_prediction.request_id,
        true_label=1,
    )

    insert_feedback(database, feedback)

    output = tmp_path / "feedback.csv"

    count = export_feedback(database, output)

    with output.open(
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

        assert reader.fieldnames == EXPORT_COLUMNS

    assert count == 1
    assert len(rows) == 1
    assert len(EXPORT_COLUMNS) == 25

    assert rows[0]["request_id"] == str(stored_prediction.request_id)

    assert rows[0]["default"] == "1"
    assert rows[0]["model_version"] == "1"
    assert rows[0]["EDUCATION"] == "0"


def test_export_without_feedback(
    database,
    stored_prediction,
    tmp_path,
):
    output = tmp_path / "empty_feedback.csv"

    count = export_feedback(database, output)

    with output.open(
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.reader(file))

    assert count == 0
    assert rows == [EXPORT_COLUMNS]

def test_exporters_use_same_feedback_timestamp(
    database,
    stored_prediction,
    tmp_path,
):
    """Les deux exporteurs respectent le même contrat."""

    feedback = FeedbackRequest(
        request_id=stored_prediction.request_id,
        true_label=1,
        timestamp="2026-12-01T10:00:00Z",
    )

    insert_feedback(database, feedback)

    output = tmp_path / "feedback.csv"
    buffer = StringIO()

    assert export_feedback(database, output) == 1
    assert export_feedback_to_stream(database, buffer) == 1

    with output.open(
        encoding="utf-8",
        newline="",
    ) as file:
        file_rows = list(csv.DictReader(file))

    stream_rows = list(
        csv.DictReader(
            StringIO(buffer.getvalue())
        )
    )

    assert file_rows == stream_rows
    assert len(file_rows) == 1
    assert len(file_rows[0]) == 25
    assert file_rows[0]["timestamp"] == (
        "2026-12-01T10:00:00Z"
    )
