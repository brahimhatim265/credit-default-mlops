"""Gestion de la persistance des prédictions et des feedbacks."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from serving.schemas import (
    FeedbackRequest,
    PredictionRequest,
    PredictionResponse,
)

SQL_SCHEMA_PATH = Path(__file__).with_name("init_db.sql")

FEATURE_COLUMNS = list(PredictionRequest.model_fields)


class PredictionNotFoundError(Exception):
    """Aucune prédiction ne correspond au request_id."""


class DuplicateFeedbackError(Exception):
    """Un feedback existe déjà pour cette prédiction."""


def utc_timestamp() -> str:
    """Retourne un horodatage UTC au format ISO 8601."""

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@contextmanager
def get_connection(
    database_path: Path,
) -> Iterator[sqlite3.Connection]:
    """Ouvre une connexion SQLite et garantit sa fermeture."""

    connection = sqlite3.connect(
        database_path,
        timeout=5.0,
    )

    try:
        connection.row_factory = sqlite3.Row

        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")

        with connection:
            yield connection

    finally:
        connection.close()


def init_db(database_path: Path) -> None:
    """Crée la base et les tables si elles n'existent pas."""

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    schema = SQL_SCHEMA_PATH.read_text(encoding="utf-8")

    with get_connection(database_path) as connection:
        connection.executescript(schema)


def insert_prediction(
    database_path: Path,
    payload: PredictionRequest,
    prediction: PredictionResponse,
) -> None:
    """Enregistre une prédiction avant la réponse HTTP."""

    raw_features = payload.model_dump()

    columns = [
        "request_id",
        "timestamp",
        *FEATURE_COLUMNS,
        "default_probability",
        "decision",
        "model_version",
    ]

    values = [
        str(prediction.request_id),
        utc_timestamp(),
        *[raw_features[column] for column in FEATURE_COLUMNS],
        prediction.default_probability,
        prediction.decision,
        prediction.model_version,
    ]

    placeholders = ", ".join("?" for _ in columns)

    column_names = ", ".join(columns)

    query = f"INSERT INTO predictions ({column_names}) VALUES ({placeholders})"

    with get_connection(database_path) as connection:
        connection.execute(query, values)


def insert_feedback(
    database_path: Path,
    feedback: FeedbackRequest,
) -> None:
    """Enregistre le résultat réel d'une prédiction."""

    request_id = str(feedback.request_id)

    timestamp = feedback.timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")

    with get_connection(database_path) as connection:
        # Transaction d'écriture explicite pour éviter
        # une concurrence entre vérification et insertion.
        connection.execute("BEGIN IMMEDIATE")

        prediction = connection.execute(
            """
            SELECT request_id
            FROM predictions
            WHERE request_id = ?
            """,
            (request_id,),
        ).fetchone()

        if prediction is None:
            raise PredictionNotFoundError(request_id)

        existing_feedback = connection.execute(
            """
            SELECT request_id
            FROM feedback
            WHERE request_id = ?
            """,
            (request_id,),
        ).fetchone()

        if existing_feedback is not None:
            raise DuplicateFeedbackError(request_id)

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
                request_id,
                feedback.true_label,
                timestamp,
            ),
        )
