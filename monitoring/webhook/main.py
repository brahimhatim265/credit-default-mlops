"""Webhook authentifié de réception et de traitement des alertes."""

import hmac
import json
import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException

from monitoring.webhook.decision_engine import (
    Alert,
    AlertNotification,
    decide,
)
from monitoring.webhook.rollback_controller import (
    automatic_rollback_enabled,
    init_attempts,
    run_automatic_rollback,
    trusted_feedback_enabled,
)

LOGGER = logging.getLogger(__name__)


def init_journal(database_path: Path) -> None:
    """Initialise le journal persistant des décisions."""

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        closing(sqlite3.connect(database_path, timeout=10)) as connection,
        connection,
    ):
        connection.execute("""
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                received_at TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                starts_at TEXT NOT NULL,
                alert_status TEXT NOT NULL,
                alert_name TEXT NOT NULL,
                job TEXT NOT NULL,
                instance TEXT,
                model_version TEXT,
                feature TEXT,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL,
                labels_json TEXT NOT NULL,

                UNIQUE (
                    fingerprint,
                    starts_at,
                    alert_status
                )
            )
        """)


def record_decision(
    database_path: Path,
    alert: Alert,
    decision: str,
    reason: str,
) -> bool:
    """Enregistre une décision une seule fois par événement."""

    labels = alert.labels

    with (
        closing(sqlite3.connect(database_path, timeout=10)) as connection,
        connection,
    ):
        cursor = connection.execute(
            """
            INSERT INTO decisions (
                received_at,
                fingerprint,
                starts_at,
                alert_status,
                alert_name,
                job,
                instance,
                model_version,
                feature,
                decision,
                reason,
                labels_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT (
                fingerprint,
                starts_at,
                alert_status
            )
            DO NOTHING
            """,
            (
                datetime.now(UTC).isoformat(),
                alert.fingerprint,
                alert.starts_at.astimezone(UTC).isoformat(),
                alert.status,
                labels.get("alertname", ""),
                labels.get("job", ""),
                labels.get("instance"),
                labels.get("model_version"),
                labels.get("feature"),
                decision,
                reason,
                json.dumps(
                    labels,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            ),
        )

        return cursor.rowcount == 1

def update_decision(
    database_path: Path,
    alert: Alert,
    decision: str,
    reason: str,
) -> None:
    """Met à jour la décision après contrôle du rollback."""

    with (
        closing(
            sqlite3.connect(database_path, timeout=10)
        ) as connection,
        connection,
    ):
        connection.execute(
            """
            UPDATE decisions
            SET decision = ?,
                reason = ?
            WHERE fingerprint = ?
              AND starts_at = ?
              AND alert_status = ?
            """,
            (
                decision,
                reason,
                alert.fingerprint,
                alert.starts_at.astimezone(UTC).isoformat(),
                alert.status,
            ),
        )

def create_app(
    database_path: Path | None = None,
    token: str | None = None,
) -> FastAPI:
    """Construit le service de réception des alertes."""

    path = database_path or Path(
        os.getenv(
            "DECISION_DATABASE_PATH",
            "monitoring/data/webhook/decisions.db",
        )
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        expected_token = token

        if expected_token is None:
            token_path = Path(
                os.getenv(
                    "WEBHOOK_TOKEN_FILE",
                    "/run/secrets/webhook-token",
                )
            )

            expected_token = token_path.read_text(
                encoding="utf-8",
            ).strip()

        if not expected_token:
            raise RuntimeError(
                "Le token du webhook est absent ou vide"
            )

        init_journal(path)

        init_attempts(path)

        application.state.webhook_token = expected_token

        LOGGER.info(
            "Journal des décisions initialisé : %s",
            path,
        )

        yield

    application = FastAPI(
        title="Credit Default Decision Webhook",
        description="Traitement des alertes de monitoring.",
        version="1.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health():
        """Vérifie la disponibilité du journal."""

        try:
            with closing(
                sqlite3.connect(path, timeout=5)
            ) as connection:
                connection.execute(
                    "SELECT id FROM decisions LIMIT 1"
                ).fetchone()

        except sqlite3.Error as exc:
            raise HTTPException(
                status_code=503,
                detail="Journal indisponible",
            ) from exc

        return {
            "status": "ok",
            "automatic_rollback": automatic_rollback_enabled(),
            "trusted_production_feedback": trusted_feedback_enabled(),
        }

    @application.post("/alerts")
    def receive_alerts(
        notification: AlertNotification,
        authorization: Annotated[str | None, Header()] = None,
    ):
        """Authentifie et traite chaque alerte reçue."""

        expected = (
            f"Bearer {application.state.webhook_token}"
        )

        if not authorization or not hmac.compare_digest(
            authorization.encode("utf-8"),
            expected.encode("utf-8"),
        ):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized",
            )

        if notification.truncated_alerts:
            raise HTTPException(
                status_code=422,
                detail="Notification tronquée",
            )

        results = []

        try:
            for alert in notification.alerts:
                decision, reason = decide(alert)

                inserted = record_decision(
                    path,
                    alert,
                    decision,
                    reason,
                )

                if not inserted:
                    decision = "DUPLICATE_IGNORED"

                elif decision == "EVALUATE_ROLLBACK":
                    decision, reason = run_automatic_rollback(
                        path,
                        alert,
                    )

                    update_decision(
                        path,
                        alert,
                        decision,
                        reason,
                    )

                results.append({
                    "fingerprint": alert.fingerprint,
                    "alertname": alert.labels.get(
                        "alertname",
                        "",
                    ),
                    "decision": decision,
                })

                LOGGER.info(
                    "Alerte %s : %s",
                    alert.labels.get("alertname", ""),
                    decision,
                )

        except sqlite3.Error as exc:
            LOGGER.exception(
                "Échec de journalisation"
            )

            raise HTTPException(
                status_code=503,
                detail="Decision persistence failed",
            ) from exc

        return {
            "status": "processed",
            "results": results,
        }

    return application


app = create_app()