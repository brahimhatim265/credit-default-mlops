"""Contrôleur de rollback automatique avec protections opérationnelles."""

import logging
import math
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import requests
from mlflow.tracking import MlflowClient

from monitoring.webhook.decision_engine import (
    PRODUCTION_JOB,
    Alert,
)
from scripts.rollback import (
    MODEL_NAME,
    OPERATIONAL_ERRORS,
    get_rollback_target,
    rollback_model,
)

LOGGER = logging.getLogger(__name__)

PRODUCTION_INSTANCE = "api:8000"

MIN_FEEDBACK = 200
MIN_POSITIVES = 30
MIN_NEGATIVES = 30

MIN_RECALL = 0.56
MAX_BRIER = 0.20

MAX_ALERT_AGE_SECONDS = 300
MAX_METRIC_AGE_SECONDS = 45


def automatic_rollback_enabled() -> bool:
    """Indique si le rollback automatique est activé."""

    return os.getenv(
        "AUTO_ROLLBACK_ENABLED",
        "false",
    ).lower() == "true"


def trusted_feedback_enabled() -> bool:
    """Vérifie si le feedback de production est déclaré fiable."""

    return os.getenv(
        "TRUSTED_PRODUCTION_FEEDBACK",
        "false",
    ).lower() == "true"


def init_attempts(database_path: Path) -> None:
    """Initialise le registre persistant des tentatives."""

    with (
        closing(
            sqlite3.connect(database_path, timeout=10)
        ) as connection,
        connection,
    ):
        connection.execute("""
            CREATE TABLE IF NOT EXISTS rollback_attempts (
                model_version TEXT PRIMARY KEY,
                target_version TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                reason TEXT NOT NULL
            )
        """)


def claim_attempt(
    database_path: Path,
    version: str,
    target: str,
    fingerprint: str,
) -> bool:
    """Réserve une seule tentative automatique par version."""

    with (
        closing(
            sqlite3.connect(database_path, timeout=10)
        ) as connection,
        connection,
    ):
        connection.execute("BEGIN IMMEDIATE")

        unresolved = connection.execute("""
            SELECT COUNT(*)
            FROM rollback_attempts
            WHERE status IN ('STARTED', 'FAILED')
        """).fetchone()[0]

        if unresolved:
            return False

        cursor = connection.execute(
            """
            INSERT INTO rollback_attempts (
                model_version,
                target_version,
                fingerprint,
                started_at,
                status,
                reason
            )
            VALUES (?, ?, ?, ?, 'STARTED', ?)
            ON CONFLICT (model_version) DO NOTHING
            """,
            (
                version,
                target,
                fingerprint,
                datetime.now(UTC).isoformat(),
                "Tentative automatique réservée",
            ),
        )

        return cursor.rowcount == 1


def finish_attempt(
    database_path: Path,
    version: str,
    status: str,
    reason: str,
) -> None:
    """Enregistre le résultat final de la tentative."""

    with (
        closing(
            sqlite3.connect(database_path, timeout=10)
        ) as connection,
        connection,
    ):
        connection.execute(
            """
            UPDATE rollback_attempts
            SET status = ?,
                reason = ?,
                finished_at = ?
            WHERE model_version = ?
              AND status = 'STARTED'
            """,
            (
                status,
                reason,
                datetime.now(UTC).isoformat(),
                version,
            ),
        )


def read_prometheus_value(query: str) -> float:
    """Récupère une valeur unique et valide depuis Prometheus."""

    prometheus_url = os.getenv(
        "PROMETHEUS_URL",
        "http://localhost:9090",
    ).rstrip("/")

    response = requests.get(
        f"{prometheus_url}/api/v1/query",
        params={"query": query},
        timeout=10,
    )

    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "success":
        raise RuntimeError(
            "Échec de la requête Prometheus"
        )

    data = payload["data"]

    if data["resultType"] != "vector":
        raise RuntimeError(
            "Type de résultat Prometheus inattendu"
        )

    results = data["result"]

    if len(results) != 1:
        raise RuntimeError(
            "Métrique indisponible ou ambiguë"
        )

    value = float(results[0]["value"][1])

    if not math.isfinite(value):
        raise RuntimeError(
            "Valeur Prometheus non valide"
        )

    return value


def read_metric(
    name: str,
    version: str | None = None,
) -> float:
    """Lit une métrique récente de la production uniquement."""

    labels = (
        f'job="{PRODUCTION_JOB}",'
        f'instance="{PRODUCTION_INSTANCE}"'
    )

    if version is not None:
        labels += f',model_version="{version}"'

    selector = f"{name}{{{labels}}}"

    query = (
        f"({selector}) "
        f"and (time() - timestamp({selector}) "
        f"< {MAX_METRIC_AGE_SECONDS})"
    )

    return read_prometheus_value(query)


def validate_live_signal(version: str) -> None:
    """Confirme la dégradation réelle depuis Prometheus."""

    if read_metric("up") != 1:
        raise RuntimeError(
            "Service de production indisponible"
        )

    if read_metric("model_info", version) != 1:
        raise RuntimeError(
            "La version alertée n'est plus active"
        )

    if read_metric("model_feedback_metrics_available") != 1:
        raise RuntimeError(
            "Métriques de performance indisponibles"
        )

    alert_selector = (
        'ALERTS{alertname="ModelPerformanceDegraded",'
        'alertstate="firing",'
        f'job="{PRODUCTION_JOB}",'
        f'instance="{PRODUCTION_INSTANCE}",'
        f'model_version="{version}"'
        '}'
    )

    firing = read_prometheus_value(
        f"({alert_selector}) "
        f"and (time() - timestamp({alert_selector}) "
        f"< {MAX_METRIC_AGE_SECONDS})"
    )

    if firing != 1:
        raise RuntimeError(
            "Alerte de performance non confirmée"
        )

    count = read_metric(
        "model_feedback_count",
        version,
    )

    positives = read_metric(
        "model_feedback_positive_count",
        version,
    )

    if not 0 <= positives <= count:
        raise RuntimeError(
            "Comptage des labels incohérent"
        )

    if not count.is_integer() or not positives.is_integer():
        raise RuntimeError(
            "Comptage des observations invalide"
        )

    negatives = count - positives

    if count < MIN_FEEDBACK:
        raise RuntimeError(
            "Volume de feedback insuffisant"
        )

    if positives < MIN_POSITIVES:
        raise RuntimeError(
            "Nombre de labels positifs insuffisant"
        )

    if negatives < MIN_NEGATIVES:
        raise RuntimeError(
            "Nombre de labels négatifs insuffisant"
        )

    recall = read_metric(
        "model_recall_feedback",
        version,
    )

    brier = read_metric(
        "model_brier_feedback",
        version,
    )

    if not 0 <= recall <= 1 or not 0 <= brier <= 1:
        raise RuntimeError(
            "Métriques de performance incohérentes"
        )

    if recall >= MIN_RECALL or brier <= MAX_BRIER:
        raise RuntimeError(
            "Dégradation insuffisante pour un rollback automatique"
        )

    LOGGER.info(
        "Dégradation confirmée : version=%s, "
        "feedbacks=%s, positifs=%s, rappel=%s, brier=%s",
        version,
        count,
        positives,
        recall,
        brier,
    )


def validate_registry(
    client: MlflowClient,
    version: str,
) -> str:
    """Vérifie la production et l'éligibilité de la cible."""

    current, previous = get_rollback_target(
        client,
        expected_current=version,
    )

    current_model = client.get_model_version(
        MODEL_NAME,
        current,
    )

    previous_model = client.get_model_version(
        MODEL_NAME,
        previous,
    )

    if current_model.tags.get("dummy") == "true":
        raise RuntimeError(
            "Le modèle actuel est factice"
        )

    if current_model.tags.get("gate_status") != "passed":
        raise RuntimeError(
            "Modèle actuel non validé"
        )

    if previous_model.tags.get("dummy") == "true":
        raise RuntimeError(
            "La cible du rollback est un modèle factice"
        )

    if previous_model.tags.get("gate_status") != "passed":
        raise RuntimeError(
            "La cible du rollback n'a pas passé la quality gate"
        )

    if previous_model.status != "READY":
        raise RuntimeError(
            "La cible du rollback n'est pas disponible"
        )

    return previous


def run_automatic_rollback(
    database_path: Path,
    alert: Alert,
) -> tuple[str, str]:
    """Évalue et exécute une tentative automatique contrôlée."""

    if alert.status != "firing":
        return (
            "ROLLBACK_REFUSED",
            "L'alerte n'est plus active",
        )

    if alert.labels.get("alertname") != "ModelPerformanceDegraded":
        return (
            "ROLLBACK_REFUSED",
            "Type d'alerte incompatible",
        )

    if alert.labels.get("job") != PRODUCTION_JOB:
        return (
            "ROLLBACK_REFUSED_SIMULATION",
            "Environnement non autorisé",
        )

    if alert.labels.get("instance") != PRODUCTION_INSTANCE:
        return (
            "ROLLBACK_REFUSED",
            "Instance de production non reconnue",
        )

    version = alert.labels.get("model_version", "")

    if (
        not version.isascii()
        or not version.isdecimal()
        or len(version) > 20
        or int(version) <= 0
    ):
        return (
            "ROLLBACK_REFUSED",
            "Version du modèle invalide",
        )

    if not automatic_rollback_enabled():
        return (
            "ROLLBACK_DISABLED",
            "Rollback automatique désactivé",
        )

    if not trusted_feedback_enabled():
        return (
            "ROLLBACK_REFUSED",
            "Provenance du feedback non confirmée",
        )

    alert_age = (
        datetime.now(UTC)
        - alert.starts_at
    ).total_seconds()

    if not 0 <= alert_age <= MAX_ALERT_AGE_SECONDS:
        return (
            "ROLLBACK_REFUSED",
            "Alerte trop ancienne ou horodatage invalide",
        )

    admin_token = os.getenv("ADMIN_TOKEN", "")

    if not admin_token:
        return (
            "ROLLBACK_REFUSED",
            "Token administrateur absent",
        )

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000",
    )

    production_url = os.getenv(
        "PRODUCTION_API_URL",
        "http://localhost:8000",
    )

    try:
        client = MlflowClient(
            tracking_uri=tracking_uri
        )

        target = validate_registry(
            client,
            version,
        )

        validate_live_signal(version)

    except OPERATIONAL_ERRORS as exc:
        LOGGER.warning(
            "Rollback automatique refusé : %s",
            type(exc).__name__,
        )

        # Les messages RuntimeError sont issus de nos
        # propres contrôles métier.
        reason = (
            str(exc)
            if isinstance(exc, RuntimeError)
            else f"Vérification impossible : {type(exc).__name__}"
        )

        return "ROLLBACK_REFUSED", reason

    if not claim_attempt(
        database_path,
        version,
        target,
        alert.fingerprint,
    ):
        return (
            "ROLLBACK_REFUSED",
            "Tentative déjà exécutée ou incident non réconcilié",
        )

    try:
        success = rollback_model(
            client=client,
            production_url=production_url,
            admin_token=admin_token,
            reason="Dégradation automatique confirmée par Prometheus",
            expected_current=version,
            expected_target=target,
        )

    except OPERATIONAL_ERRORS:
        LOGGER.exception(
            "Résultat du rollback automatique incertain"
        )

        finish_attempt(
            database_path,
            version,
            "FAILED",
            "Intervention manuelle nécessaire",
        )

        return (
            "ROLLBACK_FAILED",
            "Intervention manuelle nécessaire",
        )

    if success:
        finish_attempt(
            database_path,
            version,
            "SUCCESS",
            f"Version {target} restaurée",
        )

        return (
            "ROLLBACK_SUCCESS",
            f"Version {version} remplacée par {target}",
        )

    finish_attempt(
        database_path,
        version,
        "FAILED",
        "Rollback refusé ou échoué : vérifier le journal de release",
    )

    return (
        "ROLLBACK_FAILED",
        "Vérification manuelle du registre et du service nécessaire",
    )