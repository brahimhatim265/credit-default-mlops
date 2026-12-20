"""Moteur de décision pour les alertes de monitoring."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

PRODUCTION_JOB = "credit-default-api"
SIMULATION_JOB = "credit-default-simulation"

ALLOWED_JOBS = {
    PRODUCTION_JOB,
    SIMULATION_JOB,
}

ALLOWED_ALERTS = {
    "HighDataDrift",
    "ServiceUnavailable",
    "ModelPerformanceDegraded",
}


class Alert(BaseModel):
    """Notification individuelle envoyée par Alertmanager."""

    status: Literal["firing", "resolved"]

    labels: dict[str, str]

    annotations: dict[str, str] = Field(
        default_factory=dict,
    )

    starts_at: AwareDatetime = Field(
        alias="startsAt",
    )

    fingerprint: str = Field(
        min_length=1,
        max_length=128,
    )


class AlertNotification(BaseModel):
    """Notification contenant un groupe d'alertes."""

    version: Literal["4"]

    alerts: list[Alert] = Field(
        min_length=1,
        max_length=1000,
    )

    truncated_alerts: int = Field(
        default=0,
        alias="truncatedAlerts",
        ge=0,
    )


def decide(alert: Alert) -> tuple[str, str]:
    """Détermine l'action opérationnelle associée à une alerte."""

    alert_name = alert.labels.get("alertname", "")
    job = alert.labels.get("job", "")

    if job not in ALLOWED_JOBS:
        return (
            "IGNORED",
            "Environnement non reconnu",
        )

    if alert_name not in ALLOWED_ALERTS:
        return (
            "IGNORED",
            "Type d'alerte non reconnu",
        )

    if alert.status == "resolved":
        return (
            "ALERT_RESOLVED",
            "La condition d'alerte n'est plus satisfaite",
        )

    if alert_name == "HighDataDrift":
        return (
            "INVESTIGATE_DRIFT",
            "Analyser la dérive et envisager un réentraînement",
        )

    if alert_name == "ServiceUnavailable":
        return (
            "INVESTIGATE_SERVICE",
            "Vérifier la disponibilité du service et ses logs",
        )

    if alert_name == "ModelPerformanceDegraded":
        if job == SIMULATION_JOB:
            return (
                "ROLLBACK_REFUSED_SIMULATION",
                "Une simulation ne peut pas modifier la production",
            )

        if not alert.labels.get("model_version", "").isdigit():
            return (
                "ROLLBACK_REFUSED",
                "Version du modèle absente ou invalide",
            )

        return (
            "EVALUATE_ROLLBACK",
            "Vérifier les conditions de sécurité du rollback",
        )

    return (
        "IGNORED",
        "Aucune décision applicable",
    )