"""Instrumentation Prometheus du service de prédiction."""

from time import perf_counter

from fastapi import Request
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
)

MONITORED_ROUTES = {
    "/health",
    "/predict",
    "/feedback",
    "/admin/reload",
}


class ServiceMetrics:
    """Regroupe les métriques du service et du modèle."""

    def __init__(self):
        self.registry = CollectorRegistry()

        self.requests = Counter(
            "api_requests_total",
            "Nombre de requêtes HTTP",
            ["route", "status"],
            registry=self.registry,
        )

        self.latency = Histogram(
            "api_request_latency_seconds",
            "Durée des requêtes HTTP en secondes",
            ["route"],
            buckets=(
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.2,
                0.5,
                1.0,
                2.5,
                5.0,
                10.0,
            ),
            registry=self.registry,
        )

        self.errors = Counter(
            "api_errors_total",
            "Nombre d'erreurs HTTP",
            ["route", "error_type"],
            registry=self.registry,
        )

        self.score = Histogram(
            "model_score",
            "Distribution des probabilités de défaut",
            ["model_version"],
            buckets=(
                0.0,
                0.1,
                0.18,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                1.0,
            ),
            registry=self.registry,
        )

        self.decisions = Counter(
            "model_decisions_total",
            "Décisions du modèle",
            ["decision", "model_version"],
            registry=self.registry,
        )

        self.feedback = Counter(
            "feedback_received_total",
            "Feedbacks enregistrés avec succès",
            ["label"],
            registry=self.registry,
        )

        self.model_info = Gauge(
            "model_info",
            "Version actuellement chargée",
            ["model_version"],
            registry=self.registry,
        )

        self.feedback_count = Gauge(
            "model_feedback_count",
            "Nombre de feedbacks de monitoring par version",
            ["model_version"],
            registry=self.registry,
        )

        self.feedback_positive_count = Gauge(
            "model_feedback_positive_count",
            "Nombre de labels positifs par version du modèle",
            ["model_version"],
            registry=self.registry,
        )

        self.recall = Gauge(
            "model_recall_feedback",
            "Rappel calculé sur le feedback de monitoring",
            ["model_version"],
            registry=self.registry,
        )

        self.brier = Gauge(
            "model_brier_feedback",
            "Score de Brier sur le feedback de monitoring",
            ["model_version"],
            registry=self.registry,
        )

        self.performance_available = Gauge(
            "model_feedback_metrics_available",
            "Disponibilité des métriques de feedback",
            registry=self.registry,
        )

        self.performance_available.set(0)

        self.feedback.labels(label="0")
        self.feedback.labels(label="1")

        self.feature_drift = Gauge(
            "model_feature_drift",
            "Population Stability Index par feature",
            ["feature"],
            registry=self.registry,
        )

        self.drift_sample_count = Gauge(
            "model_drift_sample_count",
            "Nombre de prédictions dans la fenêtre PSI",
            registry=self.registry,
        )

        self.drift_reference_available = Gauge(
            "model_drift_reference_available",
            "Disponibilité de la référence PSI",
            registry=self.registry,
        )

        self.drift_metrics_available = Gauge(
            "model_drift_metrics_available",
            "Disponibilité des valeurs PSI",
            registry=self.registry,
        )

        self.drift_reference_fixture = Gauge(
            "model_drift_reference_fixture",
            "Utilisation d'une référence de test",
            registry=self.registry,
        )

    def observe_prediction(
        self,
        probability: float,
        decision: str,
        version: str,
    ) -> None:
        """Enregistre une prédiction réussie."""
        self.score.labels(model_version=version).observe(probability)

        self.decisions.labels(
            decision=decision,
            model_version=version,
        ).inc()

    def observe_feedback(self, label: int) -> None:
        """Enregistre un feedback effectivement stocké."""
        self.feedback.labels(label=str(label)).inc()

    def set_model_version(self, version: str | None) -> None:
        """Expose uniquement la version actuellement chargée."""
        self.model_info.clear()

        if version is not None:
            self.model_info.labels(model_version=version).set(1)


async def metrics_middleware(request: Request, call_next):
    """Mesure la durée et le statut des routes métier."""
    route = request.url.path

    if route not in MONITORED_ROUTES:
        return await call_next(request)

    metrics = request.app.state.metrics

    start = perf_counter()
    status = 500
    error_type = "internal_error"

    try:
        response = await call_next(request)

        status = response.status_code

        error_type = getattr(
            request.state,
            "error_type",
            f"http_{status}",
        )

        return response

    finally:
        metrics.requests.labels(
            route=route,
            status=str(status),
        ).inc()

        metrics.latency.labels(route=route).observe(perf_counter() - start)

        if status >= 400:
            metrics.errors.labels(
                route=route,
                error_type=error_type,
            ).inc()
