"""Service REST de prédiction du risque de défaut."""

import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from serving.config import load_settings, load_thresholds
from serving.database import (
    DuplicateFeedbackError,
    PredictionNotFoundError,
    init_db,
    insert_feedback,
    insert_prediction,
)
from serving.decision import make_decision
from serving.drift import (
    load_model_reference,
    refresh_drift_metrics,
)
from serving.metrics import ServiceMetrics, metrics_middleware
from serving.model_loader import (
    load_registered_model,
    predict_probability,
)
from serving.model_metrics import refresh_feedback_metrics
from serving.schemas import (
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    ReloadResponse,
    UnavailableHealthResponse,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise la configuration, la base, le modèle et les métriques."""

    settings = load_settings()

    app.state.settings = settings

    app.state.reload_lock = Lock()
    app.state.metrics_lock = Lock()

    # Registre Prometheus propre à chaque instance de l'application.
    app.state.metrics = ServiceMetrics()

    app.state.thresholds = load_thresholds(settings.thresholds_path)

    # Le calcul des performances est réservé au monitoring isolé.
    app.state.monitoring_feedback_enabled = (
        os.getenv(
            "MONITORING_FEEDBACK_ENABLED",
            "false",
        ).lower()
        == "true"
    ) and settings.log_predictions

    fixture_path = os.getenv("DRIFT_REFERENCE_PATH")

    app.state.drift_fixture_path = (
        Path(fixture_path) if fixture_path and app.state.monitoring_feedback_enabled else None
    )

    app.state.drift_reference = None

    app.state.metrics.drift_reference_fixture.set(int(app.state.drift_fixture_path is not None))

    if settings.log_predictions:
        init_db(settings.database_path)

        logger.info(
            "Base SQLite initialisée : %s",
            settings.database_path,
        )

    app.state.loaded_model = None

    try:
        app.state.loaded_model = load_registered_model(settings)

        # Expose la version réellement chargée.
        app.state.metrics.set_model_version(str(app.state.loaded_model.version))

        if settings.log_predictions:
            app.state.drift_reference = load_model_reference(
                model_name=app.state.loaded_model.name,
                version=str(app.state.loaded_model.version),
                fixture_path=app.state.drift_fixture_path,
            )

        logger.info(
            "Modèle chargé : %s, version %s, alias %s",
            app.state.loaded_model.name,
            app.state.loaded_model.version,
            app.state.loaded_model.alias,
        )

    except Exception:
        app.state.metrics.set_model_version(None)

        logger.exception("Impossible de charger le modèle MLflow")

    yield


app = FastAPI(
    title="Credit Default API",
    description="Service de prédiction du risque de défaut.",
    version="1.2",
    lifespan=lifespan,
)

# Instrumentation automatique des requêtes HTTP.
app.middleware("http")(metrics_middleware)


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
    request: Request | None = None,
) -> JSONResponse:
    """Construit une réponse d'erreur conforme au contrat."""

    # Transmet le type d'erreur au middleware Prometheus.
    if request is not None:
        request.state.error_type = code

    response = ErrorResponse(
        error={
            "code": code,
            "message": message,
            "details": details,
        }
    )

    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(
            mode="json",
            exclude_none=True,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    """Convertit les erreurs FastAPI vers le format commun."""

    details = [
        {
            "field": ".".join(str(part) for part in error["loc"] if part != "body") or "body",
            "problem": error["msg"],
        }
        for error in exc.errors()
    ]

    return error_response(
        status_code=422,
        code="validation_error",
        message="Invalid input",
        details=details,
        request=request,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={
        503: {"model": UnavailableHealthResponse},
    },
)
def health(request: Request):
    """Vérifie la disponibilité du modèle."""

    loaded_model = request.app.state.loaded_model

    if loaded_model is None:
        request.state.error_type = "model_unavailable"

        response = UnavailableHealthResponse()

        return JSONResponse(
            status_code=503,
            content=response.model_dump(mode="json"),
        )

    return HealthResponse(
        model_alias=loaded_model.alias,
        model_name=loaded_model.name,
        model_version=loaded_model.version,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def predict(
    payload: PredictionRequest,
    request: Request,
):
    """Prédit et journalise le risque de défaut."""

    loaded_model = request.app.state.loaded_model

    if loaded_model is None:
        return error_response(
            status_code=503,
            code="model_unavailable",
            message="No model loaded",
            request=request,
        )

    settings = request.app.state.settings
    thresholds = request.app.state.thresholds

    try:
        probability = predict_probability(
            loaded_model,
            payload,
        )

        decision = make_decision(
            probability,
            thresholds,
        )

        prediction = PredictionResponse(
            request_id=uuid4(),
            default_probability=probability,
            decision=decision,
            model_name=loaded_model.name,
            model_version=loaded_model.version,
            thresholds=thresholds,
        )

        # La prédiction doit être enregistrée avant la réponse.
        if settings.log_predictions:
            insert_prediction(
                settings.database_path,
                payload,
                prediction,
            )

        # Instrumentation après traitement réussi.
        request.app.state.metrics.observe_prediction(
            probability=prediction.default_probability,
            decision=prediction.decision,
            version=str(prediction.model_version),
        )

        return prediction

    except Exception:
        logger.exception("Erreur pendant la prédiction")

        return error_response(
            status_code=500,
            code="internal_error",
            message="Prediction failed",
            request=request,
        )


@app.post(
    "/feedback",
    status_code=201,
    response_model=FeedbackResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def feedback(
    payload: FeedbackRequest,
    request: Request,
):
    """Enregistre le résultat réel d'une prédiction."""

    settings = request.app.state.settings

    # Une instance sans journalisation ne doit pas
    # modifier la base de production.
    if not settings.log_predictions:
        return error_response(
            status_code=404,
            code="request_id_not_found",
            message="Prediction not found",
            request=request,
        )

    try:
        insert_feedback(
            settings.database_path,
            payload,
        )

        # Comptabilise uniquement les feedbacks enregistrés.
        request.app.state.metrics.observe_feedback(
            label=payload.true_label,
        )

        return FeedbackResponse()

    except PredictionNotFoundError:
        return error_response(
            status_code=404,
            code="request_id_not_found",
            message="Prediction not found",
            request=request,
        )

    except DuplicateFeedbackError:
        return error_response(
            status_code=409,
            code="feedback_already_received",
            message="Feedback already received",
            request=request,
        )

    except Exception:
        logger.exception("Erreur pendant l'enregistrement du feedback")

        return error_response(
            status_code=500,
            code="internal_error",
            message="Feedback persistence failed",
            request=request,
        )


@app.post(
    "/admin/reload",
    response_model=ReloadResponse,
    responses={
        401: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def reload_model(
    request: Request,
    x_admin_token: str | None = Header(default=None),
):
    """Recharge le modèle associé à l'alias configuré."""

    settings = request.app.state.settings

    expected_token = settings.admin_token

    if (
        not expected_token
        or not x_admin_token
        or not hmac.compare_digest(
            expected_token.encode("utf-8"),
            x_admin_token.encode("utf-8"),
        )
    ):
        return error_response(
            status_code=401,
            code="unauthorized",
            message="Unauthorized",
            request=request,
        )

    with request.app.state.reload_lock:
        previous_model = request.app.state.loaded_model

        previous_version = previous_model.version if previous_model is not None else None

        try:
            # Le nouveau modèle est chargé et validé
            # indépendamment du modèle actuellement servi.
            candidate = load_registered_model(settings)

            response = ReloadResponse(
                previous_version=previous_version,
                model_version=candidate.version,
            )

        except Exception:
            logger.exception("Échec du rechargement du modèle")

            return error_response(
                status_code=500,
                code="reload_failed",
                message="Model reload failed",
                request=request,
            )

        candidate_reference = None

        if settings.log_predictions:
            candidate_reference = load_model_reference(
                model_name=candidate.name,
                version=str(candidate.version),
                fixture_path=request.app.state.drift_fixture_path,
            )

        with request.app.state.metrics_lock:
            request.app.state.loaded_model = candidate

            request.app.state.drift_reference = candidate_reference

            request.app.state.metrics.set_model_version(str(candidate.version))

            request.app.state.metrics.feature_drift.clear()

            request.app.state.metrics.drift_metrics_available.set(0)

        logger.info(
            "Modèle rechargé : %s -> %s",
            previous_version,
            candidate.version,
        )

        return response


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request):
    """Expose les métriques opérationnelles et métier."""

    state = request.app.state

    with state.metrics_lock:
        refresh_feedback_metrics(
            metrics=state.metrics,
            database_path=state.settings.database_path,
            enabled=state.monitoring_feedback_enabled,
        )

        model_version = str(state.loaded_model.version) if state.loaded_model is not None else None

        refresh_drift_metrics(
            metrics=state.metrics,
            database_path=state.settings.database_path,
            model_version=model_version,
            reference=state.drift_reference,
            enabled=state.settings.log_predictions,
        )

        content = generate_latest(state.metrics.registry)

    return Response(
        content=content,
        headers={
            "Content-Type": CONTENT_TYPE_LATEST,
        },
    )
