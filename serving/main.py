"""Service REST de prédiction du risque de défaut."""

import hmac
import logging
from contextlib import asynccontextmanager
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.config import load_settings, load_thresholds
from serving.database import (
    DuplicateFeedbackError,
    PredictionNotFoundError,
    init_db,
    insert_feedback,
    insert_prediction,
)
from serving.decision import make_decision
from serving.model_loader import (
    load_registered_model,
    predict_probability,
)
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
    """Initialise la configuration, la base et le modèle ML."""

    settings = load_settings()

    app.state.settings = settings

    app.state.reload_lock = Lock()

    app.state.thresholds = load_thresholds(settings.thresholds_path)

    if settings.log_predictions:
        init_db(settings.database_path)

        logger.info(
            "Base SQLite initialisée : %s",
            settings.database_path,
        )

    app.state.loaded_model = None

    try:
        app.state.loaded_model = load_registered_model(settings)

        logger.info(
            "Modèle chargé : %s, version %s, alias %s",
            app.state.loaded_model.name,
            app.state.loaded_model.version,
            app.state.loaded_model.alias,
        )

    except Exception:
        logger.exception("Impossible de charger le modèle MLflow")

    yield


app = FastAPI(
    title="Credit Default API",
    description="Service de prédiction du risque de défaut.",
    version="1.2",
    lifespan=lifespan,
)


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
) -> JSONResponse:
    """Construit une réponse d'erreur conforme au contrat."""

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

        return prediction

    except Exception:
        logger.exception("Erreur pendant la prédiction")

        return error_response(
            status_code=500,
            code="internal_error",
            message="Prediction failed",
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
        )

    try:
        insert_feedback(
            settings.database_path,
            payload,
        )

        return FeedbackResponse()

    except PredictionNotFoundError:
        return error_response(
            status_code=404,
            code="request_id_not_found",
            message="Prediction not found",
        )

    except DuplicateFeedbackError:
        return error_response(
            status_code=409,
            code="feedback_already_received",
            message="Feedback already received",
        )

    except Exception:
        logger.exception("Erreur pendant l'enregistrement du feedback")

        return error_response(
            status_code=500,
            code="internal_error",
            message="Feedback persistence failed",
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
            )

        # Remplacement uniquement après validation complète.
        request.app.state.loaded_model = candidate

        logger.info(
            "Modèle rechargé : %s -> %s",
            previous_version,
            candidate.version,
        )

        return response
