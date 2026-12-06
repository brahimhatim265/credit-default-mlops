"""Service REST de prédiction du risque de défaut."""

import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.config import load_settings, load_thresholds
from serving.decision import make_decision
from serving.model_loader import (
    load_registered_model,
    predict_probability,
)
from serving.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    UnavailableHealthResponse,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise la configuration et le modèle ML."""

    settings = load_settings()

    app.state.settings = settings

    # Des seuils incohérents empêchent le démarrage.
    app.state.thresholds = load_thresholds(settings.thresholds_path)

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
    """Prédit le risque de défaut d'un client."""

    loaded_model = request.app.state.loaded_model

    if loaded_model is None:
        return error_response(
            status_code=503,
            code="model_unavailable",
            message="No model loaded",
        )

    settings = request.app.state.settings

    # Limitation temporaire de l'étape 3 :
    # SQLite sera intégré à l'étape 4.
    if settings.log_predictions:
        return error_response(
            status_code=500,
            code="internal_error",
            message="Prediction persistence is not available",
        )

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

        return PredictionResponse(
            request_id=uuid4(),
            default_probability=probability,
            decision=decision,
            model_name=loaded_model.name,
            model_version=loaded_model.version,
            thresholds=thresholds,
        )

    except Exception:
        logger.exception("Erreur pendant la prédiction")

        return error_response(
            status_code=500,
            code="internal_error",
            message="Prediction failed",
        )
