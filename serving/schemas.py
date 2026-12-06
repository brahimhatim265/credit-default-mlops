"""Schémas de validation de l'API Credit Default.

Référence : docs/contract_api.md.
"""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    UUID4,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

PaymentStatus = Annotated[int, Field(ge=-2, le=8)]

BillAmount = Annotated[float, Field(ge=-1e7, le=1e7)]

PaymentAmount = Annotated[float, Field(ge=0)]

Probability = Annotated[float, Field(ge=0, le=1)]

Decision = Literal["accept", "review", "reject"]


class StrictSchema(BaseModel):
    """Configuration commune aux schémas de l'API."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class PredictionRequest(StrictSchema):
    """Les 21 variables brutes attendues par le modèle."""

    LIMIT_BAL: float = Field(gt=0)
    AGE: int = Field(ge=18, le=100)
    EDUCATION: int = Field(ge=0, le=6)

    PAY_1: PaymentStatus
    PAY_2: PaymentStatus
    PAY_3: PaymentStatus
    PAY_4: PaymentStatus
    PAY_5: PaymentStatus
    PAY_6: PaymentStatus

    BILL_AMT1: BillAmount
    BILL_AMT2: BillAmount
    BILL_AMT3: BillAmount
    BILL_AMT4: BillAmount
    BILL_AMT5: BillAmount
    BILL_AMT6: BillAmount

    PAY_AMT1: PaymentAmount
    PAY_AMT2: PaymentAmount
    PAY_AMT3: PaymentAmount
    PAY_AMT4: PaymentAmount
    PAY_AMT5: PaymentAmount
    PAY_AMT6: PaymentAmount


class DecisionThresholds(StrictSchema):
    """Seuils de décision utilisés pour une prédiction."""

    accept_below: float = Field(gt=0, lt=1)
    reject_from: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def validate_threshold_order(self):
        """Vérifie la cohérence des deux seuils."""

        if self.accept_below >= self.reject_from:
            raise ValueError("accept_below doit être inférieur à reject_from")

        return self


class PredictionResponse(StrictSchema):
    """Résultat retourné après une prédiction."""

    request_id: UUID4
    default_probability: Probability
    decision: Decision
    model_name: str
    model_version: str
    thresholds: DecisionThresholds


class FeedbackRequest(StrictSchema):
    """Résultat réel associé à une prédiction antérieure."""

    request_id: UUID4 = Field(strict=False)
    true_label: int = Field(ge=0, le=1)

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        strict=False,
    )

    @field_validator("timestamp", mode="before")
    @classmethod
    def validate_timestamp_format(cls, value):
        """Refuse les timestamps numériques."""

        if not isinstance(value, (str, datetime)):
            raise ValueError(  # noqa: TRY004
                "Le timestamp doit être au format ISO 8601"
            )

        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Normalise le timestamp vers UTC."""

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Le timestamp doit contenir un fuseau horaire")

        return value.astimezone(UTC)


class FeedbackResponse(StrictSchema):
    """Confirmation de l'enregistrement du feedback."""

    status: Literal["stored"] = "stored"


class HealthResponse(StrictSchema):
    """État du service lorsqu'un modèle est disponible."""

    status: Literal["ok"] = "ok"
    model_loaded: Literal[True] = True
    model_alias: str
    model_name: str
    model_version: str


class UnavailableHealthResponse(StrictSchema):
    """État du service lorsqu'aucun modèle n'est chargé."""

    status: Literal["unavailable"] = "unavailable"
    model_loaded: Literal[False] = False


class ReloadResponse(StrictSchema):
    """Résultat du rechargement du modèle."""

    status: Literal["reloaded"] = "reloaded"
    previous_version: str | None
    model_version: str


class ErrorDetail(StrictSchema):
    """Description d'une erreur de validation."""

    field: str
    problem: str


class ErrorContent(StrictSchema):
    """Contenu d'une erreur retournée par l'API."""

    code: str
    message: str
    details: list[ErrorDetail] | None = None


class ErrorResponse(StrictSchema):
    """Format commun des réponses d'erreur."""

    error: ErrorContent
