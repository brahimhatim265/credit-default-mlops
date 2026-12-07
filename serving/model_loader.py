"""Chargement des modèles versionnés dans MLflow."""

import math
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from serving.config import Settings
from serving.schemas import PredictionRequest

FEATURE_COLUMNS = list(PredictionRequest.model_fields)

INT_COLUMNS = [
    "AGE",
    "EDUCATION",
    *[f"PAY_{i}" for i in range(1, 7)],
]

FLOAT_COLUMNS = [column for column in FEATURE_COLUMNS if column not in INT_COLUMNS]

FEATURE_DTYPES = {
    **{column: "int64" for column in INT_COLUMNS},
    **{column: "float64" for column in FLOAT_COLUMNS},
}


@dataclass(frozen=True)
class LoadedModel:
    """Modèle chargé et identité exacte dans le registre."""

    model: Pipeline
    name: str
    version: str
    alias: str


def build_dataframe(
    request: PredictionRequest,
) -> pd.DataFrame:
    """Construit le DataFrame conforme au contrat du modèle."""

    dataframe = pd.DataFrame(
        [request.model_dump()],
        columns=FEATURE_COLUMNS,
    )

    return dataframe.astype(FEATURE_DTYPES)


def validate_model_signature(model_uri: str) -> None:
    """Vérifie la signature MLflow du modèle."""

    model_info = mlflow.models.get_model_info(model_uri)

    signature = model_info.signature

    if signature is None:
        raise ValueError("Signature MLflow absente")

    if signature.inputs is None or signature.outputs is None:
        raise ValueError("Signature MLflow incomplète")

    inputs = signature.inputs.to_dict()

    expected_inputs = [
        {
            "name": column,
            "type": ("long" if column in INT_COLUMNS else "double"),
        }
        for column in FEATURE_COLUMNS
    ]

    actual_inputs = [
        {
            "name": column.get("name"),
            "type": column.get("type"),
        }
        for column in inputs
    ]

    if actual_inputs != expected_inputs:
        raise ValueError("Signature d'entrée incompatible")

    outputs = signature.outputs.to_dict()

    if len(outputs) != 1:
        raise ValueError("Signature de sortie incompatible")

    tensor = outputs[0].get("tensor-spec", {})

    if tensor.get("dtype") != "float64" or list(tensor.get("shape", [])) != [-1, 2]:
        raise ValueError("Sortie probabiliste incompatible")


def predict_probability(
    loaded_model: LoadedModel,
    request: PredictionRequest,
) -> float:
    """Calcule la probabilité de défaut pour un client."""

    dataframe = build_dataframe(request)

    probabilities = np.asarray(loaded_model.model.predict_proba(dataframe))

    if probabilities.shape != (1, 2):
        raise ValueError("Dimensions des probabilités invalides")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilités non finies")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilités hors de [0, 1]")

    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("La somme des probabilités est invalide")

    probability = float(probabilities[0, 1])

    if not math.isfinite(probability):
        raise ValueError("Probabilité de défaut invalide")

    return probability


def validate_model_inference(loaded_model: LoadedModel) -> None:
    """Vérifie que le modèle chargé peut effectuer une prédiction."""

    sample = PredictionRequest(
        LIMIT_BAL=50000.0,
        AGE=35,
        EDUCATION=2,
        PAY_1=0,
        PAY_2=0,
        PAY_3=0,
        PAY_4=0,
        PAY_5=0,
        PAY_6=0,
        BILL_AMT1=12000.0,
        BILL_AMT2=11500.0,
        BILL_AMT3=11000.0,
        BILL_AMT4=10500.0,
        BILL_AMT5=10000.0,
        BILL_AMT6=9500.0,
        PAY_AMT1=1500.0,
        PAY_AMT2=1500.0,
        PAY_AMT3=1400.0,
        PAY_AMT4=1400.0,
        PAY_AMT5=1300.0,
        PAY_AMT6=1200.0,
    )

    predict_probability(loaded_model, sample)


def load_registered_model(settings: Settings) -> LoadedModel:
    """Charge une version précise du modèle depuis MLflow."""

    mlflow.set_tracking_uri(settings.tracking_uri)

    client = MlflowClient(
        tracking_uri=settings.tracking_uri,
    )

    registered_version = client.get_model_version_by_alias(
        settings.model_name,
        settings.model_alias,
    )

    version = str(registered_version.version)

    model_uri = f"models:/{settings.model_name}/{version}"

    validate_model_signature(model_uri)

    model = mlflow.sklearn.load_model(model_uri)

    if not isinstance(model, Pipeline):
        raise TypeError("Le modèle chargé doit être un Pipeline")

    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("Le modèle ne fournit pas predict_proba")

    if list(getattr(model, "classes_", [])) != [0, 1]:
        raise ValueError("Les classes du modèle sont incompatibles")

    loaded_model = LoadedModel(
        model=model,
        name=settings.model_name,
        version=version,
        alias=settings.model_alias,
    )

    validate_model_inference(loaded_model)

    return loaded_model
