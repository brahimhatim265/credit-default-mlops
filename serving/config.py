"""Configuration du service de prédiction."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from serving.schemas import DecisionThresholds

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "credit_default_model"

DEFAULT_THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "thresholds.yaml"

DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "serving" / "serving.db"


@dataclass(frozen=True)
class Settings:
    """Paramètres de configuration de l'API."""

    model_name: str
    model_alias: str
    tracking_uri: str
    log_predictions: bool
    admin_token: str
    thresholds_path: Path
    database_path: Path


def read_boolean(name: str, default: str) -> bool:
    """Lit une variable d'environnement booléenne."""

    value = os.getenv(name, default).strip().lower()

    if value not in {"true", "false"}:
        raise ValueError(f"{name} doit valoir true ou false")

    return value == "true"


def load_settings() -> Settings:
    """Charge la configuration depuis l'environnement."""

    return Settings(
        model_name=MODEL_NAME,
        model_alias=os.getenv("MODEL_ALIAS", "production"),
        tracking_uri=os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000",
        ),
        log_predictions=read_boolean(
            "LOG_PREDICTIONS",
            "true",
        ),
        admin_token=os.getenv("ADMIN_TOKEN", ""),
        thresholds_path=Path(
            os.getenv(
                "THRESHOLDS_PATH",
                str(DEFAULT_THRESHOLDS_PATH),
            )
        ),
        database_path=Path(
            os.getenv(
                "DATABASE_PATH",
                str(DEFAULT_DATABASE_PATH),
            )
        ),
    )


def load_thresholds(
    path: Path = DEFAULT_THRESHOLDS_PATH,
) -> DecisionThresholds:
    """Charge et valide les seuils métier depuis YAML."""

    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise TypeError("Configuration des seuils invalide")

    return DecisionThresholds(
        accept_below=data["accept_below"],
        reject_from=data["reject_from"],
    )
