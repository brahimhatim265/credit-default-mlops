"""Tests de fumée du service de prédiction avant mise en production."""

import argparse
import math
import sys
from uuid import UUID

import requests

MODEL_NAME = "credit_default_model"
TIMEOUT = 30

VALID_PAYLOAD = {
    "LIMIT_BAL": 50000.0,
    "AGE": 35,
    "EDUCATION": 2,
    "PAY_1": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 12000.0,
    "BILL_AMT2": 11500.0,
    "BILL_AMT3": 11000.0,
    "BILL_AMT4": 10500.0,
    "BILL_AMT5": 10000.0,
    "BILL_AMT6": 9500.0,
    "PAY_AMT1": 1500.0,
    "PAY_AMT2": 1500.0,
    "PAY_AMT3": 1400.0,
    "PAY_AMT4": 1400.0,
    "PAY_AMT5": 1300.0,
    "PAY_AMT6": 1200.0,
}


def require(condition: bool, message: str) -> None:
    """Interrompt le test si une condition n'est pas respectée."""
    if not condition:
        raise RuntimeError(message)


def run_smoke_test(
    base_url: str,
    expected_alias: str = "staging",
    expected_version: str | None = None,
) -> str:
    """Vérifie le service et retourne la version réellement chargée."""
    base_url = base_url.rstrip("/")

    response = requests.get(
        f"{base_url}/health",
        timeout=TIMEOUT,
    )

    require(response.status_code == 200, "/health indisponible")

    health = response.json()

    require(health["status"] == "ok", "Service indisponible")
    require(health["model_loaded"] is True, "Modèle non chargé")
    require(
        health["model_name"] == MODEL_NAME,
        "Nom du modèle incorrect",
    )
    require(
        health["model_alias"] == expected_alias,
        "Alias du modèle incorrect",
    )

    version = health["model_version"]

    if expected_version is not None:
        require(version == expected_version, "Version incorrecte")

    print(f"[OK] /health : {expected_alias}, version {version}")

    payloads = [
        VALID_PAYLOAD.copy(),
        {
            **VALID_PAYLOAD,
            "LIMIT_BAL": 200000.0,
            "AGE": 42,
        },
        {
            **VALID_PAYLOAD,
            "PAY_1": 2,
            "PAY_2": 2,
            "EDUCATION": 0,
        },
    ]

    request_ids = set()

    for index, payload in enumerate(payloads, start=1):
        response = requests.post(
            f"{base_url}/predict",
            json=payload,
            timeout=TIMEOUT,
        )

        require(
            response.status_code == 200,
            f"Prédiction {index} : HTTP {response.status_code}",
        )

        result = response.json()
        probability = result["default_probability"]

        require(
            math.isfinite(probability) and 0 <= probability <= 1,
            "Probabilité invalide",
        )

        require(
            result["model_name"] == MODEL_NAME,
            "Nom du modèle incorrect",
        )
        require(
            result["model_version"] == version,
            "Version incohérente",
        )

        request_id = UUID(result["request_id"])

        require(request_id.version == 4, "UUID invalide")
        require(request_id not in request_ids, "UUID dupliqué")

        request_ids.add(request_id)

        accept_below = result["thresholds"]["accept_below"]
        reject_from = result["thresholds"]["reject_from"]

        require(
            0 < accept_below < reject_from < 1,
            "Seuils invalides",
        )

        if probability < accept_below:
            expected_decision = "accept"
        elif probability < reject_from:
            expected_decision = "review"
        else:
            expected_decision = "reject"

        require(
            result["decision"] == expected_decision,
            "Décision incohérente avec les seuils",
        )

        print(f"[OK] Prédiction {index} : score={probability:.6f}, decision={result['decision']}")

    invalid_payload = {
        **VALID_PAYLOAD,
        "AGE": 10,
    }

    response = requests.post(
        f"{base_url}/predict",
        json=invalid_payload,
        timeout=TIMEOUT,
    )

    require(
        response.status_code == 422,
        "Une entrée invalide doit retourner HTTP 422",
    )

    require(
        response.json()["error"]["code"] == "validation_error",
        "Format d'erreur non conforme au contrat",
    )

    print("[OK] Entrée invalide rejetée : HTTP 422")
    print(f"SMOKE TEST: PASSED (version {version})")

    return version


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tests de fumée du service de prédiction",
    )

    parser.add_argument(
        "--url",
        default="http://localhost:8001",
    )
    parser.add_argument(
        "--alias",
        default="staging",
        choices=["staging", "production"],
    )
    parser.add_argument("--expected-version")

    args = parser.parse_args()

    try:
        run_smoke_test(
            args.url,
            args.alias,
            args.expected_version,
        )
    except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
        print(f"SMOKE TEST: FAILED — {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
