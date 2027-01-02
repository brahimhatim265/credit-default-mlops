"""Mise en production contrôlée d'un modèle validé dans MLflow."""

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import requests
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from scripts.smoke_test import run_smoke_test

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "credit_default_model"
RELEASE_LOG = ROOT / "reports" / "release_log.md"

TIMEOUT = 120


def write_release_log(
    action: str,
    previous: str,
    candidate: str,
    details: str,
) -> None:
    """Journalise les opérations de mise en production."""
    RELEASE_LOG.parent.mkdir(parents=True, exist_ok=True)

    if not RELEASE_LOG.exists():
        RELEASE_LOG.write_text(
            "# Journal des mises en production\n\n"
            "| Date UTC | Action | Ancienne version | "
            "Version candidate | Détails |\n"
            "|---|---|---|---|---|\n",
            encoding="utf-8",
        )

    timestamp = datetime.now(UTC).isoformat()
    details = details.replace("|", "/").replace("\n", " ")

    with RELEASE_LOG.open("a", encoding="utf-8") as file:
        file.write(f"| {timestamp} | {action} | {previous} | {candidate} | {details} |\n")


def reload_model(
    api_url: str,
    admin_token: str,
    expected_version: str,
) -> None:
    """Recharge le modèle et vérifie la version réellement servie."""
    api_url = api_url.rstrip("/")

    response = requests.post(
        f"{api_url}/admin/reload",
        headers={"X-Admin-Token": admin_token},
        timeout=TIMEOUT,
    )

    if response.status_code != 200:
        raise RuntimeError(f"Échec du rechargement : HTTP {response.status_code}")

    result = response.json()

    if result["status"] != "reloaded" or result["model_version"] != expected_version:
        raise RuntimeError("Réponse de rechargement incohérente")

    health = requests.get(
        f"{api_url}/health",
        timeout=30,
    )
    health.raise_for_status()

    result = health.json()

    if (
        result["status"] != "ok"
        or result["model_loaded"] is not True
        or result["model_alias"] != "production"
        or result["model_name"] != MODEL_NAME
        or result["model_version"] != expected_version
    ):
        raise RuntimeError("Version servie après rechargement incorrecte")


def release_model(
    client: MlflowClient,
    staging_url: str,
    production_url: str,
    admin_token: str,
) -> bool:
    """Déploie un candidat validé après les tests de fumée."""
    candidate_version = "-"
    previous_version = "-"

    try:
        if not admin_token:
            raise RuntimeError("ADMIN_TOKEN absent ou vide")

        candidate = client.get_model_version_by_alias(
            MODEL_NAME,
            "staging",
        )
        candidate_version = str(candidate.version)

        production = client.get_model_version_by_alias(
            MODEL_NAME,
            "production",
        )
        previous_version = str(production.version)

        if candidate.tags.get("gate_status") != "passed":
            raise RuntimeError("Le candidat n'a pas passé la quality gate")

        if candidate.tags.get("dummy") == "true":
            raise RuntimeError("Le candidat est un modèle factice")

        if candidate.tags.get("rolled_back", "").lower() == "true":
            raise RuntimeError(
                "Le candidat a déjà fait l'objet d'un rollback"
            )

        print(f"Production actuelle : v{previous_version}")
        print(f"Candidat staging : v{candidate_version}")

        if candidate_version == previous_version:
            print("NOOP: candidat déjà en production")

            write_release_log(
                "NOOP",
                previous_version,
                candidate_version,
                "Candidat déjà en production",
            )
            return True

        run_smoke_test(
            staging_url,
            expected_alias="staging",
            expected_version=candidate_version,
        )

        # Vérification après le smoke test : aucun alias ne doit
        # avoir changé pendant la validation du candidat.
        current_staging = client.get_model_version_by_alias(
            MODEL_NAME,
            "staging",
        )

        current_production = client.get_model_version_by_alias(
            MODEL_NAME,
            "production",
        )

        if str(current_staging.version) != candidate_version:
            raise RuntimeError("L'alias staging a changé")

        if current_staging.tags.get("rolled_back", "").lower() == "true":
            raise RuntimeError(
                "Le candidat a fait l'objet d'un rollback"
            )

        if str(current_production.version) != previous_version:
            raise RuntimeError("L'alias production a changé")

        client.set_model_version_tag(
            MODEL_NAME,
            candidate_version,
            "previous_production_version",
            previous_version,
        )

    except (
        MlflowException,
        requests.RequestException,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
    ) as exc:
        print(f"RELEASE: REFUSED — {exc}", file=sys.stderr)

        write_release_log(
            "REFUSED",
            previous_version,
            candidate_version,
            str(exc),
        )
        return False

    try:
        client.set_registered_model_alias(
            MODEL_NAME,
            "production",
            candidate_version,
        )

        reload_model(
            production_url,
            admin_token,
            candidate_version,
        )

    except (
        MlflowException,
        requests.RequestException,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
    ) as exc:
        print(f"Échec du déploiement : {exc}", file=sys.stderr)

        try:
            client.set_registered_model_alias(
                MODEL_NAME,
                "production",
                previous_version,
            )

            reload_model(
                production_url,
                admin_token,
                previous_version,
            )

        except (
            MlflowException,
            requests.RequestException,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
        ) as recovery_error:
            print(
                f"RECOVERY: FAILED — {recovery_error}",
                file=sys.stderr,
            )

            write_release_log(
                "RECOVERY_FAILED",
                previous_version,
                candidate_version,
                "Intervention manuelle nécessaire",
            )
            return False

        print(f"RECOVERY: PASSED — v{previous_version} restaurée")

        write_release_log(
            "RECOVERED",
            previous_version,
            candidate_version,
            "Échec du déploiement, ancienne version restaurée",
        )
        return False

    print(f"RELEASE: SUCCESS — v{previous_version} -> v{candidate_version}")

    write_release_log(
        "SUCCESS",
        previous_version,
        candidate_version,
        "Quality gate et smoke test validés, API rechargée",
    )

    return True


def main() -> int:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Mise en production contrôlée du modèle",
    )

    parser.add_argument(
        "--tracking-uri",
        default="http://localhost:5000",
    )
    parser.add_argument(
        "--staging-url",
        default="http://localhost:8001",
    )
    parser.add_argument(
        "--production-url",
        default="http://localhost:8000",
    )

    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    client = MlflowClient()

    success = release_model(
        client=client,
        staging_url=args.staging_url,
        production_url=args.production_url,
        admin_token=os.getenv("ADMIN_TOKEN", ""),
    )

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
