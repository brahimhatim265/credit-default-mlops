"""Retour arrière contrôlé vers la version précédente du modèle."""

import argparse
import os
import sys
from pathlib import Path

import mlflow
import requests
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from scripts.release import (
    MODEL_NAME,
    reload_model,
    write_release_log,
)

ROOT = Path(__file__).resolve().parents[1]

OPERATIONAL_ERRORS = (
    MlflowException,
    requests.RequestException,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    OSError,
)


def get_rollback_target(
    client: MlflowClient,
    expected_current: str | None = None,
) -> tuple[str, str]:
    """Identifie et valide la version cible du rollback."""
    production = client.get_model_version_by_alias(
        MODEL_NAME,
        "production",
    )

    current_version = str(production.version)

    if expected_current is not None and current_version != expected_current:
        raise RuntimeError(
            f"Version attendue : {expected_current}, version actuelle : {current_version}"
        )

    previous_version = production.tags.get("previous_production_version")

    if not previous_version:
        raise RuntimeError(
            "Aucune version précédente disponible (tag previous_production_version absent)"
        )

    previous_version = str(previous_version)

    if previous_version == current_version:
        raise RuntimeError("La version précédente correspond à la production actuelle")

    if not previous_version.isdigit() or int(previous_version) <= 0:
        raise RuntimeError("Version précédente invalide")

    # Vérifie que la version cible existe dans le registre.
    client.get_model_version(
        MODEL_NAME,
        previous_version,
    )

    return current_version, previous_version


def rollback_model(
    client: MlflowClient,
    production_url: str,
    admin_token: str,
    reason: str,
    expected_current: str | None = None,
    dry_run: bool = False,
    expected_target: str | None = None,
) -> bool:
    """Exécute le rollback et vérifie la version réellement servie."""
    current_version = "-"
    previous_version = "-"

    try:
        if not reason.strip():
            raise RuntimeError("Le motif du rollback est obligatoire")

        if not dry_run and not admin_token:
            raise RuntimeError("ADMIN_TOKEN absent ou vide")

        current_version, previous_version = get_rollback_target(
            client,
            expected_current,
        )

        if (
            expected_target is not None
            and previous_version != expected_target
        ):
            raise RuntimeError(
                "La cible du rollback a changé"
            )

        print(f"Production actuelle : v{current_version}")
        print(f"Version à restaurer : v{previous_version}")
        print(f"Motif : {reason}")

        if dry_run:
            print(f"ROLLBACK: DRY-RUN — v{current_version} -> v{previous_version}")
            return True

        # Vérifie que le service et le registre sont cohérents.
        health = requests.get(
            f"{production_url.rstrip('/')}/health",
            timeout=30,
        )
        health.raise_for_status()

        health_data = health.json()

        if (
            health_data["status"] != "ok"
            or health_data["model_loaded"] is not True
            or health_data["model_name"] != MODEL_NAME
            or health_data["model_alias"] != "production"
            or health_data["model_version"] != current_version
        ):
            raise RuntimeError("Incohérence entre le registre et l'API de production")

        # Dernier contrôle avant la modification de l'alias.
        current, target = get_rollback_target(
            client,
            current_version,
        )

        if current != current_version or target != previous_version:
            raise RuntimeError("Le registre a changé pendant la préparation du rollback")

    except OPERATIONAL_ERRORS as exc:
        print(f"ROLLBACK: REFUSED — {exc}", file=sys.stderr)

        if not dry_run:
            write_release_log(
                "ROLLBACK_REFUSED",
                current_version,
                previous_version,
                f"{reason} : {exc}",
            )

        return False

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

    except OPERATIONAL_ERRORS as exc:
        print(f"Échec du rollback : {exc}", file=sys.stderr)

        # Compensation : rétablit la version qui était en service.
        try:
            client.set_registered_model_alias(
                MODEL_NAME,
                "production",
                current_version,
            )

            reload_model(
                production_url,
                admin_token,
                current_version,
            )

        except OPERATIONAL_ERRORS as recovery_error:
            print(
                f"ROLLBACK RECOVERY: FAILED — {recovery_error}",
                file=sys.stderr,
            )

            write_release_log(
                "ROLLBACK_RECOVERY_FAILED",
                current_version,
                previous_version,
                f"{reason} : intervention manuelle nécessaire",
            )

            return False

        print(f"ROLLBACK RECOVERY: PASSED — v{current_version} restaurée")

        write_release_log(
            "ROLLBACK_RECOVERED",
            current_version,
            previous_version,
            f"{reason} : rollback échoué, production rétablie",
        )

        return False

    print(f"ROLLBACK: SUCCESS — v{current_version} -> v{previous_version}")

    write_release_log(
        "ROLLBACK_SUCCESS",
        current_version,
        previous_version,
        reason,
    )

    return True


def main() -> int:
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(
        description="Retour arrière contrôlé du modèle",
    )

    parser.add_argument(
        "--tracking-uri",
        default=os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://localhost:5000",
        ),
    )

    parser.add_argument(
        "--production-url",
        default="http://localhost:8000",
    )

    parser.add_argument(
        "--reason",
        required=True,
        help="Motif opérationnel du rollback",
    )

    parser.add_argument(
        "--expected-current",
        help="Version de production attendue avant le rollback",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Vérifie la cible sans modifier le registre",
    )

    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    client = MlflowClient()

    success = rollback_model(
        client=client,
        production_url=args.production_url,
        admin_token=os.getenv("ADMIN_TOKEN", ""),
        reason=args.reason,
        expected_current=args.expected_current,
        dry_run=args.dry_run,
    )

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
