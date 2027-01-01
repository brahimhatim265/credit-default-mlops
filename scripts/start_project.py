"""Démarrage reproductible et contrôlé du projet MLOps."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import requests
from dotenv import dotenv_values
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "credit_default_model"
TRACKING_URI = "http://localhost:5000"

PRODUCTION_URL = "http://localhost:8000"
STAGING_URL = "http://localhost:8001"

COMPOSE = [
    "docker",
    "compose",
    "-f",
    "docker/docker-compose.yml",
]

SERVICES = {
    "MLflow": "http://localhost:5000/health",
    "API": "http://localhost:8000/health",
    "Prometheus": "http://localhost:9090/-/ready",
    "Grafana": "http://localhost:3000/api/health",
    "Alertmanager": "http://localhost:9093/-/ready",
    "Decision Webhook": "http://localhost:8003/health",
}


def run_command(
    command: list[str],
    cwd: Path = ROOT,
) -> None:
    """Exécute une commande et interrompt le démarrage en cas d'erreur."""

    print(
        f"[COMMAND] {' '.join(command)}",
        flush=True,
    )

    environment = os.environ.copy()

    python_directory = str(
        Path(sys.executable).parent
    )

    environment["PATH"] = (
        python_directory
        + os.pathsep
        + environment.get("PATH", "")
    )

    environment["MLFLOW_TRACKING_URI"] = TRACKING_URI

    subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        check=True,
    )


def run_make(
    target: str,
    *variables: str,
) -> None:
    """Réutilise les commandes existantes du Makefile."""

    run_command(
        [
            "make",
            target,
            f"PYTHON={sys.executable}",
            f"MLFLOW_TRACKING_URI={TRACKING_URI}",
            *variables,
        ]
    )


def verify_dataset() -> None:
    """Vérifie l'intégrité du jeu de données brut."""

    run_command(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=ROOT / "data" / "raw",
    )


def wait_for_http(
    name: str,
    url: str,
    timeout: int = 180,
) -> requests.Response:
    """Attend la disponibilité HTTP avec une durée limitée."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        try:
            response = requests.get(
                url,
                timeout=5,
            )

            if response.status_code == 200:
                print(f"[OK] {name} disponible")
                return response

        except requests.RequestException:
            pass

        time.sleep(2)

    raise RuntimeError(
        f"{name} indisponible après {timeout} secondes"
    )


def get_registry(client: MlflowClient):
    """Retourne le modèle enregistré ou l'absence du registre."""

    try:
        return client.get_registered_model(MODEL_NAME)

    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None

        raise


def get_alias(
    client: MlflowClient,
    alias: str,
):
    """Retourne une version par alias sans confondre absence et panne."""

    registered = get_registry(client)

    if registered is None:
        return None

    aliases = registered.aliases or {}

    if alias not in aliases:
        return None

    return client.get_model_version(
        MODEL_NAME,
        str(aliases[alias]),
    )


def is_dummy(version) -> bool:
    """Identifie un modèle factice."""

    return version.tags.get(
        "dummy",
        "",
    ).lower() == "true"


def is_validated_model(version) -> bool:
    """Vérifie les conditions minimales de déploiement."""

    if version is None:
        return False

    tags = version.tags or {}

    return (
        version.status == "READY"
        and tags.get("gate_status") == "passed"
        and tags.get("dummy", "").lower() != "true"
        and tags.get("rolled_back", "").lower() != "true"
    )


def startup_action(
    production,
    has_versions: bool,
) -> str:
    """Détermine l'action sans modifier le registre."""

    if production is None:
        if has_versions:
            raise RuntimeError(
                "Registre existant sans alias production : "
                "intervention manuelle nécessaire"
            )

        return "INITIALIZE"

    if is_validated_model(production):
        return "REUSE"

    if (
        is_dummy(production)
        and production.status == "READY"
        and production.tags.get(
            "rolled_back", ""
        ).lower() != "true"
    ):
        return "TRAIN"

    raise RuntimeError(
        "La production existante n'est pas validée : "
        "intervention manuelle nécessaire"
    )


def verify_api(
    url: str,
    expected_alias: str,
    expected_version: str,
) -> None:
    """Vérifie que la version attendue est réellement servie."""

    response = wait_for_http(
        f"API {expected_alias}",
        f"{url}/health",
    )

    health = response.json()

    if (
        health.get("status") != "ok"
        or health.get("model_loaded") is not True
        or health.get("model_name") != MODEL_NAME
        or health.get("model_alias") != expected_alias
        or str(health.get("model_version"))
        != str(expected_version)
    ):
        raise RuntimeError(
            "L'état de l'API ne correspond pas "
            "au registre MLflow"
        )

    print(
        f"[OK] Alias {expected_alias}, "
        f"version {expected_version}"
    )


def prepare_candidate(client: MlflowClient):
    """Entraîne et enregistre un candidat validé."""

    staging = get_alias(client, "staging")

    if staging is not None:
        # Permet de reprendre une initialisation interrompue
        # uniquement si le candidat correspond au run local.
        run_info = ROOT / "reports" / "last_train_run.json"

        if run_info.is_file():
            run_id = json.loads(
                run_info.read_text(encoding="utf-8")
            ).get("run_id")

            if (
                run_id
                and is_validated_model(staging)
                and (
                    staging.run_id == run_id
                    or staging.tags.get("run_id") == run_id
                )
            ):
                print(
                    "[OK] Candidat staging valide "
                    "déjà enregistré"
                )
                return staging

        raise RuntimeError(
            "Un candidat staging existe déjà. "
            "Aucune version ne sera remplacée automatiquement."
        )

    # Force une nouvelle exécution pour éviter de réutiliser
    # un ancien run appartenant à un autre registre MLflow.
    run_make("pipeline-force")

    # Ces arguments sélectionnent le pipeline initial,
    # pas un scénario de réentraînement précédent.
    run_make(
        "promote",
        "SCENARIO=",
        "RUN_ID=",
    )

    candidate = get_alias(client, "staging")

    if not is_validated_model(candidate):
        raise RuntimeError(
            "Aucun candidat staging validé après promotion"
        )

    return candidate


def release_candidate(
    client: MlflowClient,
    candidate,
    admin_token: str,
) -> None:
    """Déploie le candidat via le mécanisme de release existant."""

    from scripts.release import release_model

    production = get_alias(client, "production")

    if production is None or not is_dummy(production):
        raise RuntimeError(
            "La production a changé pendant l'initialisation"
        )

    # Démarre l'API sur le modèle factice uniquement après
    # le passage réussi de la quality gate du vrai candidat.
    run_make("up")

    verify_api(
        PRODUCTION_URL,
        "production",
        str(production.version),
    )

    name = f"api-bootstrap-staging-{uuid4().hex[:8]}"

    try:
        run_command(
            [
                *COMPOSE,
                "run",
                "-d",
                "--rm",
                "--no-deps",
                "--name",
                name,
                "-p",
                "127.0.0.1:8001:8000",
                "-e",
                "MODEL_ALIAS=staging",
                "-e",
                "LOG_PREDICTIONS=false",
                "-e",
                "MONITORING_FEEDBACK_ENABLED=false",
                "-e",
                "DATABASE_PATH=/tmp/bootstrap-staging.db",
                "api",
            ]
        )

        verify_api(
            STAGING_URL,
            "staging",
            str(candidate.version),
        )

        if not release_model(
            client=client,
            staging_url=STAGING_URL,
            production_url=PRODUCTION_URL,
            admin_token=admin_token,
        ):
            raise RuntimeError(
                "La release a échoué"
            )

        verify_api(
            PRODUCTION_URL,
            "production",
            str(candidate.version),
        )

    finally:
        # Ne supprime que le conteneur temporaire créé
        # spécifiquement par cette exécution.
        subprocess.run(
            ["docker", "rm", "-f", name],
            check=False,
            capture_output=True,
        )


def start_project() -> None:
    """Orchestre le démarrage complet du projet."""

    config = dotenv_values(ROOT / ".env")

    admin_token = config.get("ADMIN_TOKEN")

    if not admin_token:
        raise RuntimeError("ADMIN_TOKEN absent ou vide")

    if config.get("MODEL_ALIAS") != "production":
        raise RuntimeError(
            "MODEL_ALIAS doit valoir production "
            "pour le démarrage complet"
        )

    if config.get("LOG_PREDICTIONS") != "true":
        raise RuntimeError(
            "LOG_PREDICTIONS doit valoir true en production"
        )

    verify_dataset()

    run_command(["docker", "info", "--format", "{{.ServerVersion}}"])

    run_make("mlflow-up")

    client = MlflowClient(
        tracking_uri=TRACKING_URI,
    )

    registered = get_registry(client)

    production = get_alias(
        client,
        "production",
    )

    has_versions = False

    if production is None and registered is not None:
        has_versions = bool(
            client.search_model_versions(
                f"name='{MODEL_NAME}'",
                max_results=1,
            )
        )

    action = startup_action(
        production,
        has_versions,
    )

    print(f"[INFO] Action de démarrage : {action}")

    if action == "INITIALIZE":
        run_make("dummy-model")

        production = get_alias(
            client,
            "production",
        )

        if production is None or not is_dummy(production):
            raise RuntimeError(
                "Initialisation du modèle factice échouée"
            )

        action = "TRAIN"

    if action == "TRAIN":
        candidate = prepare_candidate(client)

        release_candidate(
            client,
            candidate,
            admin_token,
        )

    else:
        print(
            "[OK] Production validée conservée : "
            f"version {production.version}"
        )

    production = get_alias(
        client,
        "production",
    )

    if not is_validated_model(production):
        raise RuntimeError(
            "Aucun modèle réel validé en production"
        )

    run_make("monitoring-up")

    for name, url in SERVICES.items():
        wait_for_http(name, url)

    verify_api(
        PRODUCTION_URL,
        "production",
        str(production.version),
    )

    print("\n=== RÉSUMÉ DU DÉMARRAGE ===")
    print(f"Modèle : {MODEL_NAME}")
    print(f"Version : {production.version}")
    print("Alias : production")

    for name, url in SERVICES.items():
        print(f"{name} : {url}")

    print("STARTUP: PASSED")


def main() -> int:
    """Point d'entrée de la commande de démarrage."""

    try:
        start_project()

    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
        MlflowException,
        requests.RequestException,
    ) as exc:
        print(
            f"STARTUP: FAILED — {exc}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())