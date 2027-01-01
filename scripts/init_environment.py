"""Initialisation reproductible de l'environnement local."""

import os
import secrets
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNTIME_DIRECTORIES = (
    "data/serving",
    "data/feedback",
    "monitoring/data",
    "monitoring/data/webhook",
)


def validate_file_path(path: Path) -> None:
    """Refuse les chemins incompatibles avec un fichier local."""

    if path.is_symlink():
        raise RuntimeError(
            f"Lien symbolique non autorisé : {path}"
        )

    if path.exists() and not path.is_file():
        raise RuntimeError(
            f"Le chemin doit être un fichier : {path}"
        )


def is_empty_value(value: str) -> bool:
    """Détecte les valeurs non renseignées."""

    value = value.strip()

    return (
        value in {"", '""', "''"}
        or value.startswith("#")
    )


def set_default(
    lines: list[str],
    key: str,
    default: str,
) -> None:
    """Ajoute une variable sans écraser une valeur existante."""

    matches = []

    for index, line in enumerate(lines):
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        name, separator, value = stripped.partition("=")

        if not separator:
            continue

        name = name.strip().removeprefix("export ").strip()

        if name == key:
            matches.append((index, value))

    if len(matches) > 1:
        raise RuntimeError(
            f"Variable déclarée plusieurs fois : {key}"
        )

    if not matches:
        lines.append(f"{key}={default}")
        return

    index, value = matches[0]

    if is_empty_value(value):
        lines[index] = f"{key}={default}"


def write_private_file(
    path: Path,
    content: str,
) -> None:
    """Écrit atomiquement un fichier de configuration privé."""

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
        ) as file:
            file.write(content)

        temporary_path.chmod(0o600)

        os.replace(temporary_path, path)

    finally:
        temporary_path.unlink(missing_ok=True)


def initialize_env(root: Path) -> None:
    """Crée ou complète le fichier .env."""

    env_path = root / ".env"
    example_path = root / ".env.example"

    validate_file_path(env_path)

    if env_path.exists():
        original = env_path.read_text(
            encoding="utf-8"
        )
        content = original
    else:
        original = None
        content = example_path.read_text(
            encoding="utf-8"
        )

    lines = content.splitlines()

    defaults = {
        "ADMIN_TOKEN": secrets.token_hex(32),
        "MODEL_ALIAS": "production",
        "LOG_PREDICTIONS": "true",
        "MLFLOW_TRACKING_URI": "http://localhost:5000",
        "HOST_UID": str(os.getuid()),
        "HOST_GID": str(os.getgid()),
        "MONITORING_FEEDBACK_ENABLED": "false",
        "AUTO_ROLLBACK_ENABLED": "false",
        "TRUSTED_PRODUCTION_FEEDBACK": "false",
    }

    for key, value in defaults.items():
        set_default(lines, key, value)

    updated = "\n".join(lines) + "\n"

    if original != updated:
        write_private_file(env_path, updated)

    env_path.chmod(0o600)

    print("[OK] Configuration locale initialisée")


def initialize_webhook_token(root: Path) -> None:
    """Crée le jeton du webhook sans remplacer un jeton existant."""

    path = (
        root
        / "monitoring"
        / "data"
        / "webhook-token.txt"
    )

    validate_file_path(path)

    if path.exists():
        if not path.read_text(encoding="utf-8").strip():
            raise RuntimeError(
                "Le fichier du jeton webhook est vide"
            )

        print("[OK] Jeton webhook existant conservé")

    else:
        with path.open(
            "x",
            encoding="utf-8",
        ) as file:
            file.write(
                secrets.token_hex(32) + "\n"
            )

        print("[OK] Jeton webhook généré")

    # Alertmanager et le webhook utilisent des UID différents.
    # Le fichier est monté en lecture seule dans les conteneurs.
    path.chmod(0o644)


def initialize_environment(root: Path) -> None:
    """Prépare les fichiers et répertoires nécessaires au projet."""

    root = root.resolve()

    validate_file_path(root / ".env")

    validate_file_path(
        root
        / "monitoring"
        / "data"
        / "webhook-token.txt"
    )

    for relative_path in RUNTIME_DIRECTORIES:
        directory = root / relative_path

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not os.access(
            directory,
            os.W_OK | os.X_OK,
        ):
            raise RuntimeError(
                f"Répertoire inaccessible : {directory}"
            )

        print(f"[OK] Répertoire : {relative_path}")

    # Limite l'accès local au dossier contenant les secrets.
    (root / "monitoring" / "data").chmod(0o700)

    initialize_env(root)
    initialize_webhook_token(root)

    print("INITIALIZATION: PASSED")


def main() -> int:
    """Point d'entrée de la commande."""

    try:
        initialize_environment(PROJECT_ROOT)

    except (OSError, RuntimeError, UnicodeError) as exc:
        print(
            f"INITIALIZATION: FAILED — {exc}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())