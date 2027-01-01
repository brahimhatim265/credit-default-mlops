"""Tests de l'initialisation de l'environnement local."""

import pytest

from scripts.init_environment import (
    initialize_environment,
)


@pytest.fixture
def project(tmp_path):
    """Prépare un projet temporaire et isolé."""

    example = tmp_path / ".env.example"

    example.write_text(
        "ADMIN_TOKEN=\n"
        "MODEL_ALIAS=production\n"
        "LOG_PREDICTIONS=true\n"
        "MLFLOW_TRACKING_URI=http://localhost:5000\n",
        encoding="utf-8",
    )

    return tmp_path


def read_env(path):
    """Lit les variables simples d'un fichier .env."""

    return dict(
        line.split("=", 1)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if "=" in line
        and not line.strip().startswith("#")
    )


def test_initialize_fresh_environment(project):
    initialize_environment(project)

    env = project / ".env"

    token = (
        project
        / "monitoring"
        / "data"
        / "webhook-token.txt"
    )

    assert env.is_file()
    assert token.is_file()

    values = read_env(env)

    assert len(values["ADMIN_TOKEN"]) == 64

    assert len(
        token.read_text(
            encoding="utf-8"
        ).strip()
    ) == 64

    assert values["MODEL_ALIAS"] == "production"


@pytest.mark.parametrize(
    "relative_path",
    [
        "data/serving",
        "data/feedback",
        "monitoring/data",
        "monitoring/data/webhook",
    ],
)
def test_runtime_directories(project, relative_path):
    initialize_environment(project)

    assert (
        project / relative_path
    ).is_dir()


def test_preserves_existing_tokens(project):
    initialize_environment(project)

    env = project / ".env"

    token = (
        project
        / "monitoring"
        / "data"
        / "webhook-token.txt"
    )

    env_before = env.read_bytes()
    token_before = token.read_bytes()

    initialize_environment(project)

    assert env.read_bytes() == env_before
    assert token.read_bytes() == token_before


def test_preserves_custom_configuration(project):
    env = project / ".env"

    env.write_text(
        "ADMIN_TOKEN=existing-local-token\n"
        "MODEL_ALIAS=production\n"
        "LOG_PREDICTIONS=true\n"
        "CUSTOM_VARIABLE=custom-value\n",
        encoding="utf-8",
    )

    initialize_environment(project)

    values = read_env(env)

    assert (
        values["ADMIN_TOKEN"]
        == "existing-local-token"
    )

    assert (
        values["CUSTOM_VARIABLE"]
        == "custom-value"
    )


def test_fills_empty_admin_token(project):
    env = project / ".env"

    env.write_text(
        "ADMIN_TOKEN=\n",
        encoding="utf-8",
    )

    initialize_environment(project)

    values = read_env(env)

    assert len(values["ADMIN_TOKEN"]) == 64


def test_security_defaults(project):
    initialize_environment(project)

    values = read_env(project / ".env")

    assert (
        values["AUTO_ROLLBACK_ENABLED"]
        == "false"
    )

    assert (
        values["TRUSTED_PRODUCTION_FEEDBACK"]
        == "false"
    )

    assert (
        values["MONITORING_FEEDBACK_ENABLED"]
        == "false"
    )


def test_refuses_token_directory(project):
    token = (
        project
        / "monitoring"
        / "data"
        / "webhook-token.txt"
    )

    token.mkdir(parents=True)

    with pytest.raises(
        RuntimeError,
        match="doit être un fichier",
    ):
        initialize_environment(project)


def test_refuses_empty_webhook_token(project):
    token = (
        project
        / "monitoring"
        / "data"
        / "webhook-token.txt"
    )

    token.parent.mkdir(parents=True)

    token.touch()

    with pytest.raises(
        RuntimeError,
        match="jeton webhook est vide",
    ):
        initialize_environment(project)


def test_preserves_existing_database(project):
    database = (
        project
        / "data"
        / "serving"
        / "serving.db"
    )

    database.parent.mkdir(parents=True)

    database.write_bytes(
        b"existing-database-content"
    )

    initialize_environment(project)

    assert database.read_bytes() == (
        b"existing-database-content"
    )


def test_duplicate_env_variable_is_refused(project):
    env = project / ".env"

    env.write_text(
        "ADMIN_TOKEN=first\n"
        "ADMIN_TOKEN=second\n",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeError,
        match="déclarée plusieurs fois",
    ):
        initialize_environment(project)