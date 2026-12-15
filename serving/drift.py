"""Détection de dérive des données par Population Stability Index."""

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow.artifacts
import numpy as np

from serving.schemas import PredictionRequest

LOGGER = logging.getLogger(__name__)

FEATURES = tuple(PredictionRequest.model_fields)

CATEGORICAL_FEATURES = {
    "EDUCATION": tuple(range(7)),
    **{f"PAY_{index}": tuple(range(-2, 9)) for index in range(1, 7)},
}

EPSILON = 1e-6
WINDOW_SIZE = 500
MIN_SAMPLES = 100


def population_stability_index(
    reference,
    observed,
    epsilon: float = EPSILON,
) -> float:
    """Calcule le PSI entre deux distributions normalisées."""
    reference = np.asarray(reference, dtype=float)
    observed = np.asarray(observed, dtype=float)

    if (
        reference.ndim != 1
        or observed.ndim != 1
        or reference.shape != observed.shape
        or reference.size == 0
    ):
        raise ValueError("Distributions incompatibles")

    if (
        not np.all(np.isfinite(reference))
        or not np.all(np.isfinite(observed))
        or np.any(reference < 0)
        or np.any(observed < 0)
    ):
        raise ValueError("Distributions invalides")

    if not np.isclose(reference.sum(), 1.0) or not np.isclose(observed.sum(), 1.0):
        raise ValueError("La somme des proportions doit être égale à 1")

    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("Epsilon invalide")

    # Lissage local, sans modification du fichier de référence.
    reference = np.maximum(reference, epsilon)
    observed = np.maximum(observed, epsilon)

    reference = reference / reference.sum()
    observed = observed / observed.sum()

    return float(np.sum((observed - reference) * np.log(observed / reference)))


def binned_proportions(values, edges) -> np.ndarray:
    """Calcule les proportions selon les bornes du train."""
    values = np.asarray(values, dtype=float)
    edges = np.asarray(edges, dtype=float)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Aucune observation valide")

    if not np.all(np.isfinite(values)):
        raise ValueError("Observations non finies")

    if edges.ndim != 1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError("Bornes invalides")

    # Règle obligatoire du contrat de Brahim :
    # case 0 : x <= edges[0].
    indices = np.searchsorted(
        edges,
        values,
        side="left",
    )

    counts = np.bincount(
        indices,
        minlength=len(edges) + 1,
    )

    return counts / len(values)


def categorical_proportions(
    values,
    categories,
) -> np.ndarray:
    """Calcule les proportions dans l'ordre des catégories."""
    values = np.asarray(values, dtype=float)
    categories = np.asarray(categories, dtype=float)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Aucune observation valide")

    if not np.all(np.isin(values, categories)):
        raise ValueError("Catégorie inconnue")

    counts = np.asarray(
        [np.count_nonzero(values == category) for category in categories],
        dtype=float,
    )

    return counts / len(values)


def load_reference(path: Path) -> dict:
    """Charge et valide la distribution de référence."""
    document = json.loads(path.read_text(encoding="utf-8"))

    entries = document.get("features", document)

    missing = set(FEATURES) - set(entries)

    if missing:
        raise ValueError(f"Features de référence manquantes : {sorted(missing)}")

    reference = {}

    for feature in FEATURES:
        entry = entries[feature]

        proportions = np.asarray(
            entry["proportions"],
            dtype=float,
        )

        if (
            proportions.ndim != 1
            or proportions.size == 0
            or not np.all(np.isfinite(proportions))
            or np.any(proportions < 0)
            or not np.isclose(proportions.sum(), 1.0)
        ):
            raise ValueError(f"Proportions invalides : {feature}")

        if feature in CATEGORICAL_FEATURES:
            categories = entry.get(
                "categories",
                entry.get("values"),
            )

            if categories is None:
                raise ValueError(f"Catégories absentes : {feature}")

            categories = tuple(categories)
            expected = CATEGORICAL_FEATURES[feature]

            if (
                len(categories) != len(expected)
                or set(categories) != set(expected)
                or len(proportions) != len(categories)
            ):
                raise ValueError(f"Catégories incompatibles : {feature}")

            reference[feature] = {
                "kind": "categorical",
                "categories": categories,
                "proportions": proportions,
            }

        else:
            edges = np.asarray(
                entry["edges"],
                dtype=float,
            )

            if (
                edges.ndim != 1
                or not np.all(np.isfinite(edges))
                or np.any(np.diff(edges) <= 0)
                or len(proportions) != len(edges) + 1
            ):
                raise ValueError(f"Bornes incompatibles : {feature}")

            reference[feature] = {
                "kind": "binned",
                "edges": edges,
                "proportions": proportions,
            }

    return reference


def load_model_reference(
    model_name: str,
    version: str,
    fixture_path: Path | None = None,
) -> dict | None:
    """Charge la référence associée à une version précise."""
    try:
        if fixture_path is not None:
            LOGGER.warning(
                "Distribution de référence de test : %s",
                fixture_path,
            )

            return load_reference(fixture_path)

        artifact_uri = f"models:/{model_name}/{version}/reference_distribution.json"

        with TemporaryDirectory() as directory:
            artifact_path = mlflow.artifacts.download_artifacts(
                artifact_uri=artifact_uri,
                dst_path=directory,
            )

            return load_reference(Path(artifact_path))

    except Exception:
        LOGGER.exception(
            "Référence PSI indisponible pour %s v%s",
            model_name,
            version,
        )

        return None


def read_recent_predictions(
    database_path: Path,
    model_version: str,
    window_size: int = WINDOW_SIZE,
) -> dict[str, list]:
    """Lit les dernières prédictions de la version surveillée."""
    if window_size <= 0:
        raise ValueError("Taille de fenêtre invalide")

    uri = f"{database_path.resolve().as_uri()}?mode=ro"

    columns = ", ".join(f'"{feature}"' for feature in FEATURES)

    query = f"""
        SELECT {columns}
        FROM predictions
        WHERE model_version = ?
        ORDER BY timestamp DESC, rowid DESC
        LIMIT ?
    """

    with closing(
        sqlite3.connect(
            uri,
            uri=True,
            timeout=5,
        )
    ) as connection:
        connection.execute("PRAGMA query_only = ON")

        rows = connection.execute(
            query,
            (model_version, window_size),
        ).fetchall()

    return {feature: [row[index] for row in rows] for index, feature in enumerate(FEATURES)}


def calculate_feature_drift(
    observations: dict,
    reference: dict,
) -> dict[str, float]:
    """Calcule un PSI pour chacune des features."""
    result = {}

    for feature in FEATURES:
        entry = reference[feature]

        values = observations[feature]

        if entry["kind"] == "categorical":
            actual = categorical_proportions(
                values,
                entry["categories"],
            )

        else:
            actual = binned_proportions(
                values,
                entry["edges"],
            )

        result[feature] = population_stability_index(
            entry["proportions"],
            actual,
        )

    return result


def refresh_drift_metrics(
    metrics,
    database_path: Path,
    model_version: str | None,
    reference: dict | None,
    min_samples: int = MIN_SAMPLES,
    window_size: int = WINDOW_SIZE,
    enabled: bool = True,
) -> None:
    """Actualise les métriques de dérive."""
    metrics.feature_drift.clear()

    metrics.drift_sample_count.set(0)
    metrics.drift_metrics_available.set(0)

    metrics.drift_reference_available.set(int(reference is not None))

    if not enabled or model_version is None:
        return

    try:
        observations = read_recent_predictions(
            database_path,
            model_version,
            window_size,
        )

        count = len(observations[FEATURES[0]])

        metrics.drift_sample_count.set(count)

        if reference is None or count < min_samples:
            return

        drift = calculate_feature_drift(
            observations,
            reference,
        )

    except (sqlite3.Error, OSError, ValueError, KeyError):
        LOGGER.exception("Impossible de calculer les métriques PSI")

        return

    for feature, score in drift.items():
        metrics.feature_drift.labels(feature=feature).set(score)

    metrics.drift_metrics_available.set(1)
