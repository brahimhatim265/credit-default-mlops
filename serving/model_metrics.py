"""Calcul des performances sur un lot de monitoring isolé."""

import logging
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from serving.metrics import ServiceMetrics

LOGGER = logging.getLogger(__name__)


def calculate_feedback_metrics(
    database_path: Path,
) -> dict[str, dict[str, float]]:
    """Calcule les performances par version du modèle."""
    uri = f"{database_path.resolve().as_uri()}?mode=ro"

    with closing(
        sqlite3.connect(
            uri,
            uri=True,
            timeout=5,
        )
    ) as connection:
        connection.execute("PRAGMA query_only = ON")

        rows = connection.execute("""
            SELECT
                p.model_version,
                COUNT(*) AS feedback_count,
                SUM(
                    CASE WHEN f.true_label = 1
                    THEN 1 ELSE 0 END
                ) AS positives,
                SUM(
                    CASE
                        WHEN f.true_label = 1
                        AND p.decision IN ('review', 'reject')
                        THEN 1 ELSE 0
                    END
                ) AS true_positives,
                AVG(
                    (p.default_probability - f.true_label)
                    * (p.default_probability - f.true_label)
                ) AS brier
            FROM predictions AS p
            INNER JOIN feedback AS f
                ON p.request_id = f.request_id
            GROUP BY p.model_version
        """).fetchall()

    results = {}

    for version, count, positives, tp, brier in rows:
        recall = float(tp) / positives if positives > 0 else math.nan

        results[str(version)] = {
            "count": float(count),
            "positives": float(positives),
            "recall": recall,
            "brier": float(brier),
        }

    return results


def refresh_feedback_metrics(
    metrics: ServiceMetrics,
    database_path: Path,
    enabled: bool,
) -> None:
    """Actualise les gauges sans publier de données obsolètes."""
    metrics.feedback_count.clear()
    metrics.feedback_positive_count.clear()
    metrics.recall.clear()
    metrics.brier.clear()

    metrics.performance_available.set(0)

    if not enabled:
        return

    try:
        results = calculate_feedback_metrics(database_path)

    except (sqlite3.Error, OSError):
        LOGGER.exception("Impossible de calculer les métriques de feedback")
        return

    for version, values in results.items():
        metrics.feedback_count.labels(
            model_version=version,
        ).set(values["count"])

        metrics.feedback_positive_count.labels(
            model_version=version,
        ).set(values["positives"])

        metrics.recall.labels(
            model_version=version,
        ).set(values["recall"])

        metrics.brier.labels(
            model_version=version,
        ).set(values["brier"])

    metrics.performance_available.set(int(bool(results)))
