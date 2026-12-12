"""Export en lecture seule des prédictions avec feedback."""

import csv
import os
import sqlite3
import sys
from pathlib import Path

from serving.schemas import PredictionRequest

FEATURES = tuple(PredictionRequest.model_fields)

EXPORT_COLUMNS = (
    "request_id",
    *FEATURES,
    "default",
    "model_version",
    "timestamp",
)


def export_feedback(
    database_path: Path,
    output,
) -> int:
    """Exporte les prédictions jointes à leurs labels réels."""
    uri = f"{database_path.resolve().as_uri()}?mode=ro"

    connection = sqlite3.connect(
        uri,
        uri=True,
        timeout=10,
    )

    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA query_only = ON")

        feature_sql = ", ".join(f'p."{feature}"' for feature in FEATURES)

        query = f"""
            SELECT
                p.request_id,
                {feature_sql},
                f.true_label AS "default",
                p.model_version,
                f.timestamp
            FROM predictions AS p
            INNER JOIN feedback AS f
                ON p.request_id = f.request_id
            ORDER BY f.timestamp, p.request_id
        """

        writer = csv.DictWriter(
            output,
            fieldnames=EXPORT_COLUMNS,
            lineterminator="\n",
        )

        writer.writeheader()

        count = 0

        for row in connection.execute(query):
            writer.writerow(dict(row))
            count += 1

        return count

    finally:
        connection.close()


def main() -> int:
    database_path = Path(
        os.getenv(
            "DATABASE_PATH",
            "/app/data/serving/serving.db",
        )
    )

    try:
        count = export_feedback(
            database_path,
            sys.stdout,
        )

    except (sqlite3.Error, OSError) as exc:
        print(f"EXPORT: FAILED — {exc}", file=sys.stderr)
        return 1

    print(
        f"EXPORT: PASSED — {count} lignes",
        file=sys.stderr,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
