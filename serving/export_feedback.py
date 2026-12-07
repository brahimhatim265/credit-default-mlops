"""Export CSV des prédictions ayant reçu un feedback."""

import argparse
import csv
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from serving.config import PROJECT_ROOT, load_settings
from serving.database import FEATURE_COLUMNS

EXPORT_COLUMNS = [
    "request_id",
    *FEATURE_COLUMNS,
    "default",
    "model_version",
    "timestamp",
]


def export_feedback(
    database_path: Path,
    output_path: Path,
) -> int:
    """Exporte la jointure prédictions-feedback en lecture seule."""

    feature_selection = ", ".join(f"p.{column}" for column in FEATURE_COLUMNS)

    query = f"""
        SELECT
            p.request_id,
            {feature_selection},
            f.true_label AS "default",
            p.model_version,
            p.timestamp
        FROM predictions p
        INNER JOIN feedback f
            ON p.request_id = f.request_id
        ORDER BY p.timestamp, p.request_id
    """

    database_uri = f"{database_path.resolve().as_uri()}?mode=ro"

    with closing(
        sqlite3.connect(
            database_uri,
            uri=True,
            timeout=5.0,
        )
    ) as connection:
        connection.execute("PRAGMA busy_timeout = 5000")

        rows = connection.execute(query).fetchall()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(EXPORT_COLUMNS)
        writer.writerows(rows)

    return len(rows)


def main() -> None:
    """Point d'entrée de la commande d'export."""

    settings = load_settings()

    date = datetime.now(UTC).strftime("%Y%m%d")

    default_output = PROJECT_ROOT / "data" / "feedback" / f"feedback_{date}.csv"

    parser = argparse.ArgumentParser(description="Export des feedbacks pour réentraînement.")

    parser.add_argument(
        "--db",
        type=Path,
        default=settings.database_path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
    )

    args = parser.parse_args()

    count = export_feedback(args.db, args.output)

    print(f"Feedbacks exportés : {count}")
    print(f"Fichier : {args.output}")


if __name__ == "__main__":
    main()
