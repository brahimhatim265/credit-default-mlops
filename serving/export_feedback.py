"""Export CSV des prédictions ayant reçu un feedback."""

import argparse
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

from scripts.export_feedback import (
    EXPORT_COLUMNS as STREAM_EXPORT_COLUMNS,
)
from scripts.export_feedback import (
    export_feedback as export_feedback_to_stream,
)
from serving.config import PROJECT_ROOT, load_settings

EXPORT_COLUMNS = list(STREAM_EXPORT_COLUMNS)


def export_feedback(
    database_path: Path,
    output_path: Path,
) -> int:
    """Exporte les feedbacks en utilisant l'exporteur commun."""

    buffer = StringIO()

    count = export_feedback_to_stream(
        database_path,
        buffer,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        buffer.getvalue(),
        encoding="utf-8",
        newline="",
    )

    return count


def main() -> None:
    """Point d'entrée de la commande d'export."""

    settings = load_settings()

    date = datetime.now(UTC).strftime("%Y%m%d")

    default_output = (
        PROJECT_ROOT
        / "data"
        / "feedback"
        / f"feedback_{date}.csv"
    )

    parser = argparse.ArgumentParser(
        description="Export des feedbacks pour réentraînement."
    )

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

    count = export_feedback(
        args.db,
        args.output,
    )

    print(f"Feedbacks exportés : {count}")
    print(f"Fichier : {args.output}")


if __name__ == "__main__":
    main()