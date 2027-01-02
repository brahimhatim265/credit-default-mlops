"""Rejeu d'un lot de feedback historique via l'API."""

import argparse
import csv
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
import requests

from serving.schemas import PredictionRequest

FEATURES = tuple(PredictionRequest.model_fields)

INTEGER_FEATURES = {
    "AGE",
    "EDUCATION",
    "PAY_1",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
}

BATCHES = (
    "feedback_retrain",
    "feedback_monitor",
    "feedback_train",
)

TIMEOUT = 30

def normalize_batch(batch: str) -> str:
    """Normalise les anciens noms de lots."""

    if batch not in BATCHES:
        raise ValueError(f"Lot inconnu : {batch}")

    if batch == "feedback_train":
        return "feedback_retrain"

    return batch

def load_batch(
    input_path: Path,
    target_column: str = "default",
) -> list[tuple[int, dict, int]]:
    """Charge et valide toutes les lignes avant le rejeu."""
    dataframe = pd.read_csv(input_path)

    required = {"ID", target_column, *FEATURES}
    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    if dataframe.empty:
        raise ValueError("Le lot est vide")

    if dataframe[list(required)].isna().any().any():
        raise ValueError("Le lot contient des valeurs manquantes")

    if dataframe["ID"].duplicated().any():
        raise ValueError("Le lot contient des ID dupliqués")

    records = []

    for row in dataframe.to_dict(orient="records"):
        payload = {}

        for feature in FEATURES:
            value = float(row[feature])

            if feature in INTEGER_FEATURES:
                if not value.is_integer():
                    raise ValueError(f"Valeur non entière : {feature}")

                payload[feature] = int(value)
            else:
                payload[feature] = value

        validated = PredictionRequest.model_validate(payload)

        label = float(row[target_column])

        if label not in (0, 1):
            raise ValueError("Label invalide : attendu 0 ou 1")

        source_id = float(row["ID"])

        if not source_id.is_integer():
            raise ValueError("ID source non entier")

        records.append(
            (
                int(source_id),
                validated.model_dump(mode="json"),
                int(label),
            )
        )

    return records


def replay(
    records: list[tuple[int, dict, int]],
    batch: str,
    base_url: str,
    output_dir: Path,
) -> Path:
    """Envoie les prédictions et les feedbacks à l'API."""

    batch = normalize_batch(batch)

    if not records:
        raise ValueError("Aucun enregistrement à rejouer")

    ids = [record[0] for record in records]

    if len(ids) != len(set(ids)):
        raise ValueError("ID dupliqués dans le rejeu")

    base_url = base_url.rstrip("/")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]

    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    journal_path = run_dir / f"replay_log_{batch}.csv"

    health = requests.get(
        f"{base_url}/health",
        timeout=TIMEOUT,
    )
    health.raise_for_status()

    model_version = health.json()["model_version"]

    print(f"Lot : {batch}")
    print(f"Version du modèle : {model_version}")
    print(f"Nombre de lignes : {len(records)}")
    print(f"Journal : {journal_path}")

    with (
        requests.Session() as session,
        journal_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as journal,
    ):
        writer = csv.DictWriter(
            journal,
            fieldnames=[
                "batch",
                "ID",
                "request_id",
                "timestamp",
            ],
        )

        writer.writeheader()
        journal.flush()

        for index, (source_id, payload, label) in enumerate(
            records,
            start=1,
        ):
            prediction = session.post(
                f"{base_url}/predict",
                json=payload,
                timeout=TIMEOUT,
            )

            prediction.raise_for_status()

            result = prediction.json()

            if result["model_version"] != model_version:
                raise RuntimeError("Version du modèle modifiée pendant le rejeu")

            request_id = result["request_id"]
            timestamp = datetime.now(UTC).isoformat()

            feedback = session.post(
                f"{base_url}/feedback",
                json={
                    "request_id": request_id,
                    "true_label": label,
                    "timestamp": timestamp,
                },
                timeout=TIMEOUT,
            )

            feedback.raise_for_status()

            if feedback.status_code != 201:
                raise RuntimeError("Le feedback doit retourner HTTP 201")

            writer.writerow(
                {
                    "batch": batch,
                    "ID": source_id,
                    "request_id": request_id,
                    "timestamp": timestamp,
                }
            )

            journal.flush()

            if index % 50 == 0 or index == len(records):
                print(f"Progression : {index}/{len(records)}")

    print(f"REPLAY: PASSED — {len(records)} lignes")
    return journal_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rejeu d'un lot de feedback",
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--batch",
        choices=BATCHES,
        required=True,
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8002",
    )
    parser.add_argument(
        "--target-column",
        default="default",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/feedback"),
    )
    parser.add_argument(
        "--limit",
        type=int,
    )

    args = parser.parse_args()

    try:
        records = load_batch(
            args.input,
            args.target_column,
        )

        if args.limit is not None:
            if args.limit <= 0:
                raise ValueError("La limite doit être positive")

            records = records[: args.limit]

        replay(
            records,
            args.batch,
            args.url,
            args.output_dir,
        )

    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        requests.RequestException,
    ) as exc:
        print(f"REPLAY: FAILED — {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
