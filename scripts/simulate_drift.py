"""Simulation reproductible des scénarios de monitoring."""

import argparse
import math
import random
import sys
from pathlib import Path

import requests

from scripts.replay_feedback import load_batch, replay
from serving.schemas import PredictionRequest


def invert_labels(
    records: list[tuple[int, dict, int]],
    fraction: float,
    seed: int,
) -> tuple[list[tuple[int, dict, int]], int]:
    """Inverse une fraction déterminée des labels."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("La fraction doit être comprise entre 0 et 1")

    count = round(len(records) * fraction)

    generator = random.Random(seed)

    selected = set(
        generator.sample(
            range(len(records)),
            count,
        )
    )

    modified = [
        (
            source_id,
            payload.copy(),
            1 - label if index in selected else label,
        )
        for index, (source_id, payload, label) in enumerate(records)
    ]

    return modified, count


def apply_data_drift(
    records: list[tuple[int, dict, int]],
) -> list[tuple[int, dict, int]]:
    """Simule un changement de distribution des features."""
    modified = []

    for source_id, original_payload, label in records:
        payload = original_payload.copy()

        payload["LIMIT_BAL"] = float(payload["LIMIT_BAL"]) * 10

        payload["AGE"] = 70
        payload["PAY_1"] = 8

        validated = PredictionRequest.model_validate(payload)

        modified.append(
            (
                source_id,
                validated.model_dump(mode="json"),
                label,
            )
        )

    return modified


def replay_predictions(
    records: list[tuple[int, dict, int]],
    base_url: str,
) -> int:
    """Rejoue les features sans soumettre de faux feedback."""
    base_url = base_url.rstrip("/")

    with requests.Session() as session:
        health = session.get(
            f"{base_url}/health",
            timeout=30,
        )

        health.raise_for_status()

        model_version = health.json()["model_version"]

        print(f"Version du modèle : {model_version}")
        print(f"Nombre de prédictions : {len(records)}")

        for index, (_, payload, _) in enumerate(
            records,
            start=1,
        ):
            response = session.post(
                f"{base_url}/predict",
                json=payload,
                timeout=30,
            )

            response.raise_for_status()

            if response.status_code != 200:
                raise RuntimeError("Statut de prédiction inattendu")

            if response.json()["model_version"] != model_version:
                raise RuntimeError("Version modifiée pendant la simulation")

            if index % 50 == 0 or index == len(records):
                print(f"Progression : {index}/{len(records)}")

    print(f"PREDICTION REPLAY: PASSED — {len(records)} lignes")

    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Simulation stable ou concept drift",
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "stable",
            "concept",
            "data-stable",
            "data",
        ],
        required=True,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.40,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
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
        default=Path("data/feedback/scenarios"),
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

        if args.scenario in ("data-stable", "data"):
            print(f"Scénario : {args.scenario}")

            if args.scenario == "data":
                records = apply_data_drift(records)

            replay_predictions(
                records,
                args.url,
            )

            print("SIMULATION: PASSED")

            return 0

        fraction = args.fraction if args.scenario == "concept" else 0.0

        modified, count = invert_labels(
            records,
            fraction,
            args.seed,
        )

        print(f"Scénario : {args.scenario}")
        print(f"Seed : {args.seed}")
        print(f"Fraction inversée : {fraction}")
        print(f"Labels inversés : {count}/{len(records)}")

        replay(
            records=modified,
            batch="feedback_monitor",
            base_url=args.url,
            output_dir=args.output_dir / args.scenario,
        )

        print("SIMULATION: PASSED")

    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        requests.RequestException,
    ) as exc:
        print(
            f"SIMULATION: FAILED — {exc}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
