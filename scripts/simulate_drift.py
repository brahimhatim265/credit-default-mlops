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

def has_high_payment_delay(payload: dict) -> bool:
    """Identifie un client présentant un retard important."""

    return any(
        payload[f"PAY_{index}"] >= 2
        for index in range(1, 7)
    )


def select_population(
    records: list[tuple[int, dict, int]],
    size: int,
    high_delay_share: float,
    seed: int,
) -> list[tuple[int, dict, int]]:
    """Construit une population décalée sans modifier les données."""

    if size <= 0 or size > len(records):
        raise ValueError(
            "Taille de population invalide"
        )

    if (
        not math.isfinite(high_delay_share)
        or not 0 <= high_delay_share <= 1
    ):
        raise ValueError(
            "La proportion doit être comprise entre 0 et 1"
        )

    high_delay = [
        record
        for record in records
        if has_high_payment_delay(record[1])
    ]

    other = [
        record
        for record in records
        if not has_high_payment_delay(record[1])
    ]

    high_count = round(size * high_delay_share)
    other_count = size - high_count

    if high_count > len(high_delay):
        raise ValueError(
            "Nombre insuffisant de clients avec retard important"
        )

    if other_count > len(other):
        raise ValueError(
            "Nombre insuffisant de clients sans retard important"
        )

    generator = random.Random(seed)

    selected = (
        generator.sample(high_delay, high_count)
        + generator.sample(other, other_count)
    )

    generator.shuffle(selected)

    return selected


def print_population_summary(
    records: list[tuple[int, dict, int]],
) -> None:
    """Affiche les caractéristiques du lot rejoué."""

    count = len(records)

    high_delay_count = sum(
        has_high_payment_delay(payload)
        for _, payload, _ in records
    )

    default_count = sum(
        label
        for _, _, label in records
    )

    print(f"Population : {count}")

    print(
        f"Retards importants : "
        f"{high_delay_count}/{count} "
        f"({high_delay_count / count:.2%})"
    )

    print(
        f"Prévalence des défauts : "
        f"{default_count}/{count} "
        f"({default_count / count:.2%})"
    )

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
            "population",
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

    parser.add_argument(
        "--population-share",
        type=float,
        default=0.60,
        help="Proportion de clients avec retard important",
    )

    parser.add_argument(
        "--random-sample",
        action="store_true",
        help="Sélection aléatoire reproductible du lot",
    )

    args = parser.parse_args()

    try:
        records = load_batch(
            args.input,
            args.target_column,
        )

        if args.limit is not None and args.limit <= 0:
            raise ValueError(
                "La limite doit être positive"
            )

        if args.scenario == "population":
            if args.limit is None:
                raise ValueError(
                    "Le scénario population nécessite --limit"
                )

            records = select_population(
                records=records,
                size=args.limit,
                high_delay_share=args.population_share,
                seed=args.seed,
            )

        elif args.random_sample:
            size = (
                args.limit
                if args.limit is not None
                else len(records)
            )

            if size > len(records):
                raise ValueError(
                    "Nombre d'observations insuffisant"
                )

            generator = random.Random(args.seed)

            records = generator.sample(
                records,
                size,
            )

        elif args.limit is not None:
            records = records[: args.limit]

        print_population_summary(records)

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
