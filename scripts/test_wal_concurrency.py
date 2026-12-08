
"""Test concurrent Docker writes and WSL read-only SQLite access."""

import argparse
import sqlite3
import threading
import time
from pathlib import Path

import requests


PAYLOAD = {
    "LIMIT_BAL": 50000,
    "AGE": 35,
    "EDUCATION": 0,
    "PAY_1": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": -1200,
    "BILL_AMT2": 11500,
    "BILL_AMT3": 11000,
    "BILL_AMT4": 10500,
    "BILL_AMT5": 10000,
    "BILL_AMT6": 9500,
    "PAY_AMT1": 1500,
    "PAY_AMT2": 1500,
    "PAY_AMT3": 1400,
    "PAY_AMT4": 1400,
    "PAY_AMT5": 1300,
    "PAY_AMT6": 1200,
}


def reader(
    database_path: Path,
    stop: threading.Event,
    errors: list[str],
    snapshots: list[tuple[int, int, int]],
) -> None:
    """Continuously reads SQLite from WSL in read-only mode."""

    uri = f"{database_path.resolve().as_uri()}?mode=ro"

    try:
        connection = sqlite3.connect(
            uri,
            uri=True,
            timeout=5.0,
        )

        connection.execute("PRAGMA query_only = ON")
        connection.execute("PRAGMA busy_timeout = 5000")

        while not stop.is_set():
            counts = connection.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM predictions),
                    (SELECT COUNT(*) FROM feedback),
                    (
                        SELECT COUNT(*)
                        FROM predictions p
                        INNER JOIN feedback f
                            ON p.request_id = f.request_id
                    )
                """
            ).fetchone()

            predictions, feedbacks, joined = counts

            if feedbacks > predictions or joined > feedbacks:
                errors.append(
                    f"Inconsistent counts: {counts}"
                )
                break

            snapshots.append(counts)

            time.sleep(0.02)

        connection.close()

    except sqlite3.Error as exc:
        errors.append(
            f"{type(exc).__name__}: {exc}"
        )


def run_test(
    base_url: str,
    database_path: Path,
    count: int,
) -> None:
    """Runs the API writer while WSL reads the SQLite database."""

    stop = threading.Event()
    errors: list[str] = []
    snapshots: list[tuple[int, int, int]] = []

    reader_thread = threading.Thread(
        target=reader,
        args=(
            database_path,
            stop,
            errors,
            snapshots,
        ),
        daemon=True,
    )

    reader_thread.start()

    try:
        with requests.Session() as session:

            for index in range(count):

                prediction = session.post(
                    f"{base_url}/predict",
                    json=PAYLOAD,
                    timeout=15,
                )

                if prediction.status_code != 200:
                    raise RuntimeError(
                        f"Prediction {index}: "
                        f"HTTP {prediction.status_code} "
                        f"{prediction.text}"
                    )

                request_id = prediction.json()["request_id"]

                feedback = session.post(
                    f"{base_url}/feedback",
                    json={
                        "request_id": request_id,
                        "true_label": index % 2,
                    },
                    timeout=15,
                )

                if feedback.status_code != 201:
                    raise RuntimeError(
                        f"Feedback {index}: "
                        f"HTTP {feedback.status_code} "
                        f"{feedback.text}"
                    )

    finally:
        stop.set()
        reader_thread.join(timeout=10)

    if errors:
        raise RuntimeError(
            "WAL read errors: " + "; ".join(errors)
        )

    uri = f"{database_path.resolve().as_uri()}?mode=ro"

    with sqlite3.connect(
        uri,
        uri=True,
        timeout=5,
    ) as connection:

        final_counts = connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM predictions),
                (SELECT COUNT(*) FROM feedback),
                (
                    SELECT COUNT(*)
                    FROM predictions p
                    INNER JOIN feedback f
                        ON p.request_id = f.request_id
                )
            """
        ).fetchone()

    expected = (count, count, count)

    if final_counts != expected:
        raise RuntimeError(
            f"Expected {expected}, got {final_counts}"
        )

    print("WAL TEST: PASSED")
    print("Predictions:", final_counts[0])
    print("Feedback:", final_counts[1])
    print("Joined records:", final_counts[2])
    print("Concurrent read snapshots:", len(snapshots))


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://localhost:8001",
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=Path(
            "data/serving/serving-wal-test.db"
        ),
    )

    parser.add_argument(
        "--count",
        type=int,
        default=200,
    )

    args = parser.parse_args()

    run_test(
        args.url,
        args.database,
        args.count,
    )


if __name__ == "__main__":
    main()
