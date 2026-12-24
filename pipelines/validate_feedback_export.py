"""Validate the feedback CSV exported by person B (`make export-feedback`) against the contract.

Step 9, person A. A does NOT read the serving database: B exports it, read-only, from the container
of the scenario (decision #42, `docs/contract_model.md` section 9). This script only checks the
CSV file that comes out, as plain text, and prints its SHA256 (proof archived in evidence/).

Which `timestamp` is exported (decision of step 9, to be confirmed by B): `make export-feedback`
runs `scripts/export_feedback.py`, whose query selects `f.timestamp` and sorts by `f.timestamp,
p.request_id`: the column is the time of the FEEDBACK (label received), not of the prediction.
(`serving/export_feedback.py` exports the time of the prediction: it is not the one used here.)
Whatever the choice, the file must be sorted by (`timestamp`, `request_id`): that is checked.

Checks (the contract of section 9): exact header `request_id`, the 21 features in canonical
order, `default`, `model_version`, `timestamp`; no other column; no empty value; one row per
`request_id`; integer columns written as integers, float columns as finite numbers; `default` in
{0, 1}; `timestamp` is an ISO 8601 date; rows sorted. With --replay-log it also checks that the
`request_id` set equals the one of the replay journal (the export comes from THE scenario base,
not from another one).

    python -m pipelines.validate_feedback_export data/feedback/promotion/feedback.csv \
        --replay-log data/feedback/promotion/replay_log_feedback_train.csv

Exit code: 0 valid; 1 invalid (the message names the check and the values); 2 file not found.
"""

import argparse
import csv
import hashlib
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pipelines.schemas import FEATURE_COLUMNS, TARGET_COLUMN

INTEGER_COLUMNS = ("AGE", "EDUCATION", *[f"PAY_{i}" for i in range(1, 7)], TARGET_COLUMN)
FLOAT_COLUMNS = tuple(c for c in FEATURE_COLUMNS if c not in INTEGER_COLUMNS)
EXPORT_COLUMNS = ("request_id", *FEATURE_COLUMNS, TARGET_COLUMN, "model_version", "timestamp")
INTEGER_PATTERN = re.compile(r"^-?\d+$")
MAX_PROBLEMS = 10


class ExportError(ValueError):
    """The exported file does not respect the contract (the message says which check)."""


@dataclass
class ExportSummary:
    path: Path
    n_rows: int
    by_model_version: dict
    sha256: str
    request_ids: list


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Header and rows of a CSV file as TEXT (nothing is converted, so formats can be checked)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = []
        for number, cells in enumerate(reader, start=2):
            if len(cells) != len(header):
                raise ExportError(
                    f"line {number}: {len(cells)} cells for {len(header)} columns in the header"
                )
            rows.append(dict(zip(header, cells, strict=True)))
    return header, rows


def _problems_in_row(number: int, row: dict) -> list[str]:
    problems = []
    for column in EXPORT_COLUMNS:
        if row[column].strip() == "":
            problems.append(f"line {number}: empty value in column {column}")
    for column in INTEGER_COLUMNS:
        value = row[column]
        if value != "" and not INTEGER_PATTERN.match(value):
            problems.append(f"line {number}: {column} must be an integer, got {value!r}")
    for column in FLOAT_COLUMNS:
        value = row[column]
        try:
            if value != "" and not math.isfinite(float(value)):
                raise ValueError
        except ValueError:
            problems.append(f"line {number}: {column} must be a finite number, got {value!r}")
    if row[TARGET_COLUMN] not in ("", "0", "1"):
        problems.append(f"line {number}: {TARGET_COLUMN} must be 0 or 1, got {row[TARGET_COLUMN]!r}")
    if row["timestamp"]:
        try:
            datetime.fromisoformat(row["timestamp"])
        except ValueError:
            problems.append(f"line {number}: timestamp is not ISO 8601: {row['timestamp']!r}")
    return problems


def validate_export(path: Path, replay_log: Path | None = None) -> ExportSummary:
    """Raise ExportError (with every problem found, at most MAX_PROBLEMS) or return a summary."""
    header, rows = read_rows(path)
    if tuple(header) != EXPORT_COLUMNS:
        missing = [c for c in EXPORT_COLUMNS if c not in header]
        extra = [c for c in header if c not in EXPORT_COLUMNS]
        raise ExportError(
            f"{path}: header differs from the contract (section 9). Missing: {missing}; "
            f"unexpected: {extra}; same columns but other order: "
            f"{not missing and not extra}"
        )
    if not rows:
        raise ExportError(f"{path}: no data row (nothing was exported: was the feedback replayed?)")

    problems = []
    for number, row in enumerate(rows, start=2):
        problems += _problems_in_row(number, row)
    ids = [row["request_id"] for row in rows]
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        problems.append(f"{len(duplicates)} duplicated request_id, e.g. {duplicates[:3]}")
    keys = [(row["timestamp"], row["request_id"]) for row in rows]
    if keys != sorted(keys):
        problems.append("rows are not sorted by (timestamp, request_id)")

    if replay_log is not None:
        _, journal = read_rows(replay_log)
        logged = {row["request_id"] for row in journal}
        only_export, only_log = set(ids) - logged, logged - set(ids)
        if only_export or only_log:
            problems.append(
                f"request_id differ from the replay journal {replay_log}: {len(only_export)} only "
                f"in the export (e.g. {sorted(only_export)[:2]}), {len(only_log)} only in the "
                f"journal (e.g. {sorted(only_log)[:2]}). Wrong database exported, or database "
                "not emptied before the replay."
            )
    if problems:
        shown = problems[:MAX_PROBLEMS]
        more = f"\n  ... and {len(problems) - MAX_PROBLEMS} more" if len(problems) > MAX_PROBLEMS else ""
        raise ExportError(f"{path}: {len(problems)} problem(s):\n  " + "\n  ".join(shown) + more)
    return ExportSummary(
        Path(path), len(rows), dict(Counter(row["model_version"] for row in rows)),
        sha256_of(path), ids,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the feedback CSV of `make export-feedback`.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--replay-log", type=Path, default=None,
                        help="replay journal of the same scenario (same request_id set expected)")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        summary = validate_export(args.csv, args.replay_log)
    except FileNotFoundError as exc:
        print(f"EXPORT CHECK: FAILED, file not found: {exc}", file=sys.stderr)
        return 2
    except ExportError as exc:
        print(f"EXPORT CHECK: FAILED, {exc}", file=sys.stderr)
        return 1
    print(f"EXPORT CHECK: PASSED, {summary.n_rows} rows, columns = contract section 9")
    print(f"  model_version: {summary.by_model_version}")
    print(f"  sha256: {summary.sha256}")
    print("  feedback is SIMULATED (replay of a batch of the dataset, decision #23)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
