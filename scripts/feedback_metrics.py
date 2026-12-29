"""Recompute, independently of person B, the feedback metrics of an exported CSV (step 9).

For each `model_version` of the CSV (export of `make export-feedback`, contract section 9) the
model of that version is loaded from the registry, scored locally on the 21 exported features,
and the script prints, with 6 decimals: the number of feedbacks, the number of positives (real
defaults), the recall (positive = score >= `accept_below`, decision #16) and the Brier score.
They are the definitions of `model_feedback_count`, `model_recall_feedback` and
`model_brier_feedback` published by the service (`serving/model_metrics.py`).

Cross-check with the values read in Prometheus / Grafana at the time of the alert:

    python -m scripts.feedback_metrics data/feedback/rollback/feedback.csv \
        --published "5:count=2250,recall=0.2865,brier=0.5873"

Written tolerance of the cross-check: the count must be equal, recall and Brier must differ by
at most 1e-4 when the published value is read with 4 decimals (the dashboard rounds), and by at
most 1e-6 when it is given with 6 or more decimals (same model, same library versions, no
rounding in the service). The tolerance used is printed. Read-only: no registry write, no file
written, no sensitive column involved. The feedback is SIMULATED (decisions #23 and #25).

Exit code: 0 consistent (or nothing to compare); 1 a published value is outside the tolerance;
2 file or model not readable.
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pipelines.features import typed_features
from pipelines.schemas import TARGET_COLUMN
from pipelines.validate_feedback_export import ExportError, validate_export

MODEL_NAME = "credit_default_model"
THRESHOLDS_PATH = Path("configs/thresholds.yaml")
DEFAULT_TRACKING_URI = "http://localhost:5000"


def compute_metrics(frame: pd.DataFrame, load_model, accept_below: float) -> dict[str, dict]:
    """Per model_version: count, positives, recall, brier. `load_model(version)` -> model."""
    results = {}
    for version, group in frame.groupby("model_version", sort=True):
        model = load_model(str(version))
        score = np.asarray(model.predict_proba(typed_features(group)))[:, 1]
        y = group[TARGET_COLUMN].to_numpy().astype(int)
        positives = int(y.sum())
        found = int(((score >= accept_below) & (y == 1)).sum())
        results[str(version)] = {
            "count": len(group),
            "positives": positives,
            "recall": found / positives if positives else math.nan,
            "brier": float(np.mean((score - y) ** 2)),
        }
    return results


def parse_published(text: str) -> tuple[str, dict]:
    """'5:count=2250,recall=0.2865,brier=0.5873' -> ('5', {...}, decimals kept as text)."""
    version, separator, rest = text.partition(":")
    if not separator or not version:
        raise ValueError(f"--published {text!r}: expected VERSION:count=N,recall=X,brier=Y")
    values = {}
    for item in rest.split(","):
        key, _, value = item.partition("=")
        if key not in ("count", "recall", "brier") or not value:
            raise ValueError(f"--published {text!r}: unknown or empty item {item!r}")
        values[key] = value
    return version, values


def tolerance_for(text: str) -> float:
    """1e-4 for a value written with at most 4 decimals, 1e-6 beyond."""
    decimals = len(text.partition(".")[2])
    return 1e-4 if decimals <= 4 else 1e-6


def compare(computed: dict, published: list[tuple[str, dict]]) -> list[str]:
    problems = []
    for version, values in published:
        if version not in computed:
            problems.append(f"version {version}: not in the CSV (versions: {sorted(computed)})")
            continue
        mine = computed[version]
        if "count" in values and int(float(values["count"])) != mine["count"]:
            problems.append(f"version {version}: count {mine['count']} here vs {values['count']} published")
        for name in ("recall", "brier"):
            if name in values:
                tolerance = tolerance_for(values[name])
                gap = abs(mine[name] - float(values[name]))
                if not gap <= tolerance:
                    problems.append(
                        f"version {version}: {name} {mine[name]:.6f} here vs {values[name]} "
                        f"published, gap {gap:.6f} > tolerance {tolerance:g}"
                    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute the feedback metrics of an export.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--published", action="append", default=[], metavar="VERSION:k=v,...",
                        help="values published by the service for a version (repeatable)")  # fmt: skip
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    args = parser.parse_args(argv)
    try:
        published = [parse_published(item) for item in args.published]
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        validate_export(args.csv)
        accept_below = float(yaml.safe_load(args.thresholds.read_text(encoding="utf-8"))["accept_below"])
        frame = pd.read_csv(args.csv)

        import mlflow.sklearn

        mlflow.set_tracking_uri(args.tracking_uri)

        def load_model(version: str):
            return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")

        computed = compute_metrics(frame, load_model, accept_below)
    except (OSError, ExportError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - model not loadable: say which, exit 2
        print(f"ERROR: cannot load or apply a model of the registry: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    print(f"Feedback metrics recomputed locally (SIMULATED feedback), accept_below = {accept_below:.6f}")
    for version, values in computed.items():
        print(f"  model_version {version}: count {values['count']}, positives {values['positives']}, "
              f"recall {values['recall']:.6f}, brier {values['brier']:.6f}")
    problems = compare(computed, published)
    if published:
        print("CROSS-CHECK: " + ("FAILED" if problems else "PASSED"))
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
