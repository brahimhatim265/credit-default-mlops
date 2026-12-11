"""Verification of the RUNNING service after the integration (step 8).

Calls the API over HTTP and checks: /health (alias, version = the one the registry gives to that
alias), /predict on a small fixed batch (contract fields, decision recomputed from
configs/thresholds.yaml, unique request_id, same score as the model loaded locally) and the
expected 422 rejections. It never touches serving.db; it only READS the registry to compare.

NOTE: every /predict that answers 200 writes one row in `predictions` of the production
instance (decision #42, contract_api section 3.2). The last line of the report says how many.

    python -m scripts.verify_integration --expect-alias production --output evidence/step8/verify_after
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import requests

from pipelines.schemas import FEATURE_COLUMNS
from scripts.check_model_contract import (
    CONTRACT_EXAMPLE,
    DEFAULT_TRACKING_URI,
    INT_FEATURES,
    MODEL_NAME,
    THRESHOLDS_PATH,
    Result,
    exit_code,
    fail,
    load_thresholds,
    ok,
    render,
    typed_frame,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "tests" / "fixtures" / "sample_credit.csv"
RESPONSE_FIELDS = {"request_id", "default_probability", "decision", "model_name", "model_version", "thresholds"}
TIMEOUT = 30


class Api:
    """Thin HTTP client: every call returns (status code, parsed JSON or None)."""

    def __init__(self, base_url: str, timeout: int = TIMEOUT):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def _answer(self, response) -> tuple[int, dict | None]:
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, None

    def get(self, path: str):
        return self._answer(requests.get(f"{self.base_url}{path}", timeout=self.timeout))

    def post(self, path: str, payload: dict):
        return self._answer(requests.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout))


# --- the batch of requests ---------------------------------------------------------------------


def to_payload(row) -> dict:
    return {c: int(row[c]) if c in INT_FEATURES else float(row[c]) for c in FEATURE_COLUMNS}


def select_rows(sample: pd.DataFrame, n: int, seed: int) -> list[dict]:
    """n rows of the sample (21 features only), deterministic for a given seed."""
    chosen = sample[FEATURE_COLUMNS].sample(n=min(n, len(sample)), random_state=seed)
    return [to_payload(row) for _, row in chosen.iterrows()]


def named_cases() -> list[tuple[str, dict]]:
    """The contract example and the edge cases of the integration (all legal for the API)."""
    base = dict(CONTRACT_EXAMPLE)
    return [
        ("contract example", base),
        ("EDUCATION=4", {**base, "EDUCATION": 4}),
        ("EDUCATION=0", {**base, "EDUCATION": 0}),
        ("EDUCATION=5", {**base, "EDUCATION": 5}),
        ("EDUCATION=6", {**base, "EDUCATION": 6}),
        ("negative bills", {**base, "BILL_AMT1": -500.0, "BILL_AMT2": -250.0, "BILL_AMT3": -684.0}),
        ("lower limits AGE=18 PAY=-2", {**base, "AGE": 18, **{f"PAY_{i}": -2 for i in range(1, 7)}}),
        ("upper limits AGE=100 PAY=8", {**base, "AGE": 100, **{f"PAY_{i}": 8 for i in range(1, 7)}}),
    ]


# --- checks on one response ----------------------------------------------------------------------


def recompute_decision(p: float, accept_below: float, reject_from: float) -> str:
    """docs/contract_api.md section 4: p < accept_below accept; < reject_from review; else reject."""
    if p < accept_below:
        return "accept"
    if p < reject_from:
        return "review"
    return "reject"


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_response(label: str, status: int, body, thresholds: dict, health_version: str) -> list[tuple[str, str]]:
    """Problems of one /predict answer as (category, message); an empty list = conforming."""
    if status != 200 or not isinstance(body, dict):
        return [("http status", f"{label}: HTTP {status}, body {body!r}")]
    problems = []
    if set(body) != RESPONSE_FIELDS:
        return [("contract fields", f"{label}: fields {sorted(body)} != {sorted(RESPONSE_FIELDS)}")]
    p = body["default_probability"]
    if not (isinstance(body["request_id"], str) and all(isinstance(body[k], str)
            for k in ("decision", "model_name", "model_version")) and isinstance(body["thresholds"], dict)):  # fmt: skip
        problems.append(("contract fields", f"{label}: wrong field types"))
    if not is_number(p) or not 0 <= p <= 1:
        return [*problems, ("probability", f"{label}: default_probability {p!r} not a number in [0, 1]")]
    try:
        if UUID(body["request_id"]).version != 4:
            problems.append(("request_id", f"{label}: {body['request_id']} is not a uuid4"))
    except (ValueError, AttributeError, TypeError):
        problems.append(("request_id", f"{label}: {body['request_id']!r} is not a uuid"))
    received = body["thresholds"]
    if not all(is_number(received.get(k)) and abs(received[k] - thresholds[k]) <= 1e-12
               for k in ("accept_below", "reject_from")):  # fmt: skip
        problems.append(("thresholds", f"{label}: response {received} != configs/thresholds.yaml {thresholds}"))
    expected = recompute_decision(p, thresholds["accept_below"], thresholds["reject_from"])
    if body["decision"] != expected:
        problems.append(("decision", f"{label}: p = {p:.6f} gives '{expected}' but the API said '{body['decision']}'"))
    if body["model_name"] != MODEL_NAME:
        problems.append(("model name", f"{label}: {body['model_name']!r}"))
    if body["model_version"] != health_version:
        problems.append(("model version", f"{label}: /predict says {body['model_version']}, /health says {health_version}"))
    return problems


def check_validation_error(status: int, body, field: str) -> str | None:
    """None if the answer is a 422 in the contract error format (section 5) naming `field`."""
    if status != 422:
        return f"expected HTTP 422, got {status}"
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict) or error.get("code") != "validation_error":
        return f"not the contract error format (error.code = validation_error): {body!r}"
    details = error.get("details")
    if not isinstance(details, list) or not any(field in str(d.get("field", "")) for d in details):
        return f"error.details does not name the field {field}: {details!r}"
    return None


def compare_probabilities(api_values, local_values, tolerance: float) -> tuple[float, bool]:
    """(largest absolute difference, within tolerance). The API does not round (model_loader)."""
    diff = np.abs(np.asarray(api_values, dtype="float64") - np.asarray(local_values, dtype="float64"))
    largest = float(diff.max()) if diff.size else 0.0
    return largest, largest <= tolerance


def health_problems(status, body, expect_alias, expect_version, registry_version) -> list[str]:
    if status != 200 or not isinstance(body, dict):
        return [f"HTTP {status}, body {body!r}"]
    problems = []
    if body.get("model_loaded") is not True or body.get("status") != "ok":
        problems.append(f"status/model_loaded = {body.get('status')}/{body.get('model_loaded')}")
    if body.get("model_name") != MODEL_NAME:
        problems.append(f"model_name = {body.get('model_name')!r}")
    if body.get("model_alias") != expect_alias:
        problems.append(f"model_alias = {body.get('model_alias')!r}, expected {expect_alias!r}")
    version = body.get("model_version")
    if registry_version is None:
        problems.append(f"registry version of '{expect_alias}' not readable: cannot compare with {version!r}")
    elif version != registry_version:
        problems.append(f"model_version = {version!r} but the registry gives version {registry_version} to '{expect_alias}'")
    if expect_version is not None and version != expect_version:
        problems.append(f"model_version = {version!r}, expected {expect_version!r}")
    return problems


# --- the whole verification ------------------------------------------------------------------------


def run_verification(api, cases, thresholds, expect_alias, expect_version, registry_version,
                     local_predict, tolerance) -> tuple[list[Result], dict]:  # fmt: skip
    """`cases` = [(label, payload)]; `local_predict(DataFrame)` returns the local P(default)."""
    results: list[Result] = []
    extras: dict = {"n_predict_requests": 0, "rows_written_to_predictions": 0}

    try:
        status, health = api.get("/health")
    except requests.RequestException as exc:
        return [fail("GET /health", f"service not reachable: {exc}")], extras
    extras["health"] = health
    problems = health_problems(status, health, expect_alias, expect_version, registry_version)
    results.append(fail("GET /health", "; ".join(problems)) if problems
                   else ok("GET /health", f"alias {expect_alias}, version {health['model_version']} = registry"))  # fmt: skip
    if problems:
        return results, extras
    version = health["model_version"]

    answers = []
    for label, payload in cases:
        status, body = api.post("/predict", payload)
        answers.append((label, payload, status, body))
        extras["n_predict_requests"] += 1
        extras["rows_written_to_predictions"] += status == 200
        if label == "contract example":
            extras["predict_example"] = body
    by_category: dict[str, list[str]] = {}
    for label, _, status, body in answers:
        for category, message in check_response(label, status, body, thresholds, version):
            by_category.setdefault(category, []).append(message)
    for category in ("http status", "contract fields", "probability", "request_id", "thresholds",
                     "decision", "model name", "model version"):  # fmt: skip
        found = by_category.get(category, [])
        results.append(fail(f"POST /predict: {category}", f"{len(found)} problem(s), first: {found[0]}") if found
                       else ok(f"POST /predict: {category}", f"{len(answers)} responses conform"))  # fmt: skip
    good = [a for a in answers if a[2] == 200 and isinstance(a[3], dict) and is_number(a[3].get("default_probability"))]
    ids = [a[3].get("request_id") for a in good]
    results.append(ok("POST /predict: request_id unique", f"{len(set(ids))} distinct of {len(ids)}")
                   if len(set(ids)) == len(ids) else fail("POST /predict: request_id unique", "duplicate request_id"))  # fmt: skip

    scores = {label: body["default_probability"] for label, _, _, body in good}
    edu = [scores.get(f"EDUCATION={e}") for e in (4, 0, 5, 6)]
    if None not in edu:
        same = all(abs(s - edu[0]) <= tolerance for s in edu)
        results.append(ok("POST /predict: EDUCATION 0/5/6 = 4", f"score {edu[0]:.6f} for all four") if same
                       else fail("POST /predict: EDUCATION 0/5/6 = 4", f"scores {[round(s, 6) for s in edu]}"))  # fmt: skip

    if good:
        try:
            local = local_predict(typed_frame([a[1] for a in good]))
        except Exception as exc:  # noqa: BLE001
            results.append(fail("same score as the local model", f"local model not usable: {type(exc).__name__}: {exc}"))
        else:
            largest, within = compare_probabilities([a[3]["default_probability"] for a in good], local, tolerance)
            results.append(ok("same score as the local model", f"max |API - local| = {largest:.6f} <= {tolerance:g} on {len(good)} rows")
                           if within else fail("same score as the local model",
                                               f"max |API - local| = {largest:.6f} > {tolerance:g}: environment mismatch "
                                               "(library versions or common/ differ between the API image and this machine)"))  # fmt: skip
            extras["max_abs_diff"] = largest

    base = dict(CONTRACT_EXAMPLE)
    rejects = [
        ("SEX field", {**base, "SEX": 1}, "SEX"),
        ("MARRIAGE field", {**base, "MARRIAGE": 1}, "MARRIAGE"),
        ("AGE=17", {**base, "AGE": 17}, "AGE"),
        ("missing PAY_AMT6", {k: v for k, v in base.items() if k != "PAY_AMT6"}, "PAY_AMT6"),
    ]
    for label, payload, field in rejects:
        status, body = api.post("/predict", payload)
        problem = check_validation_error(status, body, field)
        results.append(fail(f"422 rejection: {label}", problem) if problem
                       else ok(f"422 rejection: {label}", f"HTTP 422, validation_error, details name {field}"))  # fmt: skip
    return results, extras


def make_local_predict(tracking_uri: str, alias: str):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{alias}")

    def predict(frame):
        return np.asarray(model.predict_proba(frame))[:, 1]

    return predict


def registry_version_of(tracking_uri: str, alias: str) -> str | None:
    from mlflow import MlflowClient

    try:
        return str(MlflowClient(tracking_uri=tracking_uri).get_model_version_by_alias(MODEL_NAME, alias).version)
    except Exception:  # noqa: BLE001 - reported by health_problems
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--expect-alias", default="production", choices=["staging", "production"])
    parser.add_argument("--expect-version", help="also require this exact model_version in /health")
    parser.add_argument("--n", type=int, default=20, help="rows drawn from the sample (default 20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--sample", type=Path, default=SAMPLE_PATH)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    parser.add_argument("--output", type=Path, help="stem of the archive files: writes <stem>.txt and <stem>.json")
    args = parser.parse_args(argv)

    thresholds = load_thresholds(args.thresholds)
    cases = [("sample row", p) for p in select_rows(pd.read_csv(args.sample), args.n, args.seed)] + named_cases()
    cases = [(f"{label} #{i}" if label == "sample row" else label, p) for i, (label, p) in enumerate(cases)]
    registry_version = registry_version_of(args.tracking_uri, args.expect_alias)
    results, extras = run_verification(
        Api(args.base_url), cases, thresholds, args.expect_alias, args.expect_version, registry_version,
        lambda frame: make_local_predict(args.tracking_uri, args.expect_alias)(frame), args.tolerance)  # fmt: skip

    title = f"Integration check of {args.base_url} (expected alias: {args.expect_alias})"
    text = render(results, title)
    text += f"\n\nRaw /health: {json.dumps(extras.get('health'))}"
    text += f"\nRaw /predict (contract example): {json.dumps(extras.get('predict_example'))}"
    text += f"\nLines sent to /predict: {extras['n_predict_requests']} (+ 4 rejected requests)"
    if "max_abs_diff" in extras:
        text += f"\nMax |API - local| probability difference: {extras['max_abs_diff']:.6f}"
    text += (f"\nThese calls wrote {extras['rows_written_to_predictions']} lines in `predictions` "
             "of the instance (if LOG_PREDICTIONS=true).")  # fmt: skip
    print(text)
    code = exit_code(results)
    if args.output:
        stem = args.output.with_suffix("") if args.output.suffix in {".txt", ".json"} else args.output
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
        report = {"base_url": args.base_url, "expect_alias": args.expect_alias, "exit_code": code,
                  "results": [r.__dict__ for r in results], **extras}  # fmt: skip
        stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
