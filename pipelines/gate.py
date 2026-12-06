"""Quality gate (step 5): decides WITH EVIDENCE whether a candidate may be promoted.

Usage (from the repository root, MLflow server running: `make mlflow-up`):
    MLFLOW_TRACKING_URI=http://localhost:5000 python -m pipelines.gate --run-id <run id>

Exit code: 0 = gate passed; 1 = gate failed (at least one condition failed);
           2 = configuration or precondition error (nothing was evaluated, or it was impossible).
With --report-only (used by the DVC stage `gate`): 0 as soon as the evaluation is finished,
whatever the verdict (it is written in the JSON files); 2 still means "nothing was evaluated".
Without that option the codes above are unchanged (promote.py and the demos rely on them).

A candidate is ONE MLflow run of the experiment `credit-default` (made by pipelines/train.py).
The gate is the ONLY place where data/processed/test.csv is used, ONCE per candidate:
    1. validate configs/thresholds.yaml and configs/gate.yaml (refuse `null`, missing or unknown
       keys, a wrong positive definition, thresholds not in 0 < accept_below < reject_from < 1);
    2. check the candidate (never evaluated before, same thresholds as the config, same test
       file: SHA256 of the bytes of test.csv = tag `test_set_sha256`);
    3. find the production reference (alias `production`; absent or `dummy=true` -> condition 1
       is SKIPPED, written as such, never "passed");
    4. run `make test-data test-model` (condition 5), then predict ONCE on test.csv and compute
       the metrics of docs/contract_model.md section 5;
    5. apply the five conditions (all `>=`, an equal value passes), write
       reports/gate_report.json + .md, log metrics + report in the run, tag `gate_status`.

A failure never turns into a success: a condition that cannot be evaluated is an explicit
error (exit code 2), never a silent "passed".

Pure decision logic (`evaluate_conditions`, `check_candidate`, ...) is separated from MLflow
and from the disk, so that it is tested without any server.
"""

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)

from pipelines.features import typed_features
from pipelines.schemas import TARGET_COLUMN

MODEL_NAME = "credit_default_model"
DEFAULT_TRACKING_URI = "http://localhost:5000"
THRESHOLDS_PATH = Path("configs/thresholds.yaml")
GATE_PATH = Path("configs/gate.yaml")
TEST_PATH = Path("data/processed/test.csv")
REPORT_DIR = Path("reports")
TEST_COMMAND = ("make", "test-data", "test-model")
RECURSION_ENV = "QUALITY_GATE_RUNNING"  # set for the test subprocess: gate -> tests -> gate

# Metric names of docs/contract_model.md section 5: written ONLY by the gate, on the test set.
CONTRACT_METRICS = (
    "pr_auc", "brier", "recall_at_threshold", "precision_at_threshold", "f1_at_threshold",
)  # fmt: skip
THRESHOLD_KEYS = {"version", "accept_below", "reject_from"}
GATE_NUMERIC_KEYS = ("min_recall", "min_precision", "min_pr_auc", "tolerance_pr_auc")
GATE_KEYS = {"version", "positive_definition", *GATE_NUMERIC_KEYS}
POSITIVE_DEFINITION = "score >= accept_below"  # exact string of docs/contract_model.md 7.1
EPSILON = 1e-12  # float noise only: 0.5 - 0.015 must not fail against 0.485


class GateError(Exception):
    """Configuration or precondition error: exit code 2, never a silent pass."""


# --- 1. configuration ---------------------------------------------------------------------------


def _number(name: str, value, source: str) -> float:
    if value is None:
        raise GateError(f"{source}: '{name}' is null (a threshold must be defined)")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise GateError(f"{source}: '{name}' must be a number, got {value!r}")
    if not math.isfinite(value):
        raise GateError(f"{source}: '{name}' must be finite, got {value!r}")
    return float(value)


def _load_yaml(path: Path) -> dict:
    try:
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise GateError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise GateError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(values, dict):
        raise GateError(f"{path} must contain a mapping")
    return values


def _check_keys(values: dict, expected: set, source: str) -> None:
    missing, unknown = sorted(expected - set(values)), sorted(set(values) - expected)
    if missing:
        raise GateError(f"{source}: missing key(s) {missing}")
    if unknown:
        raise GateError(f"{source}: unknown key(s) {unknown}")


def load_config(
    thresholds_path: Path = THRESHOLDS_PATH, gate_path: Path = GATE_PATH
) -> tuple[dict, dict]:
    """Load and validate both files. Returns (thresholds, gate) with plain floats."""
    raw_thresholds = _load_yaml(thresholds_path)
    _check_keys(raw_thresholds, THRESHOLD_KEYS, str(thresholds_path))
    accept = _number("accept_below", raw_thresholds["accept_below"], str(thresholds_path))
    reject = _number("reject_from", raw_thresholds["reject_from"], str(thresholds_path))
    if not 0 < accept < reject < 1:
        raise GateError(
            f"{thresholds_path}: need 0 < accept_below < reject_from < 1, "
            f"got accept_below={accept}, reject_from={reject}"
        )

    raw_gate = _load_yaml(gate_path)
    _check_keys(raw_gate, GATE_KEYS, str(gate_path))
    definition = raw_gate["positive_definition"]
    if definition != POSITIVE_DEFINITION:
        raise GateError(
            f"{gate_path}: positive_definition must be exactly {POSITIVE_DEFINITION!r}, "
            f"got {definition!r}"
        )
    gate = {}
    for key in GATE_NUMERIC_KEYS:
        value = _number(key, raw_gate[key], str(gate_path))
        if not 0 <= value <= 1:
            raise GateError(f"{gate_path}: '{key}' must be between 0 and 1, got {value}")
        gate[key] = value
    return {"accept_below": accept, "reject_from": reject}, gate


# --- 2. candidate and reference (pure checks) ---------------------------------------------------


@dataclass
class RunData:
    run_id: str
    params: dict
    tags: dict
    metrics: dict


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_candidate(run: RunData, thresholds: dict, test_sha256: str) -> None:
    """Raise GateError unless the candidate can be evaluated (once, on the fixed test)."""
    if "gate_status" in run.tags:
        raise GateError(
            f"run {run.run_id} was already evaluated (gate_status={run.tags['gate_status']}): "
            "the test set is used ONCE per candidate. Train a new candidate."
        )
    already = sorted(set(CONTRACT_METRICS) & set(run.metrics))
    if already:
        raise GateError(
            f"run {run.run_id} already carries gate metrics {already}: "
            "the test set is used ONCE per candidate. Train a new candidate."
        )
    for key in ("accept_below", "reject_from"):
        raw = run.params.get(key)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise GateError(f"run {run.run_id}: parameter '{key}' missing or not a number") from None
        if not math.isclose(value, thresholds[key], abs_tol=1e-9):
            raise GateError(
                f"run {run.run_id} was trained with {key}={value}, but configs/thresholds.yaml "
                f"says {thresholds[key]}: retrain with the current thresholds ('make train')"
            )
    candidate_sha = run.tags.get("test_set_sha256")
    if candidate_sha != test_sha256:
        raise GateError(
            f"run {run.run_id}: tag test_set_sha256 is {candidate_sha!r} but the SHA256 of "
            f"{TEST_PATH} is {test_sha256!r}: this is not the fixed test set"
        )


def check_reference(reference: dict, candidate_test_sha256: str) -> None:
    """A real production reference must be comparable: same test set and a pr_auc."""
    if reference["state"] != "real":
        return
    version = reference.get("version")
    if reference.get("test_set_sha256") != candidate_test_sha256:
        raise GateError(
            f"production version {version} was measured on another test set "
            f"({reference.get('test_set_sha256')!r} vs {candidate_test_sha256!r}): "
            "the comparison would be meaningless"
        )
    pr_auc = reference.get("pr_auc")
    if pr_auc is None or not math.isfinite(pr_auc):
        raise GateError(f"production version {version} has no metric 'pr_auc': cannot compare")


# --- 3. metrics and decision (pure) -------------------------------------------------------------


def compute_test_metrics(y_true, score, accept_below: float) -> dict:
    """Metrics of docs/contract_model.md section 5. Positive = score >= accept_below."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    predicted = (score >= accept_below).astype(int)
    metrics = {
        "pr_auc": float(average_precision_score(y_true, score)),
        "brier": float(brier_score_loss(y_true, score)),
        "recall_at_threshold": float(recall_score(y_true, predicted, zero_division=0)),
        "precision_at_threshold": float(precision_score(y_true, predicted, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_true, predicted, zero_division=0)),
    }
    bad = [name for name, value in metrics.items() if not math.isfinite(value)]
    if bad:
        raise GateError(f"metrics not computable: {bad}")
    return metrics


@dataclass
class Condition:
    number: int
    name: str
    label: str  # French, for the readable report
    measured: float | None
    threshold: float | None
    comparator: str
    status: str  # passed | failed | skipped
    reason: str


def _at_least(measured: float, threshold: float) -> bool:
    return measured >= threshold - EPSILON  # non strict: an equal value passes


def _threshold_condition(number, name, label, measured, threshold, unit_label) -> Condition:
    ok = _at_least(measured, threshold)
    sign = "≥" if ok else "<"
    return Condition(
        number, name, label, measured, threshold, ">=", "passed" if ok else "failed",
        f"valeur mesurée {measured:.6f} {sign} seuil {threshold:.6f}",
    )  # fmt: skip


def evaluate_conditions(metrics: dict, gate: dict, reference: dict, tests: dict) -> list[Condition]:
    """The five conditions. Pure: nothing is read, nothing is written.

    reference: {"state": "absent" | "dummy" | "real", "version", "pr_auc", ...}
    tests: {"passed": bool, ...}
    A `skipped` condition counts neither as passed nor as failed, and the report says so.
    """
    state = reference["state"]
    label_1 = "PR-AUC ≥ PR-AUC de la production − tolérance"
    if state == "real":
        threshold = reference["pr_auc"] - gate["tolerance_pr_auc"]
        condition_1 = _threshold_condition(
            1, "pr_auc_vs_production", label_1, metrics["pr_auc"], threshold, "PR-AUC"
        )
        condition_1.reason += (
            f" (production v{reference['version']} : {reference['pr_auc']:.6f} "
            f"− tolérance {gate['tolerance_pr_auc']:.6f})"
        )
    else:
        why = (
            "aucune version n'a l'alias production : rien à comparer"
            if state == "absent"
            else f"la version {reference['version']} en production est le modèle factice "
            "(dummy=true, sans métriques) : ce n'est pas une référence"
        )
        condition_1 = Condition(
            1, "pr_auc_vs_production", label_1, metrics["pr_auc"], None, ">=", "skipped",
            f"condition SAUTÉE (ni réussie ni échouée) : {why}",
        )  # fmt: skip

    tests_ok = bool(tests["passed"])
    condition_5 = Condition(
        5, "tests_green", "Tests de données et de modèle verts", float(tests_ok), 1.0, "==",
        "passed" if tests_ok else "failed",
        f"`{tests.get('command', 'make test-data test-model')}` : code de sortie "
        f"{tests.get('returncode', '?')}",
    )  # fmt: skip
    return [
        condition_1,
        _threshold_condition(
            2, "pr_auc_floor", "PR-AUC ≥ plancher absolu", metrics["pr_auc"],
            gate["min_pr_auc"], "PR-AUC",
        ),
        _threshold_condition(
            3, "recall_at_threshold", "Rappel ≥ minimum (positif = score ≥ accept_below)",
            metrics["recall_at_threshold"], gate["min_recall"], "Rappel",
        ),
        _threshold_condition(
            4, "precision_at_threshold", "Précision ≥ minimum (positif = score ≥ accept_below)",
            metrics["precision_at_threshold"], gate["min_precision"], "Précision",
        ),
        condition_5,
    ]


def decide(conditions: list[Condition]) -> str:
    """`passed` only if no condition failed (skipped conditions are visible, not counted)."""
    return "rejected" if any(c.status == "failed" for c in conditions) else "passed"


# --- 4. reports ---------------------------------------------------------------------------------


@dataclass
class GateResult:
    status: str  # passed | rejected
    conditions: list[Condition]
    metrics: dict
    report: dict
    report_paths: dict = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return 0 if self.status == "passed" else 1

    def failed(self) -> list[Condition]:
        return [c for c in self.conditions if c.status == "failed"]


def build_report(
    *, run_id, model_uri, created_at, git_commit, test_sha256, thresholds, gate, metrics,
    reference, conditions, status, tests, model_type, candidate_kind,
) -> dict:  # fmt: skip
    return {
        "run_id": run_id,
        "model_uri": model_uri,
        "model_type": model_type,
        "candidate_kind": candidate_kind,
        "created_at": created_at,
        "git_commit": git_commit,
        "test_set_sha256": test_sha256,
        "status": status,
        "decision_thresholds": thresholds,
        "gate_config": gate,
        "positive_definition": "score >= accept_below",
        "test_metrics": metrics,
        "production_reference": reference,
        "tests_run": tests,
        "conditions": [
            {
                "number": c.number, "name": c.name, "label": c.label, "measured": c.measured,
                "threshold": c.threshold, "comparator": c.comparator, "status": c.status,
                "reason": c.reason,
            }
            for c in conditions
        ],
    }  # fmt: skip


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.6f}"


def report_markdown(report: dict) -> str:
    """Readable report in French that names every failed condition with value and threshold."""
    status = report["status"]
    headline = (
        "**GATE RÉUSSIE** : le candidat peut être promu en `staging`."
        if status == "passed"
        else "**GATE ÉCHOUÉE** : le candidat est **rejeté** et n'est pas enregistré dans le registre."
    )
    rows = "\n".join(
        f"| {c['number']} | {c['label']} | {_fmt(c['measured'])} | {c['comparator']} "
        f"{_fmt(c['threshold'])} | {c['status']} | {c['reason']} |"
        for c in report["conditions"]
    )
    failed = [c for c in report["conditions"] if c["status"] == "failed"]
    skipped = [c for c in report["conditions"] if c["status"] == "skipped"]
    failed_text = (
        "\n".join(
            f"- Condition {c['number']} ({c['label']}) : valeur mesurée {_fmt(c['measured'])}, "
            f"seuil {c['comparator']} {_fmt(c['threshold'])}."
            for c in failed
        )
        if failed
        else "- Aucune condition en échec."
    )
    skipped_text = (
        "\n".join(f"- Condition {c['number']} ({c['label']}) : {c['reason']}." for c in skipped)
        if skipped
        else "- Aucune."
    )
    m, t, g = report["test_metrics"], report["decision_thresholds"], report["gate_config"]
    kind = report.get("candidate_kind")
    degraded = (
        "\n> Ce candidat est **volontairement dégradé** (démo : étiquettes d'entraînement "
        "mélangées). Son rejet est le résultat attendu.\n"
        if kind
        else ""
    )
    return f"""# Rapport de la gate qualité

{headline}
{degraded}
- Run candidat : `{report['run_id']}` (modèle `{report['model_type']}`)
- URI du modèle : `{report['model_uri']}`
- Date (UTC) : {report['created_at']} ; commit Git : `{report['git_commit']}`
- Jeu de test fixe (SHA256 des octets) : `{report['test_set_sha256']}`
- Seuils de décision : accept_below = {t['accept_below']:.6f}, reject_from = {t['reject_from']:.6f}
- Positif pour rappel et précision : score ≥ accept_below

## Conditions en échec

{failed_text}

## Conditions sautées (ni réussies, ni échouées)

{skipped_text}

## Les cinq conditions

| N° | Condition | Mesuré | Seuil | Statut | Détail |
|---|---|---|---|---|---|
{rows}

## Métriques sur le jeu de test (une seule évaluation)

- PR-AUC : {m['pr_auc']:.6f}
- Brier : {m['brier']:.6f}
- Rappel au seuil : {m['recall_at_threshold']:.6f}
- Précision au seuil : {m['precision_at_threshold']:.6f}
- F1 au seuil : {m['f1_at_threshold']:.6f}

## Valeurs de `configs/gate.yaml`

- min_recall = {g['min_recall']:.6f}, min_precision = {g['min_precision']:.6f}, \
min_pr_auc = {g['min_pr_auc']:.6f}, tolerance_pr_auc = {g['tolerance_pr_auc']:.6f}
"""


def write_reports(report: dict, report_dir: Path = REPORT_DIR) -> dict:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": report_dir / "gate_report.json", "md": report_dir / "gate_report.md"}
    paths["json"].write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths["md"].write_text(report_markdown(report), encoding="utf-8")
    return paths


def format_summary(result: GateResult) -> str:
    lines = [f"Gate: {result.status.upper()} (run {result.report['run_id']})"]
    for c in result.conditions:
        lines.append(f"  [{c.status:7}] condition {c.number} - {c.label}: {c.reason}")
    return "\n".join(lines)


# --- 4b. verdict already written by the gate, and the metrics file of the DVC stage -------------


def existing_verdict(run: RunData, report: dict | None) -> GateResult | None:
    """The verdict the gate already gave to this run, rebuilt from its `gate_report.json`.

    Returns None if the run was never evaluated (no `gate_status` tag): the caller must then
    run the gate. Raises GateError if a verdict exists but is not trustworthy (missing or
    inconsistent report): in that case nothing may be promoted.
    """
    tag = run.tags.get("gate_status")
    if tag is None:
        return None
    where = f"run {run.run_id} (gate_status={tag})"
    if tag not in ("passed", "rejected"):
        raise GateError(f"{where}: unknown gate_status")
    if report is None:
        raise GateError(f"{where}: artifact gate_report.json is missing or unreadable")
    problems = []
    if report.get("run_id") != run.run_id:
        problems.append(f"report is about run {report.get('run_id')!r}")
    if report.get("test_set_sha256") != run.tags.get("test_set_sha256"):
        problems.append("test_set_sha256 of the report differs from the tag of the run")
    if report.get("status") != tag:
        problems.append(f"report status is {report.get('status')!r}")
    if report.get("positive_definition") != POSITIVE_DEFINITION:
        problems.append("unexpected positive_definition")
    if not report.get("model_uri"):
        problems.append("no model_uri")
    try:
        conditions = [Condition(**entry) for entry in report["conditions"]]
        metrics = dict(report["test_metrics"])
    except (KeyError, TypeError) as exc:
        raise GateError(f"{where}: unreadable report ({exc!r})") from exc
    failed = any(c.status == "failed" for c in conditions)
    if tag == "passed" and failed:
        problems.append("status passed but a condition failed")
    if tag == "rejected" and not failed:
        problems.append("status rejected but no condition failed")
    if problems:
        raise GateError(f"{where}: inconsistent verdict: " + "; ".join(problems))
    return GateResult(tag, conditions, metrics, report)


def gate_metrics(result: GateResult) -> dict:
    """Deterministic content of reports/gate_metrics.json (tracked by DVC).

    Only values that are the same on every execution with the same data and the same model:
    NO date, NO run id, NO commit (those are in gate_report.json, which DVC does not track).
    """
    return {
        "status": result.status,
        "test_metrics": {name: float(value) for name, value in result.metrics.items()},
        "conditions": [
            {"number": c.number, "name": c.name, "status": c.status,
             "measured": c.measured, "threshold": c.threshold}
            for c in result.conditions
        ],
    }  # fmt: skip


def write_gate_metrics(result: GateResult, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(gate_metrics(result), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def read_run_id(run_info: Path) -> str:
    """Run id written by pipelines/train.py (--run-info)."""
    try:
        return str(json.loads(Path(run_info).read_text(encoding="utf-8"))["run_id"])
    except (OSError, ValueError, KeyError) as exc:
        raise GateError(
            f"cannot read the run id in {run_info} ({exc!r}): run 'make pipeline' first"
        ) from exc


# --- 5. tests of condition 5 --------------------------------------------------------------------


def run_test_suites(command: tuple = TEST_COMMAND, cwd: Path | None = None) -> dict:
    """Run `make test-data test-model` in a subprocess and return its exit code.

    The variable QUALITY_GATE_RUNNING is set in that subprocess: if a test ever called the
    gate for real, the gate would refuse to start (no recursion gate -> tests -> gate).
    """
    env = {**os.environ, RECURSION_ENV: "1"}
    try:
        done = subprocess.run(
            list(command), capture_output=True, text=True, env=env, cwd=cwd, check=False
        )
    except OSError as exc:
        raise GateError(f"cannot run the tests {' '.join(command)}: {exc}") from exc
    tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-25:])
    return {
        "passed": done.returncode == 0,
        "returncode": done.returncode,
        "command": " ".join(command),
        "output_tail": tail,
    }


# --- 6. MLflow ----------------------------------------------------------------------------------


class MlflowBackend:
    """Everything that talks to MLflow (the only part that needs a server)."""

    def __init__(self, tracking_uri: str, model_name: str = MODEL_NAME):
        import mlflow
        import mlflow.sklearn
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        self.mlflow = mlflow
        self.client = MlflowClient(tracking_uri=tracking_uri)
        self.model_name = model_name

    def get_run(self, run_id: str) -> RunData:
        try:
            run = self.client.get_run(run_id)
        except Exception as exc:  # MlflowException: unknown run id, server down...
            raise GateError(f"cannot read run {run_id}: {exc}") from exc
        data = run.data
        return RunData(run_id, dict(data.params), dict(data.tags), dict(data.metrics))

    def read_report(self, run_id: str) -> dict | None:
        """The artifact gate_report.json of a run already evaluated (None if unreadable)."""
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            try:
                path = self.client.download_artifacts(run_id, "gate_report.json", folder)
                return json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - missing artifact, server error, bad JSON
                return None

    @staticmethod
    def model_uri_of(run: RunData) -> str:
        # Tag written by pipelines/train.py (an `m-...` logged model id in MLflow 3);
        # runs:/<id>/model is the fallback for runs logged by an older train.py.
        return run.tags.get("model_uri") or f"runs:/{run.run_id}/model"

    def load_model(self, model_uri: str):
        try:
            return self.mlflow.sklearn.load_model(model_uri)
        except Exception as exc:
            raise GateError(f"cannot load the model {model_uri}: {exc}") from exc

    def production_reference(self) -> dict:
        from mlflow.exceptions import MlflowException

        try:
            version = self.client.get_model_version_by_alias(self.model_name, "production")
        except MlflowException as exc:
            if getattr(exc, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
                return {"state": "absent", "version": None, "run_id": None, "pr_auc": None,
                        "test_set_sha256": None}  # fmt: skip
            raise GateError(f"cannot read the alias 'production': {exc}") from exc
        number = str(version.version)
        if (version.tags or {}).get("dummy") == "true":
            return {"state": "dummy", "version": number, "run_id": None, "pr_auc": None,
                    "test_set_sha256": None}  # fmt: skip
        run_id = version.run_id or (version.tags or {}).get("run_id")
        if not run_id:
            raise GateError(f"production version {number} has no run: its pr_auc is unreadable")
        run = self.get_run(run_id)
        pr_auc = run.metrics.get("pr_auc")
        return {
            "state": "real", "version": number, "run_id": run_id, "pr_auc": pr_auc,
            "test_set_sha256": run.tags.get("test_set_sha256"),
        }  # fmt: skip

    def log_results(self, run_id: str, metrics: dict, status: str, artifacts: list) -> None:
        """Metrics and artifacts first, the `gate_status` tag LAST (it marks a complete run)."""
        for name, value in metrics.items():
            self.client.log_metric(run_id, name, value)
        for path in artifacts:
            self.client.log_artifact(run_id, str(path))
        self.client.set_tag(run_id, "gate_status", status)


def server_is_up(uri: str) -> bool:
    import requests

    try:
        return requests.get(f"{uri.rstrip('/')}/health", timeout=3).ok
    except requests.RequestException:
        return False


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --- 7. the gate --------------------------------------------------------------------------------


def _predict_score(model, X: pd.DataFrame) -> np.ndarray:
    proba = np.asarray(model.predict_proba(X))
    if proba.shape != (len(X), 2):
        raise GateError(f"predict_proba must return shape ({len(X)}, 2), got {proba.shape}")
    if not np.isfinite(proba).all() or (proba < 0).any() or (proba > 1).any():
        raise GateError("predict_proba returned NaN or values outside [0, 1]")
    return proba[:, 1]  # column 1 = probability of default


def run_gate(
    run_id: str,
    *,
    backend,
    thresholds_path: Path = THRESHOLDS_PATH,
    gate_path: Path = GATE_PATH,
    test_path: Path = TEST_PATH,
    report_dir: Path = REPORT_DIR,
    test_runner=None,
    now: datetime | None = None,
    commit: str | None = None,
) -> GateResult:
    """Evaluate a candidate ONCE. Raises GateError (exit 2) when it cannot be evaluated.

    backend: MlflowBackend (or a stand-in with get_run, load_model, model_uri_of,
    production_reference, log_results). test_runner: function returning
    {"passed": bool, "returncode": int, "command": str}; inject a fake in tests
    (default: run_test_suites, i.e. `make test-data test-model` in a subprocess).
    """
    if os.environ.get(RECURSION_ENV):
        raise GateError(
            "the gate refuses to run from inside the tests it launches (no recursion)"
        )
    thresholds, gate = load_config(thresholds_path, gate_path)

    test_path = Path(test_path)
    if not test_path.is_file():
        raise GateError(f"{test_path} not found: run 'make pipeline' first")
    test_bytes = test_path.read_bytes()  # the ONE read of the test file (hash + parsing)
    test_sha256 = sha256_hex(test_bytes)

    run = backend.get_run(run_id)
    check_candidate(run, thresholds, test_sha256)

    reference = backend.production_reference()
    check_reference(reference, test_sha256)

    # Condition 5 BEFORE the test set is consumed: if the tests cannot even run, nothing has
    # been evaluated and the candidate stays usable.
    tests = (test_runner or run_test_suites)()

    model_uri = backend.model_uri_of(run)
    model = backend.load_model(model_uri)
    frame = pd.read_csv(io.BytesIO(test_bytes))
    if TARGET_COLUMN not in frame.columns:
        raise GateError(f"{test_path} has no '{TARGET_COLUMN}' column")
    X, y = typed_features(frame), frame[TARGET_COLUMN].astype("int64")  # 21 columns, no ID
    score = _predict_score(model, X)  # the ONE prediction on the test set
    metrics = compute_test_metrics(y, score, thresholds["accept_below"])

    conditions = evaluate_conditions(metrics, gate, reference, tests)
    status = decide(conditions)
    now = now or datetime.now(UTC)
    report = build_report(
        run_id=run_id, model_uri=model_uri, created_at=now.isoformat(timespec="seconds"),
        git_commit=commit or _git_commit(), test_sha256=test_sha256, thresholds=thresholds,
        gate=gate, metrics=metrics, reference=reference, conditions=conditions, status=status,
        tests=dict(tests),
        model_type=run.params.get("model_type", "unknown"),
        candidate_kind=run.params.get("candidate_kind") or run.tags.get("candidate_kind"),
    )  # fmt: skip
    paths = write_reports(report, report_dir)
    backend.log_results(run_id, metrics, status, [paths["json"], paths["md"]])
    return GateResult(status, conditions, metrics, report, paths)


# --- command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quality gate of a candidate (MLflow run).")
    parser.add_argument("--run-id", default=None, help="id of the candidate run")
    parser.add_argument(
        "--run-info", type=Path, default=None,
        help="JSON file written by pipelines.train that holds the run id (instead of --run-id)",
    )  # fmt: skip
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument(
        "--report-only", action="store_true",
        help="DVC stage: exit 0 once the evaluation is finished, whatever the verdict "
        "(the verdict is in the JSON files); errors still exit 2",
    )  # fmt: skip
    parser.add_argument(
        "--metrics-out", type=Path, default=None,
        help="also write the deterministic metrics file (tracked by DVC)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if (args.run_id is None) == (args.run_info is None):
        parser.error("give exactly one of --run-id and --run-info")

    try:
        run_id = args.run_id or read_run_id(args.run_info)
        if not server_is_up(args.tracking_uri):
            raise GateError(
                f"MLflow server not reachable at {args.tracking_uri}. Run 'make mlflow-up' first."
            )
        result = run_gate(
            run_id, backend=MlflowBackend(args.tracking_uri), report_dir=args.report_dir
        )
    except GateError as exc:
        print(f"GATE ERROR (nothing was promoted): {exc}", file=sys.stderr)
        if args.report_only and "already evaluated" in str(exc):
            print("Hint: the test set is used ONCE per candidate; 'make pipeline-force' trains "
                  "and evaluates a new candidate.", file=sys.stderr)
        return 2
    print(format_summary(result))
    print(f"Report: {result.report_paths['json']} and {result.report_paths['md']}")
    if args.metrics_out is not None:
        write_gate_metrics(result, args.metrics_out)
        print(f"Metrics: {args.metrics_out}")
    if args.report_only:
        print(f"Evaluation finished (--report-only): verdict {result.status.upper()}, exit 0.")
        return 0
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
