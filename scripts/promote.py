"""Promote a candidate up to `staging` (step 5, person A). Never beyond.

Usage (from the repository root, MLflow server running: `make mlflow-up`):
    MLFLOW_TRACKING_URI=http://localhost:5000 python -m scripts.promote --run-id <run id>
    (the run id is printed by `make train` and written in reports/last_train_run.json)

What it does:
    1. calls the quality gate (pipelines/gate.py) ITSELF: there is no option to skip it;
    2. gate PASSED  -> registers the model of the run in the registry as a NEW version of
       `credit_default_model`, tags that version `gate_status=passed` (+ git_commit,
       test_set_sha256, run_id, contract_version) and puts the alias `staging` on it;
       then checks that `models:/credit_default_model@staging` loads in a fresh process where
       only common/ is importable (what the smoke test of person B will do);
    3. gate FAILED  -> NOTHING in the registry (a rejected version is never registered): the
       proof is the run tagged `gate_status=rejected` + the artifact `gate_report.json`;
    4. in both cases a row is added to reports/acceptance_log.md.

It NEVER touches the alias `production` and never writes `previous_production_version`:
that is the job of scripts/release.py (person B).

Exit code: 0 promoted to staging; 1 rejected by the gate; 2 gate error (nothing evaluated);
           3 gate passed but the registry step failed, or the `staging` version does not
           load (written in the log).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from datetime import UTC, datetime
from pathlib import Path

from pipelines import gate as gate_module
from pipelines.gate import MODEL_NAME, GateError, GateResult

ALIAS = "staging"
LOG_PATH = Path("reports/acceptance_log.md")
CONTRACT_VERSION = "1.2"
LOG_HEADER = (
    "# Journal d'acceptation des candidats (gate qualité)\n\n"
    "Une ligne par candidat évalué par la gate (écrit par `scripts/promote.py`). "
    "Le journal de mise en production est `reports/release_log.md` (personne B).\n\n"
    "| Date (UTC) | Type de modèle | Run | Statut | Version / alias | "
    "Condition(s) en échec | Réf. décision |\n"
    "|---|---|---|---|---|---|---|\n"
)

LOAD_SCRIPT = textwrap.dedent(
    """
    import sys
    import mlflow, mlflow.sklearn
    import pandas as pd
    mlflow.set_tracking_uri(sys.argv[1])
    row = {
        "LIMIT_BAL": 50000.0, "AGE": 35, "EDUCATION": 2,
        "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 12000.0, "BILL_AMT2": 11500.0, "BILL_AMT3": 11000.0,
        "BILL_AMT4": 10500.0, "BILL_AMT5": 10000.0, "BILL_AMT6": 9500.0,
        "PAY_AMT1": 1500.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1400.0,
        "PAY_AMT4": 1400.0, "PAY_AMT5": 1300.0, "PAY_AMT6": 1200.0,
    }
    ints = ["AGE", "EDUCATION", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    X = pd.DataFrame([row]).astype({c: "int64" for c in ints})
    model = mlflow.sklearn.load_model(sys.argv[2])
    proba = model.predict_proba(X)
    assert proba.shape == (1, 2), proba.shape
    assert 0.0 <= proba[0, 1] <= 1.0, proba
    import common
    print("fresh-process-ok", common.__file__, "p_default=%.6f" % proba[0, 1])
    """
)


class MlflowRegistry:
    """Everything that talks to the Model Registry (the only part that needs a server)."""

    def __init__(self, tracking_uri: str, model_name: str = MODEL_NAME):
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        self.mlflow = mlflow
        self.client = MlflowClient(tracking_uri=tracking_uri)
        self.tracking_uri = tracking_uri
        self.model_name = model_name

    def get_alias(self, alias: str) -> str | None:
        from mlflow.exceptions import MlflowException

        try:
            return str(self.client.get_model_version_by_alias(self.model_name, alias).version)
        except MlflowException:
            # Only used to NOTE the version that `staging` leaves: no decision depends on it.
            return None

    def register(self, model_uri: str, run_id: str, tags: dict) -> str:
        """New version from the model of the run; the version tags are set right away."""
        try:
            created = self.mlflow.register_model(model_uri, self.model_name)
        except Exception:  # noqa: BLE001 - unusual source form: fall back to the run artifact path
            created = self.mlflow.register_model(f"runs:/{run_id}/model", self.model_name)
        version = str(created.version)
        for key, value in tags.items():
            self.client.set_model_version_tag(self.model_name, version, key, value)
        return version

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.model_name, alias, version)

    def verify_loads(self, alias: str, repo_root: Path) -> tuple[bool, str]:
        """Load models:/<name>@<alias> in a NEW process where only common/ is importable."""
        with tempfile.TemporaryDirectory() as folder:
            shutil.copytree(repo_root / "common", Path(folder) / "common")
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            done = subprocess.run(
                [sys.executable, "-c", LOAD_SCRIPT, self.tracking_uri,
                 f"models:/{self.model_name}@{alias}"],
                cwd=folder, env=env, capture_output=True, text=True, check=False,
            )  # fmt: skip
        if done.returncode == 0 and "fresh-process-ok" in done.stdout:
            return True, done.stdout.strip().splitlines()[-1]
        return False, (done.stderr or done.stdout).strip()[-1500:]


# --- acceptance log -------------------------------------------------------------------------------


def _cell(text) -> str:
    return str(text).replace("|", "/").replace("\n", " ").strip()


def append_acceptance_row(path: Path, cells: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = "| " + " | ".join(_cell(c) for c in cells) + " |\n"
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(LOG_HEADER + line, encoding="utf-8")
        return
    existing = path.read_text(encoding="utf-8")
    if not existing.endswith("\n"):
        existing += "\n"
    path.write_text(existing + line, encoding="utf-8")


def failed_conditions_text(result: GateResult) -> str:
    return "; ".join(
        f"{c.number}. {c.label} : {c.measured:.6f} (seuil {c.comparator} {c.threshold:.6f})"
        for c in result.failed()
    )


def model_type_text(report: dict) -> str:
    kind = report.get("candidate_kind")
    text = str(report.get("model_type", "unknown"))
    return f"{text} (volontairement dégradé : étiquettes mélangées)" if kind else text


# --- promotion ------------------------------------------------------------------------------------


def promote(
    run_id: str,
    *,
    gate_fn,
    registry,
    log_path: Path = LOG_PATH,
    decision_ref: str = "",
    repo_root: Path = Path("."),
    now: datetime | None = None,
) -> int:
    """Run the gate, then (only if it passed) register + `staging`. Returns the exit code.

    gate_fn: function run_id -> GateResult (raises GateError). It is called by this function,
    always: there is no parameter to skip it.
    """
    now = (now or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M:%S")
    try:
        result = gate_fn(run_id)
    except GateError as exc:
        print(f"GATE ERROR (nothing was promoted, nothing registered): {exc}", file=sys.stderr)
        return 2

    print(gate_module.format_summary(result))
    report = result.report
    if result.status != "passed":
        append_acceptance_row(
            log_path,
            [now, model_type_text(report), run_id, "rejetée", "— (non enregistrée)",
             failed_conditions_text(result), decision_ref],
        )  # fmt: skip
        print("\nREJECTED: nothing registered, no alias touched. Failed condition(s):")
        for condition in result.failed():
            print(
                f"  - condition {condition.number} ({condition.label}): measured "
                f"{condition.measured:.6f}, threshold {condition.comparator} "
                f"{condition.threshold:.6f}"
            )
        print("Proof of non-promotion: run tagged gate_status=rejected + artifact gate_report.json")
        return 1

    previous_staging = registry.get_alias(ALIAS)
    tags = {
        "gate_status": "passed",
        "git_commit": report["git_commit"],
        "test_set_sha256": report["test_set_sha256"],
        "run_id": run_id,
        "contract_version": CONTRACT_VERSION,
    }
    version = None
    try:
        version = registry.register(report["model_uri"], run_id, tags)
        registry.set_alias(ALIAS, version)  # only `staging`: `production` is never touched here
    except Exception as exc:  # noqa: BLE001 - registry error AFTER a passed gate: say it, never hide it
        where = f"version {version} registered but alias not set" if version else "not registered"
        print(f"ERROR: the gate passed but the registry step failed ({where}): {exc}",
              file=sys.stderr)
        append_acceptance_row(
            log_path,
            [now, model_type_text(report), run_id,
             f"gate réussie MAIS enregistrement en échec ({where})", "—", "aucune", decision_ref],
        )  # fmt: skip
        return 3
    print(f"\nPROMOTED: {MODEL_NAME} version {version} registered, tag gate_status=passed, "
          f"alias '{ALIAS}' set.")
    if previous_staging is not None and previous_staging != version:
        print(f"Alias '{ALIAS}' moved from version {previous_staging} to version {version}.")
    print("Alias 'production' was NOT touched (scripts/release.py, person B).")

    loads, detail = registry.verify_loads(ALIAS, Path(repo_root))
    status = "acceptée"
    code = 0
    if loads:
        print(f"Check OK: models:/{MODEL_NAME}@{ALIAS} loads in a fresh process "
              f"(only common/ importable): {detail}")
    else:
        status = "acceptée MAIS `staging` ne se charge pas (voir sortie du terminal)"
        code = 3
        print(f"ERROR: models:/{MODEL_NAME}@{ALIAS} does NOT load in a fresh process:\n{detail}",
              file=sys.stderr)
    moved = (
        f" (ancien staging : v{previous_staging})"
        if previous_staging is not None and previous_staging != version
        else ""
    )
    skipped = [c for c in result.conditions if c.status == "skipped"]
    note = " ; condition(s) sautée(s) : " + ", ".join(str(c.number) for c in skipped) if skipped else ""
    append_acceptance_row(
        log_path,
        [now, model_type_text(report), run_id, status, f"v{version} / {ALIAS}{moved}",
         "aucune" + note, decision_ref],
    )  # fmt: skip
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate, then register and set `staging`.")
    parser.add_argument("--run-id", required=True, help="id of the candidate run")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", gate_module.DEFAULT_TRACKING_URI),
    )
    parser.add_argument(
        "--decision-ref", default="",
        help="optional reference of the decision (e.g. '#29'), written in the acceptance log",
    )  # fmt: skip
    parser.add_argument("--log", type=Path, default=LOG_PATH)
    args = parser.parse_args(argv)

    if not gate_module.server_is_up(args.tracking_uri):
        print(f"ERROR: MLflow server not reachable at {args.tracking_uri}. "
              "Run 'make mlflow-up' first.", file=sys.stderr)
        return 2
    backend = gate_module.MlflowBackend(args.tracking_uri)
    registry = MlflowRegistry(args.tracking_uri)
    return promote(
        args.run_id,
        gate_fn=lambda run_id: gate_module.run_gate(run_id, backend=backend),
        registry=registry,
        log_path=args.log,
        decision_ref=args.decision_ref,
        repo_root=Path(__file__).resolve().parents[1],
    )


if __name__ == "__main__":
    raise SystemExit(main())
