"""Promote a candidate up to `staging` (step 5, person A). Never beyond.

Usage (from the repository root, MLflow server running: `make mlflow-up`):
    MLFLOW_TRACKING_URI=http://localhost:5000 python -m scripts.promote --run-id <run id>
    (the run id is printed by `make train` and written in reports/last_train_run.json)

    (without --run-id it reads the run id in reports/last_train_run.json: `make promote`)

What it does:
    1. needs a verdict of the quality gate (pipelines/gate.py), and there is no option to skip
       it: if the run was never evaluated, it calls the gate ITSELF; if the run was already
       evaluated (by the DVC stage `gate`), it REUSES that verdict after checking that the
       `gate_report.json` of the run is consistent (same run, same test_set_sha256, same status,
       no failed condition for a `passed` run). A rejected or inconsistent verdict is refused;
    2. gate PASSED  -> first checks the MODEL CARD (reports/model_card.md, made by `make audit`
       and `make model-card`): it must exist and match this run (same test_set_sha256, same
       model type, same test metrics), otherwise NOTHING is registered. The card is then added
       to the folder of the logged model (same method as reference_distribution.json:
       MlflowClient.log_model_artifact), so that the registered version contains `model_card.md`
       next to MLmodel and reference_distribution.json. Then it
       registers the model of the run in the registry as a NEW version of
       `credit_default_model`, tags that version `gate_status=passed` (+ git_commit,
       test_set_sha256, run_id, contract_version) and puts the alias `staging` on it;
       then checks that `models:/credit_default_model@staging` loads in a fresh process where
       only common/ is importable (what the smoke test of person B will do) and that
       model_card.md and reference_distribution.json can be downloaded by alias;
    3. gate FAILED  -> NOTHING in the registry (a rejected version is never registered): the
       proof is the run tagged `gate_status=rejected` + the artifact `gate_report.json`;
    4. in both cases a row is added to reports/acceptance_log.md.

It NEVER touches the alias `production` and never writes `previous_production_version`:
that is the job of scripts/release.py (person B).

Exit code: 0 promoted to staging; 1 rejected by the gate; 2 gate error (nothing evaluated),
           unusable existing verdict, run already registered, or model card missing or not
           matching the run (nothing registered);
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
from pipelines import model_card as card_module
from pipelines.gate import MODEL_NAME, GateError, GateResult

ALIAS = "staging"
LOG_PATH = Path("reports/acceptance_log.md")
RUN_INFO_PATH = Path("reports/last_train_run.json")
CARD_PATH = card_module.CARD_PATH
CARD_HINT = "run 'make audit' and 'make model-card' (or 'make pipeline') to produce a matching card"
REUSED = " (verdict de la gate réutilisé)"
# Step 9: tags written on the RUN by pipelines/retrain.py and copied on the registered VERSION.
SCENARIO_TAGS = (
    "scenario", "simulated_feedback", "feedback_sha256", "replay_log_sha256",
    "retrain_set_sha256", "n_feedback_rows", "n_label_differences",
)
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
    import mlflow.artifacts
    import tempfile
    sizes = []
    for name in ("model_card.md", "reference_distribution.json"):
        path = mlflow.artifacts.download_artifacts(
            artifact_uri=sys.argv[2] + "/" + name, dst_path=tempfile.mkdtemp()
        )
        sizes.append("%s=%d bytes" % (name, len(open(path, "rb").read())))
    print("fresh-process-ok", common.__file__, "p_default=%.6f" % proba[0, 1], "; ".join(sizes))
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

    def version_of_run(self, run_id: str) -> str | None:
        """Version of the registry already made from this run (None if there is none)."""
        for version in self.client.search_model_versions(f"name='{self.model_name}'"):
            if version.run_id == run_id or (version.tags or {}).get("run_id") == run_id:
                return str(version.version)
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

    def attach_model_card(self, model_uri: str, card_path: Path) -> None:
        """Add model_card.md to the folder of the logged model, BEFORE it is registered.

        Same method as reference_distribution.json (pipelines/train.py): MlflowClient.
        log_model_artifact(<model id>, file). Registering the model then copies the folder.
        """
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / card_module.CARD_FILE_NAME  # the name inside the folder
            shutil.copyfile(card_path, target)
            if model_uri.startswith("models:/m-"):  # MLflow 3 logged model: models:/<model id>
                self.client.log_model_artifact(model_uri.rsplit("/", 1)[-1], str(target))
            elif model_uri.startswith("runs:/"):  # fallback form runs:/<run id>/<path>
                run_id, _, path = model_uri[len("runs:/"):].partition("/")
                self.client.log_artifact(run_id, str(target), artifact_path=path or None)
            else:
                raise ValueError(f"cannot add a file to the model folder of {model_uri!r}")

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


# --- model card -----------------------------------------------------------------------------------


def card_problems(card_path: Path, report: dict) -> list[str]:
    """Why the model card cannot go with this run (empty list: it can). Never raises."""
    try:
        text = Path(card_path).read_text(encoding="utf-8")
    except OSError:
        return [f"{card_path} not found or unreadable"]
    return card_module.check_card_matches_run(text, report)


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
    verdict_fn=None,
    card_path: Path = CARD_PATH,
    extra_tags: dict | None = None,
) -> int:
    """Get the verdict of the gate, then (only if it passed) register + `staging`.

    gate_fn: function run_id -> GateResult (raises GateError). It is the only way to obtain a
    NEW verdict, and there is no parameter to skip it.
    verdict_fn: optional function run_id -> GateResult | None giving the verdict the gate ALREADY
    wrote for this run (None = never evaluated, so the gate is called). It raises GateError if
    that verdict is not consistent. card_path: the model card, REQUIRED for a passed gate: it
    must match the run (see card_problems). Returns the exit code.
    """
    now = (now or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M:%S")
    try:
        result = verdict_fn(run_id) if verdict_fn else None
        reused = result is not None
        if not reused:
            result = gate_fn(run_id)
    except GateError as exc:
        print(f"GATE ERROR (nothing was promoted, nothing registered): {exc}", file=sys.stderr)
        return 2
    suffix = REUSED if reused else ""
    if reused:
        print("The gate already evaluated this run: its verdict is reused (the test set is NOT "
              "read again).")

    print(gate_module.format_summary(result))
    report = result.report
    if result.status != "passed":
        append_acceptance_row(
            log_path,
            [now, model_type_text(report), run_id, "rejetée" + suffix, "— (non enregistrée)",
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

    problems = card_problems(card_path, report)
    if problems:
        print(f"ERROR: model card {card_path} refused (nothing registered, no alias touched):",
              file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(f"Fix: {CARD_HINT}.", file=sys.stderr)
        return 2
    already = registry.version_of_run(run_id)
    if already is not None:
        print(f"ERROR: run {run_id} is already registered as version {already}: nothing done "
              "(train a new candidate to get a new version).", file=sys.stderr)
        return 2
    previous_staging = registry.get_alias(ALIAS)
    tags = {
        "gate_status": "passed",
        "git_commit": report["git_commit"],
        "test_set_sha256": report["test_set_sha256"],
        "run_id": run_id,
        "contract_version": CONTRACT_VERSION,
        **(extra_tags or {}),  # step 9: scenario tags copied from the run (see SCENARIO_TAGS)
    }
    version = None
    try:
        registry.attach_model_card(report["model_uri"], card_path)  # before register: copied
        version = registry.register(report["model_uri"], run_id, tags)
        registry.set_alias(ALIAS, version)  # only `staging`: `production` is never touched here
    except Exception as exc:  # noqa: BLE001 - registry error AFTER a passed gate: say it, never hide it
        where = f"version {version} registered but alias not set" if version else "not registered"
        print(f"ERROR: the gate passed but the registry step failed ({where}): {exc}",
              file=sys.stderr)
        append_acceptance_row(
            log_path,
            [now, model_type_text(report), run_id,
             f"gate réussie{suffix} MAIS enregistrement en échec ({where})", "—", "aucune",
             decision_ref],
        )  # fmt: skip
        return 3
    print(f"\nPROMOTED: {MODEL_NAME} version {version} registered, tag gate_status=passed, "
          f"alias '{ALIAS}' set.")
    if previous_staging is not None and previous_staging != version:
        print(f"Alias '{ALIAS}' moved from version {previous_staging} to version {version}.")
    print("Alias 'production' was NOT touched (scripts/release.py, person B).")

    loads, detail = registry.verify_loads(ALIAS, Path(repo_root))
    status = "acceptée" + suffix
    code = 0
    if loads:
        print(f"Check OK: models:/{MODEL_NAME}@{ALIAS} loads in a fresh process "
              f"(only common/ importable): {detail}")
    else:
        status = f"acceptée{suffix} MAIS `staging` ne se charge pas (voir sortie du terminal)"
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
    parser.add_argument(
        "--run-id", default=None,
        help="id of the candidate run (default: the run id in --run-info)",
    )  # fmt: skip
    parser.add_argument("--run-info", type=Path, default=RUN_INFO_PATH)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", gate_module.DEFAULT_TRACKING_URI),
    )
    parser.add_argument(
        "--decision-ref", default="",
        help="optional reference of the decision (e.g. '#29'), written in the acceptance log",
    )  # fmt: skip
    parser.add_argument("--log", type=Path, default=LOG_PATH)
    parser.add_argument("--model-card", type=Path, default=CARD_PATH,
                        help="model card to attach (default: %(default)s)")  # fmt: skip
    args = parser.parse_args(argv)

    if not gate_module.server_is_up(args.tracking_uri):
        print(f"ERROR: MLflow server not reachable at {args.tracking_uri}. "
              "Run 'make mlflow-up' first.", file=sys.stderr)
        return 2
    try:
        run_id = args.run_id or gate_module.read_run_id(args.run_info)
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    backend = gate_module.MlflowBackend(args.tracking_uri)
    registry = MlflowRegistry(args.tracking_uri)

    def existing_verdict(rid: str):
        run = backend.get_run(rid)
        if "gate_status" not in run.tags:
            return None  # never evaluated: promote() calls the gate
        return gate_module.existing_verdict(run, backend.read_report(rid))

    run_tags = backend.get_run(run_id).tags
    return promote(
        run_id,
        gate_fn=lambda rid: gate_module.run_gate(rid, backend=backend),
        verdict_fn=existing_verdict,
        registry=registry,
        log_path=args.log,
        decision_ref=args.decision_ref,
        repo_root=Path(__file__).resolve().parents[1],
        card_path=args.model_card,
        extra_tags={key: run_tags[key] for key in SCENARIO_TAGS if key in run_tags},
    )


if __name__ == "__main__":
    raise SystemExit(main())
