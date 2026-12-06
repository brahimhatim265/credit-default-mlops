"""The three demos of step 5 (decision #29). One command each, see the Makefile:

    make demo-nominal      a valid candidate goes through the gate, the fairness audit and the
                           model card, then reaches `staging` (the card is mandatory, step 7)
    make demo-fail-data    an invalid data file stops the pipeline BEFORE any training
    make demo-fail-gate    a deliberately bad candidate is rejected by the gate

A demo SUCCEEDS (exit code 0) when the EXPECTED behaviour is observed, even if the gate or the
validation "failed" (that is the point of the demo). It FAILS (non-zero) when what is observed
is not what was expected. Nothing is relaxed to make a demo pass: the values of
configs/gate.yaml and configs/thresholds.yaml are read, never written.

Every demo checks that the MLflow server answers (`make mlflow-up` otherwise).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pipelines.gate import MODEL_NAME, server_is_up

EXPERIMENT = "credit-default"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
LAST_RUN = Path("reports/last_demo_run.json")  # not the one of the DVC stage `train`
GATE_REPORT = Path("reports/gate_report.json")
GATE_REPORT_MD = Path("reports/gate_report.md")
ACCEPTANCE_LOG = Path("reports/acceptance_log.md")
INVALID_FILE = Path("tests/fixtures/invalid_credit.csv")
QUALITY_REPORT = Path("reports/data_quality_report.md")
EVIDENCE = Path("evidence/step5")


def banner(title: str, shows: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{shows}\n{line}")


class Checks:
    """Collects observed vs expected, prints one line each."""

    def __init__(self):
        self.failures: list[str] = []

    def check(self, ok: bool, text: str) -> None:
        print(f"  [{'OK' if ok else 'KO'}] {text}")
        if not ok:
            self.failures.append(text)

    def finish(self, success_text: str) -> int:
        if self.failures:
            print(f"\nDEMO FAILED: the observed behaviour is not the expected one "
                  f"({len(self.failures)} check(s) KO):")
            for failure in self.failures:
                print(f"  - {failure}")
            return 1
        print(f"\nDEMO SUCCEEDED: {success_text}")
        return 0


def require_server() -> bool:
    if server_is_up(TRACKING_URI):
        return True
    print(f"ERROR: MLflow server not reachable at {TRACKING_URI}: run 'make mlflow-up' first.",
          file=sys.stderr)
    return False


def client():
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=TRACKING_URI)


def registry_state(c) -> dict:
    """Number of versions and versions behind the aliases production / staging."""
    from mlflow.exceptions import MlflowException

    versions = c.search_model_versions(f"name='{MODEL_NAME}'")
    state = {"count": len(versions), "numbers": sorted(int(v.version) for v in versions)}
    for alias in ("production", "staging"):
        try:
            state[alias] = str(c.get_model_version_by_alias(MODEL_NAME, alias).version)
        except MlflowException:
            state[alias] = None
    return state


def run_count(c) -> int:
    experiment = c.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return 0
    return len(c.search_runs([experiment.experiment_id], max_results=50000))


def train_candidate(extra: list[str], reports_dir: Path | None = None) -> str | None:
    """Run pipelines.train in a new process; returns the run id (None if it failed).

    reports_dir: where the calibration reports and train_metrics.json go (the nominal demo keeps
    them for the model card). Default: a temporary folder, so that the versioned reports/ stay
    untouched.
    """
    LAST_RUN.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        command = [sys.executable, "-m", "pipelines.train", "--report-dir",
                   str(reports_dir or temporary), "--run-info", str(LAST_RUN), *extra]
        done = subprocess.run(command, check=False)
    if done.returncode != 0 or not LAST_RUN.exists():
        return None
    return json.loads(LAST_RUN.read_text(encoding="utf-8"))["run_id"]


def run_module(module: str, *arguments: str) -> int:
    """Run `python -m <module> ...` in a new process (same environment, same tracking URI)."""
    return subprocess.run([sys.executable, "-m", module, *arguments], check=False).returncode


def promote_candidate(run_id: str) -> int:
    command = [sys.executable, "-m", "scripts.promote", "--run-id", run_id,
               "--decision-ref", "démo"]
    return subprocess.run(command, check=False).returncode


def copy_evidence(kind: str) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    for source, suffix in ((GATE_REPORT, "json"), (GATE_REPORT_MD, "md")):
        if source.exists():
            shutil.copy(source, EVIDENCE / f"gate_report_{kind}.{suffix}")
    print(f"Gate report copied to {EVIDENCE}/gate_report_{kind}.json and .md")


def read_gate_report() -> dict | None:
    if not GATE_REPORT.exists():
        return None
    return json.loads(GATE_REPORT.read_text(encoding="utf-8"))


def conditions_by_number(report: dict) -> dict:
    return {c["number"]: c for c in report["conditions"]}


def expected_condition_1(before: dict, c) -> tuple[str, str]:
    """`skipped` while production is absent or the dummy; otherwise an evaluated condition."""
    production = before["production"]
    if production is None:
        return "skipped", "no production version"
    tags = c.get_model_version(MODEL_NAME, production).tags
    if tags.get("dummy") == "true":
        return "skipped", f"production v{production} is the dummy model (dummy=true)"
    return "evaluated", f"production v{production} is a real model (compared with tolerance)"


def version_has_file(version: str, name: str) -> bool:
    """True when models:/<name>/<version>/<file> can be downloaded (file in the model folder)."""
    import mlflow.artifacts

    try:
        with tempfile.TemporaryDirectory() as folder:
            path = mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/{MODEL_NAME}/{version}/{name}", dst_path=folder
            )
            return Path(path).stat().st_size > 0
    except Exception:  # noqa: BLE001 - any failure means the file is not there
        return False


def last_log_row(run_id: str) -> str:
    if not ACCEPTANCE_LOG.exists():
        return ""
    rows = [ln for ln in ACCEPTANCE_LOG.read_text(encoding="utf-8").splitlines() if run_id in ln]
    return rows[-1] if rows else ""


# --- demo 1: nominal ------------------------------------------------------------------------------


def demo_nominal() -> int:
    banner(
        "DEMO NOMINAL: a valid candidate is promoted to staging",
        "Shows: train (new run) -> gate (condition 1 skipped while production is the dummy, "
        "conditions 2 to 5 passed) -> fairness audit -> model card -> promote.py (card "
        "mandatory) -> new version + gate_status=passed + alias staging, model_card.md and "
        "reference_distribution.json in the model folder, production untouched, row 'acceptée' "
        "in reports/acceptance_log.md.",
    )
    if not require_server():
        return 2
    c, checks = client(), Checks()
    before = registry_state(c)
    expected_1, why_1 = expected_condition_1(before, c)
    print(f"Registry before: {before}. Condition 1 expected: {expected_1} ({why_1}).\n")

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        run_id = train_candidate([], reports_dir=work)
        if run_id is None:
            print("ERROR: training failed (see above).", file=sys.stderr)
            return 1
        # Step 7: gate -> audit -> model card -> promote.py (the card is mandatory).
        gate_metrics = work / "gate_metrics.json"
        steps = {
            "gate": run_module("pipelines.gate", "--run-id", run_id, "--report-only",
                               "--metrics-out", str(gate_metrics)),
            "audit": run_module("pipelines.fairness_audit", "--run-id", run_id,
                                "--gate-metrics", str(gate_metrics)),
            "model card": run_module("pipelines.model_card", "--gate-metrics", str(gate_metrics),
                                     "--train-metrics", str(work / "train_metrics.json"),
                                     "--calibration-report", str(work / "calibration_report.json")),
        }  # fmt: skip
        code = promote_candidate(run_id)
    after = registry_state(c)
    report = read_gate_report()

    print("\nChecks:")
    for step, step_code in steps.items():
        checks.check(step_code == 0, f"{step} exit code is 0 (got {step_code})")
    checks.check(code == 0, f"promote.py exit code is 0 (got {code})")
    checks.check(Path("reports/fairness_table.csv").is_file() and Path(
        "reports/model_card.md").is_file(), "fairness table and model card written in reports/")
    checks.check(report is not None and report["status"] == "passed", "gate status is passed")
    if report is not None:
        cond = conditions_by_number(report)
        if expected_1 == "skipped":
            checks.check(cond[1]["status"] == "skipped", "condition 1 is SKIPPED (not 'passed')")
        else:
            checks.check(cond[1]["status"] == "passed", "condition 1 passed (real production)")
        for number in (2, 3, 4, 5):
            checks.check(cond[number]["status"] == "passed", f"condition {number} passed")
        for name, value in report["test_metrics"].items():
            print(f"      test metric {name} = {value:.6f}")
    checks.check(after["count"] == before["count"] + 1,
                 f"one new version registered ({before['count']} -> {after['count']})")
    new_version = str(max(after["numbers"])) if after["numbers"] else None
    checks.check(after["staging"] == new_version, f"alias staging -> version {new_version}")
    if new_version:
        tags = c.get_model_version(MODEL_NAME, new_version).tags
        checks.check(tags.get("gate_status") == "passed", "version tag gate_status=passed")
        for name in ("model_card.md", "reference_distribution.json"):
            checks.check(version_has_file(new_version, name),
                         f"version {new_version} exposes {name} in its model folder")
    checks.check(after["production"] == before["production"],
                 f"alias production unchanged (version {before['production']})")
    run_tags = c.get_run(run_id).data.tags
    checks.check(run_tags.get("gate_status") == "passed", "run tag gate_status=passed")
    row = last_log_row(run_id)
    checks.check("acceptée" in row, "row 'acceptée' in reports/acceptance_log.md")
    copy_evidence("accepted")
    return checks.finish("candidate promoted to staging, production untouched.")


# --- demo 2: invalid data -------------------------------------------------------------------------


def tree_hash(*folders: Path) -> dict:
    """SHA256 of every file under the folders (to prove that nothing was written or changed)."""
    digests = {}
    for folder in folders:
        for path in sorted(Path(folder).rglob("*")):
            if path.is_file():
                digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def demo_fail_data() -> int:
    banner(
        "DEMO FAIL-DATA: an invalid data file stops the pipeline before any training",
        f"Shows: the preparation step on {INVALID_FILE} exits with a non-zero code, writes a "
        f"readable data-quality report ({QUALITY_REPORT}), creates NO training run and leaves "
        "data/processed/, data/audit/ and the registry unchanged.",
    )
    if not require_server():
        return 2
    c, checks = client(), Checks()
    folders = [Path("data/processed"), Path("data/audit")]
    files_before, state_before, runs_before = tree_hash(*folders), registry_state(c), run_count(c)
    QUALITY_REPORT.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as out:
        command = [
            sys.executable, "-m", "pipelines.prepare", "--raw", str(INVALID_FILE),
            "--processed-dir", str(Path(out) / "processed"),
            "--audit-dir", str(Path(out) / "audit"), "--report", str(QUALITY_REPORT),
        ]
        done = subprocess.run(command, check=False)
        leftovers = [str(p) for p in Path(out).rglob("*")]

    print("\nChecks:")
    checks.check(done.returncode != 0, f"preparation exit code is non-zero (got {done.returncode})")
    text = QUALITY_REPORT.read_text(encoding="utf-8") if QUALITY_REPORT.exists() else ""
    checks.check(bool(text), f"data-quality report written ({QUALITY_REPORT})")
    for field in ("AGE", "PAY_3"):
        checks.check(field in text, f"report names the faulty field {field}")
    checks.check(not leftovers, "nothing was written in the separate output folder")
    checks.check(tree_hash(*folders) == files_before,
                 "data/processed/ and data/audit/ unchanged (SHA256 of every file)")
    checks.check(run_count(c) == runs_before, f"no training run created ({runs_before} runs)")
    checks.check(registry_state(c) == state_before, "registry unchanged")
    if text:
        print(f"\n--- {QUALITY_REPORT} ---\n{text}")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if text:
        shutil.copy(QUALITY_REPORT, EVIDENCE / "data_quality_report_invalid.md")
    return checks.finish("invalid data refused before training, nothing overwritten.")


# --- demo 3: gate failure ---------------------------------------------------------------------------


def demo_fail_gate() -> int:
    banner(
        "DEMO FAIL-GATE: a DELIBERATELY DEGRADED candidate is rejected by the gate",
        "Shows: same path as the nominal demo (train -> gate -> promote.py), but the train labels "
        "are shuffled (seed fixed), so the model has no information. Expected: gate FAILED "
        "(at least precision and PR-AUC), condition 1 skipped while production is the dummy "
        "(not presented as passed), number of registry versions unchanged, run tagged "
        "gate_status=rejected with the artifact gate_report.json, row 'rejetée' in the log.",
    )
    if not require_server():
        return 2
    c, checks = client(), Checks()
    before = registry_state(c)
    expected_1, why_1 = expected_condition_1(before, c)
    print(f"Registry before: {before}. Condition 1 expected: {expected_1} ({why_1}).\n")

    run_id = train_candidate(["--degraded-shuffled-labels"])
    if run_id is None:
        print("ERROR: training failed (see above).", file=sys.stderr)
        return 1
    code = promote_candidate(run_id)
    after = registry_state(c)
    report = read_gate_report()

    print("\nChecks:")
    checks.check(code == 1, f"promote.py exit code is 1 = rejected (got {code})")
    checks.check(report is not None and report["status"] == "rejected", "gate status is rejected")
    if report is not None:
        cond = conditions_by_number(report)
        checks.check(cond[4]["status"] == "failed", "condition 4 (precision) FAILED")
        checks.check(cond[2]["status"] == "failed", "condition 2 (PR-AUC floor) FAILED")
        if expected_1 == "skipped":
            checks.check(cond[1]["status"] == "skipped",
                         "condition 1 is SKIPPED (production is the dummy), not 'passed'")
        for number, entry in sorted(cond.items()):
            if entry["status"] == "failed":
                print(f"      failed: condition {number} {entry['label']}: measured "
                      f"{entry['measured']:.6f}, threshold {entry['comparator']} "
                      f"{entry['threshold']:.6f}")
        for name, value in report["test_metrics"].items():
            print(f"      test metric {name} = {value:.6f}")
    checks.check(after["count"] == before["count"],
                 f"number of registry versions identical ({before['count']} -> {after['count']})")
    checks.check(after["staging"] == before["staging"] and
                 after["production"] == before["production"], "aliases staging/production unchanged")
    run = c.get_run(run_id)
    checks.check(run.data.tags.get("gate_status") == "rejected", "run tag gate_status=rejected")
    artifacts = {a.path for a in c.list_artifacts(run_id)}
    checks.check("gate_report.json" in artifacts, "artifact gate_report.json attached to the run")
    checks.check("rejetée" in last_log_row(run_id), "row 'rejetée' in reports/acceptance_log.md")
    copy_evidence("rejected")
    return checks.finish("degraded candidate rejected, nothing registered.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Demos of step 5.")
    parser.add_argument("demo", choices=["nominal", "fail-data", "fail-gate"])
    args = parser.parse_args(argv)
    return {"nominal": demo_nominal, "fail-data": demo_fail_data, "fail-gate": demo_fail_gate}[
        args.demo
    ]()


if __name__ == "__main__":
    raise SystemExit(main())
