"""Retraining chain of a scenario (step 9, person A): train + simulated feedback -> gate -> audit -> card.

The chain re-uses the code of the main pipeline (train, reference, gate, audit, model card,
promote) through their command lines, with ONE folder per scenario: everything is written in
`reports/retrain/<scenario>/` (the outputs tracked by DVC, `reports/gate_report.*`,
`reports/model_card.md`, `data/processed/*`... are never touched, so `dvc status` stays clean).

    python -m pipelines.retrain cv  --scenario degraded     # estimate by cross-validation, no MLflow
    python -m pipelines.retrain run --scenario promotion --expect passed

`cv`: out-of-fold metrics of the retraining set (same model type and hyperparameters as the
pipeline), compared with the ones of the pipeline. It reads neither the fixed test set nor MLflow.
Use it BEFORE the gate to check that a degraded scenario is strong enough (the scenario
parameter may be adjusted on person B's side, never the gate).

`run`, in this order, and it stops at the first failure:
    1. reference_distribution.json computed ON THE RETRAINING SET (what the model learns);
    2. training on retrain_<scenario>.csv (seed 42, hyperparameters of params.yaml), one MLflow
       run with the tags scenario, simulated_feedback=true, feedback_sha256, replay_log_sha256,
       retrain_set_sha256, n_feedback_rows, n_label_differences;
    3. the gate, ONCE, on the same fixed test set (condition 1 against the real production);
    4. rejected: the acceptance log gets a "rejetée" row through scripts/promote.py, NOTHING is
       registered, no alias is touched; passed: fairness audit, then the model card (with the
       context of simulated feedback, filled from the manifest).
It never promotes: `make promote SCENARIO=<name>` does (staging only), then person B releases.

--expect passed|rejected|any: exit 0 only if the verdict is the expected one (`any`: always 0).
The verdict is a RESULT: a rejected nominal candidate is not run again to get another answer.

Exit code: 0 as expected; 1 verdict different from --expect; 2 error (missing file, MLflow, step).
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPORTS_ROOT = Path("reports/retrain")
DATA_ROOT = Path("data/feedback")
TRAIN_BASELINE = Path("reports/train_metrics.json")


class ChainError(RuntimeError):
    """A step of the chain failed (the message says which)."""


def scenario_dir(scenario: str, root: Path = REPORTS_ROOT) -> Path:
    if not scenario or "/" in scenario or scenario.startswith("."):
        raise ChainError(f"invalid scenario name {scenario!r}")
    return Path(root) / scenario


def default_steps() -> SimpleNamespace:
    """The real command lines (imported late: the tests give fakes instead)."""
    from pipelines import fairness_audit, gate, model_card, reference, train
    from scripts import promote

    return SimpleNamespace(
        reference=reference.main, train=train.main, gate=gate.main,
        audit=fairness_audit.main, card=model_card.main, promote=promote.main,
        server_is_up=gate.server_is_up,
    )  # fmt: skip


def read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ChainError(f"cannot read the manifest {path}: {exc}") from exc
    if manifest.get("simulated_feedback") is not True:
        raise ChainError(f"{path}: not a manifest of simulated feedback")
    return manifest


def tag_arguments(manifest: dict) -> list[str]:
    """`--extra-tag` arguments of the run (the names are the ones of the mission)."""
    tags = {
        "scenario": manifest["scenario"],
        "simulated_feedback": "true",
        "feedback_sha256": manifest["feedback_csv_sha256"],
        "replay_log_sha256": manifest["replay_log_sha256"],
        "retrain_set_sha256": manifest["retrain_set_sha256"],
        "n_feedback_rows": manifest["n_feedback_rows_kept"],
        "n_label_differences": manifest["n_label_differences"],
    }
    return [item for key, value in tags.items() for item in ("--extra-tag", f"{key}={value}")]


def run_chain(
    scenario: str, retrain_csv: Path, manifest_path: Path, *, expect: str = "any",
    steps: SimpleNamespace | None = None, tracking_uri: str = "http://localhost:5000",
    out: Path | None = None,
) -> int:  # fmt: skip
    """Execute the chain. Returns the exit code described in the module docstring."""
    steps = steps or default_steps()
    out = Path(out) if out else scenario_dir(scenario)
    retrain_csv, manifest_path = Path(retrain_csv), Path(manifest_path)
    for path in (retrain_csv, manifest_path):
        if not path.is_file():
            raise ChainError(f"{path} not found: run 'make retrain-set SCENARIO={scenario}' first")
    manifest = read_manifest(manifest_path)
    if manifest["scenario"] != scenario:
        raise ChainError(f"the manifest is about scenario {manifest['scenario']!r}, not {scenario!r}")
    if not steps.server_is_up(tracking_uri):
        raise ChainError(f"MLflow server not reachable at {tracking_uri}: run 'make mlflow-up'")
    out.mkdir(parents=True, exist_ok=True)
    run_info = out / "last_train_run.json"
    print(f"== Scenario {scenario}: SIMULATED feedback, {manifest['n_feedback_rows_kept']} rows, "
          f"{manifest['n_label_differences']} label difference(s) ==")
    print(f"== All reports go to {out}/ (nothing tracked by DVC is written) ==")

    def step(name: str, function, argv: list[str], allowed: tuple = (0,)) -> int:
        print(f"\n-- {name}")
        code = function([str(a) for a in argv])
        if code not in allowed:
            raise ChainError(f"step '{name}' failed (exit code {code})")
        return code

    reference_path = out / "reference_distribution.json"
    step("reference_distribution of the RETRAINING set", steps.reference, [
        "--train", retrain_csv, "--output", reference_path,
        "--source", f"retraining set of scenario {scenario} (train + simulated feedback)",
    ])  # fmt: skip
    step("training", steps.train, [
        "--train-file", retrain_csv, "--reference", reference_path, "--report-dir", out,
        "--metrics-out", out / "train_metrics.json", "--run-info", run_info,
        "--run-name", f"retrain-{scenario}", "--tracking-uri", tracking_uri,
        *tag_arguments(manifest),
    ])  # fmt: skip
    verdict_code = step("quality gate (one evaluation, fixed test set)", steps.gate, [
        "--run-info", run_info, "--report-dir", out, "--metrics-out", out / "gate_metrics.json",
        "--tracking-uri", tracking_uri,
    ], allowed=(0, 1))  # fmt: skip
    verdict = "passed" if verdict_code == 0 else "rejected"
    run_id = json.loads(run_info.read_text(encoding="utf-8"))["run_id"]

    if verdict == "rejected":
        step("acceptance log (rejected: nothing is registered)", steps.promote, [
            "--run-info", run_info, "--tracking-uri", tracking_uri, "--decision-ref",
            f"étape 9 : {scenario}",
        ], allowed=(1,))  # fmt: skip
        print(f"\nRESULT: candidate {run_id} REJECTED by the gate. Registry untouched. "
              f"Proof: run tagged gate_status=rejected + {out / 'gate_report.json'}")
    else:
        step("fairness audit (descriptive)", steps.audit, [
            "--run-info", run_info, "--gate-metrics", out / "gate_metrics.json",
            "--table", out / "fairness_table.csv", "--report", out / "fairness_report.md",
            "--tracking-uri", tracking_uri,
        ])  # fmt: skip
        step("model card (context of simulated feedback)", steps.card, [
            "--gate-metrics", out / "gate_metrics.json", "--gate-report", out / "gate_report.json",
            "--train-metrics", out / "train_metrics.json",
            "--calibration-report", out / "calibration_report.json",
            "--table", out / "fairness_table.csv", "--output", out / "model_card.md",
            "--retrain-manifest", manifest_path,
        ])  # fmt: skip
        print(f"\nRESULT: candidate {run_id} PASSED the gate (not promoted yet). Next: "
              f"make promote SCENARIO={scenario}   (run {run_id}, alias staging only)")
    if expect != "any" and expect != verdict:
        print(f"UNEXPECTED VERDICT: expected {expect}, got {verdict}. Report it as it is: do not "
              "run the candidate again to get another answer.", file=sys.stderr)
        return 1
    return 0


def cv_estimate(
    scenario: str, retrain_csv: Path, out: Path | None = None, baseline: Path = TRAIN_BASELINE
) -> dict:  # fmt: skip
    """Out-of-fold metrics of the retraining set vs the pipeline's. No MLflow, no fixed test set."""
    from pipelines import train

    csv_path = Path(retrain_csv)
    if not csv_path.is_file():
        raise ChainError(f"{csv_path} not found: run 'make retrain-set SCENARIO={scenario}' first")
    model_type = train.load_model_type()
    result = train.train_reference(
        train.DATA_DIR, train.SEED, train.THRESHOLDS_PATH, model_type=model_type,
        train_file=csv_path,
    )  # fmt: skip
    reference = None
    if Path(baseline).is_file():
        reference = json.loads(Path(baseline).read_text(encoding="utf-8"))
    rows = {}
    print(f"Out-of-fold metrics on the retraining set of '{scenario}' ({model_type}, "
          f"{len(result.y)} rows; the fixed test set is not read):")
    for name, value in result.metrics.items():
        base = reference.get(name) if reference else None
        rows[name] = {"retrain": float(value), "pipeline": base,
                      "delta": None if base is None else float(value) - base}  # fmt: skip
        text = f"  {name}: {value:.6f}"
        if base is not None:
            text += f"   pipeline (train only) {base:.6f}   delta {value - base:+.6f}"
        print(text)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "cv_estimate.json").write_text(
            json.dumps({"scenario": scenario, "model_type": model_type, "metrics": rows},
                       indent=2) + "\n", encoding="utf-8")  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retraining chain of a scenario.")
    parser.add_argument("action", choices=["cv", "run"])
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="folder of data/feedback (retrain_<scenario>.csv and manifest)")  # fmt: skip
    parser.add_argument("--expect", choices=["passed", "rejected", "any"], default="any")
    parser.add_argument("--tracking-uri", default="http://localhost:5000")
    args = parser.parse_args(argv)
    folder = Path(args.data_root) / args.scenario
    retrain_csv = folder / f"retrain_{args.scenario}.csv"
    manifest = folder / f"retrain_{args.scenario}_manifest.json"
    try:
        if args.action == "cv":
            cv_estimate(args.scenario, retrain_csv, scenario_dir(args.scenario))
            return 0
        return run_chain(args.scenario, retrain_csv, manifest, expect=args.expect,
                         tracking_uri=args.tracking_uri)  # fmt: skip
    except ChainError as exc:
        print(f"RETRAIN: FAILED, {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
