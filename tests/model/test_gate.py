"""Tests of pipelines/gate.py: NO MLflow server, NO DVC, NO data/processed/ (CI-safe).

Everything runs on synthetic data (the 500-row sample written as a fake test.csv in a temporary
folder), a stand-in for MLflow (FakeBackend) and a fake test runner. The real gate would
launch `make test-data test-model`: the tests never do (no recursion).
"""

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pipelines import gate
from pipelines.gate import GateError, RunData
from pipelines.schemas import FEATURE_COLUMNS, TARGET_COLUMN

REPO_ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = {"version": 1, "accept_below": 0.18, "reject_from": 0.4}
GATE_CFG = {
    "version": 1, "positive_definition": "score >= accept_below",
    "min_recall": 0.56, "min_precision": 0.39, "min_pr_auc": 0.36, "tolerance_pr_auc": 0.015,
}  # fmt: skip
GOOD_METRICS = {
    "pr_auc": 0.5, "brier": 0.14, "recall_at_threshold": 0.7,
    "precision_at_threshold": 0.5, "f1_at_threshold": 0.58,
}  # fmt: skip
PASSING_TESTS = {"passed": True, "returncode": 0, "command": "make test-data test-model"}
FAILING_TESTS = {"passed": False, "returncode": 2, "command": "make test-data test-model"}
NO_PRODUCTION = {"state": "absent", "version": None, "run_id": None, "pr_auc": None,
                 "test_set_sha256": None}  # fmt: skip
DUMMY_PRODUCTION = {**NO_PRODUCTION, "state": "dummy", "version": "1"}


def real_production(pr_auc=0.5, sha="same", version="2"):
    return {"state": "real", "version": version, "run_id": "prod-run", "pr_auc": pr_auc,
            "test_set_sha256": sha}  # fmt: skip


def by_name(conditions):
    return {c.name: c for c in conditions}


# --- configuration ---------------------------------------------------------------------------------


def write_config(folder: Path, thresholds=None, gate_cfg=None) -> tuple[Path, Path]:
    t, g = folder / "thresholds.yaml", folder / "gate.yaml"
    t.write_text(yaml.safe_dump(thresholds if thresholds is not None else THRESHOLDS))
    g.write_text(yaml.safe_dump(gate_cfg if gate_cfg is not None else GATE_CFG))
    return t, g


def test_valid_configuration_is_loaded(tmp_path):
    thresholds, cfg = gate.load_config(*write_config(tmp_path))
    assert thresholds == {"accept_below": 0.18, "reject_from": 0.4}
    assert cfg == {k: GATE_CFG[k] for k in gate.GATE_NUMERIC_KEYS}


def test_the_real_configuration_files_are_valid():
    """configs/*.yaml as written by step 4 and made strict by step 6."""
    thresholds, cfg = gate.load_config(
        REPO_ROOT / "configs" / "thresholds.yaml", REPO_ROOT / "configs" / "gate.yaml"
    )
    assert 0 < thresholds["accept_below"] < thresholds["reject_from"] < 1
    assert all(value is not None for value in cfg.values())


@pytest.mark.parametrize("key", gate.GATE_NUMERIC_KEYS)
def test_null_value_in_gate_yaml_is_refused(tmp_path, key):
    cfg = {**GATE_CFG, key: None}
    with pytest.raises(GateError, match=f"'{key}' is null"):
        gate.load_config(*write_config(tmp_path, gate_cfg=cfg))


@pytest.mark.parametrize("key", [*gate.GATE_NUMERIC_KEYS, "positive_definition"])
def test_missing_key_in_gate_yaml_is_refused(tmp_path, key):
    cfg = {k: v for k, v in GATE_CFG.items() if k != key}
    with pytest.raises(GateError, match=f"missing key.*{key}"):
        gate.load_config(*write_config(tmp_path, gate_cfg=cfg))


def test_unknown_key_in_gate_yaml_is_refused(tmp_path):
    with pytest.raises(GateError, match="unknown key.*min_f1"):
        gate.load_config(*write_config(tmp_path, gate_cfg={**GATE_CFG, "min_f1": 0.5}))


def test_missing_or_unknown_key_in_thresholds_is_refused(tmp_path):
    with pytest.raises(GateError, match="missing key.*reject_from"):
        gate.load_config(*write_config(tmp_path, thresholds={"version": 1, "accept_below": 0.2}))
    with pytest.raises(GateError, match="unknown key"):
        gate.load_config(*write_config(tmp_path, thresholds={**THRESHOLDS, "extra": 1}))


@pytest.mark.parametrize(
    "definition", ["score > accept_below", "score >= reject_from", "", None, 0.18,
                   "score >= accept_below (0.30)", "score >= accept_below (0.18)"],
)  # fmt: skip
def test_wrong_positive_definition_is_refused(tmp_path, definition):
    cfg = {**GATE_CFG, "positive_definition": definition}
    with pytest.raises(GateError, match="positive_definition"):
        gate.load_config(*write_config(tmp_path, gate_cfg=cfg))


@pytest.mark.parametrize(
    ("accept", "reject"), [(0.4, 0.18), (0.3, 0.3), (0.0, 0.5), (0.2, 1.0), (-0.1, 0.5), (0.2, 1.5)]
)
def test_invalid_decision_thresholds_are_refused(tmp_path, accept, reject):
    thresholds = {"version": 1, "accept_below": accept, "reject_from": reject}
    with pytest.raises(GateError, match="0 < accept_below < reject_from < 1"):
        gate.load_config(*write_config(tmp_path, thresholds=thresholds))


def test_threshold_that_is_not_a_number_is_refused(tmp_path):
    with pytest.raises(GateError, match="must be a number"):
        gate.load_config(*write_config(tmp_path, gate_cfg={**GATE_CFG, "min_recall": "0.5"}))
    with pytest.raises(GateError, match="between 0 and 1"):
        gate.load_config(*write_config(tmp_path, gate_cfg={**GATE_CFG, "min_recall": 1.5}))


# --- the five conditions (pure) --------------------------------------------------------------------

CFG = {k: GATE_CFG[k] for k in gate.GATE_NUMERIC_KEYS}


def evaluate(metrics=None, reference=None, tests=None):
    return gate.evaluate_conditions(
        {**GOOD_METRICS, **(metrics or {})}, CFG, reference or real_production(),
        tests or PASSING_TESTS,
    )


def test_everything_passes_in_the_nominal_case():
    conditions = evaluate()
    assert [c.status for c in conditions] == ["passed"] * 5
    assert gate.decide(conditions) == "passed"


@pytest.mark.parametrize(
    ("kwargs", "failed_name"),
    [
        ({"metrics": {"pr_auc": 0.45}, "reference": real_production(0.5)}, "pr_auc_vs_production"),
        ({"metrics": {"pr_auc": 0.35}, "reference": NO_PRODUCTION}, "pr_auc_floor"),
        ({"metrics": {"recall_at_threshold": 0.55}}, "recall_at_threshold"),
        ({"metrics": {"precision_at_threshold": 0.38}}, "precision_at_threshold"),
        ({"tests": FAILING_TESTS}, "tests_green"),
    ],
)
def test_each_condition_fails_alone_and_is_named(kwargs, failed_name):
    conditions = evaluate(**kwargs)
    failed = [c.name for c in conditions if c.status == "failed"]
    assert failed == [failed_name]
    assert gate.decide(conditions) == "rejected"
    # the other conditions are not affected (skipped counts as neither passed nor failed)
    others = [c for c in conditions if c.name != failed_name]
    assert all(c.status in ("passed", "skipped") for c in others)


def test_condition_1_alone_fails_when_only_the_regression_is_too_big():
    """pr_auc 0.45 passes the floor (0.36) but is 0.05 below production (tolerance 0.015)."""
    cond = by_name(evaluate({"pr_auc": 0.45}, real_production(0.5)))
    assert cond["pr_auc_floor"].status == "passed"
    assert cond["pr_auc_vs_production"].status == "failed"


@pytest.mark.parametrize(
    ("metric", "value", "name"),
    [
        ("pr_auc", 0.36, "pr_auc_floor"),
        ("recall_at_threshold", 0.56, "recall_at_threshold"),
        ("precision_at_threshold", 0.39, "precision_at_threshold"),
    ],
)
def test_a_value_exactly_equal_to_the_threshold_passes(metric, value, name):
    cond = by_name(evaluate({metric: value}, NO_PRODUCTION))
    assert cond[name].status == "passed"


def test_condition_1_exactly_at_production_minus_tolerance_passes():
    reference = real_production(0.5)
    at_limit = 0.5 - CFG["tolerance_pr_auc"]
    assert by_name(evaluate({"pr_auc": at_limit}, reference))["pr_auc_vs_production"].status == (
        "passed"
    )
    just_below = at_limit - 1e-6
    assert by_name(evaluate({"pr_auc": just_below}, reference))["pr_auc_vs_production"].status == (
        "failed"
    )


@pytest.mark.parametrize("reference", [NO_PRODUCTION, DUMMY_PRODUCTION])
def test_condition_1_is_skipped_without_a_real_production(reference):
    condition = by_name(evaluate(reference=reference))["pr_auc_vs_production"]
    assert condition.status == "skipped"  # never "passed"
    assert "SAUTÉE" in condition.reason
    if reference["state"] == "dummy":
        assert "dummy=true" in condition.reason
    assert gate.decide(evaluate(reference=reference)) == "passed"  # skipped does not block


def test_condition_1_uses_the_tolerance_with_a_real_production():
    cond = by_name(evaluate({"pr_auc": 0.49}, real_production(0.5)))["pr_auc_vs_production"]
    assert cond.status == "passed"
    assert cond.threshold == pytest.approx(0.485)
    assert cond.comparator == ">="
    assert cond.measured == pytest.approx(0.49)


def test_dummy_production_never_has_a_threshold_or_a_pass():
    cond = by_name(evaluate({"pr_auc": 0.01}, DUMMY_PRODUCTION))["pr_auc_vs_production"]
    assert cond.status == "skipped" and cond.threshold is None


# --- candidate and reference preconditions (pure) -------------------------------------------------


def candidate(**overrides) -> RunData:
    base = {
        "run_id": "run-1",
        "params": {"accept_below": "0.18", "reject_from": "0.4", "model_type": "logistic_regression"},
        "tags": {"test_set_sha256": "abc"},
        "metrics": {"cv_pr_auc": 0.5},
    }
    base.update(overrides)
    return RunData(**base)


THRESHOLDS_ONLY = {"accept_below": 0.18, "reject_from": 0.4}


def test_a_fresh_candidate_is_accepted():
    gate.check_candidate(candidate(), THRESHOLDS_ONLY, "abc")


def test_candidate_with_a_gate_status_is_refused():
    run = candidate(tags={"test_set_sha256": "abc", "gate_status": "rejected"})
    with pytest.raises(GateError, match="already evaluated"):
        gate.check_candidate(run, THRESHOLDS_ONLY, "abc")


@pytest.mark.parametrize("metric", gate.CONTRACT_METRICS)
def test_candidate_with_gate_metrics_is_refused(metric):
    run = candidate(metrics={"cv_pr_auc": 0.5, metric: 0.3})
    with pytest.raises(GateError, match="ONCE per candidate"):
        gate.check_candidate(run, THRESHOLDS_ONLY, "abc")


def test_cv_metrics_are_not_gate_metrics():
    run = candidate(metrics={"cv_pr_auc": 0.5, "cv_brier": 0.1, "cv_recall_at_threshold": 0.6})
    gate.check_candidate(run, THRESHOLDS_ONLY, "abc")


def test_candidate_trained_with_other_thresholds_is_refused():
    run = candidate(params={"accept_below": "0.30", "reject_from": "0.4"})
    with pytest.raises(GateError, match="retrain with the current thresholds"):
        gate.check_candidate(run, THRESHOLDS_ONLY, "abc")


def test_candidate_without_threshold_params_is_refused():
    with pytest.raises(GateError, match="missing"):
        gate.check_candidate(candidate(params={}), THRESHOLDS_ONLY, "abc")


@pytest.mark.parametrize("tag", [None, "unavailable", "other"])
def test_candidate_measured_against_another_test_file_is_refused(tag):
    tags = {} if tag is None else {"test_set_sha256": tag}
    with pytest.raises(GateError, match="not the fixed test set"):
        gate.check_candidate(candidate(tags=tags), THRESHOLDS_ONLY, "abc")


def test_reference_on_another_test_set_is_an_error_not_a_comparison():
    with pytest.raises(GateError, match="another test set"):
        gate.check_reference(real_production(sha="other"), "same")


def test_reference_without_pr_auc_is_an_error():
    with pytest.raises(GateError, match="no metric 'pr_auc'"):
        gate.check_reference(real_production(pr_auc=None), "same")


def test_matching_reference_dummy_and_absent_are_accepted():
    gate.check_reference(real_production(), "same")
    gate.check_reference(DUMMY_PRODUCTION, "whatever")
    gate.check_reference(NO_PRODUCTION, "whatever")


# --- metrics ---------------------------------------------------------------------------------------


def test_threshold_metrics_use_score_greater_or_equal_to_accept_below():
    y = [0, 0, 1, 1]
    score = [0.1, 0.18, 0.18, 0.9]  # 0.18 counts as positive (decision #16)
    metrics = gate.compute_test_metrics(y, score, 0.18)
    assert metrics["recall_at_threshold"] == pytest.approx(1.0)
    assert metrics["precision_at_threshold"] == pytest.approx(2 / 3)
    assert metrics["f1_at_threshold"] == pytest.approx(0.8)
    assert set(metrics) == set(gate.CONTRACT_METRICS)


# --- the whole gate on synthetic data -------------------------------------------------------------


class FixedModel:
    """Stand-in for the Pipeline: fixed scores, checks the input it receives."""

    def __init__(self, scores):
        self.scores, self.calls = np.asarray(scores, dtype=float), 0

    def predict_proba(self, X):
        self.calls += 1
        assert list(X.columns) == FEATURE_COLUMNS  # 21 columns, no ID, no target
        assert len(X) == len(self.scores)
        return np.column_stack([1 - self.scores, self.scores])


class FakeBackend:
    def __init__(self, run, scores, reference=NO_PRODUCTION):
        self.run, self.model, self.reference = run, FixedModel(scores), reference
        self.logged = []

    def get_run(self, run_id):
        return copy.deepcopy(self.run)

    @staticmethod
    def model_uri_of(run):
        return "models:/m-synthetic"

    def load_model(self, uri):
        return self.model

    def production_reference(self):
        return self.reference

    def log_results(self, run_id, metrics, status, artifacts):
        self.logged.append({"metrics": metrics, "status": status,
                            "artifacts": [Path(a).name for a in artifacts]})  # fmt: skip
        self.run.metrics.update(metrics)
        self.run.tags["gate_status"] = status


@pytest.fixture
def workspace(tmp_path, sample):
    """Config files, a synthetic test.csv (the sample) and the matching candidate run."""
    thresholds, gate_yaml = write_config(tmp_path)
    test_csv = tmp_path / "test.csv"
    sample.to_csv(test_csv, index=False, lineterminator="\n")
    sha = gate.sha256_hex(test_csv.read_bytes())
    run = RunData(
        "run-1",
        {"accept_below": "0.18", "reject_from": "0.4", "model_type": "logistic_regression"},
        {"test_set_sha256": sha, "git_commit": "abc1234"}, {"cv_pr_auc": 0.5},
    )
    return {
        "thresholds": thresholds, "gate": gate_yaml, "test": test_csv, "sha": sha, "run": run,
        "y": sample[TARGET_COLUMN].to_numpy(), "reports": tmp_path / "reports",
    }


def good_scores(y):
    return np.where(y == 1, 0.6, 0.05)  # positives exactly the defaults: recall = precision = 1


def run(workspace, scores, reference=NO_PRODUCTION, tests=PASSING_TESTS, backend=None):
    backend = backend or FakeBackend(workspace["run"], scores, reference)
    result = gate.run_gate(
        "run-1", backend=backend, thresholds_path=workspace["thresholds"],
        gate_path=workspace["gate"], test_path=workspace["test"],
        report_dir=workspace["reports"], test_runner=lambda: tests, commit="deadbee",
    )  # fmt: skip
    return result, backend


def test_good_candidate_passes_and_condition_1_is_skipped(workspace):
    result, backend = run(workspace, good_scores(workspace["y"]), DUMMY_PRODUCTION)
    assert result.status == "passed" and result.exit_code == 0
    statuses = {c.number: c.status for c in result.conditions}
    assert statuses == {1: "skipped", 2: "passed", 3: "passed", 4: "passed", 5: "passed"}
    assert backend.logged[0]["status"] == "passed"
    assert set(backend.logged[0]["metrics"]) == set(gate.CONTRACT_METRICS)
    assert backend.logged[0]["artifacts"] == ["gate_report.json", "gate_report.md"]


def test_the_test_set_is_predicted_exactly_once(workspace):
    _result, backend = run(workspace, good_scores(workspace["y"]))
    assert backend.model.calls == 1
    # a second evaluation of the same candidate is refused (it now carries gate_status + metrics)
    with pytest.raises(GateError, match="already evaluated"):
        run(workspace, good_scores(workspace["y"]), backend=backend)
    assert backend.model.calls == 1


def test_candidate_without_information_is_rejected_with_named_conditions(workspace):
    constant = np.full(len(workspace["y"]), 0.22)  # no information: everybody is "positive"
    result, backend = run(workspace, constant, DUMMY_PRODUCTION)
    assert result.status == "rejected" and result.exit_code == 1
    failed = {c.number for c in result.failed()}
    assert {2, 4} <= failed  # PR-AUC and precision
    assert 3 not in failed  # recall is 1.0
    assert result.conditions[0].status == "skipped"
    markdown = (workspace["reports"] / "gate_report.md").read_text(encoding="utf-8")
    assert "GATE ÉCHOUÉE" in markdown
    for condition in result.failed():
        assert condition.label in markdown
        assert f"{condition.measured:.6f}" in markdown
    assert backend.logged[0]["status"] == "rejected"


def test_failing_tests_alone_reject_the_candidate(workspace):
    result, _ = run(workspace, good_scores(workspace["y"]), tests=FAILING_TESTS)
    assert result.status == "rejected"
    assert [c.number for c in result.failed()] == [5]


def test_real_production_is_compared_with_tolerance(workspace):
    y = workspace["y"]
    ok, _ = run(workspace, good_scores(y), real_production(0.99, workspace["sha"]))
    assert ok.conditions[0].status == "passed"  # candidate pr_auc is 1.0
    workspace["run"].tags.pop("gate_status", None)
    workspace["run"].metrics = {"cv_pr_auc": 0.5}
    # reference above what the candidate reaches by more than the tolerance
    degraded = np.where(y == 1, 0.6, 0.05)
    degraded[:5] = 0.9  # a few false positives: pr_auc < 1
    result, _ = run(workspace, degraded, real_production(1.0, workspace["sha"]))
    assert result.conditions[0].status == "failed"
    assert result.status == "rejected"


def test_production_measured_on_another_test_is_an_error(workspace):
    with pytest.raises(GateError, match="another test set"):
        run(workspace, good_scores(workspace["y"]), real_production(0.5, "another-sha"))


def test_production_without_pr_auc_is_an_error(workspace):
    with pytest.raises(GateError, match="pr_auc"):
        run(workspace, good_scores(workspace["y"]), real_production(None, workspace["sha"]))


def test_candidate_with_another_test_sha_is_refused_before_any_prediction(workspace):
    workspace["run"].tags["test_set_sha256"] = "not-the-fixed-test"
    backend = FakeBackend(workspace["run"], good_scores(workspace["y"]))
    with pytest.raises(GateError, match="not the fixed test set"):
        run(workspace, None, backend=backend)
    assert backend.model.calls == 0 and not backend.logged


def test_missing_test_file_is_an_error(workspace):
    workspace["test"].unlink()
    with pytest.raises(GateError, match="not found"):
        run(workspace, good_scores(workspace["y"]))


def test_invalid_predictions_are_an_error_not_a_pass(workspace):
    bad = np.full(len(workspace["y"]), np.nan)
    with pytest.raises(GateError, match="NaN"):
        run(workspace, bad)


def test_configuration_error_stops_everything_before_any_run_is_read(workspace):
    workspace["gate"].write_text(yaml.safe_dump({**GATE_CFG, "min_recall": None}))
    backend = FakeBackend(workspace["run"], good_scores(workspace["y"]))
    with pytest.raises(GateError, match="null"):
        run(workspace, None, backend=backend)
    assert backend.model.calls == 0 and not backend.logged


def test_gate_refuses_to_run_inside_the_tests_it_launches(workspace, monkeypatch):
    monkeypatch.setenv(gate.RECURSION_ENV, "1")
    with pytest.raises(GateError, match="recursion"):
        run(workspace, good_scores(workspace["y"]))


def test_test_suites_are_run_with_the_recursion_guard(monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"], seen["env"] = command, kwargs["env"]

        class Done:
            returncode, stdout, stderr = 0, "3 passed", ""

        return Done()

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    outcome = gate.run_test_suites()
    assert seen["command"] == ["make", "test-data", "test-model"]
    assert seen["env"][gate.RECURSION_ENV] == "1"
    assert outcome["passed"] is True and outcome["returncode"] == 0


def test_test_suites_unreachable_is_an_error(monkeypatch):
    def boom(*args, **kwargs):
        raise FileNotFoundError("make")

    monkeypatch.setattr(gate.subprocess, "run", boom)
    with pytest.raises(GateError, match="cannot run the tests"):
        gate.run_test_suites()


# --- output files and exit codes ---------------------------------------------------------------------


def test_gate_report_json_has_the_expected_fields(workspace):
    result, _ = run(workspace, np.full(len(workspace["y"]), 0.22), DUMMY_PRODUCTION)
    report = json.loads((workspace["reports"] / "gate_report.json").read_text(encoding="utf-8"))
    for key in ("run_id", "model_uri", "created_at", "git_commit", "test_set_sha256",
                "decision_thresholds", "gate_config", "conditions", "status", "test_metrics"):
        assert key in report, key  # fmt: skip
    assert report["run_id"] == "run-1" and report["git_commit"] == "deadbee"
    assert report["test_set_sha256"] == workspace["sha"]
    assert report["decision_thresholds"] == THRESHOLDS_ONLY
    assert len(report["conditions"]) == 5
    assert [c["number"] for c in report["conditions"]] == [1, 2, 3, 4, 5]
    for entry in report["conditions"]:
        assert set(entry) >= {"number", "name", "measured", "threshold", "comparator",
                              "status", "reason"}  # fmt: skip
        assert entry["status"] in ("passed", "failed", "skipped")
    assert report["conditions"][0]["status"] == "skipped"
    assert report == result.report


def test_gate_report_markdown_is_in_french_and_names_skipped_conditions(workspace):
    run(workspace, good_scores(workspace["y"]), DUMMY_PRODUCTION)
    markdown = (workspace["reports"] / "gate_report.md").read_text(encoding="utf-8")
    assert "GATE RÉUSSIE" in markdown and "Conditions sautées" in markdown
    assert "SAUTÉE" in markdown
    assert re.search(r"PR-AUC : \d\.\d{6}", markdown)  # six decimals


def test_exit_codes_0_1_2_of_the_command_line(workspace, monkeypatch, tmp_path, capsys):
    """0 passed, 1 rejected, 2 error: through main(), with the MLflow part replaced."""
    scores = {"value": good_scores(workspace["y"])}
    monkeypatch.setattr(gate, "server_is_up", lambda uri: True)

    def build(uri):
        workspace["run"].tags.pop("gate_status", None)
        workspace["run"].metrics = {"cv_pr_auc": 0.5}
        return FakeBackend(workspace["run"], scores["value"], DUMMY_PRODUCTION)

    monkeypatch.setattr(gate, "MlflowBackend", build)
    monkeypatch.setattr(gate, "run_test_suites", lambda: PASSING_TESTS)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    for name in ("thresholds", "gate"):
        shutil_copy(workspace[name], tmp_path / "configs" / f"{name}.yaml")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    shutil_copy(workspace["test"], tmp_path / "data" / "processed" / "test.csv")
    argv = ["--run-id", "run-1", "--report-dir", str(tmp_path / "out")]

    assert gate.main(argv) == 0
    scores["value"] = np.full(len(workspace["y"]), 0.22)
    assert gate.main(argv) == 1
    (tmp_path / "configs" / "gate.yaml").write_text(yaml.safe_dump({**GATE_CFG, "min_pr_auc": None}))
    assert gate.main(argv) == 2
    assert "GATE ERROR" in capsys.readouterr().err


def shutil_copy(source, target):
    Path(target).write_bytes(Path(source).read_bytes())


# --- static checks: the test file is read once, only by the gate -----------------------------------


def test_gate_reads_the_test_file_once():
    source = (REPO_ROOT / "pipelines" / "gate.py").read_text(encoding="utf-8")
    assert source.count("test_path.read_bytes()") == 1
    assert source.count("read_csv(") == 1  # parsed from those same bytes, not from the disk
    assert "read_csv(test_path" not in source


def test_gate_never_writes_configuration_files():
    source = (REPO_ROOT / "pipelines" / "gate.py").read_text(encoding="utf-8")
    assert "write_text" in source  # reports only
    assert "yaml.dump" not in source and "safe_dump" not in source


def test_gate_report_values_are_finite_numbers(workspace):
    result, _ = run(workspace, good_scores(workspace["y"]))
    assert all(math.isfinite(v) for v in result.metrics.values())


def test_a_dataframe_with_extra_columns_is_still_given_21_columns(workspace, sample):
    assert "ID" in pd.read_csv(workspace["test"]).columns  # the file has ID ...
    run(workspace, good_scores(workspace["y"]))  # ... and FixedModel asserts it never reaches it


# --- step 6: verdict already written, metrics file, --report-only -----------------------------------


def evaluated(workspace, scores=None, reference=DUMMY_PRODUCTION):
    """A run the gate already evaluated, with its report, as promote.py would find them."""
    scores = good_scores(workspace["y"]) if scores is None else scores
    result, backend = run(workspace, scores, reference)
    return result, backend.run


def test_never_evaluated_run_has_no_existing_verdict(workspace):
    assert gate.existing_verdict(workspace["run"], None) is None


def test_existing_passed_verdict_is_rebuilt_from_its_report(workspace):
    result, evaluated_run = evaluated(workspace)
    again = gate.existing_verdict(evaluated_run, result.report)
    assert again.status == "passed" and again.exit_code == 0
    assert [c.status for c in again.conditions] == [c.status for c in result.conditions]
    assert again.metrics == result.metrics


def test_existing_rejected_verdict_is_rebuilt_and_still_rejected(workspace):
    constant = np.full(len(workspace["y"]), 0.22)
    result, evaluated_run = evaluated(workspace, constant)
    again = gate.existing_verdict(evaluated_run, result.report)
    assert again.status == "rejected" and again.failed()


def test_existing_verdict_without_report_is_an_error(workspace):
    _result, evaluated_run = evaluated(workspace)
    with pytest.raises(GateError, match="gate_report.json is missing"):
        gate.existing_verdict(evaluated_run, None)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r, run_: r.update(run_id="another-run"), "report is about run"),
        (lambda r, run_: r.update(test_set_sha256="other"), "test_set_sha256"),
        (lambda r, run_: r.update(status="rejected"), "report status"),
        (lambda r, run_: r.update(positive_definition="score > accept_below"),
         "positive_definition"),
        (lambda r, run_: r["conditions"][1].update(status="failed"),
         "status passed but a condition failed"),
        (lambda r, run_: run_.tags.update(gate_status="rejected"), "report status"),
    ],
)  # fmt: skip
def test_inconsistent_existing_verdict_is_refused(workspace, change, message):
    result, evaluated_run = evaluated(workspace)
    report = copy.deepcopy(result.report)
    change(report, evaluated_run)
    with pytest.raises(GateError, match=message):
        gate.existing_verdict(evaluated_run, report)


def test_rejected_tag_with_no_failed_condition_is_refused(workspace):
    result, evaluated_run = evaluated(workspace)
    evaluated_run.tags["gate_status"] = "rejected"
    report = copy.deepcopy(result.report)
    report["status"] = "rejected"
    with pytest.raises(GateError, match="no condition failed"):
        gate.existing_verdict(evaluated_run, report)


def test_gate_metrics_file_is_deterministic_and_holds_no_date_or_run_id(workspace, tmp_path):
    first, _ = evaluated(workspace)
    content = gate.gate_metrics(first)
    assert set(content) == {"status", "test_metrics", "conditions"}
    text = json.dumps(content)
    for volatile in ("run-1", "deadbee", "created_at", "T0", "T1", "T2"):
        assert volatile not in text
    workspace["run"].tags.pop("gate_status", None)  # same candidate evaluated again
    workspace["run"].metrics = {"cv_pr_auc": 0.5}
    second, _ = evaluated(workspace)
    gate.write_gate_metrics(first, tmp_path / "a" / "m.json")
    gate.write_gate_metrics(second, tmp_path / "b" / "m.json")
    assert (tmp_path / "a" / "m.json").read_bytes() == (tmp_path / "b" / "m.json").read_bytes()


def test_run_id_is_read_from_the_run_info_file(tmp_path):
    info = tmp_path / "last.json"
    info.write_text(json.dumps({"run_id": "abc123", "created_at": "x"}), encoding="utf-8")
    assert gate.read_run_id(info) == "abc123"
    with pytest.raises(GateError, match="make pipeline"):
        gate.read_run_id(tmp_path / "absent.json")


def cli_workspace(workspace, monkeypatch, tmp_path, scores):
    monkeypatch.setattr(gate, "server_is_up", lambda uri: True)

    def build(uri):
        workspace["run"].tags.pop("gate_status", None)
        workspace["run"].metrics = {"cv_pr_auc": 0.5}
        return FakeBackend(workspace["run"], scores["value"], DUMMY_PRODUCTION)

    monkeypatch.setattr(gate, "MlflowBackend", build)
    monkeypatch.setattr(gate, "run_test_suites", lambda: PASSING_TESTS)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    for name in ("thresholds", "gate"):
        shutil_copy(workspace[name], tmp_path / "configs" / f"{name}.yaml")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    shutil_copy(workspace["test"], tmp_path / "data" / "processed" / "test.csv")
    (tmp_path / "last.json").write_text(json.dumps({"run_id": "run-1"}), encoding="utf-8")


def test_report_only_exits_0_even_for_a_rejected_candidate(
    workspace, monkeypatch, tmp_path, capsys
):
    scores = {"value": np.full(len(workspace["y"]), 0.22)}  # no information: rejected
    cli_workspace(workspace, monkeypatch, tmp_path, scores)
    base = ["--run-info", "last.json", "--report-dir", str(tmp_path / "out")]
    assert gate.main(base) == 1  # without the option: the usual code 1
    assert gate.main([*base, "--report-only", "--metrics-out", "m.json"]) == 0
    assert json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["status"] == "rejected"
    assert "verdict REJECTED" in capsys.readouterr().out


def test_report_only_still_exits_2_when_nothing_was_evaluated(
    workspace, monkeypatch, tmp_path, capsys
):
    scores = {"value": good_scores(workspace["y"])}
    cli_workspace(workspace, monkeypatch, tmp_path, scores)
    (tmp_path / "data" / "processed" / "test.csv").write_text("broken", encoding="utf-8")
    code = gate.main(["--run-info", "last.json", "--report-only", "--metrics-out", "m.json"])
    assert code == 2 and not (tmp_path / "m.json").exists()
    assert "GATE ERROR" in capsys.readouterr().err


def test_command_line_needs_exactly_one_of_run_id_and_run_info():
    for argv in ([], ["--run-id", "a", "--run-info", "b.json"]):
        with pytest.raises(SystemExit) as stop:
            gate.main(argv)
        assert stop.value.code == 2
