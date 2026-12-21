"""Step 9: chain of a scenario (train + simulated feedback -> gate -> audit -> card).

No MLflow server, no DVC, no data/processed/: the steps are stand-ins that record their command
line, except one test that really trains on tests/fixtures/sample_credit.csv.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pipelines import model_card as mc
from pipelines import reference, retrain, train
from pipelines.schemas import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "tests" / "fixtures" / "sample_credit.csv"
PATH_OPTIONS = {"--output", "--report-dir", "--metrics-out", "--run-info", "--reference", "--table",
                "--report", "--gate-metrics", "--gate-report", "--train-metrics",
                "--calibration-report"}  # fmt: skip

MANIFEST = {
    "scenario": "promotion", "simulated_feedback": True, "n_train_rows": 21000,
    "n_feedback_rows_kept": 2250, "n_total_rows": 23250, "n_label_differences": 0,
    "retrain_set_sha256": "a" * 64, "feedback_csv_sha256": "b" * 64, "replay_log_sha256": "c" * 64,
}


def option(argv, name):
    return argv[argv.index(name) + 1]


class Recorder:
    """Stand-in steps: they record the command line and write what a real step would write."""

    def __init__(self, gate_code=0, fail_at=None):
        self.calls, self.gate_code, self.fail_at, self.up = [], gate_code, fail_at, True
        self.steps = SimpleNamespace(
            reference=self.make("reference"), train=self.make("train"), gate=self.make("gate"),
            audit=self.make("audit"), card=self.make("card"), promote=self.make("promote"),
            server_is_up=lambda uri: self.up,
        )  # fmt: skip

    def make(self, name):
        def call(argv):
            self.calls.append((name, argv))
            for key in PATH_OPTIONS:
                if key in argv:
                    path = Path(option(argv, key))
                    if key == "--report-dir":
                        path.mkdir(parents=True, exist_ok=True)
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"run_id": "run-123"}) if key == "--run-info" else "{}")
            if name == self.fail_at:
                return 2
            if name == "gate":
                return self.gate_code
            if name == "promote":
                return 1  # a rejected verdict: promote.py logs it and returns 1
            return 0
        return call

    @property
    def order(self):
        return [name for name, _ in self.calls]


@pytest.fixture
def scenario_files(tmp_path):
    csv_path, manifest = tmp_path / "retrain_promotion.csv", tmp_path / "manifest.json"
    csv_path.write_text("ID\n1\n")
    manifest.write_text(json.dumps(MANIFEST))
    return csv_path, manifest


def run(recorder, scenario_files, tmp_path, **kwargs):
    csv_path, manifest = scenario_files
    return retrain.run_chain("promotion", csv_path, manifest, steps=recorder.steps,
                             out=tmp_path / "reports" / "retrain" / "promotion", **kwargs)  # fmt: skip


def test_a_passed_candidate_goes_through_audit_and_card_and_is_never_promoted(scenario_files, tmp_path, capsys):
    recorder = Recorder(gate_code=0)
    assert run(recorder, scenario_files, tmp_path, expect="passed") == 0
    assert recorder.order == ["reference", "train", "gate", "audit", "card"]  # no promote
    assert "make promote SCENARIO=promotion" in capsys.readouterr().out


def test_a_rejected_candidate_is_logged_but_has_no_audit_no_card_no_registration(scenario_files, tmp_path, capsys):
    recorder = Recorder(gate_code=1)
    assert run(recorder, scenario_files, tmp_path, expect="rejected") == 0
    assert recorder.order == ["reference", "train", "gate", "promote"]  # promote.py only logs
    argv = dict(recorder.calls)["promote"]
    assert "--run-id" not in argv and "REJECTED" in capsys.readouterr().out


def test_an_unexpected_verdict_exits_1_and_says_not_to_run_again(scenario_files, tmp_path, capsys):
    assert run(Recorder(gate_code=1), scenario_files, tmp_path, expect="passed") == 1
    assert "do not run the candidate again" in capsys.readouterr().err
    assert run(Recorder(gate_code=0), scenario_files, tmp_path, expect="rejected") == 1
    assert run(Recorder(gate_code=1), scenario_files, tmp_path, expect="any") == 0


def test_every_output_goes_to_the_scenario_folder_only(scenario_files, tmp_path):
    recorder = Recorder(gate_code=0)
    run(recorder, scenario_files, tmp_path, expect="passed")
    out = tmp_path / "reports" / "retrain" / "promotion"
    for name, argv in recorder.calls:
        for key in PATH_OPTIONS & set(argv):
            assert Path(option(argv, key)).is_relative_to(out), (name, key)
    written = {p for p in tmp_path.rglob("*") if p.is_file()} - set(scenario_files) - {
        p for p in out.rglob("*")}  # fmt: skip
    assert written == set()  # nothing outside the scenario folder (nor `reports/gate_report.*`)


def test_the_training_gets_the_retraining_set_the_reference_and_the_mission_tags(scenario_files, tmp_path):
    recorder = Recorder()
    run(recorder, scenario_files, tmp_path)
    calls = dict(recorder.calls)
    out = tmp_path / "reports" / "retrain" / "promotion"
    assert option(calls["reference"], "--train") == str(scenario_files[0])  # the retraining set
    assert option(calls["reference"], "--output") == str(out / "reference_distribution.json")
    assert option(calls["train"], "--train-file") == str(scenario_files[0])
    assert option(calls["train"], "--reference") == str(out / "reference_distribution.json")
    tags = dict(item.split("=", 1) for flag, item in zip(calls["train"], calls["train"][1:], strict=False)
                if flag == "--extra-tag")  # fmt: skip
    assert tags == {
        "scenario": "promotion", "simulated_feedback": "true", "feedback_sha256": "b" * 64,
        "replay_log_sha256": "c" * 64, "retrain_set_sha256": "a" * 64,
        "n_feedback_rows": "2250", "n_label_differences": "0",
    }
    assert option(calls["card"], "--retrain-manifest") == str(scenario_files[1])
    assert "--no-mlflow" not in calls["train"]


def test_the_chain_stops_at_the_first_failing_step(scenario_files, tmp_path):
    recorder = Recorder(fail_at="train")
    with pytest.raises(retrain.ChainError, match="step 'training' failed"):
        run(recorder, scenario_files, tmp_path)
    assert recorder.order == ["reference", "train"]


def test_gate_error_code_is_not_confused_with_a_rejection(scenario_files, tmp_path):
    with pytest.raises(retrain.ChainError, match="quality gate"):
        run(Recorder(gate_code=2), scenario_files, tmp_path)


def test_preconditions_are_checked_before_any_step(scenario_files, tmp_path):
    recorder = Recorder()
    recorder.up = False
    with pytest.raises(retrain.ChainError, match="MLflow server not reachable"):
        run(recorder, scenario_files, tmp_path)
    with pytest.raises(retrain.ChainError, match="not found"):
        retrain.run_chain("promotion", tmp_path / "nope.csv", scenario_files[1], steps=Recorder().steps)
    with pytest.raises(retrain.ChainError, match="not 'degraded'"):
        retrain.run_chain("degraded", *scenario_files, steps=Recorder().steps, out=tmp_path)
    assert recorder.calls == []


def test_a_manifest_without_the_simulated_mention_is_refused(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({**MANIFEST, "simulated_feedback": False}))
    with pytest.raises(retrain.ChainError, match="simulated feedback"):
        retrain.read_manifest(path)


def test_scenario_names_cannot_escape_the_reports_folder():
    for bad in ("", "../x", "a/b", ".hidden"):
        with pytest.raises(retrain.ChainError):
            retrain.scenario_dir(bad)


# --- the real training code with the new options ---------------------------------------------


def test_real_training_on_fixtures_sets_the_tags_and_writes_only_in_the_scenario_folder(tmp_path, monkeypatch):
    """Same code as the main pipeline (train.main), on sample_credit.csv, MLflow stubbed out."""
    frame = pd.read_csv(SAMPLE)
    retrain_csv = tmp_path / "retrain_s.csv"
    frame.to_csv(retrain_csv, index=False)
    ref = tmp_path / "out" / "reference_distribution.json"
    assert reference.main(["--train", str(retrain_csv), "--output", str(ref), "--source", "fixture"]) == 0
    fixed_test = tmp_path / "fixed_test_set.csv"  # only hashed (a stand-in of the fixed test set)
    fixed_test.write_text("ID\n1\n")
    captured = {}

    def fake_log(result, tags, report_paths, tracking_uri, **kwargs):
        captured.update(tags=tags, paths=report_paths, kwargs=kwargs)
        return {"run_id": "run-fixture", "model_uri": "models:/m-x", "model_id": "m-x"}

    monkeypatch.setattr(train, "server_is_up", lambda uri: True)
    monkeypatch.setattr(train, "log_to_mlflow", fake_log)
    before = sorted(p for p in (ROOT / "reports").rglob("*") if p.is_file())
    code = train.main([
        "--train-file", str(retrain_csv), "--test-file", str(fixed_test), "--reference", str(ref),
        "--report-dir", str(tmp_path / "out"), "--metrics-out", str(tmp_path / "out" / "train_metrics.json"),
        "--run-info", str(tmp_path / "out" / "last_train_run.json"), "--tracking-uri", "http://stub",
        "--extra-tag", "scenario=s", "--extra-tag", "simulated_feedback=true",
        "--extra-tag", "n_feedback_rows=3",
    ])  # fmt: skip
    assert code == 0
    assert captured["tags"]["scenario"] == "s" and captured["tags"]["n_feedback_rows"] == "3"
    assert captured["tags"]["simulated_feedback"] == "true"
    import hashlib

    assert captured["tags"]["test_set_sha256"] == hashlib.sha256(fixed_test.read_bytes()).hexdigest()
    assert json.loads((tmp_path / "out" / "last_train_run.json").read_text())["run_id"] == "run-fixture"
    assert before == sorted(p for p in (ROOT / "reports").rglob("*") if p.is_file())  # DVC outputs untouched
    assert len(FEATURE_COLUMNS) == 21


def test_train_refuses_a_malformed_extra_tag(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "server_is_up", lambda uri: True)
    assert train.main(["--train-file", str(SAMPLE), "--extra-tag", "no_equal_sign"]) == 1


# --- registration of a scenario candidate, card context -------------------------------------


def test_card_gets_a_section_from_the_manifest_and_says_simulated(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(MANIFEST))
    context = mc.retrain_context(manifest)
    section = mc.retrain_section(context)
    assert "feedback SIMULÉ" in section and "23250" in section and "2250" in section
    assert MANIFEST["retrain_set_sha256"] in section and "promotion" in section
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**MANIFEST, "retrain_set_sha256": ""}))
    with pytest.raises(mc.ModelCardError, match="not a valid retraining manifest"):
        mc.retrain_context(bad)
