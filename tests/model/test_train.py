"""Tests of pipelines/train.py that need NO MLflow server and NO data/processed/ (CI-safe).

They run on tests/fixtures/sample_credit.csv, copied as `train.csv` into a temporary folder.
"""

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score

from pipelines import train
from pipelines.features import build_pipeline
from pipelines.schemas import TARGET_COLUMN

CONTRACT_METRIC_NAMES = {
    "pr_auc", "recall_at_threshold", "precision_at_threshold", "f1_at_threshold", "brier",
}  # fmt: skip
THRESHOLDS = Path(__file__).resolve().parents[2] / "configs" / "thresholds.yaml"


@pytest.fixture
def data_dir(tmp_path, sample_path) -> Path:
    folder = tmp_path / "processed"
    folder.mkdir()
    shutil.copy(sample_path, folder / "train.csv")
    return folder


# --- metrics ---------------------------------------------------------------------------------


def test_threshold_metrics_use_score_greater_or_equal_to_the_threshold():
    y = np.array([0, 0, 1, 1])
    oof = np.array([0.1, 0.3, 0.3, 0.9])  # 0.3 counts as positive (decision #16)
    metrics = train.cv_metrics(y, oof, accept_below=0.3)
    assert metrics["cv_recall_at_threshold"] == pytest.approx(1.0)
    assert metrics["cv_precision_at_threshold"] == pytest.approx(2 / 3)
    assert metrics["cv_f1_at_threshold"] == pytest.approx(0.8)


def test_metrics_carry_the_cv_prefix_and_never_the_contract_names():
    metrics = train.cv_metrics(np.array([0, 1, 0, 1]), np.array([0.2, 0.8, 0.4, 0.6]), 0.3)
    assert set(metrics) == {
        "cv_pr_auc", "cv_roc_auc", "cv_brier", "cv_recall_at_threshold",
        "cv_precision_at_threshold", "cv_f1_at_threshold",
    }  # fmt: skip
    assert not set(metrics) & CONTRACT_METRIC_NAMES


def test_out_of_fold_uses_the_default_column_not_the_opposite(data_dir):
    X, y = train.load_train(data_dir)
    oof = train.out_of_fold_probabilities(build_pipeline("logistic_regression"), X, y)
    assert oof.shape == (len(y),)
    assert roc_auc_score(y, oof) > 0.5  # column 0 would give an AUC below 0.5


def test_load_train_gives_the_21_columns_with_contract_dtypes(data_dir):
    X, y = train.load_train(data_dir)
    assert "ID" not in X.columns and X.shape[1] == 21
    assert all(str(X[c].dtype) == "int64" for c in ["AGE", "EDUCATION", "PAY_1", "PAY_6"])
    assert all(str(X[c].dtype) == "float64" for c in ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT6"])
    assert set(y) <= {0, 1}


# --- determinism, reading only train.csv -------------------------------------------------------


def test_two_trainings_with_the_same_seed_give_the_same_metrics(data_dir):
    first = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    second = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    assert first.metrics == second.metrics
    assert np.array_equal(first.oof, second.oof)
    assert np.array_equal(
        first.pipeline.predict_proba(first.X), second.pipeline.predict_proba(second.X)
    )


def test_training_reads_only_train_csv(data_dir, monkeypatch):
    """test.csv and the feedback lots may be absent, garbage or unreadable: never opened."""
    garbage = b"\x00\xffnot,a,csv\n"
    for name in ("test", "feedback_retrain", "feedback_monitor"):
        (data_dir / f"{name}.csv").write_bytes(garbage)

    read = []
    real_read_csv = pd.read_csv

    def spy(path, *args, **kwargs):
        read.append(Path(path).name)
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    tags = train.collect_tags(data_dir)

    assert read == ["train.csv"]
    assert result.metrics["cv_pr_auc"] > 0
    # only the BYTES of test.csv are hashed
    assert tags["test_set_sha256"] == hashlib.sha256(garbage).hexdigest()


def test_training_works_without_test_csv_and_tags_say_so(data_dir, capsys):
    assert not (data_dir / "test.csv").exists()
    train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    assert train.collect_tags(data_dir)["test_set_sha256"] == "unavailable"
    assert "WARNING" in capsys.readouterr().err


def test_tags_are_the_traceability_tags_of_the_contract(data_dir):
    tags = train.collect_tags(data_dir)
    assert set(tags) == {
        "git_commit", "data_sha256", "dvc_lock_hash", "test_set_sha256", "contract_version"
    }  # fmt: skip
    assert tags["contract_version"] == "1.2"
    assert "gate_status" not in tags and "dummy" not in tags
    root = Path(__file__).resolve().parents[2]
    expected_raw = (root / "data/raw/SHA256SUMS").read_text().split()[0]
    assert tags["data_sha256"] == expected_raw
    lock = (root / "dvc.lock").read_bytes()
    assert tags["dvc_lock_hash"] == hashlib.sha256(lock).hexdigest()


def test_params_follow_the_contract(data_dir):
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    params = result.params
    assert params["model_type"] == "logistic_regression"
    assert params["seed"] == 42 and params["split"] == "70/15/15" and params["cv_folds"] == 5
    saved = train.load_thresholds(THRESHOLDS)  # derived from configs/costs.yaml since step 4
    assert (params["accept_below"], params["reject_from"]) == (saved["accept_below"], saved["reject_from"])
    assert "class_weight" not in params


# --- calibration -----------------------------------------------------------------------------


def test_calibration_bins_agree_with_scikit_learn_and_cover_every_row():
    rng = np.random.default_rng(0)
    oof = rng.beta(2, 6, size=3000)
    y = (rng.random(3000) < oof).astype(int)
    table = train.calibration_bins(y, oof)
    observed, predicted = calibration_curve(y, oof, n_bins=10, strategy="uniform")
    assert np.allclose(table["observed_rate"], observed)
    assert np.allclose(table["mean_predicted"], predicted)
    assert table["n"].sum() == len(y)


def test_baseline_brier_is_prevalence_times_one_minus_prevalence():
    y = np.array([1] * 22 + [0] * 78)
    assert train.baseline_brier(y) == pytest.approx(0.22 * 0.78)


def test_rule_does_not_recalibrate_a_calibrated_model():
    rng = np.random.default_rng(1)
    oof = rng.uniform(0.0, 0.9, size=30000)
    y = (rng.random(30000) < oof).astype(int)  # perfectly calibrated by construction
    analysis = train.calibration_analysis(y, oof)
    assert analysis["condition_A"] is False
    assert analysis["recalibration_needed"] is False
    assert analysis["condition_B"] is None  # B is not even computed when A is false


def test_rule_flags_a_miscalibrated_model_in_the_threshold_zone():
    rng = np.random.default_rng(2)
    oof = rng.uniform(0.2, 0.7, size=6000)
    y = (rng.random(6000) < np.clip(oof + 0.15, 0, 1)).astype(int)  # under-predicts by 0.15
    analysis = train.calibration_analysis(y, oof)
    assert analysis["condition_A"] is True
    assert analysis["max_gap_in_zone"] > train.MAX_GAP
    # without candidates to compare, B is unknown so nothing is applied yet
    assert analysis["recalibration_needed"] is False


def test_rule_applies_a_recalibration_only_when_both_conditions_hold():
    rng = np.random.default_rng(3)
    oof = rng.uniform(0.2, 0.7, size=6000)
    y = (rng.random(6000) < np.clip(oof + 0.15, 0, 1)).astype(int)
    better = np.clip(oof + 0.15, 0, 1)  # a "recalibrated" candidate that fixes the gap
    analysis = train.calibration_analysis(y, oof, {"sigmoid": oof, "isotonic": better})
    assert analysis["best_method"] == "isotonic"
    assert analysis["condition_B"] is True and analysis["recalibration_needed"] is True
    useless = train.calibration_analysis(y, oof, {"sigmoid": oof, "isotonic": oof})
    assert useless["condition_B"] is False and useless["recalibration_needed"] is False


def test_automatic_mode_gives_a_consistent_result_on_the_sample(data_dir):
    result = train.train_reference(data_dir, 42, THRESHOLDS)  # calibration="auto"
    assert result.calibration in (None, "sigmoid", "isotonic")
    assert (result.calibration is not None) == result.analysis["recalibration_needed"]
    assert (result.analysis_after is not None) == (result.calibration is not None)
    assert result.params["calibration"] == (result.calibration or "none")


def test_forced_calibration_puts_it_as_last_step_of_the_pipeline(data_dir):
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration="sigmoid")
    assert result.calibration == "sigmoid"
    assert type(result.pipeline.steps[-1][1]).__name__ == "CalibratedClassifierCV"
    proba = result.pipeline.predict_proba(result.X)
    assert proba.shape == (len(result.X), 2) and ((proba >= 0) & (proba <= 1)).all()


# --- reports, safety net, CLI ----------------------------------------------------------------


def test_plausibility_check_stops_on_a_suspiciously_high_auc():
    assert train.plausibility_message({"cv_roc_auc": 0.90}).startswith("STOP")
    assert train.plausibility_message({"cv_roc_auc": 0.77}) is None
    assert train.plausibility_message({"cv_roc_auc": 0.72}).startswith("NOTE")


def test_write_reports_creates_the_three_files(data_dir, tmp_path):
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    paths = train.write_reports(result, tmp_path / "reports")
    assert paths["png"].stat().st_size > 1000
    assert "recalibration_needed" in paths["json"].read_text(encoding="utf-8")
    assert "Rapport de calibration" in paths["md"].read_text(encoding="utf-8")


def test_cli_without_mlflow_runs_and_writes_reports(data_dir, tmp_path, capsys):
    code = train.main(
        ["--data-dir", str(data_dir), "--report-dir", str(tmp_path / "r"), "--no-mlflow",
         "--calibration", "none"]
    )  # fmt: skip
    assert code == 0
    assert "cv_pr_auc" in capsys.readouterr().out
    assert (tmp_path / "r" / "calibration_curve.png").exists()


def test_cli_fails_cleanly_when_train_csv_is_missing(tmp_path, capsys):
    assert train.main(["--data-dir", str(tmp_path), "--no-mlflow"]) == 1
    assert "make pipeline" in capsys.readouterr().err


def test_skops_trusted_types_only_lists_common_and_sklearn(data_dir):
    pytest.importorskip("skops")
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration="isotonic")
    types = train.skops_trusted_types(result.pipeline)
    assert "common.preprocessing.clean_education" in types
    assert all(t.startswith(("common.", "sklearn.")) for t in types)


def test_final_model_hist_gradient_boosting_keeps_the_interface_and_skops_types(data_dir):
    """Step 6: same Pipeline, 21 columns, predict_proba of shape (n, 2), only trusted types."""
    pytest.importorskip("skops")
    result = train.train_reference(
        data_dir, 42, THRESHOLDS, model_type="hist_gradient_boosting", calibration=None
    )
    assert result.hyperparams == {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15}
    proba = result.pipeline.predict_proba(result.X.head(7))
    assert proba.shape == (7, 2) and np.allclose(proba.sum(axis=1), 1.0)
    types = train.skops_trusted_types(result.pipeline)
    assert all(t.startswith(("common.", "sklearn.")) for t in types)


def test_target_is_not_among_the_model_inputs(data_dir):
    X, _ = train.load_train(data_dir)
    assert TARGET_COLUMN not in X.columns


# --- degraded candidate of the gate demo (step 5) -------------------------------------------------------


def test_shuffled_labels_give_a_model_without_information(data_dir):
    normal = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    degraded = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None, shuffle_labels=True)
    assert normal.metrics["cv_roc_auc"] > 0.65
    assert abs(degraded.metrics["cv_roc_auc"] - 0.5) < 0.15  # nothing to learn
    assert degraded.params["candidate_kind"] == train.DEGRADED_KIND
    assert "candidate_kind" not in normal.params
    assert float(degraded.y.mean()) == pytest.approx(float(normal.y.mean()))  # same prevalence


def test_shuffled_labels_are_deterministic(data_dir):
    first = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None, shuffle_labels=True)
    second = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None, shuffle_labels=True)
    assert first.metrics == second.metrics


def test_cli_degraded_option_is_announced_and_needs_no_mlflow(data_dir, tmp_path, capsys):
    code = train.main(
        ["--data-dir", str(data_dir), "--report-dir", str(tmp_path / "reports"),
         "--thresholds", str(THRESHOLDS), "--no-mlflow", "--degraded-shuffled-labels"]
    )  # fmt: skip
    assert code == 0
    assert "DELIBERATELY DEGRADED" in capsys.readouterr().out


def test_last_run_file_is_readable_by_a_script(tmp_path):
    import json

    path = tmp_path / "last.json"
    train.write_last_run({"run_id": "abc", "model_uri": "models:/m-1"}, "http://x:5000", path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run_id"] == "abc" and data["model_uri"] == "models:/m-1"


def test_report_of_a_forced_no_calibration_run_does_not_crash_when_condition_a_is_true():
    """Bug found in step 5: condition A true + calibration forced to none -> no Brier gain."""
    table = train.calibration_analysis(
        np.array([1] * 9 + [0] * 1).repeat(40), np.full(400, 0.5)  # observed 0.9 vs predicted 0.5
    )
    assert table["condition_A"] is True and table["relative_brier_gain"] is None
    text = train.calibration_markdown(table, {"cv_pr_auc": 0.5, "cv_roc_auc": 0.5}, 400)
    assert "condition B n'a pas été évaluée" in text


# --- step 6: model type from params.yaml, deterministic metrics file ------------------------------


def test_model_type_comes_from_params_yaml(tmp_path):
    params = tmp_path / "params.yaml"
    assert train.load_model_type(tmp_path / "absent.yaml") == "logistic_regression"
    params.write_text("train:\n  model_type: hist_gradient_boosting\n", encoding="utf-8")
    assert train.load_model_type(params) == "hist_gradient_boosting"
    params.write_text("train:\n  model_type: random_forest\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model_type"):
        train.load_model_type(params)


def test_params_file_of_the_repository_is_read_by_train():
    repo = Path(__file__).resolve().parents[2]
    assert train.load_model_type(repo / "params.yaml") in ("logistic_regression",
                                                           "hist_gradient_boosting")


def test_cli_uses_the_model_type_of_params_and_writes_the_metrics_file(data_dir, tmp_path):
    import json

    params = tmp_path / "params.yaml"
    params.write_text("train:\n  model_type: hist_gradient_boosting\n", encoding="utf-8")
    out = tmp_path / "metrics.json"
    argv = ["--data-dir", str(data_dir), "--report-dir", str(tmp_path / "r"), "--no-mlflow",
            "--calibration", "none", "--params", str(params), "--metrics-out", str(out)]  # fmt: skip
    assert train.main(argv) == 0
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert "cv_pr_auc" in metrics and all(name.startswith("cv_") for name in metrics)
    assert not (set(metrics) & CONTRACT_METRIC_NAMES)  # never the names of the gate
    first = out.read_bytes()
    assert train.main(argv) == 0
    assert out.read_bytes() == first  # deterministic: same bytes at every execution


def test_metrics_file_defaults_to_the_report_dir(data_dir, tmp_path):
    report_dir = tmp_path / "r"
    assert train.main(["--data-dir", str(data_dir), "--report-dir", str(report_dir),
                       "--no-mlflow", "--calibration", "none"]) == 0  # fmt: skip
    assert (report_dir / "train_metrics.json").is_file()


# --- step 6: the reference distribution travels with the model ------------------------------------


@pytest.fixture
def reference_file(tmp_path, sample_path):
    path = tmp_path / "reference_distribution.json"
    shutil.copy(sample_path.parent / "reference_distribution_sample.json", path)
    return path


def test_reference_of_this_training_set_is_accepted(data_dir, reference_file):
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    assert train.load_reference_for(result, reference_file) == reference_file


def test_reference_of_another_training_set_is_refused(data_dir, reference_file):
    import json

    stale = json.loads(reference_file.read_text(encoding="utf-8"))
    stale["n_rows"] = 21000  # file computed on the real train set, data_dir holds the sample
    reference_file.write_text(json.dumps(stale), encoding="utf-8")
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    with pytest.raises(ValueError, match="re-run the stage `reference`"):
        train.load_reference_for(result, reference_file)


def test_broken_or_misnamed_reference_is_refused(data_dir, reference_file, tmp_path):
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    reference_file.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid reference"):
        train.load_reference_for(result, reference_file)
    other = tmp_path / "other.json"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must be named"):
        train.load_reference_for(result, other)


def test_logging_without_reference_file_stops_before_training(data_dir, monkeypatch, capsys):
    monkeypatch.setattr(train, "server_is_up", lambda uri: True)
    code = train.main(["--data-dir", str(data_dir), "--calibration", "none"])
    assert code == 1 and "stage `reference`" in capsys.readouterr().err
