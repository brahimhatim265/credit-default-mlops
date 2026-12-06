"""Choice of the final model (step 6): no MLflow, no DVC, no data/processed/, no test.csv."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pipelines import compare_models as cm

LR_ROW = {"max_gap_in_zone": 0.01, "review_share": 0.2}


def hgb_row(gap=0.02, share=0.2):
    return {"max_gap_in_zone": gap, "review_share": share}


# --- the rule, without any model ------------------------------------------------------------------


def test_all_three_conditions_true_retains_hgb():
    decision = cm.decide(LR_ROW, hgb_row(), delta=0.01, sigma=0.002)
    assert decision["chosen_model_type"] == cm.HGB
    assert [c["passed"] for c in decision["conditions"]] == [True, True, True]


def test_gain_within_the_noise_keeps_the_logistic_regression():
    decision = cm.decide(LR_ROW, hgb_row(), delta=0.003, sigma=0.002)  # 3 mille < 2 sigma = 4 mille
    assert decision["chosen_model_type"] == cm.LR
    assert decision["conditions"][0]["passed"] is False


def test_exactly_two_sigma_is_not_enough_and_a_negative_gain_never_wins():
    assert cm.decide(LR_ROW, hgb_row(), delta=0.004, sigma=0.002)["chosen_model_type"] == cm.LR
    assert cm.decide(LR_ROW, hgb_row(), delta=-0.01, sigma=0.0)["chosen_model_type"] == cm.LR


def test_bad_calibration_keeps_the_logistic_regression():
    decision = cm.decide(LR_ROW, hgb_row(gap=0.0501), delta=0.05, sigma=0.001)
    assert decision["chosen_model_type"] == cm.LR
    assert decision["conditions"][1]["passed"] is False


@pytest.mark.parametrize("share, expected", [(0.1499, cm.LR), (0.15, cm.HGB), (0.25, cm.HGB),
                                              (0.2501, cm.LR)])  # fmt: skip
def test_review_share_must_be_between_15_and_25_percent(share, expected):
    decision = cm.decide(LR_ROW, hgb_row(share=share), delta=0.05, sigma=0.001)
    assert decision["chosen_model_type"] == expected


def test_grid_is_the_four_validated_combinations():
    pairs = {(g["learning_rate"], g["max_leaf_nodes"]) for g in cm.GRID}
    assert pairs == {(0.05, 15), (0.05, 31), (0.1, 15), (0.1, 31)}
    assert all(g["max_iter"] == 200 for g in cm.GRID)
    assert all("class_weight" not in g for g in cm.GRID)


# --- paired bootstrap -------------------------------------------------------------------------------


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.22).astype(int)
    return y, rng


def test_identical_models_have_no_gain():
    y, rng = synthetic()
    score = np.clip(0.22 + 0.2 * (y - 0.22) + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
    delta, sigma = cm.paired_bootstrap_delta(y, score, score, n_boot=50)
    assert delta == 0.0 and sigma == 0.0


def test_a_clearly_better_model_is_beyond_two_sigma_and_a_twin_is_not():
    y, rng = synthetic(6000)
    weak = np.clip(0.22 + 0.10 * (y - 0.22) + rng.normal(0, 0.15, len(y)), 0.01, 0.99)
    strong = np.clip(0.22 + 0.30 * (y - 0.22) + rng.normal(0, 0.15, len(y)), 0.01, 0.99)
    twin = np.clip(weak + rng.normal(0, 0.005, len(y)), 0.01, 0.99)  # same model, tiny noise
    delta, sigma = cm.paired_bootstrap_delta(y, strong, weak, n_boot=200)
    assert delta > 2 * sigma > 0
    delta, sigma = cm.paired_bootstrap_delta(y, twin, weak, n_boot=200)
    assert not (delta > 2 * sigma)


def test_bootstrap_is_deterministic():
    y, rng = synthetic()
    a, b = rng.random(len(y)), rng.random(len(y))
    assert cm.paired_bootstrap_delta(y, a, b, 40) == cm.paired_bootstrap_delta(y, a, b, 40)


def test_single_model_sigma_is_positive_and_deterministic():
    y, rng = synthetic()
    score = rng.random(len(y))
    assert cm.bootstrap_sigma(y, score, 30) > 0
    assert cm.bootstrap_sigma(y, score, 30) == cm.bootstrap_sigma(y, score, 30)


# --- the whole comparison on the 500-row sample ------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path, sample_path):
    folder = tmp_path / "processed"
    folder.mkdir()
    shutil.copy(sample_path, folder / "train.csv")  # NO test.csv: it must never be needed
    return folder


def test_comparison_runs_without_the_test_set_and_reports_everything(data_dir, tmp_path):
    report = cm.run_comparison(data_dir, n_boot=20)
    assert all(c["fit_seconds"] is not None and c["pr_auc_sigma"] > 0 for c in report["candidates"])
    assert len(report["candidates"]) == 5  # logistic regression + the 4 combinations
    assert report["decision"]["chosen_model_type"] in (cm.LR, cm.HGB)
    paths = cm.write_reports(report, tmp_path / "out")
    text = paths["md"].read_text(encoding="utf-8")
    for expected in ("régression logistique", "HistGradientBoosting #4", "delta", "Décision"):
        assert expected in text
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["n_bootstrap"] == 20


def test_reports_are_deterministic_and_carry_no_date(data_dir, tmp_path):
    first = cm.write_reports(cm.run_comparison(data_dir, n_boot=20, measure_time=False), tmp_path / "a")
    second = cm.write_reports(cm.run_comparison(data_dir, n_boot=20, measure_time=False), tmp_path / "b")
    for kind in ("md", "json"):
        assert first[kind].read_bytes() == second[kind].read_bytes()
    assert "2026" not in first["md"].read_text(encoding="utf-8")


def test_command_line_does_not_touch_params_yaml_and_fails_cleanly_without_train(
    data_dir, tmp_path, capsys
):
    params = Path(__file__).resolve().parents[2] / "params.yaml"
    before = params.read_bytes()
    assert cm.main(["--data-dir", str(data_dir), "--report-dir", str(tmp_path / "r"),
                    "--n-bootstrap", "20"]) == 0  # fmt: skip
    assert "RECOMMENDED model_type" in capsys.readouterr().out
    assert params.read_bytes() == before
    assert cm.main(["--data-dir", str(tmp_path / "nothing")]) == 1


def test_comparison_never_reads_the_test_file():
    source = Path(__file__).resolve().parents[2] / "pipelines" / "compare_models.py"
    text = source.read_text(encoding="utf-8")
    assert "read_csv" not in text  # data only through train_reference (train.csv)
