"""Tests of pipelines/thresholds.py (step 4): costs -> thresholds, zones, gate values, configs.

Synthetic cases are computed by hand; the tests on the committed configs check that they agree
with each other. The test on the real train set is marked `requires_dvc_outputs`.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from pipelines import thresholds as thr

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# 8 clients, accept_below=0.2, reject_from=0.5 (p = accept_below is examined, p = reject_from is refused)
OOF = np.array([0.10, 0.19, 0.20, 0.35, 0.50, 0.60, 0.90, 0.05])
Y = np.array([0, 0, 1, 0, 1, 1, 1, 0])


def load(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


# --- costs -> thresholds ---------------------------------------------------------------------


def test_thresholds_from_costs_hand_computed_example():
    result = thr.thresholds_from_costs(5, 1, 0.2)
    assert result["accept_below"] == pytest.approx(0.04)
    assert result["reject_from"] == pytest.approx(0.8)


def test_thresholds_of_the_chosen_costs():
    result = thr.thresholds_from_costs(100, 30, 18)
    assert result == {"accept_below": pytest.approx(0.18), "reject_from": pytest.approx(0.40)}


@pytest.mark.parametrize("costs", [(100, 30, 18), (100, 25, 15), (100, 40, 20), (10, 2, 1), (1, 1, 0.3)])
def test_thresholds_are_ordered_and_inside_zero_one(costs):
    result = thr.thresholds_from_costs(*costs)
    assert 0 < result["accept_below"] < result["reject_from"] < 1


@pytest.mark.parametrize(
    "costs",
    [
        (100, 30, 23.08),  # cm just above ca*cr/(ca+cr) = 23.0769: no review zone
        (100, 30, 30),
        (100, 25, 20),  # cm == ca*cr/(ca+cr): the two thresholds meet, still refused
        (100, 30, 0),
        (100, -1, 5),
        (0, 30, 5),
        (100, 30, float("nan")),
    ],
)
def test_impossible_costs_are_refused(costs):
    with pytest.raises(ValueError):
        thr.thresholds_from_costs(*costs)


# --- zones -----------------------------------------------------------------------------------


def test_zone_boundaries_follow_decision_16():
    accepted, review, refused = thr.zone_masks(OOF, 0.2, 0.5)
    assert OOF[accepted].tolist() == [0.10, 0.19, 0.05]
    assert OOF[review].tolist() == [0.20, 0.35]  # p == accept_below is examined
    assert OOF[refused].tolist() == [0.50, 0.60, 0.90]  # p == reject_from is refused
    assert (accepted | review | refused).all() and not (accepted & review).any()


def test_zone_analysis_by_hand():
    z = thr.zone_analysis(Y, OOF, 0.2, 0.5)
    assert (z["n_accepted"], z["n_review"], z["n_refused"]) == (3, 2, 3)
    assert z["share_accepted"] == pytest.approx(3 / 8)
    assert z["default_rate_accepted"] == 0.0
    assert z["default_rate_review"] == pytest.approx(0.5)
    assert z["default_rate_refused"] == 1.0
    # positive = score >= 0.2 -> 5 clients, 4 defaults caught out of 4
    assert z["recall"] == pytest.approx(1.0)
    assert z["precision"] == pytest.approx(0.8)
    assert z["f1"] == pytest.approx(8 / 9)


def test_expected_cost_and_no_review_policy_by_hand():
    # review: 2 clients x cm=1 ; no accepted default ; no good client refused -> 2/8
    assert thr.expected_cost(Y, OOF, 10, 2, 1, 0.2, 0.5) == pytest.approx(0.25)
    # no review, refuse when p > 2/12: refuses 0.19 and 0.35 (good clients) -> 2 x cr=2 -> 4/8
    assert thr.best_no_review_cost(Y, OOF, 10, 2) == pytest.approx(0.5)


def test_sensitivity_table_center_equals_the_zone_share():
    table = thr.sensitivity_table(Y, OOF, 0.2, 0.5, shifts=(-0.01, 0.0, 0.01))
    assert table.shape == (3, 3)
    assert table.loc["+0.00", "+0.00"] == pytest.approx(thr.zone_analysis(Y, OOF, 0.2, 0.5)["share_review"])


def test_sensitivity_table_marks_crossing_thresholds_as_nan():
    table = thr.sensitivity_table(Y, OOF, 0.30, 0.31, shifts=(-0.01, 0.0, 0.01))
    assert np.isnan(table.loc["+0.01", "-0.01"])  # 0.31 >= 0.30: not a valid pair


def test_calibration_around_a_threshold_by_hand():
    oof = np.array([0.05, 0.15, 0.15, 0.25, 0.35])
    y = np.array([0, 1, 0, 1, 1])
    table = thr.calibration_around(y, oof, 0.2, width=0.1, half_width=0.2)
    assert table["n"].tolist() == [1, 2, 1, 1]
    middle = table.iloc[1]
    assert middle["predicted"] == pytest.approx(0.15)
    assert middle["observed"] == pytest.approx(0.5)
    assert middle["gap"] == pytest.approx(0.35)
    assert not table["reliable"].any()  # fewer than 100 clients everywhere


# --- gate values -----------------------------------------------------------------------------


def test_round_down_never_rounds_up():
    assert thr.round_down(0.5639, 0.01) == 0.56
    assert thr.round_down(0.56, 0.01) == 0.56
    assert thr.round_down(0.0173, 0.005) == 0.015


def test_binomial_sd_formula():
    assert thr.binomial_sd(0.5, 100) == pytest.approx(0.05)


def test_gate_values_on_a_reproducible_synthetic_score():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=3000) < 0.25).astype(int)
    score = np.clip(0.25 + 0.35 * (y - 0.25) + rng.normal(0, 0.15, size=3000), 0.001, 0.999)
    gate = thr.gate_values(y, score, 0.25)
    values, ref = gate["values"], gate["reference"]
    assert values["min_recall"] < ref["recall"] and values["min_precision"] < ref["precision"]
    assert gate["prevalence"] < values["min_pr_auc"] < ref["pr_auc"]
    assert values["tolerance_pr_auc"] >= 0.005
    assert all(thr.gate_check(values, ref).values())  # the reference passes its own gate
    assert gate == thr.gate_values(y, score, 0.25)  # same seed, same numbers


def test_a_score_without_information_fails_the_gate():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=5000) < 0.22).astype(int)
    informative = np.clip(0.22 + 0.4 * (y - 0.22) + rng.normal(0, 0.12, size=5000), 0.001, 0.999)
    values = thr.gate_values(y, informative, 0.2)["values"]
    candidate = thr.random_candidate(y, 0.2)
    assert candidate["precision"] < values["min_precision"]
    assert candidate["pr_auc"] < values["min_pr_auc"]


# --- committed configs -----------------------------------------------------------------------


def test_costs_file_has_exactly_the_three_costs():
    costs = load("costs.yaml")
    assert set(costs) == {"ca", "cr", "cm"}
    assert all(isinstance(v, int | float) and v > 0 for v in costs.values())


def test_thresholds_file_is_derived_from_the_costs():
    costs, saved = load("costs.yaml"), load("thresholds.yaml")
    assert set(saved) == {"version", "accept_below", "reject_from"}
    expected = thr.thresholds_from_costs(**costs)
    assert saved["accept_below"] == pytest.approx(expected["accept_below"])
    assert saved["reject_from"] == pytest.approx(expected["reject_from"])
    assert 0 < saved["accept_below"] < saved["reject_from"] < 1


def test_gate_file_is_complete_and_sane():
    gate = load("gate.yaml")
    assert set(gate) == {"version", "positive_definition", "min_recall", "min_precision",
                         "min_pr_auc", "tolerance_pr_auc"}  # fmt: skip
    assert all(value is not None for value in gate.values())
    for key in ("min_recall", "min_precision", "min_pr_auc"):
        assert 0 < gate[key] < 1
    assert 0 < gate["tolerance_pr_auc"] < 0.05
    assert gate["positive_definition"] == "score >= accept_below"  # exact contract string


def test_module_never_names_the_fixed_test_file():
    assert "test.csv" not in (ROOT / "pipelines" / "thresholds.py").read_text(encoding="utf-8")


# --- real train set --------------------------------------------------------------------------


@pytest.mark.requires_dvc_outputs
@pytest.mark.skipif(
    not (ROOT / "data" / "processed" / "train.csv").exists(),
    reason="data/processed/train.csv missing (run 'make pipeline')",
)
def test_reference_model_respects_capacity_and_its_own_gate():
    # Decision #59 (step 9): the values of configs/gate.yaml come from the written rule applied to the
    # FINAL model (params.yaml), so the reference model checked here is the final one.
    from pipelines.train import SEED, THRESHOLDS_PATH, load_model_type, train_reference

    result = train_reference(
        ROOT / "data" / "processed", SEED, THRESHOLDS_PATH,
        model_type=load_model_type(ROOT / "params.yaml"),
    )  # fmt: skip
    y, oof = result.y, result.oof
    saved, gate = load("thresholds.yaml"), load("gate.yaml")
    zones = thr.zone_analysis(y.to_numpy(), oof, saved["accept_below"], saved["reject_from"])
    assert zones["share_review"] <= thr.MAX_REVIEW_SHARE
    assert zones["recall"] >= gate["min_recall"]
    assert zones["precision"] >= gate["min_precision"]
