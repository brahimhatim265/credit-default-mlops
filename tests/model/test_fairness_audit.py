"""Fairness audit (step 7): no MLflow, no DVC, no data/processed/.

A tiny synthetic table whose results are computed BY HAND (see the comments), plus a fake model
on the 500-row sample for the parts that need a prediction.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipelines import fairness_audit as fa
from pipelines import gate
from pipelines.gate import RunData
from pipelines.schemas import FEATURE_COLUMNS

ACCEPT, REJECT = 0.18, 0.40

# SEX, AGE, default, score -> decision. Hand-made: the boundaries p = accept_below (review) and
# p = reject_from (refused) and the age bounds 29, 30, 39, 40, 49, 50 are all used.
ROWS = [
    (1, 25, 0, 0.10),  # accepted
    (1, 29, 1, 0.18),  # p = accept_below -> review
    (1, 30, 0, 0.40),  # p = reject_from -> refused (a non-default: false refusal)
    (1, 39, 1, 0.70),  # refused
    (2, 40, 0, 0.05),  # accepted
    (2, 49, 0, 0.25),  # review
    (2, 50, 1, 0.12),  # accepted although it defaults (missed default)
    (2, 62, 0, 0.90),  # refused (false refusal)
    (2, 35, 1, 0.50),  # refused
    (1, 45, 0, 0.30),  # review
]


def synthetic_frame() -> pd.DataFrame:
    frame = pd.DataFrame(ROWS, columns=["SEX", "AGE", "default", "score"])
    frame["decision"] = fa.decisions(frame["score"], ACCEPT, REJECT)
    return frame.drop(columns="score")


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return fa.fairness_table(synthetic_frame())


def row(table, variable, group):
    return table[(table["variable"] == variable) & (table["group"] == group)].iloc[0]


# --- statistics ------------------------------------------------------------------------------


def test_wilson_interval_known_values():
    low, high = fa.wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4) and high == pytest.approx(0.7634, abs=1e-4)
    low, high = fa.wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = fa.wilson_interval(81, 263)  # Newcombe (1998), example 1 of the Wilson interval
    assert (low, high) == (pytest.approx(0.2553, abs=1e-4), pytest.approx(0.3662, abs=1e-4))
    assert fa.wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        fa.wilson_interval(5, 3)


def test_newcombe_difference_known_value():
    # Newcombe (1998), table 2, method 10: 56/70 against 48/80 -> 0.2000 (0.0524, 0.3339)
    difference, low, high = fa.newcombe_difference(56, 70, 48, 80)
    assert difference == pytest.approx(0.2) and low == pytest.approx(0.0524, abs=1e-4)
    assert high == pytest.approx(0.3339, abs=1e-4)
    assert fa.newcombe_difference(1, 0, 1, 5) is None


def test_newcombe_difference_of_equal_rates_is_centred_on_zero():
    difference, low, high = fa.newcombe_difference(50, 100, 50, 100)
    assert difference == 0 and low == pytest.approx(-high) and low < 0 < high


# --- decisions and bands ----------------------------------------------------------------------


def test_decision_boundaries_follow_the_rule_of_the_api():
    out = fa.decisions([0.0, 0.1799999, 0.18, 0.3999999, 0.40, 1.0], ACCEPT, REJECT)
    assert out.tolist() == ["accepted", "accepted", "review", "review", "refused", "refused"]


def test_age_band_bounds():
    bands = fa.age_band([18, 29, 30, 39, 40, 49, 50, 79])
    assert bands.tolist() == ["< 30", "< 30", "30–39", "30–39", "40–49", "40–49", "50+", "50+"]


def test_age_band_refuses_missing_ages():
    with pytest.raises(fa.AuditError):
        fa.age_band([30, None])


# --- table (results computed by hand) -----------------------------------------------------------


def test_sizes_by_group(table):
    assert row(table, "all", "all")["n"] == 10
    assert (row(table, "SEX", 1)["n"], row(table, "SEX", 2)["n"]) == (5, 5)
    assert [row(table, "AGE", g)["n"] for g in fa.AGE_LABELS] == [2, 3, 3, 2]
    for variable in fa.VARIABLES:
        assert table[table["variable"] == variable]["n"].sum() == 10  # every client counted once


def test_rates_of_sex_1_by_hand(table):
    r = row(table, "SEX", 1)  # rows 1, 2, 3, 4, 10: 2 defaults, 3 non-defaults
    assert (r["n_defaults"], r["n_non_defaults"]) == (2, 3)
    assert (r["n_accepted"], r["n_review"], r["n_refused"]) == (1, 2, 2)
    assert r["accept_rate"] == pytest.approx(1 / 5) and r["review_rate"] == pytest.approx(2 / 5)
    assert r["refuse_rate"] == pytest.approx(2 / 5) and r["default_rate"] == pytest.approx(2 / 5)
    assert r["recall"] == pytest.approx(1.0)  # both defaults have score >= accept_below


def test_false_refusal_denominator_is_the_non_defaults_of_the_group(table):
    r = row(table, "SEX", 1)  # one refused non-default (row 3) among 3 non-defaults
    assert r["n_false_refusals"] == 1 and r["false_refusal_rate"] == pytest.approx(1 / 3)
    assert r["false_refusal_rate"] != pytest.approx(1 / 5)  # NOT the share of all the clients
    r = row(table, "SEX", 2)  # row 8 (refused non-default) among 3 non-defaults (rows 5, 6, 8)
    assert r["false_refusal_rate"] == pytest.approx(1 / 3)


def test_recall_denominator_is_the_defaults_of_the_group(table):
    r = row(table, "SEX", 2)  # defaults: rows 7 (accepted, missed) and 9 (refused)
    assert (r["n_defaults"], r["n_recalled"]) == (2, 1)
    assert r["recall"] == pytest.approx(1 / 2)


def test_boundary_scores_are_in_the_right_zone(table):
    # row 2 (p = accept_below) is NOT accepted (review) and row 3 (p = reject_from) is refused
    young = row(table, "AGE", "< 30")  # rows 1 (25, accepted) and 2 (29, review)
    assert (young["n_accepted"], young["n_review"], young["n_refused"]) == (1, 1, 0)
    mid = row(table, "AGE", "30–39")  # rows 3 (30, refused), 4 (39, refused), 9 (35, refused)
    assert mid["n_refused"] == 3 and mid["n_false_refusals"] == 1


def test_overall_row_and_differences_to_the_whole(table):
    overall = row(table, "all", "all")
    assert overall["accept_rate"] == pytest.approx(3 / 10)
    sex_1 = row(table, "SEX", 1)
    assert sex_1["accept_rate_diff_vs_all"] == pytest.approx(1 / 5 - 3 / 10)
    assert row(table, "all", "all")["accept_rate_diff_vs_all"] == 0


def test_ratio_to_the_most_favoured_group_is_descriptive(table):
    # SEX 2 has the highest acceptance (2/5); SEX 1 has 1/5
    assert row(table, "SEX", 2)["accept_ratio_vs_best"] == pytest.approx(1.0)
    assert row(table, "SEX", 1)["accept_ratio_vs_best"] == pytest.approx(0.5)


def test_every_rate_has_a_wilson_interval(table):
    r = row(table, "SEX", 1)
    for name in fa.RATES:
        expected = fa.wilson_interval(int(r[fa.RATES[name][0]]), int(r[fa.RATES[name][1]]))
        assert (r[f"{name}_low"], r[f"{name}_high"]) == pytest.approx(expected)


def test_small_groups_and_fragile_rates_are_marked(table):
    assert fa.SMALL_ROWS == 100 and fa.SMALL_EVENTS == 30  # the written threshold
    assert table["small_group"].all()  # 10 clients: everybody is small
    assert "recall" in row(table, "SEX", 1)["fragile_rates"].split(";")
    big = pd.DataFrame({
        "SEX": [1] * 400, "AGE": [35] * 400, "default": [1, 0] * 200,
        "decision": ["accepted", "refused"] * 200,
    })  # fmt: skip
    group = row(fa.fairness_table(big), "SEX", 1)
    # 400 rows: not a small group; only the rates with fewer than 30 events are fragile
    # (no review, and no default is refused or reviewed here: 0 events)
    assert not group["small_group"]
    assert set(group["fragile_rates"].split(";")) == {"review_rate", "recall"}
    ok = pd.DataFrame({
        "SEX": [1] * 400, "AGE": [35] * 400, "default": [1, 0, 1, 0] * 100,
        "decision": ["accepted", "review", "refused", "refused"] * 100,
    })  # fmt: skip
    assert row(fa.fairness_table(ok), "SEX", 1)["fragile_rates"] == "none"


def test_gap_summary_lists_extremes_with_an_interval(table):
    gaps = {(g["variable"], g["metric"]): g for g in fa.gap_summary(table)}
    gap = gaps[("SEX", "accept_rate")]
    assert (gap["high_group"], gap["low_group"]) == (2, 1)
    assert gap["gap"] == pytest.approx(2 / 5 - 1 / 5)
    assert gap["gap_low"] < gap["gap"] < gap["gap_high"] and gap["fragile"]


# --- join of the audit file (by ID, never by position) ------------------------------------------


def make_test_and_audit(n=6):
    test = pd.DataFrame({
        "ID": range(1, n + 1), "AGE": [25, 30, 39, 45, 50, 61][:n],
        "EDUCATION": [1, 2, 3, 0, 5, 6][:n], "default": [0, 1] * (n // 2),
    })  # fmt: skip
    audit = pd.DataFrame({
        "ID": range(1, n + 1), "SEX": [1, 2] * (n // 2), "MARRIAGE": [1] * n,
        "AGE": test["AGE"], "EDUCATION": test["EDUCATION"],
    })  # fmt: skip
    return test, audit


def test_join_returns_sex_for_every_test_row_in_test_order():
    test, audit = make_test_and_audit()
    joined = fa.join_audit(test, audit, expected_rows=6)
    assert joined["ID"].tolist() == test["ID"].tolist() and joined["SEX"].tolist() == [1, 2] * 3
    assert "MARRIAGE" not in joined.columns  # not used by the audit


def test_join_is_by_id_not_by_position():
    test, audit = make_test_and_audit()
    shuffled = audit.sample(frac=1, random_state=0)  # same rows, other order
    pd.testing.assert_frame_equal(
        fa.join_audit(test, audit), fa.join_audit(test, shuffled.reset_index(drop=True))
    )


def test_join_refuses_a_missing_id():
    test, audit = make_test_and_audit()
    with pytest.raises(fa.AuditError, match="not in the audit file"):
        fa.join_audit(test, audit[audit["ID"] != 3])


def test_join_refuses_a_duplicated_id_in_either_file():
    test, audit = make_test_and_audit()
    with pytest.raises(fa.AuditError, match="duplicated"):
        fa.join_audit(test, pd.concat([audit, audit.iloc[[0]]]))
    with pytest.raises(fa.AuditError, match="duplicated"):
        fa.join_audit(pd.concat([test, test.iloc[[0]]]), audit)


def test_join_refuses_a_wrong_row_count():
    test, audit = make_test_and_audit()
    with pytest.raises(fa.AuditError, match="4500 expected"):
        fa.join_audit(test, audit, expected_rows=4500)


@pytest.mark.parametrize("column", ["AGE", "EDUCATION"])
def test_join_refuses_an_age_or_education_that_differs(column):
    test, audit = make_test_and_audit()
    audit.loc[2, column] = audit.loc[2, column] + 1
    with pytest.raises(fa.AuditError, match=column):
        fa.join_audit(test, audit)


def test_join_refuses_an_unknown_sex_code():
    test, audit = make_test_and_audit()
    audit.loc[0, "SEX"] = 3
    with pytest.raises(fa.AuditError, match="SEX"):
        fa.join_audit(test, audit)


# --- determinism and outputs ---------------------------------------------------------------------

META = {
    "model_type": "hist_gradient_boosting", "n_rows": 10, "accept_below": ACCEPT,
    "reject_from": REJECT, "test_set_sha256": "ab" * 32,
}  # fmt: skip


def test_outputs_are_identical_byte_for_byte_at_each_run():
    first, second = fa.fairness_table(synthetic_frame()), fa.fairness_table(synthetic_frame())
    assert fa.table_csv(first) == fa.table_csv(second)
    assert fa.report_markdown(first, META) == fa.report_markdown(second, META)


def test_table_csv_has_explicit_columns_six_decimals_and_no_nan():
    text = fa.table_csv(fa.fairness_table(synthetic_frame()))
    header = text.splitlines()[0].split(",")
    assert header == fa.TABLE_COLUMNS and "\r" not in text
    assert "0.333333" in text and "nan" not in text.lower()
    assert len(text.splitlines()) == 1 + 1 + 2 + 4  # header, all, 2 SEX groups, 4 age bands


def test_report_has_the_required_limits_and_no_verdict_of_fairness():
    report = fa.report_markdown(fa.fairness_table(synthetic_frame()), META)
    for phrase in (
        "variable du modèle", "effet direct", "proxys", "classe sociale",
        "ne garantit pas l'équité", "différences de taux de défaut", "10 lignes",
        "Taïwan, 2005", "pas d'analyse croisée", "haut risque", "supervision humaine",
        "pas un avis juridique",
    ):  # fmt: skip
        assert phrase in report, phrase
    for section in ("## Limites", "## Ce que l'audit ne permet pas de conclure"):
        assert section in report
    lowered = report.lower()
    for forbidden in ("modèle équitable", "est équitable", "sans biais", "nan"):
        assert forbidden not in lowered, forbidden
    import re

    assert not re.search(r"article\s+\d|art\.\s*\d|règlement \(", lowered)  # no legal citation
    assert "ni que le modèle soit équitable" in " ".join(lowered.split())
    assert "comparé à aucun seuil" in lowered or "comparé à aucun" in lowered


# --- audit of a model (fake model on the 500-row sample) ------------------------------------------


class FakeModel:
    """Score from LIMIT_BAL; refuses to see anything but the 21 raw columns (no ID, no SEX)."""

    def __init__(self):
        self.calls = 0

    def predict_proba(self, X):
        assert list(X.columns) == FEATURE_COLUMNS, "the model must only get the 21 columns"
        self.calls += 1
        p = np.clip(1 - X["LIMIT_BAL"].to_numpy() / 500000.0, 0.01, 0.99)
        return np.column_stack([1 - p, p])


@pytest.fixture
def audit_inputs(tmp_path, sample):
    test_bytes = sample.to_csv(index=False, lineterminator="\n").encode("utf-8")
    audit = pd.DataFrame({
        "ID": sample["ID"], "SEX": np.where(sample["ID"] % 2 == 0, 1, 2), "MARRIAGE": 1,
        "AGE": sample["AGE"], "EDUCATION": sample["EDUCATION"],
    })  # fmt: skip
    model = FakeModel()
    y = sample["default"].to_numpy()
    score = model.predict_proba(sample[FEATURE_COLUMNS])[:, 1]
    metrics = gate.compute_test_metrics(y, score, ACCEPT)
    model.calls = 0
    return {"bytes": test_bytes, "audit": audit, "model": model, "metrics": metrics,
            "thresholds": {"accept_below": ACCEPT, "reject_from": REJECT}}  # fmt: skip


def test_audit_model_predicts_once_and_counts_every_client(audit_inputs):
    table = fa.audit_model(
        audit_inputs["model"], audit_inputs["bytes"], audit_inputs["audit"],
        audit_inputs["thresholds"], audit_inputs["metrics"], expected_rows=None,
    )
    assert audit_inputs["model"].calls == 1
    assert row(table, "all", "all")["n"] == 500
    for variable in fa.VARIABLES:
        assert table[table["variable"] == variable]["n"].sum() == 500


def test_audit_model_stops_when_the_predictions_are_not_those_of_the_gate(audit_inputs):
    wrong = {**audit_inputs["metrics"], "recall_at_threshold": 0.123456}
    with pytest.raises(fa.AuditError, match="not the model / data of the gate"):
        fa.audit_model(audit_inputs["model"], audit_inputs["bytes"], audit_inputs["audit"],
                       audit_inputs["thresholds"], wrong, expected_rows=None)  # fmt: skip


def test_audit_model_refuses_the_expected_row_count_of_the_real_test_set(audit_inputs):
    assert fa.EXPECTED_TEST_ROWS == 4500
    with pytest.raises(fa.AuditError, match="4500 expected"):
        fa.audit_model(audit_inputs["model"], audit_inputs["bytes"], audit_inputs["audit"],
                       audit_inputs["thresholds"], audit_inputs["metrics"])  # fmt: skip


# --- run_audit: verdict of the gate, rejected candidate ---------------------------------------------


class FakeBackend:
    def __init__(self, run, model):
        self.run, self.model = run, model

    def get_run(self, run_id):
        return self.run

    @staticmethod
    def model_uri_of(run):
        return "models:/m-synthetic"

    def load_model(self, uri):
        return self.model


@pytest.fixture
def files(tmp_path, audit_inputs):
    import json

    (tmp_path / "test.csv").write_bytes(audit_inputs["bytes"])
    audit_inputs["audit"].to_csv(tmp_path / "audit.csv", index=False, lineterminator="\n")
    (tmp_path / "thresholds.yaml").write_text("version: 1\naccept_below: 0.18\nreject_from: 0.4\n")
    gate_yaml = Path(__file__).resolve().parents[2] / "configs" / "gate.yaml"
    (tmp_path / "gate_metrics.json").write_text(json.dumps({
        "status": "passed", "test_metrics": audit_inputs["metrics"], "conditions": [],
    }))  # fmt: skip
    sha = gate.sha256_hex(audit_inputs["bytes"])
    run = RunData("run-1", {"model_type": "hist_gradient_boosting"},
                  {"gate_status": "passed", "test_set_sha256": sha}, {})  # fmt: skip
    return {"dir": tmp_path, "gate_yaml": gate_yaml, "run": run}


def call_run_audit(files, audit_inputs, **overrides):
    folder = files["dir"]
    arguments = {
        "gate_metrics_path": folder / "gate_metrics.json", "test_path": folder / "test.csv",
        "audit_path": folder / "audit.csv", "thresholds_path": folder / "thresholds.yaml",
        "gate_path": files["gate_yaml"], "table_path": folder / "out" / "table.csv",
        "report_path": folder / "out" / "report.md", "expected_rows": None,
    }  # fmt: skip
    arguments.update(overrides)
    backend = FakeBackend(files["run"], audit_inputs["model"])
    return fa.run_audit("run-1", backend=backend, **arguments), arguments


def patch_expected_rows(monkeypatch):
    """Kept for readability: call_run_audit passes expected_rows=None (the sample has 500 rows)."""


def test_run_audit_writes_both_outputs_for_a_passed_candidate(files, audit_inputs, monkeypatch):
    patch_expected_rows(monkeypatch)
    status, arguments = call_run_audit(files, audit_inputs)
    assert status == "passed"
    table = pd.read_csv(arguments["table_path"])
    assert table.loc[table["variable"] == "all", "n"].iloc[0] == 500
    report = arguments["report_path"].read_text(encoding="utf-8")
    assert "hist_gradient_boosting" in report and files["run"].tags["test_set_sha256"] in report


def test_run_audit_twice_gives_the_same_bytes(files, audit_inputs, monkeypatch):
    patch_expected_rows(monkeypatch)
    _, arguments = call_run_audit(files, audit_inputs)
    first = (arguments["table_path"].read_bytes(), arguments["report_path"].read_bytes())
    audit_inputs["model"].calls = 0
    call_run_audit(files, audit_inputs)
    assert first == (arguments["table_path"].read_bytes(), arguments["report_path"].read_bytes())


def test_run_audit_of_a_rejected_candidate_writes_explicit_outputs_and_needs_no_model(files):
    import json

    (files["dir"] / "gate_metrics.json").write_text(json.dumps({
        "status": "rejected", "test_metrics": {}, "conditions": [],
    }))  # fmt: skip
    out = files["dir"] / "out"
    status = fa.run_audit("run-1", backend=None, gate_metrics_path=files["dir"] / "gate_metrics.json",
                          table_path=out / "t.csv", report_path=out / "r.md")  # fmt: skip
    assert status == "rejected"
    assert "audit non produit" in (out / "t.csv").read_text(encoding="utf-8")
    assert "audit non produit" in (out / "r.md").read_text(encoding="utf-8")


def test_run_audit_refuses_a_run_that_did_not_pass_the_gate(files, audit_inputs, monkeypatch):
    patch_expected_rows(monkeypatch)
    files["run"].tags["gate_status"] = "rejected"
    with pytest.raises(fa.AuditError, match="only a candidate accepted by the gate"):
        call_run_audit(files, audit_inputs)


def test_run_audit_refuses_another_test_set(files, audit_inputs, monkeypatch):
    patch_expected_rows(monkeypatch)
    files["run"].tags["test_set_sha256"] = "0" * 64
    with pytest.raises(fa.AuditError, match="not the fixed test set"):
        call_run_audit(files, audit_inputs)


def test_main_exit_code_2_when_the_verdict_file_is_missing(tmp_path, capsys):
    assert fa.main(["--gate-metrics", str(tmp_path / "absent.json")]) == 2
    assert "AUDIT ERROR" in capsys.readouterr().err


def test_main_writes_explicit_outputs_for_a_rejected_candidate_without_mlflow(tmp_path):
    import json

    metrics = tmp_path / "gate_metrics.json"
    metrics.write_text(json.dumps({"status": "rejected", "test_metrics": {}, "conditions": []}))
    code = fa.main(["--gate-metrics", str(metrics), "--table", str(tmp_path / "t.csv"),
                    "--report", str(tmp_path / "r.md")])  # fmt: skip
    assert code == 0 and "non produit" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_the_audit_never_modifies_a_configuration_file():
    source = (Path(fa.__file__)).read_text(encoding="utf-8")
    assert "safe_dump" not in source and "yaml.dump" not in source
    assert "configs/" not in source.replace("configs/thresholds", "").replace("configs/gate", "")


def test_numbers_are_finite_in_the_real_function_outputs(table):
    for column in table.select_dtypes("number").columns:
        values = table[column].dropna()
        assert all(math.isfinite(v) for v in values)
