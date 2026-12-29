"""Step 9: `show_registry --expect` and `feedback_metrics`, with stand-ins (no MLflow server)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import feedback_metrics as fm
from scripts import show_registry as sr


def make_row(version, aliases=(), **tags):
    return {"version": str(version), "aliases": sorted(aliases), "run_id": "", "created": "",
            "tags": {key: tags.get(key, "") for key in sr.TAG_COLUMNS}, "all_tags": tags}  # fmt: skip


# State after the promotion scenario: v5 in production, v4 its predecessor.
AFTER_RELEASE = [
    make_row(1), make_row(2), make_row(3),
    make_row(4, ["staging"], previous_production_version="1"),
    make_row(5, ["production"], previous_production_version="4", scenario="promotion"),
]


def test_expectations_that_hold_give_no_problem():
    assert sr.check_expectations(AFTER_RELEASE, [
        "production=5", "previous_production_version@5=4", "staging=4", "versions=5",
        "aliases@5=production", "aliases@1=none", "scenario@5=promotion", "scenario@4=none",
    ]) == []  # fmt: skip


def test_a_difference_is_reported_with_expected_and_observed_values():
    problems = sr.check_expectations(AFTER_RELEASE, ["production=4", "previous_production_version@5=1",
                                                     "versions=6", "aliases@4=production"])  # fmt: skip
    assert len(problems) == 4
    assert "production=4: expected '4', registry holds '5'" in problems[0]
    assert "expected '1', registry holds '4'" in problems[1]
    assert "versions=6: expected '6', registry holds '5'" in problems[2]
    assert "registry holds 'staging'" in problems[3]


def test_alias_absent_and_unknown_version_and_bad_syntax():
    assert sr.check_expectations(AFTER_RELEASE[:4], ["production=none"]) == []
    assert sr.check_expectations(AFTER_RELEASE, ["production=none"])  # an alias that exists
    assert "version 9 does not exist" in sr.check_expectations(AFTER_RELEASE, ["x@9=1"])[0]
    assert "expected KEY=VALUE" in sr.check_expectations(AFTER_RELEASE, ["nonsense"])[0]
    assert "unknown assertion" in sr.check_expectations(AFTER_RELEASE, ["whatever=1"])[0]


def test_non_promotion_proof_is_the_same_number_of_versions_and_the_same_aliases():
    before = AFTER_RELEASE
    after = [dict(r) for r in AFTER_RELEASE]  # nothing registered by a rejected candidate
    assert sr.check_expectations(after, [f"versions={len(before)}", "production=5", "staging=4"]) == []
    after.append(make_row(6))
    assert sr.check_expectations(after, [f"versions={len(before)}"])


def run_main(monkeypatch, capsys, rows, argv):
    import mlflow

    monkeypatch.setattr(mlflow, "MlflowClient", lambda tracking_uri: object())
    monkeypatch.setattr(sr, "collect_rows", lambda client: rows)
    code = sr.main(["--tracking-uri", "http://stub", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_command_line_exit_codes_and_messages(monkeypatch, capsys, tmp_path):
    code, out, _ = run_main(monkeypatch, capsys, AFTER_RELEASE, ["--expect", "production=5"])
    assert code == 0 and "REGISTRY CHECK: PASSED" in out
    code, _, err = run_main(monkeypatch, capsys, AFTER_RELEASE, ["--expect", "production=4"])
    assert code == 1 and "REGISTRY CHECK: FAILED" in err and "registry holds '5'" in err
    proof = tmp_path / "after.txt"
    run_main(monkeypatch, capsys, AFTER_RELEASE, ["--expect", "production=5", "--output", str(proof)])
    assert "REGISTRY CHECK: PASSED" in proof.read_text()  # the proof file holds table + verdict
    code, _, _ = run_main(monkeypatch, capsys, AFTER_RELEASE, [])
    assert code == 0  # without --expect: unchanged behaviour


def test_collect_rows_keeps_every_tag_for_the_assertions():
    mv = SimpleNamespace(version=5, tags={"scenario": "promotion", "gate_status": "passed"},
                         run_id="r", creation_timestamp=0, aliases=["staging"])  # fmt: skip
    client = SimpleNamespace(
        get_registered_model=lambda name: SimpleNamespace(aliases={"staging": 5}),
        search_model_versions=lambda query: [mv],
    )  # fmt: skip
    (row,) = sr.collect_rows(client)
    assert row["all_tags"]["scenario"] == "promotion" and row["aliases"] == ["staging"]


# --- feedback_metrics -------------------------------------------------------------------------


class FixedModel:
    def __init__(self, scores):
        self.scores = np.asarray(scores)

    def predict_proba(self, X):
        return np.column_stack([1 - self.scores[: len(X)], self.scores[: len(X)]])


def test_recall_and_brier_are_recomputed_per_version_with_the_service_definitions():
    from pipelines.schemas import FEATURE_COLUMNS

    base = {c: 1.0 for c in FEATURE_COLUMNS}
    frame = pd.DataFrame([{**base, "default": y, "model_version": v}
                          for y, v in [(1, "5"), (1, "5"), (0, "5"), (1, "4"), (0, "4")]])  # fmt: skip
    models = {"5": FixedModel([0.30, 0.10, 0.50]), "4": FixedModel([0.60, 0.05])}
    result = fm.compute_metrics(frame, lambda v: models[v], accept_below=0.18)
    assert result["5"]["count"] == 3 and result["5"]["positives"] == 2
    assert result["5"]["recall"] == pytest.approx(0.5)  # 0.30 >= 0.18 found, 0.10 missed
    assert result["5"]["brier"] == pytest.approx(((0.3 - 1) ** 2 + (0.1 - 1) ** 2 + 0.5**2) / 3)
    assert result["4"]["recall"] == 1.0 and result["4"]["brier"] == pytest.approx((0.4**2 + 0.05**2) / 2)


def test_cross_check_uses_the_written_tolerance():
    computed = {"5": {"count": 3, "positives": 2, "recall": 0.5, "brier": 0.2}}
    ok = fm.parse_published("5:count=3,recall=0.5000,brier=0.2000")
    assert fm.compare(computed, [ok]) == []  # 4 decimals: tolerance 1e-4
    strict = fm.parse_published("5:recall=0.500002")  # 6 decimals: tolerance 1e-6
    assert fm.compare(computed, [strict])
    assert "count 3 here vs 4 published" in fm.compare(computed, [fm.parse_published("5:count=4")])[0]
    assert "not in the CSV" in fm.compare(computed, [fm.parse_published("9:count=1")])[0]
    with pytest.raises(ValueError):
        fm.parse_published("5:foo=1")
    assert fm.tolerance_for("0.2865") == 1e-4 and fm.tolerance_for("0.286543") == 1e-6
