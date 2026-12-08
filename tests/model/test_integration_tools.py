"""Tests of the step 8 tools (show_registry, check_model_contract, verify_integration).

Synthetic inputs and simulated answers only: no MLflow server, no API, no data/processed/.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from common.preprocessing import clean_education
from pipelines.schemas import FEATURE_COLUMNS
from scripts import check_model_contract as cmc
from scripts import show_registry as sr
from scripts import verify_integration as vi

REPO_ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = {"accept_below": 0.18, "reject_from": 0.40}


# --- helpers ---------------------------------------------------------------------------------


def status_of(results, name_start):
    return next(r.status for r in results if r.name.startswith(name_start))


@pytest.fixture(scope="module")
def toy_pipeline(sample):
    X = cmc.typed_frame(sample[FEATURE_COLUMNS].to_dict("records"))
    steps = [("clean", FunctionTransformer(clean_education)),
             ("model", HistGradientBoostingClassifier(max_iter=10, random_state=42))]  # fmt: skip
    return Pipeline(steps).fit(X, sample["default"])


class EducationSensitive:
    """Stand-in for a model that forgot clean_education: the score depends on raw EDUCATION."""

    def predict_proba(self, X):
        p = 0.1 + 0.05 * X["EDUCATION"].to_numpy() / 6
        return np.column_stack([1 - p, p])


class FakeApi:
    """Simulated service: the score depends on the row, the decision follows the thresholds."""

    def __init__(self, version="4", alias="production", bug=None):
        self.version, self.alias, self.bug, self.count = version, alias, bug, 0

    def get(self, path):
        return 200, {"status": "ok", "model_loaded": True, "model_alias": self.alias,
                     "model_name": "credit_default_model", "model_version": self.version}  # fmt: skip

    def post(self, path, payload):
        extra = {"SEX", "MARRIAGE"} & set(payload)
        missing = [c for c in FEATURE_COLUMNS if c not in payload]
        too_young = payload.get("AGE", 99) < 18
        if extra or missing or too_young:
            field = (sorted(extra) + missing + ["AGE"])[0]
            return 422, {"error": {"code": "validation_error", "message": "Invalid input",
                                   "details": [{"field": field, "problem": "bad"}]}}  # fmt: skip
        self.count += 1
        p = fake_score(payload)
        decision = vi.recompute_decision(p, **THRESHOLDS)
        if self.bug == "decision":
            decision = "accept"
        return 200, {"request_id": f"00000000-0000-4000-8000-{self.count:012d}",
                     "default_probability": p, "decision": decision,
                     "model_name": "credit_default_model", "model_version": self.version,
                     "thresholds": THRESHOLDS}  # fmt: skip


def fake_score(payload):
    education = 4 if payload["EDUCATION"] in (0, 5, 6) else payload["EDUCATION"]
    return min(0.99, 0.05 + 0.1 * education + payload["PAY_1"] * 0.01 + payload["AGE"] / 1000)


def fake_local(frame):
    return np.array([fake_score(row) for row in frame.to_dict("records")])


def run(api, local=fake_local, registry_version="4", **kwargs):
    cases = [("sample row", p) for p in vi.select_rows(pd.read_csv(vi.SAMPLE_PATH), 5, 42)]
    return vi.run_verification(api, cases + vi.named_cases(), THRESHOLDS, "production", None,
                               registry_version, local, 1e-6, **kwargs)  # fmt: skip


# --- decision, thresholds, probabilities -----------------------------------------------------


def test_decision_boundaries_are_exact():
    a, r = THRESHOLDS["accept_below"], THRESHOLDS["reject_from"]
    assert vi.recompute_decision(0.0, a, r) == "accept"
    assert vi.recompute_decision(a - 1e-9, a, r) == "accept"
    assert vi.recompute_decision(a, a, r) == "review"  # p = accept_below -> review
    assert vi.recompute_decision(r - 1e-9, a, r) == "review"
    assert vi.recompute_decision(r, a, r) == "reject"  # p = reject_from -> reject
    assert vi.recompute_decision(1.0, a, r) == "reject"


def test_threshold_mismatch_between_run_and_file_is_a_warning():
    same = cmc.check_threshold_params({"accept_below": "0.18", "reject_from": "0.4"}, THRESHOLDS, False)
    assert same.status == cmc.OK
    other = cmc.check_threshold_params({"accept_below": "0.30", "reject_from": "0.4"}, THRESHOLDS, False)
    assert other.status == cmc.WARN and "0.300000" in other.detail and "0.180000" in other.detail
    assert cmc.check_threshold_params({}, THRESHOLDS, False).status == cmc.FAIL
    assert cmc.check_threshold_params({}, THRESHOLDS, True).status == cmc.INFO  # legacy


def test_probability_tolerance():
    largest, within = vi.compare_probabilities([0.1, 0.2], [0.1, 0.2 + 5e-7], 1e-6)
    assert within and largest == pytest.approx(5e-7)
    largest, within = vi.compare_probabilities([0.1, 0.2], [0.1, 0.2 + 5e-6], 1e-6)
    assert not within and largest == pytest.approx(5e-6)


# --- environment (version-skew) --------------------------------------------------------------

REPO_REQS = "scikit-learn==1.9.1\npandas==3.1.2\nnumpy==2.4.6\nmlflow==3.18.0\nskops==0.16.0\n"


def test_environment_identical_passes_and_skew_fails():
    good = cmc.check_environment(REPO_REQS + "cloudpickle==3.1.3\n", "3.11.9", REPO_REQS, "3.11")
    assert all(r.status == cmc.OK for r in good)
    skew = cmc.check_environment(REPO_REQS.replace("1.9.1", "1.8.0"), "3.11.9", REPO_REQS, "3.11")
    bad = next(r for r in skew if r.name.endswith("scikit-learn"))
    assert bad.status == cmc.FAIL and "1.8.0" in bad.detail and "1.9.1" in bad.detail
    assert cmc.exit_code(skew) == 1


def test_environment_python_minor_difference_and_missing_package():
    results = cmc.check_environment(REPO_REQS, "3.12.1", REPO_REQS, "3.11")
    assert status_of(results, "environment: python") == cmc.FAIL
    results = cmc.check_environment(REPO_REQS.replace("pandas==3.1.2\n", ""), "3.11.9", REPO_REQS, "3.11")
    assert status_of(results, "environment: pandas") == cmc.FAIL
    results = cmc.check_environment(REPO_REQS.replace("skops==0.16.0\n", ""), "3.11.9", REPO_REQS, "3.11")
    assert status_of(results, "environment: skops") == cmc.WARN  # reported, the image pins it anyway


def test_mlflow_skinny_is_accepted_for_mlflow_and_python_is_read_from_mlmodel():
    recorded = REPO_REQS.replace("mlflow==", "mlflow-skinny==")
    assert status_of(cmc.check_environment(recorded, "3.11.2", REPO_REQS, "3.11"), "environment: mlflow") == cmc.OK
    mlmodel = "flavors:\n  python_function:\n    python_version: 3.11.14\n"
    assert cmc.recorded_python_version(mlmodel) == "3.11.14"


# --- SQL file (read as text) -----------------------------------------------------------------


def test_real_init_db_sql_matches_the_contract():
    results = cmc.check_sql((REPO_ROOT / "serving" / "init_db.sql").read_text(encoding="utf-8"))
    assert all(r.status == cmc.OK for r in results), [r for r in results if r.status != cmc.OK]


def test_sql_with_sex_column_fails():
    sql = (REPO_ROOT / "serving" / "init_db.sql").read_text(encoding="utf-8")
    bad = sql.replace("AGE INTEGER NOT NULL,", "AGE INTEGER NOT NULL,\n    SEX INTEGER NOT NULL,")
    results = cmc.check_sql(bad)
    assert status_of(results, "sql: no SEX") == cmc.FAIL
    assert cmc.exit_code(results) == 1


def test_sql_with_swapped_columns_or_wrong_type_fails():
    sql = (REPO_ROOT / "serving" / "init_db.sql").read_text(encoding="utf-8")
    swapped = sql.replace("PAY_1 INTEGER NOT NULL,\n    PAY_2 INTEGER NOT NULL,",
                          "PAY_2 INTEGER NOT NULL,\n    PAY_1 INTEGER NOT NULL,")  # fmt: skip
    failed = [r for r in cmc.check_sql(swapped) if r.status == cmc.FAIL]
    assert failed and "position" in failed[0].detail
    typed = sql.replace("LIMIT_BAL REAL NOT NULL", "LIMIT_BAL INTEGER NOT NULL")
    failed = [r for r in cmc.check_sql(typed) if r.status == cmc.FAIL]
    assert failed and "LIMIT_BAL" in failed[0].detail
    assert cmc.check_sql("CREATE TABLE other (a TEXT);")[0].status == cmc.FAIL


# --- model: signature, pipeline, prediction, files -----------------------------------------------


def good_signature():
    inputs = [{"name": c, "type": "long" if c in cmc.INT_FEATURES else "double"} for c in FEATURE_COLUMNS]
    return inputs, [{"type": "tensor", "tensor-spec": {"dtype": "float64", "shape": [-1, 2]}}]


def test_signature_check():
    inputs, outputs = good_signature()
    assert cmc.check_signature(inputs, outputs).status == cmc.OK
    swapped = [inputs[1], inputs[0], *inputs[2:]]
    assert cmc.check_signature(swapped, outputs).status == cmc.FAIL
    wrong_shape = [{"type": "tensor", "tensor-spec": {"dtype": "float64", "shape": [-1]}}]
    assert cmc.check_signature(inputs, wrong_shape).status == cmc.FAIL


def test_good_pipeline_and_prediction_pass(toy_pipeline):
    assert all(r.status == cmc.OK for r in cmc.check_pipeline(toy_pipeline))
    results = cmc.check_prediction(toy_pipeline)
    assert [r.status for r in results] == [cmc.OK, cmc.OK]


def test_lambda_class_weight_and_wrong_cleaner_are_detected(sample):
    X = cmc.typed_frame(sample[FEATURE_COLUMNS].to_dict("records"))
    model = HistGradientBoostingClassifier(max_iter=5, random_state=42, class_weight="balanced")
    weighted = Pipeline([("clean", FunctionTransformer(clean_education)), ("model", model)]).fit(X, sample["default"])
    assert status_of(cmc.check_pipeline(weighted), "pipeline: no class_weight") == cmc.FAIL
    lam = Pipeline([("clean", FunctionTransformer(lambda df: df)), ("model", HistGradientBoostingClassifier(max_iter=5))])
    results = cmc.check_pipeline(lam)
    assert status_of(results, "pipeline: no lambda") == cmc.FAIL
    assert status_of(results, "pipeline: cleaning step") == cmc.FAIL
    assert cmc.check_pipeline(object())[0].status == cmc.FAIL


def test_education_equivalence_failure_is_detected():
    results = cmc.check_prediction(EducationSensitive())
    assert status_of(results, "prediction: EDUCATION") == cmc.FAIL


def test_artifact_files_expected_absence_for_legacy_versions_only():
    def missing(name):
        raise FileNotFoundError(name)

    legacy = cmc.check_artifact_files(missing, legacy=True)
    assert [r.status for r in legacy] == [cmc.INFO, cmc.INFO]
    strict = cmc.check_artifact_files(missing, legacy=False)
    assert [r.status for r in strict] == [cmc.FAIL, cmc.FAIL]
    reference = (REPO_ROOT / "tests" / "fixtures" / "reference_distribution_sample.json").read_text(encoding="utf-8")
    present = cmc.check_artifact_files(lambda n: "# card" if n.endswith(".md") else reference, legacy=False)
    assert [r.status for r in present] == [cmc.OK, cmc.OK]


def test_reference_file_broken_proportions_fail():
    reference = json.loads((REPO_ROOT / "tests" / "fixtures" / "reference_distribution_sample.json").read_text(encoding="utf-8"))
    reference["features"]["AGE"]["proportions"][0] += 0.01
    result = cmc.check_reference_file(json.dumps(reference))
    assert result.status == cmc.FAIL and "AGE" in result.detail
    assert cmc.check_reference_file("not json").status == cmc.FAIL


def test_tags_checks():
    good = {"gate_status": "passed", "contract_version": "1.2", "test_set_sha256": "ab" * 32}
    assert all(r.status == cmc.OK for r in cmc.check_tags(good, False))
    assert status_of(cmc.check_tags({**good, "gate_status": "rejected"}, False), "tag gate_status") == cmc.FAIL
    assert status_of(cmc.check_tags({**good, "test_set_sha256": "unavailable"}, False), "tag test_set") == cmc.FAIL
    assert cmc.check_tags({"dummy": "true"}, True)[0].status == cmc.INFO


# --- the running service (simulated) ----------------------------------------------------------------


def test_row_selection_is_deterministic_and_has_only_the_21_features(sample):
    first, second = vi.select_rows(sample, 20, 42), vi.select_rows(sample, 20, 42)
    assert first == second and len(first) == 20
    assert vi.select_rows(sample, 20, 7) != first
    assert all(list(row) == FEATURE_COLUMNS for row in first)
    assert not any({"SEX", "MARRIAGE", "ID", "default"} & set(row) for row in first)


def test_full_verification_passes_on_a_conforming_service():
    api = FakeApi()
    results, extras = run(api)
    assert [r for r in results if r.status == cmc.FAIL] == []
    assert cmc.exit_code(results) == 0
    assert extras["max_abs_diff"] == 0.0
    assert extras["n_predict_requests"] == extras["rows_written_to_predictions"] == 5 + len(vi.named_cases())
    assert api.count == extras["rows_written_to_predictions"]  # the 4 rejected requests wrote nothing


def test_wrong_decision_gives_failure_and_nonzero_exit_code():
    results, _ = run(FakeApi(bug="decision"))
    bad = next(r for r in results if r.name == "POST /predict: decision")
    assert bad.status == cmc.FAIL and "'accept'" in bad.detail
    assert cmc.exit_code(results) == 1


def test_score_mismatch_with_local_model_is_a_failure_with_the_maximal_gap():
    def shifted(frame):
        return fake_local(frame) + 1e-4

    results, extras = run(FakeApi(), local=shifted)
    bad = next(r for r in results if r.name == "same score as the local model")
    assert bad.status == cmc.FAIL and "0.000100" in bad.detail
    assert extras["max_abs_diff"] == pytest.approx(1e-4)


def test_health_with_old_version_or_wrong_alias_fails():
    results, extras = run(FakeApi(version="1"), registry_version="4")
    assert results[0].status == cmc.FAIL and "version 4" in results[0].detail
    assert len(results) == 1 and extras["n_predict_requests"] == 0
    results, _ = run(FakeApi(alias="staging"))
    assert results[0].status == cmc.FAIL and "model_alias" in results[0].detail
    results, _ = run(FakeApi(), registry_version=None)
    assert results[0].status == cmc.FAIL and "not readable" in results[0].detail


def test_422_format_check():
    good = {"error": {"code": "validation_error", "message": "Invalid input",
                      "details": [{"field": "SEX", "problem": "Extra inputs are not permitted"}]}}  # fmt: skip
    assert vi.check_validation_error(422, good, "SEX") is None
    assert "422" in vi.check_validation_error(200, good, "SEX")
    assert "format" in vi.check_validation_error(422, {"detail": [{"loc": ["body", "SEX"]}]}, "SEX")
    assert "AGE" in vi.check_validation_error(422, good, "AGE")


def test_response_with_bad_fields_ids_and_thresholds_is_reported():
    _, body = FakeApi().post("/predict", dict(cmc.CONTRACT_EXAMPLE))
    assert vi.check_response("x", 200, body, THRESHOLDS, "4") == []
    assert vi.check_response("x", 200, {**body, "request_id": "abc"}, THRESHOLDS, "4")[0][0] == "request_id"
    other = {**body, "thresholds": {"accept_below": 0.3, "reject_from": 0.6}}
    assert vi.check_response("x", 200, other, THRESHOLDS, "4")[0][0] == "thresholds"
    assert vi.check_response("x", 200, {**body, "default_probability": 1.2}, THRESHOLDS, "4")[0][0] == "probability"
    assert vi.check_response("x", 200, {k: v for k, v in body.items() if k != "decision"}, THRESHOLDS, "4")[0][0] == "contract fields"
    assert vi.check_response("x", 200, body, THRESHOLDS, "5")[0][0] == "model version"
    assert vi.check_response("x", 503, None, THRESHOLDS, "4")[0][0] == "http status"


def test_duplicate_request_id_is_a_failure():
    class DuplicateApi(FakeApi):
        def post(self, path, payload):
            status, body = super().post(path, payload)
            if status == 200:
                body = {**body, "request_id": "00000000-0000-4000-8000-000000000001"}
            return status, body

    results, _ = run(DuplicateApi())
    assert next(r for r in results if r.name == "POST /predict: request_id unique").status == cmc.FAIL


# --- show_registry ----------------------------------------------------------------------------------


def test_show_registry_table():
    def version(number, tags, aliases=()):
        return SimpleNamespace(version=str(number), tags=tags, run_id=f"run{number}", aliases=list(aliases),
                               creation_timestamp=1_765_000_000_000 + number)  # fmt: skip

    class Client:
        def get_registered_model(self, name):
            return SimpleNamespace(aliases={"production": "1", "staging": "4"})

        def search_model_versions(self, query):
            return [version(4, {"gate_status": "passed", "git_commit": "0123456789abcdef", "contract_version": "1.2"}),
                    version(1, {"dummy": "true"})]  # fmt: skip

    rows = sr.collect_rows(Client())
    assert [r["version"] for r in rows] == ["1", "4"]
    assert rows[0]["aliases"] == ["production"] and rows[1]["aliases"] == ["staging"]
    text = sr.format_table(rows, "http://localhost:5000", now=datetime(2026, 12, 8, 12, 0, tzinfo=UTC))
    assert "2026-12-08 12:00:00 UTC" in text and "0123456789" in text and "0123456789a" not in text
    assert "passed" in text and "true" in text
    assert "(no version registered)" in sr.format_table([], "uri")
