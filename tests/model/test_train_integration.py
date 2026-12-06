"""Integration test of pipelines/train.py: needs the MLflow server (`make mlflow-up`).

Skipped (with a reason) when the server does not answer, so that `make test-model` stays
green in the CI. The run is logged in a separate experiment (`credit-default-test`) on the
500-row sample, so the real `credit-default` experiment is never polluted. The registry must
stay untouched (decision: registration is done by promote.py after the gate).
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
import mlflow
import requests
from mlflow import MlflowClient

from pipelines import train

pytestmark = pytest.mark.integration

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
TEST_EXPERIMENT = "credit-default-test"
MODEL_NAME = "credit_default_model"
CONTRACT_METRIC_NAMES = {
    "pr_auc", "recall_at_threshold", "precision_at_threshold", "f1_at_threshold", "brier",
}  # fmt: skip
THRESHOLDS = Path(__file__).resolve().parents[2] / "configs" / "thresholds.yaml"


def _registry_state(client):
    """Versions and the versions behind `production` / `staging`: compared BEFORE / AFTER the
    test, never against an absolute value (promote.py and release.py change the registry)."""
    versions = sorted(v.version for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
    aliases = {}
    for name in ("production", "staging"):
        try:
            aliases[name] = client.get_model_version_by_alias(MODEL_NAME, name).version
        except mlflow.exceptions.MlflowException:
            aliases[name] = None
    return versions, aliases


@pytest.fixture(scope="module")
def logged(tmp_path_factory, sample_path):
    try:
        requests.get(f"{TRACKING_URI.rstrip('/')}/health", timeout=2).raise_for_status()
    except requests.RequestException:
        pytest.skip(f"MLflow server not reachable at {TRACKING_URI} (run 'make mlflow-up')")

    client = MlflowClient(tracking_uri=TRACKING_URI)
    before = _registry_state(client)

    data_dir = tmp_path_factory.mktemp("processed")
    shutil.copy(sample_path, data_dir / "train.csv")
    (data_dir / "test.csv").write_bytes(b"test set bytes, never parsed")
    reference = data_dir / "reference_distribution.json"
    shutil.copy(sample_path.parent / "reference_distribution_sample.json", reference)
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    reports = train.write_reports(result, tmp_path_factory.mktemp("reports"))
    tags = train.collect_tags(data_dir)
    info = train.log_to_mlflow(
        result, tags, reports, TRACKING_URI, experiment=TEST_EXPERIMENT, reference_path=reference
    )
    return {
        "client": client, "before": before, "info": info, "result": result, "tags": tags,
        "reference": reference,
    }  # fmt: skip


def test_run_has_params_metrics_and_tags(logged):
    run = logged["client"].get_run(logged["info"]["run_id"])
    params, metrics, tags = run.data.params, run.data.metrics, run.data.tags

    for key in ("model_type", "seed", "split", "cv_folds", "accept_below", "reject_from"):
        assert key in params, key
    assert params["seed"] == "42" and params["split"] == "70/15/15" and params["cv_folds"] == "5"

    assert {"cv_pr_auc", "cv_roc_auc", "cv_brier"} <= set(metrics)
    assert {"cv_recall_at_threshold", "cv_precision_at_threshold", "cv_f1_at_threshold"} <= set(
        metrics
    )
    assert not set(metrics) & CONTRACT_METRIC_NAMES  # those names belong to the gate

    for key in ("git_commit", "data_sha256", "dvc_lock_hash", "test_set_sha256"):
        assert tags.get(key), key
    assert tags["contract_version"] == "1.2"
    assert "gate_status" not in tags and "dummy" not in tags


def test_run_has_the_calibration_artifacts(logged):
    names = {a.path for a in logged["client"].list_artifacts(logged["info"]["run_id"])}
    assert {"calibration_curve.png", "calibration_report.json"} <= names


def test_registry_is_untouched(logged):
    assert _registry_state(logged["client"]) == logged["before"]


LOAD_SCRIPT = textwrap.dedent(
    """
    import io, json, sys
    import mlflow, mlflow.sklearn
    import pandas as pd
    mlflow.set_tracking_uri(sys.argv[1])
    X = pd.read_json(io.StringIO(sys.argv[3]), orient="records").astype(json.loads(sys.argv[4]))
    model = mlflow.sklearn.load_model(sys.argv[2])
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2) and ((proba >= 0) & (proba <= 1)).all()
    import common
    print("fresh-process-ok", common.__file__)
    """
)


def test_model_of_the_run_loads_in_a_fresh_process_where_only_common_is_importable(
    logged, tmp_path, repo_root
):
    model_uri = logged["info"]["model_uri"]
    assert model_uri, "log_model did not return a model URI"
    X = logged["result"].X.head(5)
    shutil.copytree(repo_root / "common", tmp_path / "common")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    args = [
        sys.executable, "-c", LOAD_SCRIPT, TRACKING_URI, model_uri,
        X.to_json(orient="records"), json.dumps({c: str(t) for c, t in X.dtypes.items()}),
    ]  # fmt: skip
    result = subprocess.run(
        args, check=False, cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "fresh-process-ok" in result.stdout


def test_logged_model_signature_matches_the_contract(logged):
    train.check_signature(mlflow.models.Model.load(logged["info"]["model_uri"]).signature)


def test_reference_file_is_inside_the_model_folder_next_to_mlmodel(logged):
    files = {f.path for f in logged["client"].list_logged_model_artifacts(logged["info"]["model_id"])}
    assert {"MLmodel", "reference_distribution.json"} <= files


def test_registered_version_exposes_the_reference_to_a_new_process(logged, tmp_path):
    """What person B does: download the file from the registry by alias, in another process."""
    name, client = "credit_default_model_reference_test", logged["client"]
    version = mlflow.register_model(logged["info"]["model_uri"], name).version
    try:
        client.set_registered_model_alias(name, "staging", version)
        code = (
            "import sys, mlflow, mlflow.artifacts; mlflow.set_tracking_uri(sys.argv[1]);"
            "print(mlflow.artifacts.download_artifacts(artifact_uri=sys.argv[2]))"
        )
        uri = f"models:/{name}@staging/reference_distribution.json"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run([sys.executable, "-c", code, TRACKING_URI, uri], check=False,
                              cwd=tmp_path, env=env, capture_output=True, text=True)  # fmt: skip
        assert done.returncode == 0, done.stderr[-1500:]
        downloaded = Path(done.stdout.strip().splitlines()[-1])
        assert json.loads(downloaded.read_text(encoding="utf-8")) == json.loads(
            logged["reference"].read_text(encoding="utf-8")
        )
    finally:
        client.delete_registered_model(name)
