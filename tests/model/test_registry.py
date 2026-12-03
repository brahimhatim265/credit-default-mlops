"""Registry tests: they need the MLflow server (`make mlflow-up`) and a registered model
(`make dummy-model`). They are skipped when the server does not answer, so that
`make test-model` stays green in the CI (no MLflow there).
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import mlflow
import pytest
import requests
from mlflow import MlflowClient

from pipelines.schemas import FEATURE_COLUMNS, FLOAT_COLUMNS

pytestmark = pytest.mark.integration

MODEL_NAME = "credit_default_model"
MODEL_URI = f"models:/{MODEL_NAME}@production"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")


@pytest.fixture(scope="module")
def client():
    try:
        requests.get(f"{TRACKING_URI.rstrip('/')}/health", timeout=2).raise_for_status()
    except requests.RequestException:
        pytest.skip(f"MLflow server not reachable at {TRACKING_URI} (run 'make mlflow-up')")
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()


@pytest.fixture(scope="module")
def production_version(client):
    return client.get_model_version_by_alias(MODEL_NAME, "production")


def test_alias_production_exists(production_version):
    assert production_version.name == MODEL_NAME
    assert production_version.version


def test_a_registered_version_carries_the_dummy_tag(client, production_version):
    # Searches all versions so that the test still holds once the real model is production.
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    assert any(v.tags.get("dummy") == "true" for v in versions)
    assert production_version.tags.get("contract_version") == "1.2"


def test_registered_signature_matches_the_contract(client, production_version):
    signature = mlflow.models.Model.load(MODEL_URI).signature
    inputs = signature.inputs.to_dict()
    assert [c["name"] for c in inputs] == FEATURE_COLUMNS
    for column in inputs:
        expected = "double" if column["name"] in FLOAT_COLUMNS else "long"
        assert column["type"] == expected, column
    output = signature.outputs.to_dict()[0]["tensor-spec"]
    assert output["dtype"] == "float64"
    assert list(output["shape"]) == [-1, 2]


def test_load_model_by_alias_and_predict(client, contract_example):
    model = mlflow.sklearn.load_model(MODEL_URI)
    proba = model.predict_proba(contract_example)
    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0, 1] <= 1.0


LOAD_SCRIPT = textwrap.dedent(
    """
    import io, json, sys
    import mlflow, mlflow.sklearn
    import pandas as pd
    mlflow.set_tracking_uri(sys.argv[1])
    X = pd.read_json(io.StringIO(sys.argv[3]), orient="records").astype(json.loads(sys.argv[4]))
    model = mlflow.sklearn.load_model(sys.argv[2])
    proba = model.predict_proba(X)
    assert proba.shape == (1, 2) and 0.0 <= proba[0, 1] <= 1.0
    import common
    print("fresh-process-ok", common.__file__)
    """
)


def _load_in_fresh_process(cwd, contract_example):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    args = [
        sys.executable, "-c", LOAD_SCRIPT, TRACKING_URI, MODEL_URI,
        contract_example.to_json(orient="records"),
        json.dumps({c: str(t) for c, t in contract_example.dtypes.items()}),
    ]  # fmt: skip
    return subprocess.run(
        args, check=False, cwd=cwd, env=env, capture_output=True, text=True
    )


def test_load_in_a_fresh_process_where_only_common_is_importable(
    client, contract_example, tmp_path, repo_root
):
    shutil.copytree(repo_root / "common", tmp_path / "common")
    result = _load_in_fresh_process(tmp_path, contract_example)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "fresh-process-ok" in result.stdout


def test_code_paths_alone_is_enough_to_load_in_an_empty_folder(
    client, contract_example, tmp_path
):
    """The artifact ships its own copy of common/ (code_paths), so even an empty working
    folder works. If this fails, the API image must install/copy common/ (decision #41)."""
    result = _load_in_fresh_process(tmp_path, contract_example)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "fresh-process-ok" in result.stdout
