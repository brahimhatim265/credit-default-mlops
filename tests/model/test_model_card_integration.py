"""Integration test (step 7): the model card travels with the REGISTERED version.

Needs the MLflow server (`make mlflow-up`); skipped, with a reason, when it does not answer (CI).
It uses the real method of promote.py (`MlflowRegistry.attach_model_card`, same technique as
reference_distribution.json) on a model logged in the test experiment, registers it under a
TEST model name (deleted at the end), then downloads the card AND the reference file by alias in a
NEW process where only common/ is importable. The real registry and its aliases are never touched.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
import mlflow
import requests
from mlflow import MlflowClient

from pipelines import train
from scripts import promote

pytestmark = pytest.mark.integration

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
TEST_EXPERIMENT = "credit-default-test"
TEST_MODEL = "credit_default_model_card_test"
THRESHOLDS = Path(__file__).resolve().parents[2] / "configs" / "thresholds.yaml"
DOWNLOAD = (
    "import sys, mlflow, mlflow.artifacts; mlflow.set_tracking_uri(sys.argv[1]);"
    "print(mlflow.artifacts.download_artifacts(artifact_uri=sys.argv[2]))"
)


@pytest.fixture(scope="module")
def registered(tmp_path_factory, sample_path):
    try:
        requests.get(f"{TRACKING_URI.rstrip('/')}/health", timeout=2).raise_for_status()
    except requests.RequestException:
        pytest.skip(f"MLflow server not reachable at {TRACKING_URI} (run 'make mlflow-up')")
    data_dir = tmp_path_factory.mktemp("processed")
    shutil.copy(sample_path, data_dir / "train.csv")
    (data_dir / "test.csv").write_bytes(b"test set bytes, never parsed")
    reference = data_dir / "reference_distribution.json"
    shutil.copy(sample_path.parent / "reference_distribution_sample.json", reference)
    result = train.train_reference(data_dir, 42, THRESHOLDS, calibration=None)
    reports = train.write_reports(result, tmp_path_factory.mktemp("reports"))
    info = train.log_to_mlflow(
        result, train.collect_tags(data_dir), reports, TRACKING_URI,
        experiment=TEST_EXPERIMENT, reference_path=reference,
    )  # fmt: skip
    card = tmp_path_factory.mktemp("card") / "model_card.md"
    card.write_text("# Model card of the integration test\n", encoding="utf-8")

    registry = promote.MlflowRegistry(TRACKING_URI)
    registry.attach_model_card(info["model_uri"], card)  # the method used by promote.py
    client = MlflowClient(tracking_uri=TRACKING_URI)
    version = mlflow.register_model(info["model_uri"], TEST_MODEL).version
    client.set_registered_model_alias(TEST_MODEL, "staging", version)
    yield {"card": card, "reference": reference, "version": version}
    client.delete_registered_model(TEST_MODEL)


@pytest.mark.parametrize("name", ["model_card.md", "reference_distribution.json"])
def test_registered_version_exposes_both_files_to_a_new_process(registered, tmp_path, name):
    shutil.copytree(Path(__file__).resolve().parents[2] / "common", tmp_path / "common")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # only common/ importable
    uri = f"models:/{TEST_MODEL}@staging/{name}"
    done = subprocess.run([sys.executable, "-c", DOWNLOAD, TRACKING_URI, uri], check=False,
                          cwd=tmp_path, env=env, capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 0, done.stderr[-1500:]
    downloaded = Path(done.stdout.strip().splitlines()[-1])
    expected = registered["card"] if name == "model_card.md" else registered["reference"]
    assert downloaded.read_bytes() == expected.read_bytes()
    if name == "reference_distribution.json":
        json.loads(downloaded.read_text(encoding="utf-8"))
