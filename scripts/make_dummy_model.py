"""Build the DUMMY model of the contract (docs/contract_model.md section 8).

Usage (from the repository root, MLflow server running: `make mlflow-up`):
    MLFLOW_TRACKING_URI=http://localhost:5000 python -m scripts.make_dummy_model
    (or simply: make dummy-model)

What it does:
    1. trains a plain logistic regression Pipeline on tests/fixtures/sample_credit.csv
       (step 1 = clean_education from common/preprocessing.py, imported, never redefined);
    2. registers it in MLflow as `credit_default_model` (flavor sklearn, signature,
       code_paths=common), sets the alias `production` and the tag `dummy=true`;
    3. saves the same Pipeline to tests/fixtures/dummy_model.joblib (tests without MLflow).

This model is a FAKE: trained on ~500 rows, never evaluated, no metrics. It only
unblocks the API work. Running the script again creates a NEW registered version and
moves the alias `production` to it (accepted behaviour).
"""

import inspect
import os
import subprocess
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import requests
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common.preprocessing import clean_education
from pipelines.schemas import FEATURE_COLUMNS, FLOAT_COLUMNS, INT_COLUMNS, TARGET_COLUMN

SEED = 42
MODEL_NAME = "credit_default_model"
ALIAS = "production"
CONTRACT_VERSION = "1.2"
EXPERIMENT = "credit-default-dummy"
SAMPLE_PATH = Path("tests/fixtures/sample_credit.csv")
JOBLIB_PATH = Path("tests/fixtures/dummy_model.joblib")
DEFAULT_TRACKING_URI = "http://localhost:5000"


def typed_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 21 model inputs, in canonical order, with the dtypes of the contract."""
    X = df[FEATURE_COLUMNS].copy()
    for column in FEATURE_COLUMNS:
        if column in INT_COLUMNS:
            X[column] = X[column].astype("int64")
        elif column in FLOAT_COLUMNS:
            X[column] = X[column].astype("float64")
    return X


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            # Named function (no lambda): the pickle only stores its import path.
            ("clean_education", FunctionTransformer(clean_education, validate=False)),
            # Columns are selected by NAME; anything else is dropped.
            (
                "preprocess",
                ColumnTransformer([("scale", StandardScaler(), FEATURE_COLUMNS)], remainder="drop"),
            ),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def check_signature(signature) -> None:
    """Fail loudly if pandas 3 produced string/object columns instead of double/long."""
    inputs = signature.inputs.to_dict()
    names = [c["name"] for c in inputs]
    assert names == FEATURE_COLUMNS, f"signature columns differ from contract: {names}"
    for column in inputs:
        expected = "double" if column["name"] in FLOAT_COLUMNS else "long"
        assert column["type"] == expected, f"{column['name']}: {column['type']} != {expected}"
    output = signature.outputs.to_dict()[0]["tensor-spec"]
    assert output["dtype"] == "float64" and list(output["shape"]) == [-1, 2], output


def server_is_up(uri: str) -> bool:
    try:
        return requests.get(f"{uri.rstrip('/')}/health", timeout=3).ok
    except requests.RequestException:
        return False


def main() -> int:
    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    if not server_is_up(uri):
        print(f"ERROR: MLflow server not reachable at {uri}. Run 'make mlflow-up' first.",
              file=sys.stderr)
        return 1
    if not SAMPLE_PATH.exists():
        print(f"ERROR: {SAMPLE_PATH} not found. Run 'make sample' first.", file=sys.stderr)
        return 1

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)

    sample = pd.read_csv(SAMPLE_PATH)
    X, y = typed_features(sample), sample[TARGET_COLUMN]
    pipeline = build_pipeline().fit(X, y)
    probabilities = pipeline.predict_proba(X)
    signature = infer_signature(X, probabilities)
    check_signature(signature)

    commit = git_commit()
    tags = {"dummy": "true", "contract_version": CONTRACT_VERSION, "git_commit": commit}
    log_model_params = inspect.signature(mlflow.sklearn.log_model).parameters
    name_argument = "name" if "name" in log_model_params else "artifact_path"  # MLflow 3 vs 2

    with mlflow.start_run(run_name="dummy-model") as run:
        mlflow.set_tags(tags)
        mlflow.log_params({"model_type": "dummy_logistic_regression", "seed": SEED})
        # No metric on purpose: the dummy model is not evaluated.
        info = mlflow.sklearn.log_model(
            pipeline,
            **{name_argument: "model"},
            signature=signature,
            registered_model_name=MODEL_NAME,
            code_paths=["common"],
            skops_trusted_types=["common.preprocessing.clean_education"],
        )

    client = MlflowClient()
    version = getattr(info, "registered_model_version", None)
    if version is None:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = next(v.version for v in versions if v.run_id == run.info.run_id)
    version = str(version)
    for key, value in tags.items():
        client.set_model_version_tag(MODEL_NAME, version, key, value)
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version)

    joblib.dump(pipeline, JOBLIB_PATH)

    print(f"OK: registered {MODEL_NAME} version {version} (alias '{ALIAS}', tag dummy=true)")
    print(f"Load with: mlflow.sklearn.load_model('models:/{MODEL_NAME}@{ALIAS}')")
    print(f"MLflow URL: {uri}   run id: {run.info.run_id}")
    print(f"Joblib file: {JOBLIB_PATH} ({JOBLIB_PATH.stat().st_size} bytes)")
    print("WARNING: this is a DUMMY model, not evaluated, do not present it as a real model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
