from pathlib import Path

import joblib
import pandas as pd
import pytest

from pipelines.schemas import FEATURE_COLUMNS, FLOAT_COLUMNS, INT_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
SAMPLE_PATH = FIXTURES / "sample_credit.csv"
JOBLIB_PATH = FIXTURES / "dummy_model.joblib"

# Example of docs/contract_api.md section 3.2 (POST /predict request).
CONTRACT_EXAMPLE = {
    "LIMIT_BAL": 50000, "AGE": 35, "EDUCATION": 2,
    "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 12000, "BILL_AMT2": 11500, "BILL_AMT3": 11000,
    "BILL_AMT4": 10500, "BILL_AMT5": 10000, "BILL_AMT6": 9500,
    "PAY_AMT1": 1500, "PAY_AMT2": 1500, "PAY_AMT3": 1400,
    "PAY_AMT4": 1400, "PAY_AMT5": 1300, "PAY_AMT6": 1200,
}  # fmt: skip


def typed(df: pd.DataFrame) -> pd.DataFrame:
    """The 21 inputs in canonical order with the contract dtypes (what the API builds)."""
    X = df[FEATURE_COLUMNS].copy()
    for column in INT_COLUMNS:
        if column in X.columns:
            X[column] = X[column].astype("int64")
    for column in FLOAT_COLUMNS:
        X[column] = X[column].astype("float64")
    return X


@pytest.fixture(autouse=True)
def _allow_gate_in_tests(monkeypatch):
    """The real gate sets QUALITY_GATE_RUNNING in the tests it launches (no recursion). These
    tests call the gate with FAKES, so they must not inherit that variable when they are
    themselves launched by the gate (condition 5)."""
    monkeypatch.delenv("QUALITY_GATE_RUNNING", raising=False)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def joblib_path() -> Path:
    return JOBLIB_PATH


@pytest.fixture(scope="session")
def sample_path() -> Path:
    return SAMPLE_PATH


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


@pytest.fixture(scope="session")
def X(sample) -> pd.DataFrame:
    return typed(sample)


@pytest.fixture(scope="session")
def model():
    return joblib.load(JOBLIB_PATH)


@pytest.fixture
def contract_example() -> pd.DataFrame:
    return typed(pd.DataFrame([CONTRACT_EXAMPLE]))
