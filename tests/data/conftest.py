import shutil
from pathlib import Path

import pandas as pd
import pytest

from pipelines import prepare, schemas


@pytest.fixture(scope="session")
def raw_path() -> Path:
    return prepare.find_raw_file()


@pytest.fixture(scope="session")
def real_frame(raw_path) -> pd.DataFrame:
    """The real raw file, renamed and cast (no schema validation)."""
    return prepare.cast_canonical(prepare.normalize_columns(prepare.read_raw(raw_path)))


@pytest.fixture(scope="session")
def prepared_outputs(tmp_path_factory) -> dict:
    """Run the prepare step on the real file into temporary directories (no DVC needed)."""
    base = tmp_path_factory.mktemp("prepared")
    processed, audit = base / "processed", base / "audit"
    prepare.run(prepare.find_raw_file(), prepare.DEFAULT_SUMS, processed, audit)
    return {
        "prepared": pd.read_csv(processed / "prepared.csv"),
        "audit": pd.read_csv(audit / "audit_columns.csv"),
    }


@pytest.fixture
def valid_frame() -> pd.DataFrame:
    """A tiny valid raw DataFrame (includes a negative BILL_AMT)."""
    rows = []
    for i in range(1, 4):
        row = {"ID": i, "SEX": 1 + i % 2, "MARRIAGE": 1, "AGE": 30 + i, "EDUCATION": 2}
        row["LIMIT_BAL"] = 50000.0
        row.update({c: 0 for c in schemas.PAY_COLUMNS})
        row.update({c: 1000.0 for c in schemas.BILL_COLUMNS})
        row.update({c: 100.0 for c in schemas.PAY_AMT_COLUMNS})
        row["default"] = i % 2
        rows.append(row)
    df = pd.DataFrame(rows)[schemas.RAW_COLUMNS]
    df.loc[0, "BILL_AMT1"] = -250.0
    return df.astype({c: "int64" for c in schemas.INT_COLUMNS})


@pytest.fixture
def tampered_copy(raw_path, tmp_path) -> dict:
    """A temporary copy of the raw file with one extra byte, next to the REAL checksum file.

    The real raw file is never touched.
    """
    copy = tmp_path / raw_path.name
    shutil.copy(raw_path, copy)
    with open(copy, "ab") as handle:
        handle.write(b"\n")
    sums = tmp_path / "SHA256SUMS"
    shutil.copy(prepare.DEFAULT_SUMS, sums)
    return {"raw": copy, "sums": sums, "dir": tmp_path}
