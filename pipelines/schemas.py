"""Pandera schemas for the credit-default dataset: raw (ingestion) and clean.

Contract references: docs/contract_api.md section 2, decisions #9 and #10.
- Raw schema: tolerates the undocumented values of the dataset (EDUCATION 0/5/6, MARRIAGE 0).
- Clean schema: same rules, EDUCATION must be in {1, 2, 3, 4} (after clean_education).
- BILL_AMT*: no lower bound (negative bills are legitimate), sanity bound +-10^7 only.
"""

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

ID_COLUMN = "ID"
TARGET_COLUMN = "default"
PAY_COLUMNS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Canonical order of the 21 model features (same as the API contract).
FEATURE_COLUMNS = ["LIMIT_BAL", "AGE", "EDUCATION", *PAY_COLUMNS, *BILL_COLUMNS, *PAY_AMT_COLUMNS]
AUDIT_COLUMNS = ["ID", "SEX", "MARRIAGE", "AGE", "EDUCATION"]
RAW_COLUMNS = [ID_COLUMN, "SEX", "MARRIAGE", *FEATURE_COLUMNS, TARGET_COLUMN]

INT_COLUMNS = [ID_COLUMN, "SEX", "MARRIAGE", "AGE", "EDUCATION", *PAY_COLUMNS, TARGET_COLUMN]
FLOAT_COLUMNS = ["LIMIT_BAL", *BILL_COLUMNS, *PAY_AMT_COLUMNS]

BILL_SANITY_BOUND = 10_000_000


class DataValidationError(ValueError):
    """Raised when a DataFrame does not satisfy a schema. The message is a readable report."""


def _build_schema(education_values: list[int], require_audit_columns: bool, name: str):
    columns = {
        ID_COLUMN: pa.Column("int64", nullable=False, unique=True),
        "SEX": pa.Column(
            "int64", pa.Check.isin([1, 2]), nullable=False, required=require_audit_columns
        ),
        "MARRIAGE": pa.Column(
            "int64", pa.Check.isin([0, 1, 2, 3]), nullable=False, required=require_audit_columns
        ),
        "LIMIT_BAL": pa.Column("float64", pa.Check.greater_than(0), nullable=False),
        "AGE": pa.Column("int64", pa.Check.in_range(18, 100), nullable=False),
        "EDUCATION": pa.Column("int64", pa.Check.isin(education_values), nullable=False),
        TARGET_COLUMN: pa.Column("int64", pa.Check.isin([0, 1]), nullable=False),
    }
    for col in PAY_COLUMNS:
        columns[col] = pa.Column("int64", pa.Check.in_range(-2, 8), nullable=False)
    for col in BILL_COLUMNS:
        columns[col] = pa.Column(
            "float64", pa.Check.in_range(-BILL_SANITY_BOUND, BILL_SANITY_BOUND), nullable=False
        )
    for col in PAY_AMT_COLUMNS:
        columns[col] = pa.Column(
            "float64", pa.Check.greater_than_or_equal_to(0), nullable=False
        )
    # strict=True: any column not listed here is an error.
    return pa.DataFrameSchema(columns, strict=True, name=name)


# Raw: the 3 audit columns (ID, SEX, MARRIAGE) must be present, EDUCATION 0..6 tolerated.
RAW_SCHEMA = _build_schema(list(range(7)), require_audit_columns=True, name="raw")
# Clean: SEX / MARRIAGE optional (prepared.csv does not contain them), EDUCATION in 1..4.
CLEAN_SCHEMA = _build_schema([1, 2, 3, 4], require_audit_columns=False, name="clean")


def _format_failures(label: str, exc: Exception) -> str:
    cases = getattr(exc, "failure_cases", None)
    lines = [f"{label} schema validation failed:"]
    if cases is None or len(cases) == 0:
        lines.append(f"  {exc}")
        return "\n".join(lines)
    cases = cases.copy()
    cases["column"] = cases["column"].astype("object").where(cases["column"].notna(), "(table)")
    cases["check"] = cases["check"].astype("object").astype(str)
    for (column, check), group in cases.groupby(["column", "check"], sort=True):
        indexes = group["index"].dropna()
        n_rows = indexes.nunique() if len(indexes) else len(group)
        examples = ", ".join(repr(v) for v in group["failure_case"].head(3))
        where = f" (first row indexes: {indexes.head(3).tolist()})" if len(indexes) else ""
        lines.append(
            f"  - column {column}: check '{check}' failed on {n_rows} row(s){where}; "
            f"example values: {examples}"
        )
    return "\n".join(lines)


def _validate(df: pd.DataFrame, schema, label: str) -> pd.DataFrame:
    try:
        # lazy=True: collect all errors instead of stopping at the first one.
        return schema.validate(df, lazy=True)
    except (SchemaErrors, SchemaError) as exc:
        raise DataValidationError(_format_failures(label, exc)) from exc


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw DataFrame (after renaming PAY_0 -> PAY_1 and the target -> default)."""
    return _validate(df, RAW_SCHEMA, "Raw")


def validate_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a DataFrame after clean_education (EDUCATION in {1, 2, 3, 4})."""
    return _validate(df, CLEAN_SCHEMA, "Clean")
