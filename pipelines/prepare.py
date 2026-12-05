"""Prepare step: verify, read and validate the raw file, then write the prepared outputs.

Usage (from the repository root):
    python -m pipelines.prepare
    python -m pipelines.prepare --raw tests/fixtures/invalid_credit.csv --processed-dir /tmp/p

Order of operations (any failure stops with a non-zero exit code BEFORE anything is
written to the output directories):
    1. SHA256 of the raw file vs data/raw/SHA256SUMS
    2. read the raw file (CSV / XLS / XLSX, one or two header rows)
    3. rename PAY_0 -> PAY_1 and the target -> default, check the exact column set
    4. validate with the raw schema
    5. build the audit file and the prepared file, validate clean_education(prepared)
    6. write data/audit/audit_columns.csv and data/processed/prepared.csv

The raw file is never modified.
"""

import argparse
import hashlib
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from common.preprocessing import clean_education
from pipelines import schemas
from pipelines.schemas import DataValidationError

RAW_DIR = Path("data/raw")
DEFAULT_SUMS = RAW_DIR / "SHA256SUMS"
PROCESSED_DIR = Path("data/processed")
AUDIT_DIR = Path("data/audit")
RAW_EXTENSIONS = (".csv", ".xls", ".xlsx")
TARGET_ALIASES = (
    "default payment next month",
    "default.payment.next.month",
    "default_payment_next_month",
)


class PrepareError(Exception):
    """A problem with the raw file (checksum, format, columns, values)."""


# --- 1. checksum -------------------------------------------------------------------------


def find_raw_file(raw_dir: Path = RAW_DIR) -> Path:
    candidates = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in RAW_EXTENSIONS)
    if len(candidates) != 1:
        names = [p.name for p in candidates]
        raise PrepareError(f"expected exactly one raw data file in {raw_dir}, found: {names}")
    return candidates[0]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sums(sums_path: Path) -> dict[str, str]:
    """Parse a standard `sha256sum` file: '<hash>  <file name>' per line."""
    sums = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition(" ")
        sums[name.lstrip(" *")] = digest.lower()
    return sums


def verify_checksum(raw_path: Path, sums_path: Path) -> str:
    if not sums_path.exists():
        raise PrepareError(f"checksum file not found: {sums_path}")
    expected = parse_sums(sums_path).get(raw_path.name)
    if expected is None:
        raise PrepareError(f"no SHA256 entry for '{raw_path.name}' in {sums_path}")
    actual = sha256_of(raw_path)
    if actual != expected:
        raise PrepareError(
            f"SHA256 mismatch for '{raw_path.name}': expected {expected}, got {actual}. "
            "The raw file was modified or corrupted; refusing to continue."
        )
    return actual


# --- 2-3. read and normalize ---------------------------------------------------------------


def read_raw(path: Path) -> pd.DataFrame:
    """Read the raw file into a numeric DataFrame, handling an optional double header.

    The official UCI Excel file can have a first row 'X1 ... X23, Y' followed by the real
    names row; the header row is the first of the first three rows containing 'LIMIT_BAL'.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        table = pd.read_csv(path, header=None, dtype=object)
    elif suffix == ".xls":
        table = pd.read_excel(path, header=None, dtype=object, engine="xlrd")
    elif suffix == ".xlsx":
        table = pd.read_excel(path, header=None, dtype=object, engine="openpyxl")
    else:
        raise PrepareError(f"unsupported raw file type: {path.suffix}")

    header_index = None
    for i in range(min(3, len(table))):
        values = [str(v).strip() for v in table.iloc[i].tolist()]
        if "LIMIT_BAL" in values:
            header_index = i
            break
    if header_index is None:
        raise PrepareError("cannot find the header row (no 'LIMIT_BAL' in the first 3 rows)")

    body = table.iloc[header_index + 1 :].copy()
    body.columns = [str(v).strip() for v in table.iloc[header_index].tolist()]
    body = body.reset_index(drop=True)
    for column in body.columns:
        try:
            body[column] = pd.to_numeric(body[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise PrepareError(f"column '{column}' contains non-numeric values: {exc}") from exc
    return body


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """PAY_0 -> PAY_1, target -> default, then check that the column set is exactly as expected."""
    if not df.columns.is_unique:
        raise PrepareError("duplicated column names in the raw file")
    rename = {}
    if "PAY_0" in df.columns:
        if "PAY_1" in df.columns:
            raise PrepareError("both PAY_0 and PAY_1 are present in the raw file")
        rename["PAY_0"] = "PAY_1"
    targets = [c for c in df.columns if c in TARGET_ALIASES]
    if len(targets) > 1:
        raise PrepareError(f"several target columns found: {targets}")
    if targets:
        rename[targets[0]] = schemas.TARGET_COLUMN
    df = df.rename(columns=rename)

    missing = sorted(set(schemas.RAW_COLUMNS) - set(df.columns))
    extra = sorted(set(df.columns) - set(schemas.RAW_COLUMNS))
    if missing or extra:
        raise PrepareError(f"unexpected columns. Missing: {missing}. Unexpected: {extra}")
    return df[schemas.RAW_COLUMNS]


def cast_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Cast to the canonical dtypes (int64 / float64); refuse missing or non-integer values."""
    df = df.copy()
    for column in schemas.INT_COLUMNS + schemas.FLOAT_COLUMNS:
        series = df[column]
        n_missing = int(series.isna().sum())
        if n_missing:
            raise PrepareError(f"column '{column}' has {n_missing} missing value(s)")
        if column in schemas.INT_COLUMNS:
            if not ((series % 1) == 0).all():
                raise PrepareError(f"column '{column}' has non-integer values")
            df[column] = series.astype("int64")
        else:
            df[column] = series.astype("float64")
    return df


def count_content_duplicates(df: pd.DataFrame) -> int:
    """Number of rows identical to an earlier row on all columns except ID."""
    return int(df.drop(columns=[schemas.ID_COLUMN]).duplicated().sum())


# --- 4-6. run ---------------------------------------------------------------------------------


def run(
    raw_path: Path,
    sums_path: Path | None,
    processed_dir: Path = PROCESSED_DIR,
    audit_dir: Path = AUDIT_DIR,
) -> dict:
    """Run the whole step. sums_path=None skips the checksum (custom inputs only)."""
    if sums_path is not None:
        verify_checksum(raw_path, sums_path)

    df = cast_canonical(normalize_columns(read_raw(raw_path)))
    schemas.validate_raw(df)

    audit = df[schemas.AUDIT_COLUMNS].copy()
    prepared = df[[schemas.ID_COLUMN, *schemas.FEATURE_COLUMNS, schemas.TARGET_COLUMN]].copy()
    schemas.validate_clean(clean_education(prepared))

    processed_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_dir / "audit_columns.csv", index=False, lineterminator="\n")
    prepared.to_csv(processed_dir / "prepared.csv", index=False, lineterminator="\n")

    return {
        "rows": len(df),
        "default_rate": float(df[schemas.TARGET_COLUMN].mean()),
        "content_duplicates": count_content_duplicates(df),
    }


def write_quality_report(path: Path, raw_path: Path | None, message: str) -> None:
    """Readable data-quality report written when the validation stops the pipeline (French).

    Only called on failure and only when --report is given: on success nothing is written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    path.write_text(
        "# Rapport de qualité des données : fichier REFUSÉ\n\n"
        f"- Date (UTC) : {now}\n"
        f"- Fichier analysé : `{raw_path}`\n"
        "- Résultat : **validation échouée, le pipeline s'arrête avant tout entraînement**.\n"
        "- Aucun fichier de `data/processed/` ni de `data/audit/` n'a été écrit.\n\n"
        "## Problèmes détectés (champ, contrôle en échec, lignes fautives)\n\n"
        "Les numéros de ligne sont les index des lignes de données (0 = première ligne après "
        "l'en-tête).\n\n"
        f"```\n{message}\n```\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the credit-default data.")
    parser.add_argument("--raw", type=Path, help="raw file (default: the file in data/raw)")
    parser.add_argument(
        "--sums",
        type=Path,
        help="SHA256SUMS file. Default: data/raw/SHA256SUMS when --raw is not given; "
        "when --raw is given without --sums the checksum is skipped (test inputs only).",
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_DIR)
    parser.add_argument(
        "--report", type=Path, default=None,
        help="write a readable data-quality report here when the validation fails "
        "(default: no report file, the error is only printed)",
    )  # fmt: skip
    args = parser.parse_args(argv)

    try:
        if args.raw is None:
            raw_path, sums_path = find_raw_file(), args.sums or DEFAULT_SUMS
        else:
            raw_path, sums_path = args.raw, args.sums
            if sums_path is None:
                print("WARNING: custom --raw without --sums: checksum NOT verified", file=sys.stderr)
        summary = run(raw_path, sums_path, args.processed_dir, args.audit_dir)
    except (PrepareError, DataValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if args.report is not None:
            write_quality_report(args.report, args.raw or DEFAULT_SUMS.parent, str(exc))
            print(f"Data-quality report written: {args.report}", file=sys.stderr)
        return 1

    if summary["content_duplicates"]:
        print(
            f"WARNING: {summary['content_duplicates']} row(s) duplicated on all columns "
            "except ID (kept, see docs/data_dictionary.md)",
            file=sys.stderr,
        )
    print(f"OK: {summary['rows']} rows prepared, default rate {summary['default_rate']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
