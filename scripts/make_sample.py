"""Build tests/fixtures/sample_credit.csv: a small, deterministic, stratified sample.

Usage (from the repository root):
    python -m scripts.make_sample

The sample is drawn from data/processed/prepared.csv (run `make pipeline` first if the
file is missing). It keeps the same columns as prepared.csv (ID, the 21 features, default),
so it never contains SEX or MARRIAGE. EDUCATION stays raw (0 to 6).

The file is versioned in Git: the CI of the API (no DVC, no MLflow) uses it.
Running the script twice gives the same file, byte for byte (seed = 42).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from pipelines.schemas import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN

SEED = 42
N_ROWS = 500
SOURCE = Path("data/processed/prepared.csv")
TARGET = Path("tests/fixtures/sample_credit.csv")
EXPECTED_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]


def stratified_sample(df: pd.DataFrame, n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Draw about n_rows rows keeping the share of default = 0 / 1; sorted by ID."""
    rate = df[TARGET_COLUMN].mean()
    n_positive = round(n_rows * rate)
    sizes = {1: n_positive, 0: n_rows - n_positive}
    parts = [
        df[df[TARGET_COLUMN] == label].sample(n=size, random_state=seed)
        for label, size in sizes.items()
    ]
    return pd.concat(parts).sort_values(ID_COLUMN).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the stratified test sample.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args(argv)

    if not args.source.exists():
        print(f"ERROR: {args.source} not found. Run 'make pipeline' first.", file=sys.stderr)
        return 1

    df = pd.read_csv(args.source)
    if list(df.columns) != EXPECTED_COLUMNS:
        print(f"ERROR: unexpected columns in {args.source}", file=sys.stderr)
        return 1

    sample = stratified_sample(df)
    args.target.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.target, index=False, lineterminator="\n")

    print(f"OK: {len(sample)} rows written to {args.target}")
    print(f"default rate: sample {sample[TARGET_COLUMN].mean():.4f} / full data "
          f"{df[TARGET_COLUMN].mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
