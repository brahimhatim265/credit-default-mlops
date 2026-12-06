"""Reference distribution of the model inputs, computed on the TRAIN set (step 6).

Usage (from the repository root):
    python -m pipelines.reference     # train.csv -> data/processed/reference_distribution.json
    python -m pipelines.reference --train tests/fixtures/sample_credit.csv \
        --output tests/fixtures/reference_distribution_sample.json \
        --source tests/fixtures/sample_credit.csv      # the small file given to person B

Contract: docs/contract_model.md section 6. Format: docs/reference_distribution_format.md.

Rules (written once, tested in tests/model/test_reference.py):
    * computed on the RAW values of the 21 features, exactly as the API receives and logs them
      (NO clean_education: an EDUCATION of 0 counts in the box 0, not in the box 4);
    * PAY_1..PAY_6 and EDUCATION ("categorical"): the interval IS the value; every legal value
      of the API has a box, with a proportion that may be 0;
    * the other 14 variables ("binned"): decile edges (0.1 ... 0.9), de-duplicated, open at both
      ends. Interval i holds x with  edges[i-1] < x <= edges[i]  (first: x <= edges[0],
      last: x > edges[-1]); in numpy: np.searchsorted(edges, x, side="left");
    * proportions are RAW (sum = 1). No epsilon here: person B applies it when computing the PSI;
    * the file is deterministic: no date, no run id, same bytes on every execution.
"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.schemas import FEATURE_COLUMNS, PAY_COLUMNS

FORMAT_VERSION = 1
CONTRACT_VERSION = "1.2"
DEFAULT_TRAIN = Path("data/processed/train.csv")
DEFAULT_OUTPUT = Path("data/processed/reference_distribution.json")
DEFAULT_SOURCE = "data/processed/train.csv"

# Every value the API accepts (contract_api.md section 2): one box each, even with 0 rows.
CATEGORICAL_VALUES = {
    **{column: list(range(-2, 9)) for column in PAY_COLUMNS},  # -2 .. 8
    "EDUCATION": list(range(7)),  # 0 .. 6, RAW value
}
DECILES = [i / 10 for i in range(1, 10)]


class ReferenceDistributionError(ValueError):
    """The train data or a reference file is not valid (message = what is wrong)."""


def _check_frame(train: pd.DataFrame) -> None:
    missing = [c for c in FEATURE_COLUMNS if c not in train.columns]
    if missing:
        raise ReferenceDistributionError(f"train data misses column(s): {missing}")
    if len(train) == 0:
        raise ReferenceDistributionError("train data is empty")
    nulls = train[FEATURE_COLUMNS].isna().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        raise ReferenceDistributionError(f"train data has missing values: {nulls.to_dict()}")


def bin_edges(values: pd.Series) -> list[float]:
    """Inner edges: deciles 0.1 .. 0.9 rounded to 6 decimals, de-duplicated, strictly increasing.

    Rounding comes BEFORE counting, so the proportions always describe the edges of the file;
    it also removes float noise (the file does not depend on the numpy version).
    """
    deciles = np.round(np.quantile(values.to_numpy(dtype="float64"), DECILES), 6)
    return [float(x) for x in np.unique(deciles)]  # np.unique sorts and removes duplicates


def bin_index(spec: dict, values) -> np.ndarray:
    """Index of the box of every value, following the convention of the format.

    This is the REFERENCE implementation of the convention (also used by the tests).
    """
    values = np.asarray(values)
    if spec["type"] == "categorical":
        labels = np.asarray(spec["values"])
        index = np.searchsorted(labels, values)  # labels are sorted
        found = (index < len(labels)) & (labels[np.minimum(index, len(labels) - 1)] == values)
        if not found.all():
            raise ReferenceDistributionError(
                f"value(s) outside the legal values: {np.unique(values[~found])}"
            )
        return index
    return np.searchsorted(np.asarray(spec["edges"], dtype="float64"), values, side="left")


def _proportions(spec: dict, values: pd.Series) -> list[float]:
    size = len(spec["values"]) if spec["type"] == "categorical" else len(spec["edges"]) + 1
    counts = np.bincount(bin_index(spec, values.to_numpy()), minlength=size)
    return [float(c) / len(values) for c in counts]


def build_reference_distribution(train: pd.DataFrame, source: str = DEFAULT_SOURCE) -> dict:
    """Pure function: DataFrame of the train set -> dictionary of the JSON file."""
    _check_frame(train)
    features = {}
    for column in FEATURE_COLUMNS:  # canonical order
        if column in CATEGORICAL_VALUES:
            spec = {"type": "categorical", "values": list(CATEGORICAL_VALUES[column])}
        else:
            spec = {"type": "binned", "edges": bin_edges(train[column])}
        spec["proportions"] = _proportions(spec, train[column])
        features[column] = spec
    reference = {
        "format_version": FORMAT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "source": source,
        "n_rows": len(train),
        "features": features,
    }
    check_reference(reference)
    return reference


def check_reference(reference: dict) -> None:
    """Raise ReferenceDistributionError if the structure breaks one rule of the format."""
    if list(reference["features"]) != FEATURE_COLUMNS:
        raise ReferenceDistributionError("features are not the 21 columns in canonical order")
    for name, spec in reference["features"].items():
        props = spec["proportions"]
        if spec["type"] == "binned":
            edges = spec["edges"]
            if len(props) != len(edges) + 1:
                raise ReferenceDistributionError(f"{name}: need len(proportions) = len(edges) + 1")
            if any(b <= a for a, b in itertools.pairwise(edges)):
                raise ReferenceDistributionError(f"{name}: edges must be strictly increasing")
        elif spec["type"] == "categorical":
            if len(props) != len(spec["values"]):
                raise ReferenceDistributionError(f"{name}: need len(proportions) = len(values)")
        else:
            raise ReferenceDistributionError(f"{name}: unknown type {spec['type']!r}")
        if any(not math.isfinite(p) or p < 0 for p in props):
            raise ReferenceDistributionError(f"{name}: proportions must be finite and >= 0")
        if abs(sum(props) - 1.0) > 1e-9:
            raise ReferenceDistributionError(f"{name}: proportions sum to {sum(props)}, expected 1")


def to_json(reference: dict) -> str:
    """Deterministic text (no NaN/Infinity allowed, fixed key order, final newline)."""
    return json.dumps(reference, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_reference(reference: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(reference), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build reference_distribution.json (train set).")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="text written in `source`")
    args = parser.parse_args(argv)
    if not args.train.is_file():
        print(f"ERROR: {args.train} not found. Run 'make pipeline' first.", file=sys.stderr)
        return 1
    try:
        reference = build_reference_distribution(pd.read_csv(args.train), args.source)
    except ReferenceDistributionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    write_reference(reference, args.output)
    n_binned = sum(s["type"] == "binned" for s in reference["features"].values())
    print(f"OK: {args.output} written ({reference['n_rows']} rows, {n_binned} binned "
          f"features, {len(reference['features']) - n_binned} categorical features)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
