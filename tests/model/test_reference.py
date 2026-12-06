"""reference_distribution.json (step 6, contract section 6): no DVC, no MLflow, no data/."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipelines import reference
from pipelines.reference import ReferenceDistributionError as RefError
from pipelines.schemas import FEATURE_COLUMNS, PAY_AMT_COLUMNS, PAY_COLUMNS

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SAMPLE = FIXTURES / "sample_credit.csv"
SAMPLE_REFERENCE = FIXTURES / "reference_distribution_sample.json"


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE)


@pytest.fixture(scope="module")
def built(sample) -> dict:
    return reference.build_reference_distribution(sample, "tests/fixtures/sample_credit.csv")


def test_features_are_the_21_columns_in_canonical_order(built):
    assert list(built["features"]) == FEATURE_COLUMNS
    assert built["n_rows"] == 500
    assert built["format_version"] == 1 and built["contract_version"] == "1.2"


def test_proportions_sum_to_one(built):
    for name, spec in built["features"].items():
        assert abs(sum(spec["proportions"]) - 1.0) < 1e-9, name


def test_binned_shapes_and_strictly_increasing_edges(built):
    for name, spec in built["features"].items():
        if spec["type"] != "binned":
            continue
        assert len(spec["proportions"]) == len(spec["edges"]) + 1, name
        assert all(b > a for a, b in itertools.pairwise(spec["edges"])), name


def test_pay_amount_with_many_zeros_has_fewer_intervals_without_duplicates():
    frame = pd.read_csv(SAMPLE)
    for column in PAY_AMT_COLUMNS:  # 80 % of zeros: deciles 0.1..0.8 are all 0
        frame.loc[frame.index[: int(0.8 * len(frame))], column] = 0.0
    spec = reference.build_reference_distribution(frame)["features"]["PAY_AMT1"]
    assert spec["edges"][0] == 0.0
    assert len(spec["edges"]) < 9  # de-duplicated: fewer than 10 intervals is normal
    assert spec["proportions"][0] >= 0.8  # the first box (x <= 0) holds all the zeros


def test_constant_column_gives_a_single_open_interval():
    frame = pd.read_csv(SAMPLE)
    frame["LIMIT_BAL"] = 50000.0
    spec = reference.build_reference_distribution(frame)["features"]["LIMIT_BAL"]
    assert spec["edges"] == [50000.0] and spec["proportions"] == [1.0, 0.0]


def test_categorical_features_list_every_legal_value(built):
    for column in PAY_COLUMNS:
        spec = built["features"][column]
        assert spec["type"] == "categorical"
        assert spec["values"] == list(range(-2, 9)) and len(spec["proportions"]) == 11
    spec = built["features"]["EDUCATION"]
    assert spec["values"] == list(range(7)) and len(spec["proportions"]) == 7
    # A legal value that never occurs in the train set still has its box (proportion 0).
    frame = pd.read_csv(SAMPLE)
    frame["PAY_1"] = 0
    spec = reference.build_reference_distribution(frame)["features"]["PAY_1"]
    assert spec["proportions"][spec["values"].index(0)] == 1.0
    assert spec["proportions"][spec["values"].index(8)] == 0.0


def test_values_are_raw_education_0_counts_in_box_0_not_in_box_4():
    frame = pd.read_csv(SAMPLE)
    frame["EDUCATION"] = 1
    frame.loc[frame.index[:10], "EDUCATION"] = 0  # 10 rows with the raw undocumented value
    spec = reference.build_reference_distribution(frame)["features"]["EDUCATION"]
    assert spec["proportions"][0] == pytest.approx(10 / len(frame))
    assert spec["proportions"][4] == 0.0


def test_round_trip_convention_gives_back_the_proportions_of_the_file(sample, built):
    """Applying the interval convention to the train data gives exactly the file's proportions."""
    for name, spec in built["features"].items():
        index = reference.bin_index(spec, sample[name].to_numpy())
        size = len(spec["proportions"])
        again = np.bincount(index, minlength=size) / len(sample)
        assert again.tolist() == spec["proportions"], name


def test_convention_on_the_edges_and_outside_the_range():
    spec = {"type": "binned", "edges": [10.0, 20.0], "proportions": [0, 0, 0]}
    x = np.array([-1e9, 10.0, 10.0001, 20.0, 20.0001, 1e9])
    assert reference.bin_index(spec, x).tolist() == [0, 0, 1, 1, 2, 2]  # open at both ends


def test_illegal_category_value_is_refused():
    spec = {"type": "categorical", "values": [0, 1], "proportions": [0, 0]}
    with pytest.raises(RefError, match="outside the legal values"):
        reference.bin_index(spec, np.array([0, 5]))


def test_missing_column_and_missing_values_are_refused(sample):
    with pytest.raises(RefError, match="misses column"):
        reference.build_reference_distribution(sample.drop(columns=["AGE"]))
    broken = sample.copy()
    broken.loc[0, "AGE"] = np.nan
    with pytest.raises(RefError, match="missing values"):
        reference.build_reference_distribution(broken)


def test_id_and_target_are_not_in_the_file(built):
    assert "ID" not in built["features"] and "default" not in built["features"]


def test_json_is_valid_without_nan_or_infinity(built):
    text = reference.to_json(built)
    forbidden = ("NaN", "Infinity")
    assert not any(word in text for word in forbidden)
    loaded = json.loads(text, parse_constant=lambda c: pytest.fail(f"constant {c}"))
    for spec in loaded["features"].values():
        assert all(math.isfinite(p) for p in spec["proportions"])


def test_output_is_deterministic_byte_for_byte(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    args = ["--train", str(SAMPLE), "--source", "x"]
    assert reference.main([*args, "--output", str(first)]) == 0
    assert reference.main([*args, "--output", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    text = first.read_text(encoding="utf-8")
    assert "created" not in text and "run_id" not in text and "T00:" not in text  # no date, no id


def test_file_given_to_b_matches_the_code(built):
    """tests/fixtures/reference_distribution_sample.json is what the code produces today."""
    stored = json.loads(SAMPLE_REFERENCE.read_text(encoding="utf-8"))
    assert stored == built


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r["features"]["AGE"]["edges"].reverse(), "strictly increasing"),
        (lambda r: r["features"]["AGE"]["proportions"].pop(), "len\\(proportions\\)"),
        (lambda r: r["features"]["AGE"]["proportions"].__setitem__(0, 0.9), "sum to"),
    ],
)
def test_check_reference_detects_broken_files(built, mutate, message):
    broken = json.loads(json.dumps(built))
    mutate(broken)
    with pytest.raises(RefError, match=message):
        reference.check_reference(broken)
