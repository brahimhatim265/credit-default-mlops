"""Anti-leakage tests of the split (decisions #11, #43).

Two families:
- logic tests on tests/fixtures/sample_credit.csv (500 rows): always run, CI included;
- file tests on the REAL outputs data/processed/*.csv: marked `requires_dvc_outputs`, skipped
  (with a visible reason) when `make pipeline` was not run, which is the case in the CI.
"""

from pathlib import Path

import pandas as pd
import pytest

from pipelines import split
from pipelines.schemas import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN

EXPECTED_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
LOTS = split.LOT_NAMES
SAMPLE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "sample_credit.csv"
EXPECTED_SHARE = {"train": 0.70, "test": 0.15, "feedback_retrain": 0.075, "feedback_monitor": 0.075}


@pytest.fixture(scope="module")
def sample_path() -> Path:
    return SAMPLE_PATH


@pytest.fixture(scope="module")
def sample(sample_path) -> pd.DataFrame:
    return pd.read_csv(sample_path)


@pytest.fixture(scope="module")
def sample_lots(sample):
    return split.split_dataframe(sample, seed=42)


@pytest.fixture(scope="module")
def real_lots():
    paths = {name: split.PROCESSED_DIR / split.OUTPUT_FILES[name] for name in LOTS}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        pytest.skip(f"DVC outputs absent ({', '.join(missing)}): run 'make pipeline' first")
    return {name: pd.read_csv(path) for name, path in paths.items()}


# --- shared checks, applied to the sample (CI) and to the real files (local) -------------------


def check_disjoint_and_complete(lots, full):
    ids = {name: set(lot[ID_COLUMN]) for name, lot in lots.items()}
    for i, first in enumerate(LOTS):
        for second in LOTS[i + 1 :]:
            assert not ids[first] & ids[second], f"{first} and {second} share rows (by ID)"
    all_ids = pd.concat([lot[ID_COLUMN] for lot in lots.values()])
    assert all_ids.is_unique, "an ID appears twice across the lots"
    assert set(all_ids) == set(full[ID_COLUMN])
    assert len(all_ids) == len(full), "rows were lost or duplicated"


def check_shares(lots, tolerance):
    total = sum(len(lot) for lot in lots.values())
    for name, expected in EXPECTED_SHARE.items():
        assert len(lots[name]) / total == pytest.approx(expected, abs=tolerance), name


def check_default_rate(lots, full, tolerance):
    rate = full[TARGET_COLUMN].mean()
    for name, lot in lots.items():
        assert lot[TARGET_COLUMN].mean() == pytest.approx(rate, abs=tolerance), name


def check_columns_and_ids(lots):
    for name, lot in lots.items():
        assert list(lot.columns) == EXPECTED_COLUMNS, name
        assert "SEX" not in lot.columns and "MARRIAGE" not in lot.columns
        assert lot[ID_COLUMN].is_unique, name
        assert lot[ID_COLUMN].is_monotonic_increasing, f"{name} is not sorted by ID"


# --- logic tests on the 500-row sample (always run) ----------------------------------------------


def test_sample_lots_are_disjoint_and_cover_the_input(sample, sample_lots):
    check_disjoint_and_complete(sample_lots, sample)


def test_sample_lot_sizes(sample_lots):
    check_shares(sample_lots, tolerance=0.01)


def test_sample_default_rate_is_close_in_every_lot(sample, sample_lots):
    # small lots (~37 rows): one row is ~2.7 points, so the tolerance is wider than on real data
    check_default_rate(sample_lots, sample, tolerance=0.04)


def test_sample_columns_ids_and_order(sample_lots):
    check_columns_and_ids(sample_lots)


def test_split_is_deterministic(sample, sample_lots):
    again = split.split_dataframe(sample, seed=42)
    for name in LOTS:
        pd.testing.assert_frame_equal(sample_lots[name], again[name])


def test_a_different_seed_changes_the_split(sample, sample_lots):
    other = split.split_dataframe(sample, seed=7)
    assert set(other["test"][ID_COLUMN]) != set(sample_lots["test"][ID_COLUMN])


def test_input_dataframe_is_not_modified(sample):
    before = sample.copy()
    split.split_dataframe(sample, seed=42)
    pd.testing.assert_frame_equal(sample, before)


def test_duplicate_ids_are_refused(sample):
    with pytest.raises(ValueError, match="ID must be unique"):
        split.split_dataframe(pd.concat([sample, sample.head(1)]), seed=42)


def test_cross_lot_duplicates_are_counted():
    base = pd.DataFrame(
        {ID_COLUMN: [1, 2, 3], **{c: [1, 1, 2] for c in FEATURE_COLUMNS}, TARGET_COLUMN: [0, 0, 1]}
    )
    lots = {
        "train": base.iloc[[0]],
        "test": base.iloc[[1]],  # same content as the train row (ID differs)
        "feedback_retrain": base.iloc[[2]],
        "feedback_monitor": base.iloc[:0],
    }
    result = split.duplicate_content_across_lots(lots)
    assert result["rows_in_several_lots"] == 2
    assert result["distinct_contents"] == 1
    assert result["test_rows_with_train_twin"] == 1


def test_write_lots_is_byte_identical_when_rerun(sample_lots, tmp_path):
    split.write_lots(sample_lots, tmp_path / "a")
    split.write_lots(sample_lots, tmp_path / "b")
    for name in LOTS:
        file_name = split.OUTPUT_FILES[name]
        first = (tmp_path / "a" / file_name).read_bytes()
        assert first == (tmp_path / "b" / file_name).read_bytes()


def test_run_writes_four_files_and_a_report(sample_path, tmp_path):
    split.run(sample_path, tmp_path / "out", tmp_path / "report.md", seed=42)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(
        split.OUTPUT_FILES.values()
    )
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "feedback_monitor" in report and "doublons" in report


# --- tests on the real files (local only: DVC outputs) -------------------------------------------


@pytest.mark.requires_dvc_outputs
def test_real_lots_are_disjoint_and_cover_prepared(real_lots):
    full = pd.read_csv(split.SOURCE)
    check_disjoint_and_complete(real_lots, full)


@pytest.mark.requires_dvc_outputs
def test_real_lot_sizes_and_default_rates(real_lots):
    full = pd.read_csv(split.SOURCE)
    check_shares(real_lots, tolerance=0.001)
    check_default_rate(real_lots, full, tolerance=0.005)


@pytest.mark.requires_dvc_outputs
def test_real_lots_columns_ids_and_order(real_lots):
    check_columns_and_ids(real_lots)


@pytest.mark.requires_dvc_outputs
def test_real_files_match_a_fresh_split(real_lots):
    fresh = split.split_dataframe(pd.read_csv(split.SOURCE), seed=42)
    for name in LOTS:
        pd.testing.assert_frame_equal(real_lots[name], fresh[name])
