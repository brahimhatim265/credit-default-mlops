import pandas as pd

from common.preprocessing import clean_education


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"EDUCATION": [0, 1, 2, 3, 4, 5, 6], "AGE": [20, 30, 40, 50, 60, 70, 80]}
    )


def test_clean_education_leaves_only_1_to_4():
    cleaned = clean_education(_frame())
    assert set(cleaned["EDUCATION"]) == {1, 2, 3, 4}
    assert cleaned["EDUCATION"].tolist() == [4, 1, 2, 3, 4, 4, 4]


def test_clean_education_does_not_modify_its_input():
    original = _frame()
    snapshot = original.copy()
    clean_education(original)
    pd.testing.assert_frame_equal(original, snapshot)


def test_clean_education_keeps_dtype_and_other_columns():
    original = _frame()
    cleaned = clean_education(original)
    assert cleaned["EDUCATION"].dtype == original["EDUCATION"].dtype
    pd.testing.assert_series_equal(cleaned["AGE"], original["AGE"])
