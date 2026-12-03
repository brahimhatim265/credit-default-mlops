import pandas as pd
import pytest

from common.preprocessing import clean_education
from pipelines import prepare, schemas
from pipelines.schemas import DataValidationError, validate_clean, validate_raw


def test_raw_schema_accepts_real_file(real_frame):
    validate_raw(real_frame)


def test_clean_schema_accepts_real_data_after_clean_education(real_frame):
    prepared = real_frame[["ID", *schemas.FEATURE_COLUMNS, "default"]]
    validate_clean(clean_education(prepared))


def test_real_file_has_unique_ids(real_frame):
    # Blocking rule: ID must be unique (also enforced by the schema).
    assert real_frame["ID"].is_unique


def test_negative_bill_amt_is_accepted(valid_frame):
    assert (valid_frame["BILL_AMT1"] < 0).any()
    validate_raw(valid_frame)
    validate_clean(valid_frame)


def test_bill_amt_sanity_bound_is_enforced(valid_frame):
    valid_frame.loc[0, "BILL_AMT2"] = 5e7
    with pytest.raises(DataValidationError, match="BILL_AMT2"):
        validate_raw(valid_frame)


@pytest.mark.parametrize("value", [0, 5, 6])
def test_undocumented_education_raw_ok_clean_rejected(valid_frame, value):
    valid_frame.loc[0, "EDUCATION"] = value
    validate_raw(valid_frame)
    with pytest.raises(DataValidationError, match="EDUCATION"):
        validate_clean(valid_frame)
    validate_clean(clean_education(valid_frame))


def test_education_out_of_raw_range_rejected(valid_frame):
    valid_frame.loc[0, "EDUCATION"] = 7
    with pytest.raises(DataValidationError, match="EDUCATION"):
        validate_raw(valid_frame)


def test_negative_age_rejected_with_clear_message(valid_frame):
    valid_frame.loc[1, "AGE"] = -5
    with pytest.raises(DataValidationError, match="AGE") as info:
        validate_raw(valid_frame)
    assert "1 row(s)" in str(info.value)


def test_pay_out_of_range_rejected(valid_frame):
    valid_frame.loc[2, "PAY_3"] = 12
    with pytest.raises(DataValidationError, match="PAY_3"):
        validate_raw(valid_frame)


def test_all_errors_are_listed_at_once(valid_frame):
    valid_frame.loc[1, "AGE"] = -5
    valid_frame.loc[2, "PAY_3"] = 12
    with pytest.raises(DataValidationError) as info:
        validate_raw(valid_frame)
    assert "AGE" in str(info.value) and "PAY_3" in str(info.value)


def test_marriage_zero_tolerated_but_not_four(valid_frame):
    valid_frame.loc[0, "MARRIAGE"] = 0
    validate_raw(valid_frame)
    valid_frame.loc[0, "MARRIAGE"] = 4
    with pytest.raises(DataValidationError, match="MARRIAGE"):
        validate_raw(valid_frame)


def test_duplicated_id_is_blocking(valid_frame):
    valid_frame.loc[1, "ID"] = valid_frame.loc[0, "ID"]
    with pytest.raises(DataValidationError, match="ID"):
        validate_raw(valid_frame)


def test_content_duplicates_are_only_counted_not_blocking(valid_frame):
    duplicate = valid_frame.iloc[[0]].copy()
    duplicate["ID"] = 99
    frame = pd.concat([valid_frame, duplicate], ignore_index=True)
    assert prepare.count_content_duplicates(frame) == 1
    validate_raw(frame)


def test_missing_column_is_rejected(valid_frame):
    with pytest.raises(DataValidationError, match="PAY_AMT6"):
        validate_raw(valid_frame.drop(columns=["PAY_AMT6"]))
