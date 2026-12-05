from pathlib import Path

import pytest

from pipelines import prepare, schemas

FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_real_file_matches_its_sha256():
    prepare.verify_checksum(prepare.find_raw_file(), prepare.DEFAULT_SUMS)


def test_prepare_stops_on_wrong_sha256(tampered_copy, capsys):
    out = tampered_copy["dir"]
    code = prepare.main(
        [
            "--raw", str(tampered_copy["raw"]),
            "--sums", str(tampered_copy["sums"]),
            "--processed-dir", str(out / "processed"),
            "--audit-dir", str(out / "audit"),
        ]
    )
    assert code != 0
    assert "SHA256 mismatch" in capsys.readouterr().err
    assert not (out / "processed").exists()
    assert not (out / "audit").exists()


@pytest.mark.parametrize(
    ("fixture", "expected_in_message"),
    [
        ("invalid_credit.csv", ["AGE", "PAY_3"]),
        ("invalid_credit_missing_column.csv", ["PAY_AMT6", "Missing"]),
    ],
)
def test_invalid_files_are_rejected_with_a_clear_message(
    fixture, expected_in_message, tmp_path, capsys
):
    code = prepare.main(
        [
            "--raw", str(FIXTURES / fixture),
            "--processed-dir", str(tmp_path / "processed"),
            "--audit-dir", str(tmp_path / "audit"),
        ]
    )
    stderr = capsys.readouterr().err
    assert code != 0
    for text in expected_in_message:
        assert text in stderr
    # Nothing is written when validation fails.
    assert not (tmp_path / "processed").exists()
    assert not (tmp_path / "audit").exists()


def test_prepared_file_columns_and_dtypes(prepared_outputs):
    prepared = prepared_outputs["prepared"]
    assert list(prepared.columns) == ["ID", *schemas.FEATURE_COLUMNS, "default"]
    assert "SEX" not in prepared.columns and "MARRIAGE" not in prepared.columns
    assert len(schemas.FEATURE_COLUMNS) == 21
    for column in schemas.FLOAT_COLUMNS:
        assert str(prepared[column].dtype) == "float64", column
    for column in ["ID", "AGE", "EDUCATION", *schemas.PAY_COLUMNS, "default"]:
        assert str(prepared[column].dtype) == "int64", column


def test_prepared_file_keeps_raw_education(prepared_outputs, real_frame):
    # Cleaning EDUCATION is part of the model preprocessing, not of the data.
    assert set(prepared_outputs["prepared"]["EDUCATION"]) == set(real_frame["EDUCATION"])


def test_audit_file_columns_and_rows(prepared_outputs):
    audit, prepared = prepared_outputs["audit"], prepared_outputs["prepared"]
    assert list(audit.columns) == ["ID", "SEX", "MARRIAGE", "AGE", "EDUCATION"]
    assert len(audit) == len(prepared)
    assert audit["ID"].tolist() == prepared["ID"].tolist()


def test_failure_writes_a_readable_quality_report_only_when_asked(tmp_path, capsys):
    report = tmp_path / "reports" / "quality.md"
    args = [
        "--raw", str(FIXTURES / "invalid_credit.csv"),
        "--processed-dir", str(tmp_path / "processed"), "--audit-dir", str(tmp_path / "audit"),
    ]
    assert prepare.main(args) != 0
    assert not report.exists()  # no report unless --report is given
    assert prepare.main([*args, "--report", str(report)]) != 0
    text = report.read_text(encoding="utf-8")
    assert "REFUSÉ" in text and "AGE" in text and "PAY_3" in text
    assert not (tmp_path / "processed").exists() and not (tmp_path / "audit").exists()
