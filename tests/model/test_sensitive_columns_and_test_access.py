"""Step 7 guard rails, read as text / on the sample (no MLflow, no DVC, no data/processed/).

1. `SEX` and `MARRIAGE` are used ONLY by the fairness audit (decisions #7, #28, #38).
2. The fixed test set is opened by an explicit WHITELIST of modules (this is the rule "test.csv is
   only read by the gate", UPDATED in step 7: the audit is a second, wanted reading, decision #28).
   The model card never reads it.
"""

import re
from pathlib import Path

from pipelines.features import build_pipeline, typed_features
from pipelines.schemas import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
SENSITIVE = re.compile(r"\b(SEX|MARRIAGE)\b")

# Modules that must not even mention the sensitive columns (model, features, reference, gate, API).
NEVER_SENSITIVE = [
    *sorted((ROOT / "common").glob("*.py")),
    ROOT / "pipelines" / "features.py", ROOT / "pipelines" / "train.py",
    ROOT / "pipelines" / "reference.py", ROOT / "pipelines" / "gate.py",
    ROOT / "pipelines" / "thresholds.py", ROOT / "pipelines" / "compare_models.py",
]  # fmt: skip
SERVICE_FILES = [
    p for folder in ("serving", "monitoring", "docker") for p in sorted((ROOT / folder).rglob("*"))
    if p.is_file() and p.suffix in {".py", ".sql", ".yml", ".yaml"}
]  # read only: that is the part of person B

# Where the file test.csv is opened. split.py PRODUCES it, train.py only hashes its BYTES (tag
# test_set_sha256), gate.py evaluates on it, fairness_audit.py describes the chosen model on it.
TEST_FILE_WHITELIST = {"split.py", "train.py", "gate.py", "fairness_audit.py"}


def test_sensitive_columns_are_absent_from_the_model_and_the_service_code():
    for path in NEVER_SENSITIVE:
        assert not SENSITIVE.search(path.read_text(encoding="utf-8")), path
    for path in SERVICE_FILES:
        assert not SENSITIVE.search(path.read_text(encoding="utf-8")), path


def test_the_21_model_columns_contain_neither_sex_nor_marriage_nor_id(sample):
    assert len(FEATURE_COLUMNS) == 21
    assert not {"SEX", "MARRIAGE", "ID"} & set(FEATURE_COLUMNS)
    pipeline = build_pipeline("logistic_regression", 42, calibration=None)
    pipeline.fit(typed_features(sample), sample["default"])
    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS


def test_fairness_audit_is_the_only_pipeline_module_that_reads_the_audit_columns():
    """Producers of the audit file (prepare, schemas) and plain text mentions are the only others."""
    readers = [
        p.name for p in sorted((ROOT / "pipelines").glob("*.py"))
        if "audit_columns" in p.read_text(encoding="utf-8")
    ]  # fmt: skip
    assert set(readers) <= {"prepare.py", "schemas.py", "fairness_audit.py", "model_card.py"}
    assert "fairness_audit.py" in readers
    # model_card.py only names the file in its text: it never opens it
    assert "read_csv(" not in (ROOT / "pipelines" / "model_card.py").read_text(
        encoding="utf-8"
    ).replace("pd.read_csv(table_path)", "")


def test_only_whitelisted_modules_mention_the_test_file():
    found = {
        p.name for folder in ("pipelines", "scripts", "common")
        for p in (ROOT / folder).glob("*.py")
        if re.search(r"test\.csv|TEST_PATH", p.read_text(encoding="utf-8"))
        and p.name not in {"test_dummy.py"}
    }  # fmt: skip
    assert found <= TEST_FILE_WHITELIST, f"unexpected readers of the test set: {found - TEST_FILE_WHITELIST}"
    assert {"gate.py", "fairness_audit.py"} <= found  # the two readers named by decision #28


def test_model_card_never_reads_the_test_file():
    source = (ROOT / "pipelines" / "model_card.py").read_text(encoding="utf-8")
    assert "test.csv" not in source and "TEST_PATH" not in source
    assert "TEST_PATH" not in source.replace("test_set_sha256", "")


def test_audit_reads_the_test_file_once_and_only_from_bytes():
    source = (ROOT / "pipelines" / "fairness_audit.py").read_text(encoding="utf-8")
    assert source.count("test_path.read_bytes()") == 1
    assert "read_csv(test_path" not in source and "read_csv(TEST_PATH" not in source
