"""Step 9: validation of B's feedback export and construction of the retraining set.

SYNTHETIC data only: no MLflow, no DVC, no data/processed/, no service. The feedback is simulated.
"""

import csv
import hashlib
import io
import re
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from pipelines import build_retrain_set as brs
from pipelines import validate_feedback_export as vfe
from pipelines.schemas import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
EXPORT_HEADER = list(vfe.EXPORT_COLUMNS)
INT_COLUMNS = set(vfe.INTEGER_COLUMNS)


def feature_row(identifier: int) -> dict:
    """Deterministic features of a client, with the contract dtypes."""
    row = {}
    for column in FEATURE_COLUMNS:
        if column in INT_COLUMNS:
            row[column] = (identifier + len(column)) % 3
        else:
            row[column] = float(1000 * identifier + len(column))
    row["AGE"] = 20 + identifier % 40
    return row


def lot(ids, label=0) -> pd.DataFrame:
    rows = [{"ID": i, **feature_row(i), "default": label if not callable(label) else label(i)}
            for i in ids]  # fmt: skip
    return pd.DataFrame(rows)


def export_frame(ids, labels=None, version="4") -> pd.DataFrame:
    labels = labels or {}
    rows = []
    for position, i in enumerate(ids):
        rows.append({
            "request_id": f"req-{i}", **feature_row(i), "default": labels.get(i, 0),
            "model_version": version, "timestamp": f"2026-12-20T10:00:{position:02d}+00:00",
        })  # fmt: skip
    return pd.DataFrame(rows, columns=EXPORT_HEADER)


def write_export(path: Path, frame: pd.DataFrame) -> Path:
    path.write_text(frame.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    return path


def journal_frame(ids, batch="feedback_train") -> pd.DataFrame:
    return pd.DataFrame({
        "batch": batch, "ID": list(ids), "request_id": [f"req-{i}" for i in ids],
        "timestamp": "2026-12-20T10:00:00+00:00",
    })  # fmt: skip


TRAIN_IDS = list(range(1, 21))
RETRAIN_IDS = list(range(101, 111))
MONITOR_IDS = list(range(201, 211))


@pytest.fixture
def lots():
    return lot(TRAIN_IDS), lot(RETRAIN_IDS), lot(MONITOR_IDS)


def build(lots, export=None, journal=None, **kwargs):
    train, retrain, monitor = lots
    kwargs.setdefault("scenario", "promotion")
    kwargs.setdefault("labels", "nominal")
    return brs.build_retrain_frame(
        export if export is not None else export_frame(RETRAIN_IDS),
        journal if journal is not None else journal_frame(RETRAIN_IDS),
        train, retrain, monitor, **kwargs,
    )  # fmt: skip


# --- validation of the export (contract section 9) ---------------------------------------------


def test_a_valid_export_passes_and_is_summarised(tmp_path):
    path = write_export(tmp_path / "feedback.csv", export_frame(RETRAIN_IDS))
    summary = vfe.validate_export(path)
    assert summary.n_rows == 10
    assert summary.by_model_version == {"4": 10}
    assert summary.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("mutation, message", [
    (lambda f: f.drop(columns=["PAY_3"]), "Missing"),
    (lambda f: f.assign(EXTRA=1), "unexpected"),
    (lambda f: f[[*f.columns[1:], "request_id"]], "other order"),
])  # fmt: skip
def test_a_header_that_differs_from_the_contract_is_refused(tmp_path, mutation, message):
    path = write_export(tmp_path / "f.csv", mutation(export_frame(RETRAIN_IDS)))
    with pytest.raises(vfe.ExportError, match=message):
        vfe.validate_export(path)


def test_row_problems_are_named_with_their_line(tmp_path):
    frame = export_frame(RETRAIN_IDS).astype(object)
    frame.loc[0, "AGE"] = "35.0"  # a float where an integer is expected
    frame.loc[1, "LIMIT_BAL"] = "abc"
    frame.loc[2, "default"] = 2
    frame.loc[3, "timestamp"] = "yesterday"
    frame.loc[4, "model_version"] = ""
    path = write_export(tmp_path / "f.csv", frame)
    with pytest.raises(vfe.ExportError) as error:
        vfe.validate_export(path)
    text = str(error.value)
    for expected in ("line 2: AGE must be an integer", "line 3: LIMIT_BAL must be a finite",
                     "line 4: default must be 0 or 1", "line 5: timestamp is not ISO",
                     "line 6: empty value in column model_version"):  # fmt: skip
        assert expected in text


def test_duplicates_unsorted_and_empty_files_are_refused(tmp_path):
    frame = export_frame(RETRAIN_IDS)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(vfe.ExportError, match="duplicated request_id"):
        vfe.validate_export(write_export(tmp_path / "a.csv", duplicated))
    with pytest.raises(vfe.ExportError, match="not sorted"):
        vfe.validate_export(write_export(tmp_path / "b.csv", frame.iloc[::-1]))
    with pytest.raises(vfe.ExportError, match="no data row"):
        vfe.validate_export(write_export(tmp_path / "c.csv", frame.iloc[0:0]))


def test_the_replay_journal_must_match_the_export(tmp_path):
    export = write_export(tmp_path / "f.csv", export_frame(RETRAIN_IDS))
    journal = tmp_path / "journal.csv"
    journal.write_text(journal_frame(RETRAIN_IDS).to_csv(index=False), encoding="utf-8")
    assert vfe.validate_export(export, journal).n_rows == 10
    journal.write_text(journal_frame(RETRAIN_IDS[:-1]).to_csv(index=False), encoding="utf-8")
    with pytest.raises(vfe.ExportError, match="differ from the replay journal"):
        vfe.validate_export(export, journal)


def test_command_line_exit_codes(tmp_path, capsys):
    good = write_export(tmp_path / "good.csv", export_frame(RETRAIN_IDS))
    bad = write_export(tmp_path / "bad.csv", export_frame(RETRAIN_IDS).drop(columns=["AGE"]))
    assert vfe.main([str(good)]) == 0
    assert "SIMULATED" in capsys.readouterr().out
    assert vfe.main([str(bad)]) == 1
    assert "FAILED" in capsys.readouterr().err
    assert vfe.main([str(tmp_path / "missing.csv")]) == 2


def test_the_real_exporter_of_b_respects_the_contract(tmp_path):
    """`make export-feedback` runs scripts/export_feedback.py: its output must pass the contract."""
    from scripts.export_feedback import export_feedback

    database = tmp_path / "serving.db"
    connection = sqlite3.connect(database)
    connection.executescript((ROOT / "serving" / "init_db.sql").read_text(encoding="utf-8"))
    columns = ["request_id", "timestamp", *FEATURE_COLUMNS, "default_probability", "decision",
               "model_version"]  # fmt: skip
    for i in (3, 1, 2):  # inserted in disorder; 2 has no feedback
        row = feature_row(i)
        values = [f"req-{i}", f"2026-12-20T09:00:0{i}+00:00", *row.values(), 0.2, "accept", "4"]
        connection.execute(
            f"INSERT INTO predictions ({', '.join(columns)}) VALUES ({', '.join('?' * len(values))})",
            values,
        )  # nosec - test data
    for i, stamp in ((3, "2026-12-20T10:00:00+00:00"), (1, "2026-12-20T10:00:05+00:00")):
        connection.execute("INSERT INTO feedback VALUES (?, ?, ?)", (f"req-{i}", i % 2, stamp))
    connection.commit()
    connection.close()
    buffer = io.StringIO()
    assert export_feedback(database, buffer) == 2  # the prediction without feedback is excluded
    path = tmp_path / "export.csv"
    path.write_text(buffer.getvalue(), encoding="utf-8")
    summary = vfe.validate_export(path)
    assert summary.request_ids == ["req-3", "req-1"]  # sorted by the FEEDBACK timestamp
    with path.open(encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == EXPORT_HEADER


# --- construction of the retraining set --------------------------------------------------------


def test_nominal_set_is_train_plus_feedback_sorted_by_id(lots):
    built = build(lots)
    assert list(built.frame.columns) == brs.RETRAIN_COLUMNS
    assert built.frame["ID"].tolist() == sorted(TRAIN_IDS + RETRAIN_IDS)
    manifest = built.manifest
    assert (manifest["n_train_rows"], manifest["n_feedback_rows_kept"], manifest["n_total_rows"]) == (20, 10, 30)
    assert manifest["n_label_differences"] == 0
    assert manifest["simulated_feedback"] is True and "simulé" in manifest["note"]
    assert built.frame.dtypes["AGE"] == lots[0].dtypes["AGE"]


def test_an_id_in_train_is_a_blocking_error(lots):
    train, retrain, monitor = lots
    leaked = pd.concat([retrain, train.iloc[[0]]], ignore_index=True)
    export = export_frame([*RETRAIN_IDS, 1])
    with pytest.raises(brs.RetrainSetError, match="present in train.csv"):
        build((train, leaked, monitor), export, journal_frame([*RETRAIN_IDS, 1]))


def test_an_id_in_the_monitoring_lot_is_a_blocking_error(lots):
    train, retrain, monitor = lots
    mixed = pd.concat([retrain, monitor.iloc[[0]]], ignore_index=True)
    ids = [*RETRAIN_IDS, 201]
    with pytest.raises(brs.RetrainSetError, match="feedback_monitor.csv"):
        build((train, mixed, monitor), export_frame(ids), journal_frame(ids))


def test_the_monitoring_lot_replay_is_refused_as_a_retraining_lot(lots):
    with pytest.raises(brs.RetrainSetError, match="absent from feedback_retrain.csv"):
        build(lots, export_frame(MONITOR_IDS), journal_frame(MONITOR_IDS))


def test_a_batch_replayed_twice_is_refused(tmp_path):
    twice = pd.concat([journal_frame(RETRAIN_IDS), journal_frame(RETRAIN_IDS).assign(
        request_id=lambda f: f["request_id"] + "-bis")], ignore_index=True)  # fmt: skip
    path = tmp_path / "journal.csv"
    path.write_text(twice.to_csv(index=False), encoding="utf-8")
    with pytest.raises(brs.RetrainSetError, match="Empty the database"):
        brs.read_journal(path)


def test_exported_features_must_equal_those_of_the_lot(lots):
    export = export_frame(RETRAIN_IDS)
    export.loc[2, "LIMIT_BAL"] += 1.0
    with pytest.raises(brs.RetrainSetError, match="features differ"):
        build(lots, export)


def test_labels_nominal_with_a_difference_is_an_error(lots):
    with pytest.raises(brs.RetrainSetError, match="0 expected"):
        build(lots, export_frame(RETRAIN_IDS, labels={105: 1}))


def test_labels_degraded_are_counted_and_used(lots):
    built = build(lots, export_frame(RETRAIN_IDS, labels={105: 1, 106: 1}), scenario="degraded",
                  labels="degraded")  # fmt: skip
    assert built.manifest["n_label_differences"] == 2
    reported = built.frame.set_index("ID")["default"]
    assert reported[105] == 1 and reported[106] == 1  # the label REPORTED by the feedback


def test_degraded_without_any_difference_is_an_error(lots):
    with pytest.raises(brs.RetrainSetError, match="not applied"):
        build(lots, labels="degraded")


def test_other_batches_and_unjournaled_rows_are_ignored_and_counted(lots):
    journal = pd.concat([journal_frame(RETRAIN_IDS), journal_frame([201], "feedback_monitor")])
    export = export_frame([*RETRAIN_IDS, 201, 999])  # 999: a verification call, not in the journal
    built = build(lots, export, journal.reset_index(drop=True))
    assert built.manifest["n_feedback_rows_kept"] == 10
    assert built.manifest["n_feedback_rows_ignored"] == 2
    assert built.manifest["n_journal_rows_ignored"] == 1


def test_a_journal_row_missing_from_the_export_is_an_error(lots):
    with pytest.raises(brs.RetrainSetError, match="not in the export"):
        build(lots, export_frame(RETRAIN_IDS[:-1]))


def test_no_row_with_an_accepted_label_points_to_batch_labels(lots):
    with pytest.raises(brs.RetrainSetError, match="--batch-labels"):
        build(lots, journal=journal_frame(RETRAIN_IDS, "feedback_monitor"))
    built = build(lots, journal=journal_frame(RETRAIN_IDS, "feedback_monitor"),
                  batch_labels=("feedback_monitor",))  # fmt: skip
    assert built.manifest["n_feedback_rows_kept"] == 10  # the IDs are still checked one by one


def write_inputs(folder: Path, lots_, export, journal) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = {name: folder / f"{name}.csv" for name in ("train", "feedback_retrain", "feedback_monitor")}
    for frame, name in zip(lots_, paths, strict=True):
        frame.to_csv(paths[name], index=False)
    write_export(folder / "feedback.csv", export)
    journal.to_csv(folder / "replay_log.csv", index=False)
    return [
        "--feedback-csv", str(folder / "feedback.csv"), "--replay-log", str(folder / "replay_log.csv"),
        "--train", str(paths["train"]), "--lot-retrain", str(paths["feedback_retrain"]),
        "--lot-monitor", str(paths["feedback_monitor"]),
    ]  # fmt: skip


def test_output_is_deterministic_byte_for_byte_with_sha256_in_the_manifest(tmp_path, lots, capsys):
    args = write_inputs(tmp_path / "in", lots, export_frame(RETRAIN_IDS), journal_frame(RETRAIN_IDS))
    outputs = []
    for name in ("run1", "run2"):
        code = brs.main([*args, "--scenario", "promotion", "--output-dir", str(tmp_path / name)])
        assert code == 0
        outputs.append(tmp_path / name)
    for name in ("retrain_promotion.csv", "retrain_promotion_manifest.json"):
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes()
    manifest = __import__("json").loads((outputs[0] / "retrain_promotion_manifest.json").read_text())
    data = (outputs[0] / "retrain_promotion.csv").read_bytes()
    assert manifest["retrain_set_sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["feedback_csv_sha256"] == hashlib.sha256((tmp_path / "in/feedback.csv").read_bytes()).hexdigest()
    assert manifest["replay_log_sha256"] == hashlib.sha256((tmp_path / "in/replay_log.csv").read_bytes()).hexdigest()
    assert "simulé" in manifest["note"]
    assert re.search(r"\d{4}-\d{2}-\d{2}T", (outputs[0] / "retrain_promotion_manifest.json").read_text()) is None
    assert "SIMULATED" in capsys.readouterr().out


def test_command_line_failure_exit_codes(tmp_path, lots):
    args = write_inputs(tmp_path / "in", lots, export_frame(RETRAIN_IDS, labels={105: 1}), journal_frame(RETRAIN_IDS))
    assert brs.main([*args, "--scenario", "promotion", "--output-dir", str(tmp_path / "o")]) == 1
    assert not (tmp_path / "o" / "retrain_promotion.csv").exists()  # nothing written on failure
    assert brs.main([*args, "--scenario", "degraded", "--output-dir", str(tmp_path / "o2")]) == 0
    missing = [*args[:-2], "--lot-monitor", str(tmp_path / "nope.csv")]
    assert brs.main([*missing, "--scenario", "promotion", "--output-dir", str(tmp_path / "o3")]) == 2


# --- rules of the step that concern the source files -------------------------------------------


STEP9_FILES = [
    "pipelines/validate_feedback_export.py", "pipelines/build_retrain_set.py",
    "pipelines/retrain.py", "scripts/feedback_metrics.py", "docs/lifecycle_scenarios.md",
]  # fmt: skip


def test_new_modules_never_open_the_fixed_test_set():
    for name in STEP9_FILES[:4]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "test.csv" not in text and "TEST_PATH" not in text, name


def test_no_sensitive_column_in_the_files_of_the_step():
    pattern = re.compile("|".join(("SE" + "X", "MARR" + "IAGE")))
    for name in STEP9_FILES:
        path = ROOT / name
        if path.exists():
            assert not pattern.search(path.read_text(encoding="utf-8")), name
    assert not pattern.search(" ".join(vfe.EXPORT_COLUMNS))
