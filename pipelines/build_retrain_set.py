"""Build the retraining set of a scenario: train + SIMULATED feedback (step 9, person A).

Inputs (explicit on the command line):
    --feedback-csv   CSV of `make export-feedback` of the scenario base (contract section 9),
    --replay-log     replay journal written by scripts/replay_feedback.py for the SAME replay
                     (columns batch, ID, request_id, timestamp; it links `ID` to `request_id`),
    --scenario       name of the scenario (e.g. promotion, degraded),
    --output-dir     where retrain_<scenario>.csv and retrain_<scenario>_manifest.json are written.
It also reads train.csv, feedback_retrain.csv and feedback_monitor.csv of data/processed/. The
fixed test set is NEVER opened here (its disjointness is guaranteed and tested by the split).

What is feedback? The API received a prediction and later the true label. Here the label is
SIMULATED: a batch of the dataset is replayed through the API (decision #23), and in the
degraded scenario part of the labels is flipped on purpose (concept drift, decision #25).

Rules (each failure is a blocking error, exit code 1, the message names the check and values):
    1. only the rows whose request_id is in the journal with an accepted batch label are kept
       (default labels: feedback_train, the name used by scripts/replay_feedback.py, and
       feedback_retrain, the name of the file). The other rows are counted and reported;
    2. every kept ID must be in feedback_retrain.csv, never in train.csv and never in
       feedback_monitor.csv (the monitoring lot never trains a model);
    3. no ID twice (a batch replayed twice: empty the database before the replay, or give the
       right journal); every journal row must be in the export;
    4. the exported features must equal those of feedback_retrain.csv for the same ID;
    5. labels: nominal scenario -> 0 difference expected (otherwise error); degraded scenario ->
       at least one difference expected (otherwise the scenario was not applied). The training
       set uses the label REPORTED BY THE FEEDBACK, and the manifest counts the differences.

Output: retrain_<scenario>.csv = train.csv rows + feedback rows (ID, 21 features in canonical
order, default), sorted by ID, deterministic byte for byte; manifest with row counts and SHA256
(no date, no run id). The manifest says "feedback simulé".
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pipelines.schemas import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN
from pipelines.validate_feedback_export import ExportError, validate_export

PROCESSED = Path("data/processed")
JOURNAL_COLUMNS = ["batch", "ID", "request_id", "timestamp"]
DEFAULT_BATCH_LABELS = ("feedback_train", "feedback_retrain")
RETRAIN_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
NOTE = (
    "feedback simulé : rejeu d'un lot du jeu de données par l'API (décision #23) ; "
    "ne représente pas des clients réels"
)


class RetrainSetError(ValueError):
    """A blocking check failed (the message names the check and the values)."""


@dataclass
class Built:
    frame: pd.DataFrame
    manifest: dict


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def read_journal(path: Path) -> pd.DataFrame:
    """The replay journal of scripts/replay_feedback.py (one journal per replay)."""
    journal = pd.read_csv(path, dtype={"request_id": "string", "batch": "string"})
    if list(journal.columns) != JOURNAL_COLUMNS:
        raise RetrainSetError(
            f"replay journal {path}: columns {list(journal.columns)} instead of {JOURNAL_COLUMNS}"
        )
    if journal.empty:
        raise RetrainSetError(f"replay journal {path} is empty")
    if journal["request_id"].duplicated().any():
        raise RetrainSetError("replay journal: a request_id appears twice")
    repeated = journal.loc[journal["ID"].duplicated(keep=False), "ID"]
    if len(repeated):
        raise RetrainSetError(
            f"ID in double in the replay journal ({repeated.nunique()} ID, e.g. "
            f"{sorted(repeated.unique())[:3]}): the batch was replayed several times. Empty the "
            "database before the replay, or give the right journal."
        )
    return journal


def _ids(frame: pd.DataFrame) -> set:
    return set(frame[ID_COLUMN].tolist())


def build_retrain_frame(
    export: pd.DataFrame, journal: pd.DataFrame, train: pd.DataFrame, lot_retrain: pd.DataFrame,
    lot_monitor: pd.DataFrame, *, scenario: str, labels: str,
    batch_labels: tuple = DEFAULT_BATCH_LABELS,
) -> Built:  # fmt: skip
    """Pure function (data frames in, frame + manifest out) used by the command and the tests.

    labels: "nominal" (0 label difference required) or "degraded" (at least 1 required).
    The manifest is incomplete: main() adds the SHA256 of the files.
    """
    if labels not in ("nominal", "degraded"):
        raise RetrainSetError(f"labels must be 'nominal' or 'degraded', got {labels!r}")
    for name, frame in (("train", train), ("feedback_retrain", lot_retrain),
                        ("feedback_monitor", lot_monitor)):  # fmt: skip
        if list(frame.columns) != RETRAIN_COLUMNS:
            raise RetrainSetError(f"{name}: columns differ from {RETRAIN_COLUMNS}")

    kept_journal = journal[journal["batch"].isin(batch_labels)]
    n_journal_ignored = len(journal) - len(kept_journal)
    if kept_journal.empty:
        raise RetrainSetError(
            f"no journal row has a batch label in {list(batch_labels)} (labels found: "
            f"{sorted(journal['batch'].unique())}). Use --batch-labels if the replay tool wrote "
            "another label for the retraining lot."
        )
    export = export.copy()
    export["request_id"] = export["request_id"].astype("string")
    missing = set(kept_journal["request_id"]) - set(export["request_id"])
    if missing:
        raise RetrainSetError(
            f"{len(missing)} request_id of the journal are not in the export (e.g. "
            f"{sorted(missing)[:2]}): incomplete export, or export of another database"
        )
    kept_export = export[export["request_id"].isin(set(kept_journal["request_id"]))]
    n_ignored = len(export) - len(kept_export)  # other lots, verification calls, old replays

    joined = kept_journal[["ID", "request_id"]].merge(
        kept_export.drop(columns=["timestamp"]), on="request_id", how="inner", validate="1:1"
    )
    ids = _ids(joined)
    not_in_lot = ids - _ids(lot_retrain)
    if not_in_lot:
        raise RetrainSetError(
            f"{len(not_in_lot)} ID absent from feedback_retrain.csv (e.g. {sorted(not_in_lot)[:3]}): "
            "this replay is not the retraining lot"
        )
    in_train = ids & _ids(train)
    if in_train:
        raise RetrainSetError(
            f"{len(in_train)} ID present in train.csv (e.g. {sorted(in_train)[:3]}): leak"
        )
    in_monitor = ids & _ids(lot_monitor)
    if in_monitor:
        raise RetrainSetError(
            f"{len(in_monitor)} ID present in feedback_monitor.csv (e.g. {sorted(in_monitor)[:3]}): "
            "the monitoring lot never trains a model"
        )
    if joined[ID_COLUMN].duplicated().any():
        raise RetrainSetError("an ID appears twice among the kept feedback rows")

    reported = joined.set_index(ID_COLUMN).sort_index()
    original = lot_retrain.set_index(ID_COLUMN).loc[reported.index]
    changed = (
        reported[FEATURE_COLUMNS].astype("float64") != original[FEATURE_COLUMNS].astype("float64")
    ).any(axis=1)
    if changed.any():
        first = reported.index[changed][:3].tolist()
        raise RetrainSetError(
            f"{int(changed.sum())} row(s) whose exported features differ from "
            f"feedback_retrain.csv (e.g. ID {first}): the API logged something else than what "
            "was sent"
        )
    n_differences = int((reported[TARGET_COLUMN] != original[TARGET_COLUMN]).sum())
    if labels == "nominal" and n_differences:
        raise RetrainSetError(
            f"nominal scenario: {n_differences} label(s) differ from feedback_retrain.csv, 0 "
            "expected. Is this the degraded replay?"
        )
    if labels == "degraded" and n_differences == 0:
        raise RetrainSetError(
            "degraded scenario: 0 label differs from feedback_retrain.csv, at least 1 expected "
            "(the degradation was not applied to this replay)"
        )

    feedback_rows = original.copy()
    feedback_rows[TARGET_COLUMN] = reported[TARGET_COLUMN].astype(original[TARGET_COLUMN].dtype)
    feedback_rows = feedback_rows.reset_index()[RETRAIN_COLUMNS]
    frame = pd.concat([train, feedback_rows], ignore_index=True).sort_values(ID_COLUMN)
    frame = frame.reset_index(drop=True)
    if frame[ID_COLUMN].duplicated().any():
        raise RetrainSetError("an ID appears twice in the retraining set")
    manifest = {
        "scenario": scenario,
        "simulated_feedback": True,
        "note": NOTE,
        "label_mode": labels,
        "accepted_batch_labels": sorted(batch_labels),
        "n_train_rows": len(train),
        "n_feedback_rows_kept": len(feedback_rows),
        "n_feedback_rows_ignored": n_ignored,
        "n_journal_rows_ignored": n_journal_ignored,
        "n_total_rows": len(frame),
        "n_label_differences": n_differences,
    }
    return Built(frame, manifest)


def frame_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def manifest_text(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def run(args: argparse.Namespace) -> dict:
    export_summary = validate_export(args.feedback_csv)
    journal = read_journal(args.replay_log)
    inputs = {name: Path(path) for name, path in (
        ("train", args.train), ("feedback_retrain", args.lot_retrain),
        ("feedback_monitor", args.lot_monitor)
    )}  # fmt: skip
    for name, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    frames = {name: pd.read_csv(path) for name, path in inputs.items()}
    labels = args.labels
    if labels == "auto":
        labels = "degraded" if "degraded" in args.scenario else "nominal"
    built = build_retrain_frame(
        pd.read_csv(args.feedback_csv), journal, frames["train"], frames["feedback_retrain"],
        frames["feedback_monitor"], scenario=args.scenario, labels=labels,
        batch_labels=tuple(args.batch_labels),
    )  # fmt: skip
    data = frame_bytes(built.frame)
    manifest = {
        **built.manifest,
        "feedback_csv_sha256": export_summary.sha256,
        "replay_log_sha256": sha256_file(args.replay_log),
        "train_csv_sha256": sha256_file(inputs["train"]),
        "retrain_set_sha256": sha256_bytes(data),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"retrain_{args.scenario}.csv"
    manifest_path = out / f"retrain_{args.scenario}_manifest.json"
    csv_path.write_bytes(data)
    manifest_path.write_text(manifest_text(manifest), encoding="utf-8", newline="\n")
    return {"manifest": manifest, "csv": csv_path, "manifest_path": manifest_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build train + simulated feedback for a scenario.")
    parser.add_argument("--feedback-csv", type=Path, required=True)
    parser.add_argument("--replay-log", type=Path, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels", choices=["auto", "nominal", "degraded"], default="auto",
                        help="auto: 'degraded' if the scenario name contains it (default)")  # fmt: skip
    parser.add_argument("--batch-labels", nargs="+", default=list(DEFAULT_BATCH_LABELS),
                        help="journal batch labels that designate the retraining lot")  # fmt: skip
    parser.add_argument("--train", type=Path, default=PROCESSED / "train.csv")
    parser.add_argument("--lot-retrain", type=Path, default=PROCESSED / "feedback_retrain.csv")
    parser.add_argument("--lot-monitor", type=Path, default=PROCESSED / "feedback_monitor.csv")
    args = parser.parse_args(argv)
    try:
        done = run(args)
    except FileNotFoundError as exc:
        print(f"RETRAIN SET: FAILED, file not found: {exc}", file=sys.stderr)
        return 2
    except (RetrainSetError, ExportError) as exc:
        print(f"RETRAIN SET: FAILED, {exc}", file=sys.stderr)
        return 1
    m = done["manifest"]
    print(f"RETRAIN SET: PASSED, scenario {m['scenario']} (feedback SIMULATED)")
    print(f"  train rows {m['n_train_rows']} + feedback rows {m['n_feedback_rows_kept']} "
          f"= {m['n_total_rows']}")
    print(f"  ignored: {m['n_feedback_rows_ignored']} exported row(s) outside the journal, "
          f"{m['n_journal_rows_ignored']} journal row(s) of another batch")
    print(f"  label differences with feedback_retrain.csv: {m['n_label_differences']} "
          f"({m['label_mode']})")
    print(f"  {done['csv']}  sha256 {m['retrain_set_sha256']}")
    print(f"  {done['manifest_path']}")
    if m["n_feedback_rows_ignored"]:
        print("  WARNING: the export holds rows that are not in this journal (verification "
              "calls, another replay): empty the database before each replay.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
