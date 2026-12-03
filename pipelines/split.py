"""Split step: four disjoint, stratified lots (decisions #11 and #43).

Usage (from the repository root):
    python -m pipelines.split

Protocol, stratified on `default`, seed 42:
    1. 70 % train / 30 % rest
    2. rest -> 50 % test (15 % of the total) / 50 % feedback batch (15 %)
    3. feedback batch -> 50 % feedback_retrain / 50 % feedback_monitor (~7.5 % each)

Outputs (data/processed/): train.csv, test.csv, feedback_retrain.csv, feedback_monitor.csv.
Same columns as prepared.csv (ID, the 21 features in canonical order, default), sorted by ID,
written the same way every time (the files are identical byte for byte when re-run).

The test set is FIXED: it is only used by the quality gate (step 5). Nothing in this step
reads its content to evaluate or choose anything.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from pipelines.schemas import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN

SEED = 42
PROCESSED_DIR = Path("data/processed")
SOURCE = PROCESSED_DIR / "prepared.csv"
REPORT_PATH = Path("reports/split_report.md")
EXPECTED_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
LOT_NAMES = ("train", "test", "feedback_retrain", "feedback_monitor")
OUTPUT_FILES = {name: f"{name}.csv" for name in LOT_NAMES}
CONTENT_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]  # everything except ID


def split_dataframe(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Split df into the four lots. Pure function: no disk access, input never modified."""
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("ID must be unique before splitting")
    y = df[TARGET_COLUMN]
    train, rest = train_test_split(df, test_size=0.30, stratify=y, random_state=seed)
    test, feedback = train_test_split(
        rest, test_size=0.50, stratify=rest[TARGET_COLUMN], random_state=seed
    )
    feedback_retrain, feedback_monitor = train_test_split(
        feedback, test_size=0.50, stratify=feedback[TARGET_COLUMN], random_state=seed
    )
    lots = {
        "train": train,
        "test": test,
        "feedback_retrain": feedback_retrain,
        "feedback_monitor": feedback_monitor,
    }
    return {
        name: lot.sort_values(ID_COLUMN).reset_index(drop=True)[list(df.columns)]
        for name, lot in lots.items()
    }


def duplicate_content_across_lots(lots: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Rows with identical content (all columns except ID) found in several lots.

    The 35 content duplicates of the dataset are kept (decision #44), so some of them
    can land in different lots. This is a documented limit, not something to fix silently.
    """
    stacked = pd.concat(
        [lot[CONTENT_COLUMNS].assign(_lot=name) for name, lot in lots.items()], ignore_index=True
    )
    n_lots = stacked.groupby(CONTENT_COLUMNS)["_lot"].transform("nunique")
    spanning = stacked[n_lots > 1]
    train_contents = lots["train"][CONTENT_COLUMNS].drop_duplicates()
    test_twins = lots["test"][CONTENT_COLUMNS].merge(train_contents, how="inner")
    return {
        "rows_in_several_lots": len(spanning),
        "distinct_contents": len(spanning.drop(columns="_lot").drop_duplicates()),
        "test_rows_with_train_twin": len(test_twins),
    }


def write_lots(lots: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, lot in lots.items():
        lot.to_csv(out_dir / OUTPUT_FILES[name], index=False, lineterminator="\n")


def build_report(df: pd.DataFrame, lots: dict[str, pd.DataFrame], seed: int = SEED) -> str:
    duplicates = duplicate_content_across_lots(lots)
    total = len(df)
    n_rows_span = duplicates["rows_in_several_lots"]
    n_twins = duplicates["test_rows_with_train_twin"]
    n_test = len(lots["test"])
    n_dup = int(df[CONTENT_COLUMNS].duplicated().sum())
    intro = (
        f"Données : `data/processed/prepared.csv`, {total} lignes, "
        f"{df[TARGET_COLUMN].mean():.2%} de défauts. Seed : {seed}."
    )
    protocol = (
        "Protocole (décisions #11 et #43), stratifié sur `default` : 70 % entraînement, "
        "puis les 30 % restants coupés en deux moitiés (jeu de test fixe 15 % et lot de "
        "feedback 15 %), le lot de feedback étant lui-même coupé en deux moitiés disjointes."
    )
    limit = (
        f"Sur les colonnes de `prepared.csv` (les 21 variables + `default`), {n_dup} lignes "
        "sont identiques à une autre (gardées, décision #44). Ce chiffre est plus grand que "
        "les 35 de l'étape 1, qui comptaient aussi `SEX` et `MARRIAGE` (deux clients au même "
        "profil mais de sexe ou de statut marital différent ne sont des doublons que pour le "
        "modèle, qui ne voit pas ces colonnes). Le découpage se faisant par ligne, certaines "
        "copies se retrouvent dans des lots différents."
    )
    risk = (
        "On le documente sans le corriger. Le risque est une très légère surestimation des "
        "performances mesurées sur le test (un client « jumeau » déjà vu à l'entraînement)."
    )
    lines = [
        "# Rapport du découpage (split)",
        "",
        intro,
        "",
        protocol,
        "",
        "| Lot | Lignes | Part du total | Défauts | Proportion de défauts |",
        "|---|---|---|---|---|",
    ]
    for name in LOT_NAMES:
        lot = lots[name]
        lines.append(
            f"| `{name}` | {len(lot)} | {len(lot) / total:.2%} | "
            f"{int(lot[TARGET_COLUMN].sum())} | {lot[TARGET_COLUMN].mean():.2%} |"
        )
    lines += [
        "",
        "## Limite connue : doublons de contenu",
        "",
        limit,
        "",
        f"- Lignes dont le contenu apparaît dans plusieurs lots : {n_rows_span}",
        f"- Contenus distincts concernés : {duplicates['distinct_contents']}",
        f"- Lignes du test dont le contenu existe aussi dans le train : {n_twins} / {n_test}",
        "",
        risk,
        "",
    ]
    return "\n".join(lines)


def run(
    source: Path = SOURCE,
    out_dir: Path = PROCESSED_DIR,
    report_path: Path | None = REPORT_PATH,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(source)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected columns in {source}: {list(df.columns)}")
    lots = split_dataframe(df, seed=seed)
    write_lots(lots, out_dir)
    report = build_report(df, lots, seed=seed)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
    print(report)
    return lots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split prepared.csv into four disjoint lots.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if not args.source.exists():
        print(f"ERROR: {args.source} not found. Run 'dvc repro prepare' first.", file=sys.stderr)
        return 1
    run(args.source, args.out_dir, args.report, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
