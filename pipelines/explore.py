"""Light data exploration. Writes reports/data_exploration.md (real numbers only).

Usage (from the repository root): python -m pipelines.explore
Works on the raw file after renaming/casting, WITHOUT schema validation, so it can describe
data that the schema would reject.
"""

from pathlib import Path

import pandas as pd

from pipelines import schemas
from pipelines.prepare import (
    cast_canonical,
    count_content_duplicates,
    find_raw_file,
    normalize_columns,
    read_raw,
    sha256_of,
)

REPORT_PATH = Path("reports/data_exploration.md")


def build_report(raw_path: Path) -> str:
    df = cast_canonical(normalize_columns(read_raw(raw_path)))
    n_rows, n_cols = df.shape
    content_dups = count_content_duplicates(df)
    default_rate = df[schemas.TARGET_COLUMN].mean()

    pay_counts = pd.concat(
        {c: df[c].value_counts() for c in schemas.PAY_COLUMNS}, axis=1
    ).sort_index().fillna(0).astype(int)
    min_max = df.agg(["min", "max"]).T
    negative_bills = (df[schemas.BILL_COLUMNS] < 0).sum().rename("lignes négatives")

    def counts(column: str) -> str:
        return df[column].value_counts().sort_index().rename("lignes").to_markdown()

    parts = [
        "# Exploration des données",
        "",
        (
            f"Généré par `python -m pipelines.explore` sur `{raw_path.name}` "
            f"(SHA256 `{sha256_of(raw_path)}`)."
        ),
        "",
        "## Forme et valeurs manquantes",
        f"- Lignes : {n_rows}, colonnes : {n_cols}",
        f"- Valeurs manquantes (total) : {int(df.isna().sum().sum())}",
        "",
        "## Doublons",
        f"- `ID` en double : {int(df[schemas.ID_COLUMN].duplicated().sum())}",
        (
            "- Lignes identiques à une ligne précédente sur toutes les colonnes hors `ID` : "
            f"{content_dups}"
        ),
        "",
        "## Cible `default`",
        df[schemas.TARGET_COLUMN].value_counts().sort_index().rename("lignes").to_markdown(),
        "",
        f"Taux de défaut : {default_rate:.4%}",
        "",
        "## EDUCATION",
        counts("EDUCATION"),
        "",
        "## MARRIAGE",
        counts("MARRIAGE"),
        "",
        "## SEX",
        counts("SEX"),
        "",
        "## PAY_1 à PAY_6 (nombre de lignes par valeur)",
        pay_counts.to_markdown(),
        "",
        "## Minimum et maximum de chaque variable",
        min_max.to_markdown(),
        "",
        "## BILL_AMT négatifs (légitimes, non rejetés)",
        negative_bills.to_markdown(),
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    report = build_report(find_raw_file())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
