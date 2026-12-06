"""Light fairness audit of the FINAL model (step 7, decisions #7, #28, #38).

Usage (from the repository root, MLflow server running: `make mlflow-up`):
    MLFLOW_TRACKING_URI=http://localhost:5000 python -m pipelines.fairness_audit
    (same as `make audit`; the run is read in reports/last_train_run.json, or --run-id)

The audit is DESCRIPTIVE. It changes nothing: not the model, not the thresholds, not the costs,
not the values of the gate. It only describes how the model that the gate already accepted
behaves on the groups `SEX` and `AGE` bands, on the fixed test set (second, wanted and written
reading of `test.csv`, after the gate: decision #28).

What it does:
    1. checks that the gate PASSED for the run (a rejected candidate gets explicit "not
       produced" outputs, never a fake result) and that `test.csv` is the test set of the run;
    2. loads the model of the run, joins `data/audit/audit_columns.csv` to the test set BY `ID`
       (4 500 rows, no missing or duplicated `ID`, AGE and EDUCATION equal in both files);
    3. checks that the audited predictions give back the metrics of the gate (same model, same
       data): otherwise it stops;
    4. computes, per group: size, observed default rate, automatic acceptance / review / refusal
       rates (decision rule of the API), false-refusal rate (refused AMONG the clients who did
       not default), recall (defaults with score >= accept_below, AMONG the defaults), each with
       a 95 % Wilson confidence interval, and the gaps between groups;
    5. writes `reports/fairness_table.csv` and `reports/fairness_report.md`, byte for byte the
       same at every execution (no date, no run id: they are tracked by DVC).

Exit code: 0 outputs written (also the explicit "candidate rejected" outputs); 2 error.

The pure functions below work on small DataFrames and need neither MLflow nor the disk.
"""

import argparse
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines import gate as gate_module
from pipelines.features import typed_features
from pipelines.schemas import ID_COLUMN, TARGET_COLUMN

DEFAULT_TRACKING_URI = gate_module.DEFAULT_TRACKING_URI
TEST_PATH = gate_module.TEST_PATH
THRESHOLDS_PATH = gate_module.THRESHOLDS_PATH
GATE_PATH = gate_module.GATE_PATH
AUDIT_COLUMNS_PATH = Path("data/audit/audit_columns.csv")
RUN_INFO_PATH = Path("reports/last_train_run.json")
GATE_METRICS_PATH = Path("reports/gate_metrics.json")
TABLE_PATH = Path("reports/fairness_table.csv")
REPORT_PATH = Path("reports/fairness_report.md")

EXPECTED_TEST_ROWS = 4500  # 15 % of 30 000 (decision #11): another size means another split
Z95 = 1.959963984540054  # 97.5 % quantile of the normal law (95 % two-sided interval)

# Group definitions (decision #28): SEX (codes 1 and 2 of the UCI file) and four age bands.
SEX_GROUPS = (1, 2)
AGE_LABELS = ("< 30", "30–39", "40–49", "50+")
AGE_EDGES = (30, 40, 50)  # left-closed bands: 29 -> "< 30", 30 -> "30–39", 49 -> "40–49", 50 -> "50+"
VARIABLES = ("SEX", "AGE")
OVERALL = "all"

# "Small number" rule, written once and repeated in the report: a rate is FRAGILE when its
# denominator has fewer than SMALL_ROWS rows or when it counts fewer than SMALL_EVENTS events.
SMALL_ROWS = 100
SMALL_EVENTS = 30

# rate name -> (numerator column, denominator column) of the table
RATES = {
    "default_rate": ("n_defaults", "n"),
    "accept_rate": ("n_accepted", "n"),
    "review_rate": ("n_review", "n"),
    "refuse_rate": ("n_refused", "n"),
    "false_refusal_rate": ("n_false_refusals", "n_non_defaults"),
    "recall": ("n_recalled", "n_defaults"),
}
GAP_METRICS = ("accept_rate", "false_refusal_rate", "recall")  # gaps between groups reported
DIFF_METRICS = ("accept_rate", "review_rate", "refuse_rate", "false_refusal_rate", "recall")

COUNT_COLUMNS = [
    "n", "n_defaults", "n_non_defaults", "n_accepted", "n_review", "n_refused",
    "n_false_refusals", "n_recalled",
]  # fmt: skip
TABLE_COLUMNS = [
    "variable", "group", *COUNT_COLUMNS,
    *[f"{name}{suffix}" for name in RATES for suffix in ("", "_low", "_high")],
    "accept_ratio_vs_best", *[f"{name}_diff_vs_all" for name in DIFF_METRICS],
    "small_group", "fragile_rates",
]  # fmt: skip

NOT_PRODUCED_TABLE = "status,message\nnot_produced,candidat rejeté : audit non produit\n"
NOT_PRODUCED_REPORT = (
    "# Audit d'équité : non produit\n\n"
    "**Candidat rejeté par la gate : audit non produit.** L'audit ne décrit que le modèle final "
    "qui a passé la gate qualité ; aucun résultat n'est attribué à un candidat rejeté.\n"
)


class AuditError(Exception):
    """Precondition or consistency error: exit code 2, never a silent result."""


# --- 1. statistics (pure) ---------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval of a proportion (None when n = 0: no rate to describe)."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n, got {successes} / {n}")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_difference(k1: int, n1: int, k2: int, n2: int, z: float = Z95):
    """Difference p1 - p2 of two independent proportions with Newcombe's hybrid-score interval.

    Built from the two Wilson intervals. Returns (difference, low, high), or None if a group
    has no denominator. DESCRIPTIVE: it does not take into account that the two groups were
    picked because they are the extremes.
    """
    first, second = wilson_interval(k1, n1, z), wilson_interval(k2, n2, z)
    if first is None or second is None:
        return None
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = first, second
    difference = p1 - p2
    low = difference - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = difference + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return difference, low, high


# --- 2. decisions and groups (pure) -------------------------------------------------------------


def decisions(scores, accept_below: float, reject_from: float) -> np.ndarray:
    """Decision rule of the API (contract_api section 4): p < accept_below -> accepted,
    accept_below <= p < reject_from -> review, p >= reject_from -> refused."""
    scores = np.asarray(scores, dtype="float64")
    return np.where(scores < accept_below, "accepted",
                    np.where(scores < reject_from, "review", "refused"))  # fmt: skip


def age_band(ages) -> pd.Series:
    """Age bands `< 30`, `30–39`, `40–49`, `50+` (a band starts at its lower bound)."""
    ages = pd.Series(ages)
    if ages.isna().any():
        raise AuditError("AGE has missing values")
    edges = [-np.inf, *AGE_EDGES, np.inf]
    bands = pd.cut(ages, bins=edges, right=False, labels=list(AGE_LABELS))
    return bands.astype("object")


# --- 3. join of the audit file (pure) ---------------------------------------------------------


def join_audit(test: pd.DataFrame, audit: pd.DataFrame, expected_rows: int | None = None):
    """Join the audit columns to the test set BY `ID` (never by position).

    Raises AuditError on: a missing or duplicated ID (in either file), a row count different
    from `expected_rows`, an AGE or EDUCATION that differs between the two files, a SEX
    outside {1, 2}. Returns the test rows (same order) with the column SEX added.
    """
    for name, frame in (("test set", test), ("audit file", audit)):
        if ID_COLUMN not in frame.columns:
            raise AuditError(f"the {name} has no {ID_COLUMN!r} column")
        if frame[ID_COLUMN].isna().any():
            raise AuditError(f"the {name} has a missing {ID_COLUMN}")
        duplicated = frame[ID_COLUMN][frame[ID_COLUMN].duplicated()].tolist()
        if duplicated:
            raise AuditError(f"the {name} has duplicated {ID_COLUMN}: {duplicated[:5]}")
    for column in ("SEX", "AGE", "EDUCATION"):
        if column not in audit.columns:
            raise AuditError(f"the audit file has no {column!r} column")
    missing = sorted(set(test[ID_COLUMN]) - set(audit[ID_COLUMN]))
    if missing:
        raise AuditError(f"{len(missing)} ID of the test set are not in the audit file: "
                         f"{missing[:5]}")  # fmt: skip
    joined = test.merge(
        audit[[ID_COLUMN, "SEX", "AGE", "EDUCATION"]], on=ID_COLUMN, how="left",
        suffixes=("", "_audit"), validate="one_to_one",
    )  # fmt: skip
    if len(joined) != len(test):
        raise AuditError(f"the join has {len(joined)} rows, the test set has {len(test)}")
    if expected_rows is not None and len(joined) != expected_rows:
        raise AuditError(f"the join has {len(joined)} rows, {expected_rows} expected")
    for column in ("AGE", "EDUCATION"):
        different = joined[column] != joined[f"{column}_audit"]
        if different.any():
            raise AuditError(
                f"{column} differs between the test set and the audit file on "
                f"{int(different.sum())} row(s) (first ID: "
                f"{joined.loc[different, ID_COLUMN].head(3).tolist()})"
            )
    if not joined["SEX"].isin(SEX_GROUPS).all():
        raise AuditError(f"SEX must be in {list(SEX_GROUPS)} for every row")
    return joined.drop(columns=["AGE_audit", "EDUCATION_audit"])


# --- 4. the table (pure) ------------------------------------------------------------------------


def _rate_cells(row: dict) -> None:
    """Add rate, rate_low, rate_high (None when the denominator is 0) to the row."""
    fragile = []
    for name, (numerator, denominator) in RATES.items():
        k, n = row[numerator], row[denominator]
        interval = wilson_interval(k, n)
        row[name] = None if interval is None else k / n
        row[f"{name}_low"], row[f"{name}_high"] = interval if interval else (None, None)
        if n < SMALL_ROWS or k < SMALL_EVENTS:
            fragile.append(name)
    row["small_group"] = row["n"] < SMALL_ROWS
    row["fragile_rates"] = ";".join(fragile) if fragile else "none"


def group_row(frame: pd.DataFrame, variable: str, group) -> dict:
    """Counts and rates of one group. `frame` has the columns default and decision."""
    default = frame[TARGET_COLUMN].to_numpy() == 1
    decision = frame["decision"].to_numpy()
    refused = decision == "refused"
    row = {
        "variable": variable, "group": group, "n": len(frame),
        "n_defaults": int(default.sum()), "n_non_defaults": int((~default).sum()),
        "n_accepted": int((decision == "accepted").sum()),
        "n_review": int((decision == "review").sum()), "n_refused": int(refused.sum()),
        "n_false_refusals": int((refused & ~default).sum()),  # refused AMONG non-defaults
        "n_recalled": int((default & (decision != "accepted")).sum()),  # score >= accept_below
    }  # fmt: skip
    _rate_cells(row)
    return row


def fairness_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per group (SEX, age bands) + one row for the whole test set.

    frame: one row per test client with the columns `SEX`, `AGE`, `default` and `decision`.
    """
    frame = frame.copy()
    frame["age_band"] = age_band(frame["AGE"])
    rows = [group_row(frame, OVERALL, OVERALL)]
    for variable, column, groups in (("SEX", "SEX", SEX_GROUPS), ("AGE", "age_band", AGE_LABELS)):
        for group in groups:
            part = frame[frame[column] == group]
            if len(part):
                rows.append(group_row(part, variable, group))
    table = pd.DataFrame(rows)
    for name in RATES:  # None (empty denominator) -> NaN, in every rate column
        for suffix in ("", "_low", "_high"):
            table[f"{name}{suffix}"] = table[f"{name}{suffix}"].astype("float64")
    overall = table[table["variable"] == OVERALL].iloc[0]
    for name in DIFF_METRICS:
        table[f"{name}_diff_vs_all"] = table[name] - overall[name]
    ratio = pd.Series(np.nan, index=table.index, dtype="float64")
    for variable in VARIABLES:
        part = table[table["variable"] == variable]
        best = part["accept_rate"].max()
        if best and best > 0:
            ratio[part.index] = part["accept_rate"] / best
    table["accept_ratio_vs_best"] = ratio
    return table[TABLE_COLUMNS]


def gap_summary(table: pd.DataFrame) -> list[dict]:
    """For each variable and metric: highest and lowest group, gap and its 95 % interval.

    The gap is between the extreme groups, chosen AFTER looking at the rates: it is the largest
    possible gap, so it overstates what a fixed pair of groups would show.
    """
    gaps = []
    for variable in VARIABLES:
        part = table[table["variable"] == variable]
        for metric in GAP_METRICS:
            numerator, denominator = RATES[metric]
            valid = part[part[metric].notna()]
            if len(valid) < 2:
                continue
            high, low = valid.loc[valid[metric].idxmax()], valid.loc[valid[metric].idxmin()]
            diff = newcombe_difference(
                int(high[numerator]), int(high[denominator]),
                int(low[numerator]), int(low[denominator]),
            )  # fmt: skip
            if diff is None:
                continue
            fragile = [g for g in (high, low) if metric in str(g["fragile_rates"]).split(";")]
            gaps.append({
                "variable": variable, "metric": metric,
                "high_group": high["group"], "high_value": float(high[metric]),
                "low_group": low["group"], "low_value": float(low[metric]),
                "gap": diff[0], "gap_low": diff[1], "gap_high": diff[2],
                "fragile": bool(fragile),
            })  # fmt: skip
    return gaps


def table_csv(table: pd.DataFrame) -> str:
    """CSV text: explicit columns, 6 decimals, LF line endings (same bytes at every run)."""
    return table.to_csv(index=False, float_format="%.6f", lineterminator="\n")


# --- 5. the report (pure) -----------------------------------------------------------------------

METRIC_LABELS = {
    "accept_rate": "taux d'acceptation automatique",
    "false_refusal_rate": "taux de faux refus",
    "recall": "rappel",
}

LIMITS = [
    ("`AGE` est **une variable du modèle** : l'audit par tranches d'âge teste donc un **effet "
    "direct** (pas un proxy)."),
    ("`EDUCATION` et `AGE` peuvent servir de **proxys** à des groupes protégés ou à la **classe "
    "sociale**."),
    ("**Retirer `SEX` et `MARRIAGE` ne garantit pas l'équité** (d'autres proxys sont possibles) ; "
    "un écart faible sur `SEX` n'est pas une preuve d'absence de biais."),
    ("Les écarts de taux entre groupes peuvent venir de **différences de taux de défaut "
    "observés** autant que du modèle : l'audit ne démêle pas les causes."),
    ("Jeu de test unique de {n_rows} lignes : l'incertitude est réelle et les petits groupes sont "
    "peu précis (voir les intervalles et le marquage « fragile »). L'écart entre groupes extrêmes "
    "est choisi après avoir regardé les taux : il est plus grand qu'un écart entre deux groupes "
    "fixés à l'avance, et son intervalle n'en tient pas compte."),
    ("Données de **Taïwan, 2005**, 30 000 clients : aucune garantie de représentativité pour un "
    "autre contexte."),
    ("L'audit porte sur les **groupes `SEX` et `AGE` seulement** : pas d'analyse croisée, pas de "
    "`MARRIAGE` ni d'`EDUCATION` comme groupes."),
    ("Le scoring de crédit est généralement classé parmi les **usages à haut risque** dans le "
    "cadre réglementaire européen sur l'IA, et l'issue « **examen manuel** » apporte une "
    "**supervision humaine** ; **ce n'est pas un avis juridique** (aucun article n'est cité : "
    "le texte officiel doit être vérifié avant de citer quoi que ce soit de précis)."),
]

CANNOT_CONCLUDE = [
    ("que le modèle soit équitable, ou qu'il ne le soit pas : un écart de taux est un **fait "
    "observé**, pas une preuve de discrimination, et l'absence d'écart n'est pas une preuve "
    "d'absence de biais ;"),
    ("pourquoi un écart existe (différence de profils de risque, effet direct d'`AGE`, proxys "
    "d'`EDUCATION`, hasard d'échantillonnage) ;"),
    "ce qui se passerait avec d'autres clients, un autre pays ou une autre période ;",
    ("si le rapport entre taux d'acceptation est « acceptable » : ce rapport est descriptif, il "
    "n'est comparé à aucun seuil (ni juridique, ni règle des 80 %)."),
]

LEADS = [
    ("un entraînement comparatif **sans `AGE` ni `EDUCATION`**, tracé dans MLflow, pour mesurer ce "
    "que ces variables changent (non réalisé : hors périmètre de cette étape) ;"),
    "un suivi des mêmes taux par groupe **en production** (non réalisé).",
]


def _fmt(value, digits: int = 4) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


def _rate_with_interval(row, name: str) -> str:
    if pd.isna(row[name]):
        return "—"
    return f"{_fmt(row[name])} [{_fmt(row[f'{name}_low'])} ; {_fmt(row[f'{name}_high'])}]"


def _group_table(table: pd.DataFrame, variable: str) -> str:
    lines = [
        ("| Groupe | Effectif | Défaut observé | Acceptation auto. [IC 95 %] | Examen | Refus "
        "| Faux refus [IC 95 %] | Rappel [IC 95 %] | Marque |"),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in table[table["variable"] == variable].iterrows():
        mark = "petit groupe" if row["small_group"] else ""
        if row["fragile_rates"] != "none":
            mark = (mark + " ; " if mark else "") + "taux fragiles : " + row[
                "fragile_rates"
            ].replace(";", ", ")
        lines.append(
            f"| {row['group']} | {int(row['n'])} | {_fmt(row['default_rate'])} "
            f"| {_rate_with_interval(row, 'accept_rate')} | {_fmt(row['review_rate'])} "
            f"| {_fmt(row['refuse_rate'])} | {_rate_with_interval(row, 'false_refusal_rate')} "
            f"| {_rate_with_interval(row, 'recall')} | {mark or '—'} |"
        )
    return "\n".join(lines)


def _gap_lines(gaps: list[dict]) -> str:
    lines = []
    for gap in gaps:
        includes_zero = gap["gap_low"] <= 0 <= gap["gap_high"]
        zero = "l'intervalle contient 0" if includes_zero else "l'intervalle ne contient pas 0"
        fragile = " Au moins un des deux taux est **fragile** (petit effectif)." if gap[
            "fragile"
        ] else ""
        lines.append(
            f"- `{gap['variable']}`, {METRIC_LABELS[gap['metric']]} : le plus élevé "
            f"« {gap['high_group']} » ({_fmt(gap['high_value'])}), le plus bas "
            f"« {gap['low_group']} » ({_fmt(gap['low_value'])}) ; écart {_fmt(gap['gap'])}, "
            f"intervalle à 95 % [{_fmt(gap['gap_low'])} ; {_fmt(gap['gap_high'])}] ({zero})."
            f"{fragile}"
        )
    return "\n".join(lines)


def _ratio_lines(table: pd.DataFrame) -> str:
    lines = []
    for variable in VARIABLES:
        part = table[(table["variable"] == variable) & table["accept_ratio_vs_best"].notna()]
        if part.empty:
            continue
        best = part.loc[part["accept_rate"].idxmax(), "group"]
        items = ", ".join(f"« {r['group']} » {_fmt(r['accept_ratio_vs_best'])}"
                          for _, r in part.iterrows())  # fmt: skip
        lines.append(f"- `{variable}` (groupe le plus favorisé : « {best} ») : {items}.")
    return "\n".join(lines)


def report_markdown(table: pd.DataFrame, meta: dict) -> str:
    """Report in French, generated from the table and from `meta` (read in files by main).

    meta: model_type, n_rows, accept_below, reject_from, test_set_sha256.
    """
    overall = table[table["variable"] == OVERALL].iloc[0]
    gaps = gap_summary(table)
    limits = "\n".join(f"{i}. {text.format(n_rows=meta['n_rows'])}"
                       for i, text in enumerate(LIMITS, start=1))  # fmt: skip
    cannot = "\n".join(f"- {text}" for text in CANNOT_CONCLUDE)
    leads = "\n".join(f"- {text}" for text in LEADS)
    return f"""# Audit d'équité léger du modèle final

## Objet de l'audit

Décrire, sur le jeu de test fixe, comment le modèle final traite les groupes `SEX` et les tranches
d'`AGE` : taux d'acceptation automatique, d'examen manuel et de refus, taux de faux refus et
rappel, avec leur incertitude. **C'est une description, pas un jugement** : l'audit ne prouve ni que
le modèle soit équitable, ni qu'il discrimine, et il ne modifie rien (ni modèle, ni seuils, ni coûts,
ni valeurs de la gate).

Définitions (en une phrase chacune) :

- **Taux d'acceptation automatique** : part des clients du groupe dont le score est sous
  `accept_below` (acceptés sans examen).
- **Taux d'examen** / **taux de refus** : parts des clients envoyés à l'examen manuel
  (`accept_below` ≤ score < `reject_from`) ou refusés (score ≥ `reject_from`).
- **Taux de faux refus** : part des clients qui **n'ont pas fait défaut** et qui sont **refusés**,
  parmi les non-défauts du groupe.
- **Rappel** : part des clients qui ont fait défaut et dont le score est ≥ `accept_below` (non
  acceptés automatiquement), parmi les défauts du groupe.
- **Intervalle de Wilson à 95 %** : fourchette plausible d'un taux compte tenu de la taille du
  groupe ; plus le groupe est petit, plus elle est large.
- **Proxy** : variable qui, sans être protégée, porte une partie de l'information d'un groupe
  protégé.

## Données et modèle audités

- Modèle : `{meta['model_type']}` (le modèle final déjà accepté par la gate qualité ; ses
  prédictions redonnent exactement les métriques de la gate).
- Jeu de test fixe : {meta['n_rows']} clients (SHA256 des octets : `{meta['test_set_sha256']}`),
  joint au fichier d'audit `data/audit/audit_columns.csv` par `ID`.
- Seuils (`configs/thresholds.yaml`) : `accept_below` = {meta['accept_below']:.6f},
  `reject_from` = {meta['reject_from']:.6f}. Règle de l'API : score < `accept_below` → accepté ;
  `accept_below` ≤ score < `reject_from` → examen manuel ; score ≥ `reject_from` → refusé.
- Ensemble du jeu de test : défaut observé {_fmt(overall['default_rate'])}, acceptation
  automatique {_fmt(overall['accept_rate'])}, examen {_fmt(overall['review_rate'])}, refus
  {_fmt(overall['refuse_rate'])}, faux refus {_fmt(overall['false_refusal_rate'])}, rappel
  {_fmt(overall['recall'])}.
- Marquage « fragile » : un taux est marqué quand son dénominateur compte moins de {SMALL_ROWS}
  lignes ou quand il repose sur moins de {SMALL_EVENTS} événements ; un groupe est marqué « petit
  groupe » s'il a moins de {SMALL_ROWS} lignes.

## Résultats par groupe

Proportions entre 0 et 1, 4 décimales ici (le fichier `reports/fairness_table.csv` donne 6
décimales, les effectifs et les intervalles de tous les taux). Codes `SEX` du fichier UCI : 1 et 2.

### `SEX`

{_group_table(table, 'SEX')}

### Tranches d'`AGE`

{_group_table(table, 'AGE')}

## Lecture neutre des écarts observés

Écarts entre le groupe le plus haut et le groupe le plus bas de chaque variable (différence de
taux, avec un intervalle à 95 % de type Newcombe construit à partir des intervalles de Wilson) :

{_gap_lines(gaps)}

Rapport entre le taux d'acceptation automatique d'un groupe et celui du groupe le plus favorisé
(descriptif, comparé à aucun seuil) :

{_ratio_lines(table)}

Ce sont des faits observés sur ce jeu de test. Ils ne disent pas si l'écart vient du modèle, des
données ou du hasard.

## Limites

{limits}

## Ce que l'audit ne permet pas de conclure

L'audit ne permet pas de conclure :

{cannot}

## Pistes (non réalisées, aucune décision prise)

{leads}
"""


# --- 6. outputs ---------------------------------------------------------------------------------


def write_outputs(table_text: str, report_text: str, table_path: Path, report_path: Path) -> None:
    for path, text in ((table_path, table_text), (report_path, report_text)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def write_not_produced(table_path: Path = TABLE_PATH, report_path: Path = REPORT_PATH) -> None:
    """Explicit outputs for a rejected candidate (same file names, no invented result)."""
    write_outputs(NOT_PRODUCED_TABLE, NOT_PRODUCED_REPORT, table_path, report_path)


# --- 7. audit of a model (disk + model; the model is any object with predict_proba) --------------


def audit_model(
    model, test_bytes: bytes, audit_frame: pd.DataFrame, thresholds: dict,
    gate_test_metrics: dict | None = None, expected_rows: int | None = EXPECTED_TEST_ROWS,
) -> pd.DataFrame:  # fmt: skip
    """Predict ONCE on the test set, join the audit columns, return the fairness table.

    gate_test_metrics: metrics of the gate for this run. When given, the audited predictions
    must give them back (tolerance 1e-9): that proves the audited model and data are the
    ones of the gate. Raises AuditError otherwise.
    """
    test = pd.read_csv(io.BytesIO(test_bytes))
    if TARGET_COLUMN not in test.columns:
        raise AuditError(f"the test set has no {TARGET_COLUMN!r} column")
    joined = join_audit(test, audit_frame, expected_rows)
    X = typed_features(joined)  # the 21 raw columns only: neither ID nor SEX reaches the model
    proba = np.asarray(model.predict_proba(X))
    if proba.shape != (len(X), 2) or not np.isfinite(proba).all():
        raise AuditError(f"predict_proba must return finite values of shape ({len(X)}, 2)")
    score = proba[:, 1]
    y = joined[TARGET_COLUMN].astype("int64").to_numpy()
    if gate_test_metrics is not None:
        measured = gate_module.compute_test_metrics(y, score, thresholds["accept_below"])
        for name, expected in gate_test_metrics.items():
            if not math.isclose(measured[name], expected, rel_tol=0, abs_tol=1e-9):
                raise AuditError(
                    f"the audited predictions give {name} = {measured[name]:.6f} but the gate "
                    f"measured {expected:.6f}: this is not the model / data of the gate"
                )
    frame = pd.DataFrame({
        "SEX": joined["SEX"].to_numpy(), "AGE": joined["AGE"].to_numpy(), TARGET_COLUMN: y,
        "decision": decisions(score, thresholds["accept_below"], thresholds["reject_from"]),
    })  # fmt: skip
    return fairness_table(frame)


def read_gate_status(path: Path) -> tuple[str, dict]:
    """Verdict and test metrics written by the gate (reports/gate_metrics.json)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return str(data["status"]), dict(data["test_metrics"])
    except (OSError, ValueError, KeyError) as exc:
        raise AuditError(
            f"cannot read the verdict of the gate in {path} ({exc!r}): run 'make pipeline' first"
        ) from exc


def run_audit(
    run_id: str, *, backend, gate_metrics_path: Path = GATE_METRICS_PATH,
    test_path: Path = TEST_PATH, audit_path: Path = AUDIT_COLUMNS_PATH,
    thresholds_path: Path = THRESHOLDS_PATH, gate_path: Path = GATE_PATH,
    table_path: Path = TABLE_PATH, report_path: Path = REPORT_PATH,
    expected_rows: int | None = EXPECTED_TEST_ROWS,
) -> str:  # fmt: skip
    """Audit the model of the run. Returns "passed" (outputs written) or "rejected" (explicit
    "not produced" outputs). backend: MlflowBackend or a stand-in (get_run, model_uri_of,
    load_model)."""
    status, gate_test_metrics = read_gate_status(gate_metrics_path)
    if status != "passed":
        write_not_produced(table_path, report_path)
        return status
    try:
        thresholds, _ = gate_module.load_config(thresholds_path, gate_path)
    except gate_module.GateError as exc:
        raise AuditError(str(exc)) from exc
    run = backend.get_run(run_id)
    if run.tags.get("gate_status") != "passed":
        raise AuditError(
            f"run {run_id} has gate_status={run.tags.get('gate_status')!r}: only a candidate "
            "accepted by the gate is audited (the file reports/gate_metrics.json may be about "
            "another run)"
        )
    test_path = Path(test_path)
    if not test_path.is_file():
        raise AuditError(f"{test_path} not found: run 'make pipeline' first")
    test_bytes = test_path.read_bytes()
    if gate_module.sha256_hex(test_bytes) != run.tags.get("test_set_sha256"):
        raise AuditError("the SHA256 of test.csv differs from the tag test_set_sha256 of the "
                         "run: this is not the fixed test set of the candidate")  # fmt: skip
    if not Path(audit_path).is_file():
        raise AuditError(f"{audit_path} not found: run 'make pipeline' first")
    audit_frame = pd.read_csv(audit_path)
    model = backend.load_model(backend.model_uri_of(run))
    table = audit_model(model, test_bytes, audit_frame, thresholds, gate_test_metrics,
                        expected_rows=expected_rows)  # fmt: skip
    meta = {
        "model_type": run.params.get("model_type", "unknown"),
        "n_rows": int(table.loc[table["variable"] == OVERALL, "n"].iloc[0]),
        "accept_below": thresholds["accept_below"], "reject_from": thresholds["reject_from"],
        "test_set_sha256": run.tags["test_set_sha256"],
    }  # fmt: skip
    write_outputs(table_csv(table), report_markdown(table, meta), table_path, report_path)
    return status


# --- command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Light fairness audit of the final model.")
    parser.add_argument("--run-id", default=None, help="id of the audited run")
    parser.add_argument("--run-info", type=Path, default=RUN_INFO_PATH,
                        help="JSON file with the run id (default: %(default)s)")  # fmt: skip
    parser.add_argument("--gate-metrics", type=Path, default=GATE_METRICS_PATH)
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    args = parser.parse_args(argv)
    try:
        status, _ = read_gate_status(args.gate_metrics)
        if status != "passed":  # rejected: explicit outputs, no server needed
            write_not_produced(args.table, args.report)
            print(f"Candidate REJECTED by the gate ({status}): audit not produced, explicit "
                  f"outputs written in {args.table} and {args.report}.")
            return 0
        run_id = args.run_id or gate_module.read_run_id(args.run_info)
        if not gate_module.server_is_up(args.tracking_uri):
            raise AuditError(
                f"MLflow server not reachable at {args.tracking_uri}. Run 'make mlflow-up' first."
            )
        run_audit(
            run_id, backend=gate_module.MlflowBackend(args.tracking_uri),
            gate_metrics_path=args.gate_metrics, table_path=args.table, report_path=args.report,
        )  # fmt: skip
    except (AuditError, gate_module.GateError) as exc:
        print(f"AUDIT ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Fairness audit of run {run_id} written: {args.table} and {args.report}")
    table = pd.read_csv(args.table)
    print(table[["variable", "group", "n", "accept_rate", "review_rate", "refuse_rate",
                 "false_refusal_rate", "recall"]].to_string(index=False,
                                                            float_format=lambda v: f"{v:.6f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
