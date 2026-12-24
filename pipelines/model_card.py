"""Model card of the final model, generated from the files of the repository (step 7, #28).

Usage (from the repository root; no MLflow server needed):
    python -m pipelines.model_card          (same as `make model-card`)

Every figure of the card is READ from a source file (nothing is typed by hand):
    reports/gate_metrics.json   verdict and test metrics of the gate (deterministic)
    reports/gate_report.json    test_set_sha256 and model type of the evaluated candidate
    reports/train_metrics.json  out-of-fold cv_* metrics on the train set
    reports/calibration_report.json, reports/model_comparison.json   calibration, uncertainty
    reports/split_report.md     sizes of the lots and the known duplicates
    reports/fairness_table.csv  produced by `make audit`
    configs/thresholds.yaml, configs/costs.yaml, params.yaml, data/raw/SHA256SUMS,
    docs/data_dictionary.md (download date), decisions/decisions.md (section 9, copied as is);
    the versions of the libraries come from the environment.
The card NEVER reads the test set itself: its test figures come from the JSON of the gate.

The text has no date, no run id and no hour, so it can be a DVC output (same bytes at each run).
It is tied to ONE model by its type, its test metrics and `test_set_sha256`, repeated in the
machine-readable block at the end (`<!-- model-card-check ... -->`) that scripts/promote.py
checks against the run before attaching the card to the model.

Candidate rejected by the gate: an explicit "not produced" card (never invented figures).
Exit code: 0 card written; 2 error (a source file is missing or inconsistent).
"""

import argparse
import json
import math
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from common.preprocessing import EDUCATION_OTHER, UNDOCUMENTED_EDUCATION_VALUES
from pipelines import fairness_audit as audit
from pipelines.features import SEED, model_hyperparams
from pipelines.schemas import FEATURE_COLUMNS

GATE_METRICS_PATH = Path("reports/gate_metrics.json")
GATE_REPORT_PATH = Path("reports/gate_report.json")
TRAIN_METRICS_PATH = Path("reports/train_metrics.json")
CALIBRATION_PATH = Path("reports/calibration_report.json")
COMPARISON_PATH = Path("reports/model_comparison.json")
SPLIT_REPORT_PATH = Path("reports/split_report.md")
FAIRNESS_TABLE_PATH = Path("reports/fairness_table.csv")
THRESHOLDS_PATH = Path("configs/thresholds.yaml")
COSTS_PATH = Path("configs/costs.yaml")
PARAMS_PATH = Path("params.yaml")
SUMS_PATH = Path("data/raw/SHA256SUMS")
DICTIONARY_PATH = Path("docs/data_dictionary.md")
DECISIONS_PATH = Path("decisions/decisions.md")
CARD_PATH = Path("reports/model_card.md")

CARD_FILE_NAME = "model_card.md"  # name inside the model folder (contract_model section 3)
CHECK_PREFIX = "<!-- model-card-check "
CHECK_PATTERN = re.compile(r"<!-- model-card-check (\{.*\}) -->")
TEST_METRICS = ("pr_auc", "brier", "recall_at_threshold", "precision_at_threshold", "f1_at_threshold")
LIBRARIES = ("scikit-learn", "mlflow", "pandas", "numpy")
NEAR_LIMIT_RATIO = 0.9  # "close to the limit" = at least 90 % of the gap allowed by the rule
SECTION_TITLES = (
    "## 1. Usage prévu et hors usage", "## 2. Données", "## 3. Variables", "## 4. Modèle",
    "## 5. Métriques", "## 6. Seuils et coûts", "## 7. Résumé de l'audit d'équité",
    "## 8. Limites connues", "## 9. Fonctionnalités simulées ou limitées",
)  # fmt: skip
NOT_PRODUCED_CARD = (
    "# Model card : non produite\n\n"
    "**Candidat rejeté par la gate : model card non produite.** Une model card ne décrit que le "
    "modèle final qui a passé la gate qualité.\n"
)
FORBIDDEN = re.compile(r"\b(NaN|nan|None|TODO)\b|``|\[\]|\(\)")
CITATION = (
    "Yeh, I. C., & Lien, C. H. (2009). *The comparison of data mining techniques for the "
    "predictive accuracy of probabilistic estimates of default of credit card clients.* Expert "
    "Systems with Applications, 36(2), 2473-2480."
)


class ModelCardError(Exception):
    """A source file is missing, unreadable or inconsistent: exit code 2, never a hole in the card."""


# --- 1. reading the source files ------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelCardError(f"cannot read {path}: {exc}") from exc


def _json(path: Path) -> dict:
    try:
        data = json.loads(_read(path))
    except ValueError as exc:
        raise ModelCardError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelCardError(f"{path} must contain a JSON object")
    return data


def _yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(_read(path))
    except yaml.YAMLError as exc:
        raise ModelCardError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelCardError(f"{path} must contain a mapping")
    return data


def _need(value, name: str):
    """Refuse a missing value: a card with a hole is worse than no card."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ModelCardError(f"missing value: {name}")
    if isinstance(value, str) and not value.strip():
        raise ModelCardError(f"empty value: {name}")
    return value


def parse_split_report(text: str) -> dict:
    """Sizes of the lots (cells copied as written) and the duplicates section (copied)."""
    head = re.search(r"(\d+) lignes, ([\d.]+)% de défauts", text)
    lots = re.findall(
        r"^\| `(\w+)` \| (\d+) \| ([\d.]+%) \| (\d+) \| ([\d.]+%) \|\s*$", text, re.MULTILINE
    )
    section = re.search(r"^## Limite connue : doublons de contenu\s*\n(.*)\Z", text,
                        re.MULTILINE | re.DOTALL)  # fmt: skip
    if head is None or not lots or section is None:
        raise ModelCardError("reports/split_report.md has not the expected structure")
    paragraph = [line.rstrip() for line in section.group(1).strip().splitlines() if line.strip()]
    return {
        "n_rows": int(head.group(1)), "default_rate": head.group(2) + " %",
        "lots": [list(lot) for lot in lots], "duplicates": paragraph,
    }  # fmt: skip


def parse_simulated_table(text: str) -> list[str]:
    """Section 9 of decisions.md, copied faithfully (the table lines, nothing else)."""
    section = re.search(r"^## 9\. .*?\n(.*?)(?=^## \d+\.)", text, re.MULTILINE | re.DOTALL)
    if section is None:
        raise ModelCardError("section 9 of decisions/decisions.md not found")
    rows = [line.rstrip() for line in section.group(1).splitlines() if line.startswith("|")]
    if len(rows) < 3:
        raise ModelCardError("the table of section 9 of decisions/decisions.md is empty")
    return rows


def parse_sha_sums(text: str) -> tuple[str, str]:
    """(sha256, file name) of the raw file, from data/raw/SHA256SUMS."""
    for line in text.splitlines():
        match = re.match(r"^([0-9a-f]{64})\s+\*?(.+)$", line.strip())
        if match:
            return match.group(1), match.group(2)
    raise ModelCardError("no SHA256 line in data/raw/SHA256SUMS")


def environment_versions() -> dict:
    """Python and library versions of the environment that builds the card."""
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise ModelCardError(f"library {name!r} is not installed: cannot read its version") from exc
    return versions


def load_sources(
    root: Path = Path("."), *, gate_metrics: Path | None = None, gate_report: Path | None = None,
    train_metrics: Path | None = None, table: Path | None = None, versions: dict | None = None,
    calibration_report: Path | None = None, retrain_manifest: Path | None = None,
) -> dict:  # fmt: skip
    """Read every source file. Raises ModelCardError if one is missing or inconsistent.

    retrain_manifest (step 9): manifest written by pipelines/build_retrain_set.py. When given, the
    card gets a section describing the retraining on SIMULATED feedback (filled from the manifest,
    nothing typed by hand).
    """
    root = Path(root)
    gate = _json(gate_metrics or root / GATE_METRICS_PATH)
    report = _json(gate_report or root / GATE_REPORT_PATH)
    if gate.get("status") != "passed":
        return {"status": gate.get("status", "unknown")}
    if report.get("status") != "passed" or report.get("test_metrics") != gate.get("test_metrics"):
        raise ModelCardError(
            "reports/gate_report.json and reports/gate_metrics.json are not about the same "
            "evaluation (another candidate was evaluated in between): run 'make pipeline'"
        )
    table_path = table or root / FAIRNESS_TABLE_PATH
    try:
        fairness = pd.read_csv(table_path)
    except (OSError, ValueError) as exc:
        raise ModelCardError(f"cannot read {table_path}: run 'make audit' first ({exc})") from exc
    if "variable" not in fairness.columns:
        raise ModelCardError(f"{table_path} is not a fairness table: run 'make audit' first")
    sha, raw_name = parse_sha_sums(_read(root / SUMS_PATH))
    dictionary = re.search(r"\| Date de téléchargement \| (\d{4}-\d{2}-\d{2}) \|",
                           _read(root / DICTIONARY_PATH))  # fmt: skip
    if dictionary is None:
        raise ModelCardError("download date not found in docs/data_dictionary.md")
    model_type = _need(report.get("model_type"), "model_type")
    params = _yaml(root / PARAMS_PATH)
    if params.get("train", {}).get("model_type") != model_type:
        raise ModelCardError(
            f"params.yaml says {params.get('train', {}).get('model_type')!r} but the evaluated "
            f"candidate is {model_type!r}: the card would describe another model"
        )
    comparison = _json(root / COMPARISON_PATH)
    used = model_hyperparams(model_type)
    match = [c for c in comparison["candidates"]
             if c["model_type"] == model_type and c["hyperparams"] == used]  # fmt: skip
    return {
        "status": "passed",
        "test_metrics": {name: float(gate["test_metrics"][name]) for name in TEST_METRICS},
        "conditions": gate["conditions"], "test_set_sha256": _need(
            report.get("test_set_sha256"), "test_set_sha256"
        ), "model_type": model_type, "hyperparams": used, "seed": SEED,
        "train_metrics": _json(train_metrics or root / TRAIN_METRICS_PATH),
        "calibration": _json(calibration_report or root / CALIBRATION_PATH),
        "pr_auc_sigma": match[0]["pr_auc_sigma"] if match else None,
        "oof_review_share": match[0]["review_share"] if match else None,
        "thresholds": _yaml(root / THRESHOLDS_PATH), "costs": _yaml(root / COSTS_PATH),
        "raw_sha256": sha, "raw_name": raw_name, "download_date": dictionary.group(1),
        "split": parse_split_report(_read(root / SPLIT_REPORT_PATH)),
        "simulated": parse_simulated_table(_read(root / DECISIONS_PATH)),
        "fairness": fairness, "versions": versions or environment_versions(),
        "retrain": retrain_context(retrain_manifest) if retrain_manifest else None,
    }  # fmt: skip


RETRAIN_KEYS = (
    "scenario", "n_train_rows", "n_feedback_rows_kept", "n_total_rows", "n_label_differences",
    "retrain_set_sha256", "feedback_csv_sha256", "replay_log_sha256",
)


def retrain_context(manifest_path: Path) -> dict:
    """Read the manifest of a retraining set (pipelines/build_retrain_set.py). Strict."""
    manifest = _json(Path(manifest_path))
    missing = [key for key in RETRAIN_KEYS if manifest.get(key) in (None, "")]
    if missing or manifest.get("simulated_feedback") is not True:
        raise ModelCardError(
            f"{manifest_path} is not a valid retraining manifest (missing {missing}, "
            "simulated_feedback must be true)"
        )
    return {key: manifest[key] for key in (*RETRAIN_KEYS, "simulated_feedback")}


def retrain_section(retrain: dict) -> str:
    """Section 10 of the card: where the training rows come from (simulated feedback)."""
    return f"""## 10. Contexte de réentraînement (feedback simulé)

Ce modèle n'est **pas** celui du pipeline principal : il a été réentraîné dans le scénario
`{retrain['scenario']}` de l'étape 9 (boucle de vie), avec les mêmes hyperparamètres et la même
graine, sur **{retrain['n_total_rows']} lignes** = {retrain['n_train_rows']} lignes du jeu
d'entraînement + **{retrain['n_feedback_rows_kept']} lignes de feedback SIMULÉ** (rejeu d'un lot du
jeu de données par l'API, décision #23 ; ce n'est pas du feedback de clients réels).

- Labels du feedback différents de ceux du lot d'origine : {retrain['n_label_differences']}
  (0 attendu pour le scénario nominal ; non nul dans le scénario dégradé, par construction).
- SHA256 du jeu de réentraînement : `{retrain['retrain_set_sha256']}`.
- SHA256 du CSV de feedback : `{retrain['feedback_csv_sha256']}` ; du journal de rejeu :
  `{retrain['replay_log_sha256']}`.
- La distribution de référence de la dérive (`reference_distribution.json`) décrit ce jeu de
  réentraînement, pas le jeu d'entraînement seul.
- La gate a évalué ce modèle sur le **même jeu de test fixe**, qui n'a jamais été mélangé au
  feedback. Les chiffres de la section 5 ne disent rien de la performance en production réelle.
"""


# --- 2. the card (pure: a dict of sources in, text out) ---------------------------------------------


def _f(value) -> str:
    return f"{float(_need(value, 'number')):.6f}"


def _calibration_limit(calibration: dict) -> float:
    """Gap limit of the calibration rule, read in the rule text of the calibration report."""
    rule = re.search(r"> ([0-9.]+)", str(calibration.get("rule", {}).get("A", "")))
    if rule is None:
        raise ModelCardError("reports/calibration_report.json: rule A has no gap limit")
    return float(rule.group(1))


def _calibration_text(calibration: dict) -> str:
    gap = _need(calibration.get("max_gap_in_zone"), "max_gap_in_zone")
    limit = _calibration_limit(calibration)
    if calibration.get("recalibration_needed"):
        method = _need(calibration.get("best_method"), "best_method")
        return (
            f"Recalibration appliquée (méthode `{method}`) : l'écart de calibration maximal "
            f"dans la zone des seuils ({_f(gap)}) dépassait la limite de {limit:.6f} et le Brier "
            "baissait d'au moins 1 % en relatif (règle écrite avant les résultats, "
            "`reports/calibration_report.md`)."
        )
    return (
        "**Aucune recalibration.** Règle écrite avant les résultats : on recalibre seulement "
        "si, dans la zone des seuils, l'écart de calibration dépasse la limite ET si le Brier "
        f"baisse d'au moins 1 %. Écart de calibration maximal mesuré : {_f(gap)}, pour une limite "
        f"de {limit:.6f} (`reports/calibration_report.md`)."
    )


def _gate_margins(conditions: list[dict]) -> list[tuple[str, float]]:
    """(condition name, measured - threshold) of the numeric conditions that have a threshold."""
    return [
        (c["name"], float(c["measured"]) - float(c["threshold"]))
        for c in conditions
        if c["name"] != "tests_green" and c["threshold"] is not None and c["measured"] is not None
    ]


def _fairness_lines(table: pd.DataFrame) -> str:
    gaps = audit.gap_summary(table)
    if not gaps:
        raise ModelCardError("the fairness table has no gap to summarise")
    lines = []
    for gap in gaps:
        fragile = " (taux fragile : petit effectif)" if gap["fragile"] else ""
        lines.append(
            f"- `{gap['variable']}`, {audit.METRIC_LABELS[gap['metric']]} : écart maximal "
            f"observé {_f(gap['gap'])} (« {gap['high_group']} » {_f(gap['high_value'])} contre "
            f"« {gap['low_group']} » {_f(gap['low_value'])}), intervalle à 95 % "
            f"[{_f(gap['gap_low'])} ; {_f(gap['gap_high'])}]{fragile}."
        )
    return "\n".join(lines)


def _paragraphs(lines: list[str]) -> str:
    """Lines of a report section: paragraphs and bullet lists, separated by blank lines."""
    out, previous_bullet = [], None
    for line in lines:
        bullet = line.startswith("-")
        if previous_bullet is not None and bullet != previous_bullet:
            out.append("")
        out.append(line)
        previous_bullet = bullet
    return "\n".join(out)


def check_block(src: dict) -> str:
    """Machine-readable block repeated at the end of the card (no run id, no date)."""
    payload = {
        "status": "passed", "model_type": src["model_type"],
        "test_set_sha256": src["test_set_sha256"], "test_metrics": src["test_metrics"],
    }  # fmt: skip
    return f"{CHECK_PREFIX}{json.dumps(payload, sort_keys=True)} -->"


def render_card(src: dict) -> str:
    """The model card in French (about two pages). Raises ModelCardError on a hole."""
    if src.get("status") != "passed":
        return NOT_PRODUCED_CARD
    train, gate = src["train_metrics"], src["test_metrics"]
    retrain_text = ("\n" + retrain_section(src["retrain"])) if src.get("retrain") else ""
    split, thresholds, costs = src["split"], src["thresholds"], src["costs"]
    table = src["fairness"]
    overall = table[table["variable"] == audit.OVERALL].iloc[0]
    n_test = int(overall["n"])
    accept_below, reject_from = float(thresholds["accept_below"]), float(thresholds["reject_from"])
    hyper = ", ".join(f"`{k}` = {v}" for k, v in sorted(src["hyperparams"].items()))
    cv_lines = "\n".join(f"- `{name}` : {_f(value)}" for name, value in train.items())
    sigma = src["pr_auc_sigma"]
    sigma_text = (
        f"Incertitude : écart-type de la PR-AUC sur 1000 tirages bootstrap du train = {_f(sigma)} "
        "(`reports/model_comparison.md`)."
        if sigma is not None
        else "Incertitude : non disponible pour ces hyperparamètres (`reports/model_comparison.md`)."
    )
    lots = "\n".join(
        f"| `{name}` | {lines} | {share} | {defaults} | {rate} |"
        for name, lines, share, defaults, rate in split["lots"]
    )
    duplicates = _paragraphs(split["duplicates"])
    calibration = src["calibration"]
    gap = float(_need(calibration.get("max_gap_in_zone"), "max_gap_in_zone"))
    limit = _calibration_limit(calibration)
    near = gap >= NEAR_LIMIT_RATIO * limit
    if gap > limit:
        calibration_limit_text = "Calibration **au-dessus** de la limite de la règle (recalibrée)"
    elif near:
        calibration_limit_text = "**Calibration proche de la limite de la règle**"
    else:
        calibration_limit_text = "Calibration sous la limite de la règle"
    margins = _gate_margins(src["conditions"])
    weakest = min(margins, key=lambda item: item[1])
    margins_text = " ; ".join(f"`{name}` {value:+.6f}" for name, value in margins)
    versions = ", ".join(f"{name} {version}" for name, version in src["versions"].items())
    sim_rows = "\n".join(src["simulated"])
    review = src["oof_review_share"]
    review_text = (
        f"Part d'examen hors-échantillon (train, validation croisée) : {_f(review)}. "
        if review is not None
        else ""
    )
    limits = "\n".join(f"{i}. {text.format(n_rows=n_test)}"
                       for i, text in enumerate(audit.LIMITS, start=1))  # fmt: skip
    education = ", ".join(str(v) for v in UNDOCUMENTED_EDUCATION_VALUES)

    card = f"""# Model card : {src['model_type']} (modèle final)

> Générée automatiquement par `pipelines/model_card.py` à partir des fichiers du dépôt : aucun
> chiffre n'est saisi à la main. Projet pédagogique (cycle de vie MLOps), pas un produit bancaire.

## 1. Usage prévu et hors usage

- **Usage prévu** : aide à la décision (accepter / examiner / refuser) pour des demandes de crédit
  à la consommation du type de celles du jeu UCI. Le modèle estime une probabilité de défaut ;
  l'issue « examen manuel » laisse la décision à un analyste.
- **Hors usage** : pas d'usage automatique sans supervision humaine ; pas de réutilisation sur un
  autre contexte (autre pays, autre période, autre produit) sans nouvelle validation ; pas de
  décision réelle sur des personnes (coûts hypothétiques, données de 2005).

## 2. Données

- UCI « Default of Credit Card Clients » (Yeh & Lien, 2009), licence CC BY 4.0, téléchargé le
  {src['download_date']}. Citation : {CITATION}
- Fichier brut `{src['raw_name']}` (non modifié), SHA256 : `{src['raw_sha256']}`.
- {split['n_rows']} lignes, taux de défaut {split['default_rate']}. **Pas de date par ligne** : pas
  de découpage temporel possible. Découpage stratifié, graine {src['seed']} :

| Lot | Lignes | Part du total | Défauts | Proportion de défauts |
|---|---|---|---|---|
{lots}

Doublons de contenu (gardés, décision #44) :

{duplicates}

## 3. Variables

- {len(FEATURE_COLUMNS)} variables d'entrée : {", ".join(f"`{c}`" for c in FEATURE_COLUMNS)}.
- **Exclues du modèle** : `SEX` et `MARRIAGE` (variables protégées, réservées à l'audit d'équité)
  et `ID`. `AGE` et `EDUCATION` sont conservées comme facteurs de risque (décision #7).
- `EDUCATION` : les valeurs {education} deviennent {EDUCATION_OTHER} (« autre »), dans le Pipeline
  (fonction `clean_education`), jamais en dehors.

## 4. Modèle

- Type : `{src['model_type']}`, un seul `Pipeline` scikit-learn (nettoyage d'`EDUCATION`,
  sélection des colonnes par nom, modèle). Hyperparamètres : {hyper}. Graine : {src['seed']}.
  Pas de `class_weight` (décision #14).
- Calibration : {_calibration_text(src['calibration'])}
- Environnement : {versions}.

## 5. Métriques

**Bloc A : out-of-fold sur le train** (validation croisée, le jeu de test n'est pas lu).

{cv_lines}

{sigma_text}

**Bloc B : mesures uniques sur le jeu de test fixe** ({n_test} lignes), faites par la gate qualité,
une seule fois pour ce candidat (positif : score ≥ `accept_below`). Empreinte SHA256 du jeu de
test : `{src['test_set_sha256']}`.

- `pr_auc` : {_f(gate['pr_auc'])} ; `brier` : {_f(gate['brier'])}
- `recall_at_threshold` : {_f(gate['recall_at_threshold'])} ;
  `precision_at_threshold` : {_f(gate['precision_at_threshold'])} ;
  `f1_at_threshold` : {_f(gate['f1_at_threshold'])}

## 6. Seuils et coûts

- `accept_below` = {accept_below:.6f}, `reject_from` = {reject_from:.6f}
  (`configs/thresholds.yaml`, dérivés des coûts). Règle de l'API : score < `accept_below` →
  accepté ; `accept_below` ≤ score < `reject_from` → examen manuel ; score ≥ `reject_from` →
  refusé.
- **Les coûts sont des hypothèses** (`configs/costs.yaml`), pas des mesures d'une banque réelle :
  accepter un défaut = {costs['ca']}, refuser un bon client = {costs['cr']}, un examen manuel =
  {costs['cm']} (seuls les rapports comptent).
- Répartition attendue accepté / examiné / refusé : sur le jeu de test (audit, ensemble des
  clients) {_f(overall['accept_rate'])} / {_f(overall['review_rate'])} /
  {_f(overall['refuse_rate'])}. {review_text}

## 7. Résumé de l'audit d'équité

Audit léger sur le jeu de test fixe, par groupes `SEX` et tranches d'`AGE`
(rapport complet : `reports/fairness_report.md`, tableau : `reports/fairness_table.csv`). Écarts
maximaux observés entre groupes, **descriptifs** :

{_fairness_lines(table)}

Ces écarts sont des faits observés : ils ne prouvent ni l'absence ni la présence de
discrimination, et l'audit ne conclut ni à l'équité ni à son contraire. Limites de l'audit :

{limits}

## 8. Limites connues

- {calibration_limit_text} : écart maximal {_f(gap)} pour une limite de {_f(limit)}, dans la zone
  des seuils (voir section 4).
- **Marges de la gate** (mesure moins seuil) : {margins_text}. La plus faible :
  `{weakest[0]}` ({weakest[1]:+.6f}) ; c'est la condition qui s'écarterait le plus vite de son
  seuil avec un autre échantillon de test.
- **Test à usage unique** : le même jeu de test fixe sert à tous les candidats (une évaluation par
  candidat, plus la lecture descriptive de l'audit) ; il ne sert pas à choisir le modèle.
- **Doublons à cheval sur plusieurs lots** : voir la section 2 (gardés, non corrigés).
- **Données de 2005 à Taïwan** (30 000 clients) : pas de garantie ailleurs ni aujourd'hui.
- **Monitoring et feedback simulés** : voir la section 9.

## 9. Fonctionnalités simulées ou limitées

{sim_rows}
{retrain_text}
{check_block(src)}
"""
    return validate_card(card)


def validate_card(card: str) -> str:
    """The card is complete: every section is there, no NaN / None / TODO / empty field."""
    missing = [title for title in SECTION_TITLES if title not in card]
    if missing:
        raise ModelCardError(f"sections missing from the card: {missing}")
    found = FORBIDDEN.search(card)
    if found:
        raise ModelCardError(f"the card contains {found.group(0)!r}: a source value is missing")
    return card


# --- 3. consistency between a card and a run (used by scripts/promote.py) ---------------------------


def check_card_matches_run(card_text: str, report: dict) -> list[str]:
    """Problems found between a card and the gate report of the run (empty list = consistent).

    report: the gate_report.json of the run (status, model_type, test_set_sha256, test_metrics).
    """
    match = CHECK_PATTERN.search(card_text)
    if match is None:
        return ["the card has no machine-readable check block (not a card of a passed model)"]
    try:
        block = json.loads(match.group(1))
    except ValueError:
        return ["the check block of the card is not valid JSON"]
    problems = []
    if report.get("status") != "passed" or block.get("status") != "passed":
        problems.append("the gate verdict is not 'passed' for the run or for the card")
    if block.get("test_set_sha256") != report.get("test_set_sha256"):
        problems.append("test_set_sha256 of the card differs from the one of the run")
    if block.get("model_type") != report.get("model_type"):
        problems.append(f"model type of the card ({block.get('model_type')!r}) differs from the "
                        f"run ({report.get('model_type')!r})")  # fmt: skip
    for name in TEST_METRICS:
        card_value, run_value = block.get("test_metrics", {}).get(name), report["test_metrics"].get(name)
        if card_value is None or run_value is None or not math.isclose(
            float(card_value), float(run_value), rel_tol=0, abs_tol=1e-12
        ):
            problems.append(f"test metric {name} of the card ({card_value}) differs from the "
                            f"run ({run_value})")  # fmt: skip
    return problems


# --- 4. command line ----------------------------------------------------------------------------------


def write_card(text: str, path: Path = CARD_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the model card from the repository files.")
    parser.add_argument("--gate-metrics", type=Path, default=None)
    parser.add_argument("--gate-report", type=Path, default=None)
    parser.add_argument("--train-metrics", type=Path, default=None)
    parser.add_argument("--calibration-report", type=Path, default=None)
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=CARD_PATH)
    parser.add_argument("--retrain-manifest", type=Path, default=None,
                        help="step 9: manifest of the retraining set (adds section 10)")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        sources = load_sources(
            gate_metrics=args.gate_metrics, gate_report=args.gate_report,
            train_metrics=args.train_metrics, table=args.table,
            calibration_report=args.calibration_report, retrain_manifest=args.retrain_manifest,
        )  # fmt: skip
        text = render_card(sources)
    except ModelCardError as exc:
        print(f"MODEL CARD ERROR: {exc}", file=sys.stderr)
        return 2
    write_card(text, args.output)
    if sources["status"] != "passed":
        print(f"Candidate REJECTED by the gate: card not produced, explicit file {args.output}.")
    else:
        print(f"Model card written: {args.output} ({len(text.splitlines())} lines, "
              f"model {sources['model_type']}, test_set_sha256 {sources['test_set_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
