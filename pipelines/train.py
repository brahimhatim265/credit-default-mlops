"""Reference model: logistic regression, evaluated by cross-validation on the TRAIN set only.

Usage (from the repository root, MLflow server running: `make mlflow-up`):
    MLFLOW_TRACKING_URI=http://localhost:5000 python -m pipelines.train
    (or simply: make train)

What it does:
    1. reads data/processed/train.csv ONLY (test.csv and the feedback lots are never read; only
       the SHA256 of the test.csv BYTES is computed, for the `test_set_sha256` tag);
    2. 5-fold stratified cross-validation (seed 42) -> out-of-fold probabilities: every row of
       the train set is predicted by a model that never saw it. The whole Pipeline (including
       the scaler) is cloned and re-fitted in each fold;
    3. metrics on those out-of-fold predictions, prefixed `cv_`;
    4. calibration check (curve, Brier, written decision rule, see below);
    5. fits the Pipeline on the whole train set and logs it in MLflow as a RUN ARTIFACT.
       It is NOT registered and no alias is touched: registration is done by promote.py after
       the quality gate (step 5).

WHY THE `cv_` PREFIX: the metric names of docs/contract_model.md section 5 (`pr_auc`,
`recall_at_threshold`, `precision_at_threshold`, `f1_at_threshold`, `brier`) are measured on
the FIXED TEST SET, once per candidate, by the gate (step 5). The values computed here are
cross-validation estimates on the train set, so they carry another name on purpose.
Do not produce the contract names in this module.

CALIBRATION RULE (written BEFORE looking at any result; decision #14). A recalibration is
applied only if BOTH conditions hold:
    A. in the zone where the thresholds will sit (mean predicted probability in
       [0.2, 0.7]), at least one calibration-curve bin with >= 100 rows has an absolute gap
       |observed default rate - mean predicted probability| > 0.05;
    B. a recalibrated Pipeline (sigmoid or isotonic, nested cross-validation) lowers the
       out-of-fold Brier score by at least 1 % (relative).
If A is false, B is not even computed (no calibration "by reflex").
"""

import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from pipelines.features import (
    CALIBRATION_METHODS,
    MODEL_TYPES,
    build_pipeline,
    model_hyperparams,
    typed_features,
)
from pipelines.prepare import PrepareError, find_raw_file, parse_sums
from pipelines.reference import ReferenceDistributionError, check_reference
from pipelines.schemas import FEATURE_COLUMNS, FLOAT_COLUMNS, TARGET_COLUMN

matplotlib.use("Agg")  # no display needed (CI, WSL without GUI)
import matplotlib.pyplot as plt

SEED = 42
CV_FOLDS = 5
SPLIT_LABEL = "70/15/15"
CONTRACT_VERSION = "1.2"
EXPERIMENT = "credit-default"
DEFAULT_TRACKING_URI = "http://localhost:5000"
DATA_DIR = Path("data/processed")
THRESHOLDS_PATH = Path("configs/thresholds.yaml")
PARAMS_PATH = Path("params.yaml")  # DVC parameter of the stage `train`: train.model_type
DEFAULT_MODEL_TYPE = "logistic_regression"
REPORT_DIR = Path("reports")
LAST_RUN_PATH = REPORT_DIR / "last_train_run.json"  # not versioned (.gitignore), read by scripts
DEGRADED_KIND = "degraded_shuffled_labels"
DVC_LOCK_PATH = Path("dvc.lock")
SUMS_PATH = Path("data/raw/SHA256SUMS")

# Written before looking at the results (see module docstring).
CALIBRATION_BINS = 10
# Equal-width bins [0, 0.1), [0.1, 0.2) ...: the thresholds 0.30 and 0.60 sit on bin edges.
CALIBRATION_STRATEGY = "uniform"
ZONE = (0.2, 0.7)
MIN_BIN_SIZE = 100
MAX_GAP = 0.05
MIN_BRIER_GAIN = 0.01  # relative

PLAUSIBLE_ROC_AUC = (0.75, 0.78)  # indicative only, never a target
LEAK_ROC_AUC = 0.85  # above this: stop and look for a leak


# --- inputs ----------------------------------------------------------------------------------


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {key: float(values[key]) for key in ("accept_below", "reject_from")}


def load_model_type(path: Path = PARAMS_PATH) -> str:
    """The final model type, set ONCE in params.yaml (`train.model_type`, a DVC parameter)."""
    path = Path(path)
    if not path.is_file():
        return DEFAULT_MODEL_TYPE
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model_type = (values.get("train") or {}).get("model_type", DEFAULT_MODEL_TYPE)
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"{path}: train.model_type must be one of {MODEL_TYPES}, got {model_type!r}"
        )
    return model_type


def load_train(
    data_dir: Path = DATA_DIR, train_file: Path | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Read train.csv ONLY. X = the 21 columns (no ID), explicit dtypes; y = default.

    train_file (step 9): another training set with the same columns (train + simulated
    feedback of a scenario, built by pipelines/build_retrain_set.py). Default: <data_dir>/train.csv.
    """
    df = pd.read_csv(Path(train_file) if train_file else Path(data_dir) / "train.csv")
    return typed_features(df), df[TARGET_COLUMN].astype("int64")


# --- cross-validation and metrics -------------------------------------------------------------


def out_of_fold_probabilities(pipeline, X, y, seed: int = SEED, folds: int = CV_FOLDS):
    """Probability of default (column 1) for every train row, from a model that did not see it."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    # cross_val_predict clones the Pipeline and re-fits it (scaler included) in each fold.
    proba = cross_val_predict(clone(pipeline), X, y, cv=cv, method="predict_proba")
    return proba[:, 1]  # column 1 = class 1 = default (column 0 would be the opposite)


def cv_metrics(y, oof, accept_below: float) -> dict:
    """Metrics on the out-of-fold predictions. Positive = score >= accept_below (decision #16)."""
    predicted = (np.asarray(oof) >= accept_below).astype(int)
    return {
        "cv_pr_auc": float(average_precision_score(y, oof)),
        "cv_roc_auc": float(roc_auc_score(y, oof)),
        "cv_brier": float(brier_score_loss(y, oof)),
        "cv_recall_at_threshold": float(recall_score(y, predicted, zero_division=0)),
        "cv_precision_at_threshold": float(precision_score(y, predicted, zero_division=0)),
        "cv_f1_at_threshold": float(f1_score(y, predicted, zero_division=0)),
    }


# --- calibration ----------------------------------------------------------------------------


def calibration_bins(y, oof) -> pd.DataFrame:
    """Calibration curve with the size of each bin (empty bins are dropped, like scikit-learn)."""
    y, oof = np.asarray(y), np.asarray(oof)
    observed, predicted = calibration_curve(
        y, oof, n_bins=CALIBRATION_BINS, strategy=CALIBRATION_STRATEGY
    )
    edges = np.linspace(0.0, 1.0, CALIBRATION_BINS + 1)
    bin_ids = np.searchsorted(edges[1:-1], oof)  # same binning as scikit-learn ("uniform")
    sizes = np.bincount(bin_ids, minlength=CALIBRATION_BINS)
    sizes = sizes[sizes > 0]
    table = pd.DataFrame({"mean_predicted": predicted, "observed_rate": observed, "n": sizes})
    table["gap"] = table["observed_rate"] - table["mean_predicted"]
    return table


def baseline_brier(y) -> float:
    """Brier score of a model that always predicts the prevalence p: p * (1 - p)."""
    prevalence = float(np.mean(y))
    return prevalence * (1.0 - prevalence)


def gap_in_zone(table: pd.DataFrame) -> pd.DataFrame:
    low, high = ZONE
    zone = table[(table["mean_predicted"] >= low) & (table["mean_predicted"] <= high)]
    return zone[zone["n"] >= MIN_BIN_SIZE]


def nested_recalibrated_oof(X, y, model_type, seed, hyperparams) -> dict:
    """Out-of-fold probabilities of the Pipeline with a calibration step as its last step.

    Nested cross-validation: the OUTER 5 folds give honest predictions (same folds as the
    uncalibrated run, so the comparison is fair); inside each outer-training part, the
    calibration step runs its OWN 5-fold cross-validation to learn the correction on
    predictions the model did not see. The outer held-out rows are never used to fit
    anything. (The scaler is fitted on the whole outer-training part before the inner folds:
    it only uses means and variances of inputs, never the target.)
    """
    return {
        method: out_of_fold_probabilities(
            build_pipeline(model_type, seed, calibration=method, **hyperparams), X, y, seed
        )
        for method in CALIBRATION_METHODS
    }


def calibration_analysis(y, oof, nested_oof: dict | None = None) -> dict:
    """Apply the written rule (conditions A and B) and return everything the report needs."""
    nested_brier = (
        {m: float(brier_score_loss(y, p)) for m, p in nested_oof.items()} if nested_oof else None
    )
    table = calibration_bins(y, oof)
    zone = gap_in_zone(table)
    max_gap = float(zone["gap"].abs().max()) if len(zone) else 0.0
    brier = float(brier_score_loss(y, oof))
    condition_a = bool(len(zone) and max_gap > MAX_GAP)

    best_method, best_brier, relative_gain, condition_b = None, None, None, None
    if condition_a and nested_brier:
        best_method = min(nested_brier, key=nested_brier.get)
        best_brier = nested_brier[best_method]
        relative_gain = (brier - best_brier) / brier
        condition_b = bool(relative_gain >= MIN_BRIER_GAIN)

    needed = bool(condition_a and condition_b)
    return {
        "rule": {
            "A": f"a bin with >= {MIN_BIN_SIZE} rows and mean predicted probability in "
            f"{list(ZONE)} has |observed - predicted| > {MAX_GAP}",
            "B": f"recalibrated out-of-fold Brier lower by >= {MIN_BRIER_GAIN:.0%} (relative)",
            "B_computed_only_if_A": True,
        },
        "strategy": CALIBRATION_STRATEGY,
        "n_bins": CALIBRATION_BINS,
        "bins": table.round(6).to_dict(orient="records"),
        "bins_in_zone": zone.round(6).to_dict(orient="records"),
        "max_gap_in_zone": max_gap,
        "condition_A": condition_a,
        "cv_brier": brier,
        "prevalence": float(np.mean(y)),
        "baseline_brier_prevalence": baseline_brier(y),
        "recalibration_candidates_brier": nested_brier,
        "best_method": best_method,
        "relative_brier_gain": relative_gain,
        "condition_B": condition_b,
        "recalibration_needed": needed,
    }


def plot_calibration_curve(analysis: dict, path: Path, after: dict | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Calibration parfaite")
    table = pd.DataFrame(analysis["bins"])
    label = "Sans recalibration (out-of-fold)" if after else "Modèle (out-of-fold)"
    ax.plot(table["mean_predicted"], table["observed_rate"], marker="o", label=label)
    for _, row in table.iterrows():
        ax.annotate(
            f"n={int(row['n'])}", (row["mean_predicted"], row["observed_rate"]),
            textcoords="offset points", xytext=(4, -12), fontsize=7,
        )  # fmt: skip
    if after:
        table_after = pd.DataFrame(after["bins"])
        ax.plot(
            table_after["mean_predicted"], table_after["observed_rate"], marker="s",
            color="green", label="Après recalibration (out-of-fold imbriqué)",
        )  # fmt: skip
    ax.axvspan(*ZONE, color="orange", alpha=0.12, label="Zone des seuils (0,2 à 0,7)")
    ax.set_xlabel("Probabilité de défaut prédite (moyenne par intervalle)")
    ax.set_ylabel("Fréquence observée de défaut")
    ax.set_title(f"Courbe de calibration ({analysis['n_bins']} intervalles de même largeur)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gap_rows(analysis: dict) -> str:
    rows = analysis["bins_in_zone"]
    if not rows:
        return "  - aucun intervalle de la zone n'a au moins 100 lignes"
    return "\n".join(
        f"  - probabilité prédite ≈ {r['mean_predicted']:.3f} : fréquence observée "
        f"{r['observed_rate']:.3f} (écart {r['gap']:+.3f}, {int(r['n'])} lignes)"
        for r in rows
    )


def calibration_markdown(
    analysis: dict, metrics: dict, n_rows: int, after: dict | None = None
) -> str:
    brier, base = analysis["cv_brier"], analysis["baseline_brier_prevalence"]
    zone_text = gap_rows(analysis)
    if analysis["recalibration_needed"]:
        decision = (
            f"**Recalibration nécessaire** (méthode `{analysis['best_method']}`) : les deux "
            f"conditions sont vraies (gain relatif du Brier {analysis['relative_brier_gain']:.1%})."
        )
    elif analysis["condition_A"] and analysis["relative_brier_gain"] is None:
        decision = (
            "**Pas de recalibration** : la condition A est vraie, mais la condition B n'a pas "
            "été évaluée (la calibration a été forcée à « aucune », par exemple pour le candidat "
            "dégradé de la démo de la gate)."
        )
    elif analysis["condition_A"]:
        cands = analysis["recalibration_candidates_brier"]
        decision = (
            "**Pas de recalibration** : la condition A est vraie mais le gain de Brier est "
            f"insuffisant ({analysis['relative_brier_gain']:.2%} < 1 %, candidats : {cands})."
        )
    else:
        decision = (
            "**Pas de recalibration** : la condition A est fausse (écart maximal dans la zone "
            f"des seuils : {analysis['max_gap_in_zone']:.3f} ≤ {MAX_GAP}). La condition B "
            "n'a donc pas été évaluée."
        )
    after_text = ""
    if after:
        after_rows = gap_rows(after)
        after_text = (
            "\n## Après recalibration\n\n"
            f"- Brier out-of-fold : **{after['cv_brier']:.4f}** (avant : {brier:.4f}).\n"
            f"- Écart maximal dans la zone des seuils : **{after['max_gap_in_zone']:.3f}** "
            f"(avant : {analysis['max_gap_in_zone']:.3f}).\n"
            f"- Intervalles de la zone (≥ {MIN_BIN_SIZE} lignes) :\n{after_rows}\n"
            "- Les métriques `cv_*` de ce rapport et du run MLflow décrivent le modèle "
            "recalibré (celui qui est journalisé).\n"
        )
    return f"""# Rapport de calibration (modèle de référence)

Probabilités **out-of-fold** sur le train ({n_rows} lignes), validation croisée stratifiée à
{CV_FOLDS} plis, seed {SEED}. Courbe : `reports/calibration_curve.png`
(`calibration_curve` de scikit-learn, {analysis['n_bins']} intervalles de **même largeur**).

Une probabilité est calibrée quand, parmi les clients à qui on prédit 30 %, environ 30 %
font défaut. La courbe de fiabilité compare, par intervalle de probabilité prédite, la
probabilité moyenne prédite (axe x) à la fréquence réellement observée (axe y) : sur la
diagonale, c'est calibré.

## Règle de décision (écrite avant de regarder le résultat)

- Condition A : dans la zone des seuils (probabilité prédite entre 0,2 et 0,7), un intervalle
  d'au moins {MIN_BIN_SIZE} lignes a un écart absolu supérieur à {MAX_GAP} avec la diagonale.
- Condition B : le Brier out-of-fold recalibré (validation croisée imbriquée) baisse d'au
  moins 1 % en relatif.
- On recalibre seulement si A **et** B. Si A est fausse, B n'est pas calculée.

## Ce qu'on observe

- Brier out-of-fold : **{brier:.4f}** ; Brier d'un modèle qui prédit toujours la prévalence
  (prévalence {analysis['prevalence']:.2%}, p(1-p) = {base:.4f}) : {base:.4f}. Un Brier plus
  bas que cette référence montre que le modèle apporte de l'information.
- PR-AUC {metrics['cv_pr_auc']:.3f}, ROC-AUC {metrics['cv_roc_auc']:.3f} (out-of-fold).
- Intervalles de la zone des seuils (≥ {MIN_BIN_SIZE} lignes) :
{zone_text}
- Écart maximal dans la zone : **{analysis['max_gap_in_zone']:.3f}** (règle : {MAX_GAP}).

## Conclusion

{decision}
{after_text}"""


# --- traceability tags -----------------------------------------------------------------------


def sha256_bytes_of(path: Path) -> str | None:
    """SHA256 of the BYTES of a file (never parsed as data). None if the file is absent."""
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def raw_data_sha256(sums_path: Path = SUMS_PATH) -> str:
    """SHA256 of the raw file, as recorded (and verified by `prepare`) in data/raw/SHA256SUMS."""
    try:
        raw_name = find_raw_file(sums_path.parent).name
        return parse_sums(sums_path).get(raw_name, "unknown")
    except (OSError, PrepareError):  # a tag must never stop the training
        return "unknown"


def collect_tags(
    data_dir: Path = DATA_DIR, dvc_lock: Path = DVC_LOCK_PATH, sums_path: Path = SUMS_PATH,
    test_file: Path | None = None,
) -> dict:
    # test_file (step 9): the SAME fixed test.csv, only hashed here (never read as data).
    test_hash = sha256_bytes_of(Path(test_file) if test_file else Path(data_dir) / "test.csv")
    if test_hash is None:
        print("WARNING: test.csv not found: tag test_set_sha256 = 'unavailable'", file=sys.stderr)
    return {
        "git_commit": git_commit(),
        "data_sha256": raw_data_sha256(sums_path),
        "dvc_lock_hash": sha256_bytes_of(dvc_lock) or "unavailable",
        "test_set_sha256": test_hash or "unavailable",
        "contract_version": CONTRACT_VERSION,
    }


# --- the training itself (no MLflow, no server) ---------------------------------------------------


@dataclass
class ReferenceResult:
    model_type: str
    hyperparams: dict
    calibration: str | None  # method actually used in the logged Pipeline (None = no calibration)
    thresholds: dict
    metrics: dict  # cv_* metrics of the LOGGED Pipeline (calibrated or not)
    analysis: dict  # calibration analysis of the uncalibrated Pipeline + decision
    analysis_after: dict | None  # calibration analysis after recalibration (if applied)
    pipeline: object
    X: pd.DataFrame
    y: pd.Series
    oof: np.ndarray
    params: dict = field(default_factory=dict)


def train_reference(
    data_dir: Path = DATA_DIR,
    seed: int = SEED,
    thresholds_path: Path = THRESHOLDS_PATH,
    model_type: str = "logistic_regression",
    calibration: str | None = "auto",
    shuffle_labels: bool = False,
    train_file: Path | None = None,
    **hyperparams,
) -> ReferenceResult:
    """Cross-validate, apply the calibration rule, then fit on the whole train set. No MLflow.

    calibration: "auto" (default) follows the written rule of the module docstring;
    None forces no calibration; "sigmoid" / "isotonic" force that method (experiments).
    shuffle_labels: DEMO ONLY (make demo-fail-gate). The train labels are randomly permuted
    (seed fixed), so the model learns nothing: a deliberately bad candidate that goes through
    the SAME path as any other (train -> gate -> promote.py). It is no way around the gate.
    """
    thresholds = load_thresholds(thresholds_path)
    X, y = load_train(data_dir, train_file)
    if shuffle_labels:
        shuffled = np.random.RandomState(seed).permutation(y.to_numpy())
        y = pd.Series(shuffled, index=y.index, name=y.name)
    base = build_pipeline(model_type, seed, **hyperparams)
    oof = out_of_fold_probabilities(base, X, y, seed)

    analysis = calibration_analysis(y, oof)
    chosen, pipeline = None, base
    if calibration == "auto":
        if analysis["condition_A"]:  # only now is a recalibrated Pipeline worth comparing
            nested = nested_recalibrated_oof(X, y, model_type, seed, hyperparams)
            analysis = calibration_analysis(y, oof, nested)
            if analysis["recalibration_needed"]:
                chosen = analysis["best_method"]
                oof = nested[chosen]
    elif calibration is not None:
        chosen = calibration
        oof = out_of_fold_probabilities(
            build_pipeline(model_type, seed, calibration=chosen, **hyperparams), X, y, seed
        )
    analysis_after = None
    if chosen is not None:
        pipeline = build_pipeline(model_type, seed, calibration=chosen, **hyperparams)
        analysis_after = calibration_analysis(y, oof)

    metrics = cv_metrics(y, oof, thresholds["accept_below"])
    final = clone(pipeline).fit(X, y)  # reference model: fitted on the whole train set
    used = model_hyperparams(model_type, **hyperparams)
    params = {
        "model_type": model_type,
        **used,
        "seed": seed,
        "split": SPLIT_LABEL,
        "cv_folds": CV_FOLDS,
        "calibration": chosen or "none",
        **thresholds,
    }
    if shuffle_labels:
        params.update({"candidate_kind": DEGRADED_KIND, "shuffle_labels": "true"})
    return ReferenceResult(
        model_type, used, chosen, thresholds, metrics, analysis, analysis_after, final, X, y, oof,
        params,
    )  # fmt: skip


REFERENCE_FILE_NAME = "reference_distribution.json"  # name inside the model folder (contract 3)


def load_reference_for(result: ReferenceResult, path: Path) -> Path:
    """Check that the reference distribution is valid AND describes THIS training set.

    Returns the path. Raises ValueError otherwise (a stale file of another train set would give
    person B a wrong PSI without any error).
    """
    path = Path(path)
    if path.name != REFERENCE_FILE_NAME:
        raise ValueError(f"the reference file must be named {REFERENCE_FILE_NAME}, got {path.name}")
    try:
        reference = json.loads(path.read_text(encoding="utf-8"))
        check_reference(reference)
    except (OSError, ValueError, KeyError, ReferenceDistributionError) as exc:
        raise ValueError(f"{path} is not a valid reference distribution: {exc}") from exc
    if reference["n_rows"] != len(result.X):
        raise ValueError(
            f"{path} describes {reference['n_rows']} rows but the training set has "
            f"{len(result.X)}: re-run the stage `reference`"
        )
    return path


def metrics_file_content(result: ReferenceResult) -> dict:
    """Deterministic content of reports/train_metrics.json (tracked by DVC): the cv_* only."""
    return {name: float(value) for name, value in result.metrics.items()}


def write_metrics_file(result: ReferenceResult, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(metrics_file_content(result), indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def plausibility_message(metrics: dict) -> str | None:
    """Sanity check on the out-of-fold ROC-AUC (indicative range, never a target)."""
    auc = metrics["cv_roc_auc"]
    if auc > LEAK_ROC_AUC:
        return (
            f"STOP: cv_roc_auc = {auc:.3f} > {LEAK_ROC_AUC}: suspicious, look for a leak "
            "(target column, ID, preprocessing outside the Pipeline...) before going on."
        )
    low, high = PLAUSIBLE_ROC_AUC
    if not low <= auc <= high:
        return (
            f"NOTE: cv_roc_auc = {auc:.3f} is outside the indicative range ({low}-{high}); "
            "not a leak (< 0.85), but to be reported as is."
        )
    return None


def write_reports(result: ReferenceResult, report_dir: Path = REPORT_DIR) -> dict[str, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "png": report_dir / "calibration_curve.png",
        "json": report_dir / "calibration_report.json",
        "md": report_dir / "calibration_report.md",
    }
    plot_calibration_curve(result.analysis, paths["png"], result.analysis_after)
    paths["json"].write_text(
        json.dumps(
            {**result.analysis, "after_recalibration": result.analysis_after,
             "metrics": result.metrics},
            indent=2, ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    paths["md"].write_text(
        calibration_markdown(result.analysis, result.metrics, len(result.y), result.analysis_after),
        encoding="utf-8",
    )
    return paths


# --- MLflow ---------------------------------------------------------------------------------


def server_is_up(uri: str) -> bool:
    import requests

    try:
        return requests.get(f"{uri.rstrip('/')}/health", timeout=3).ok
    except requests.RequestException:
        return False


def check_signature(signature) -> None:
    """Fail loudly if pandas produced string/object columns instead of double/long."""
    inputs = signature.inputs.to_dict()
    names = [c["name"] for c in inputs]
    assert names == FEATURE_COLUMNS, f"signature columns differ from contract: {names}"
    for column in inputs:
        expected = "double" if column["name"] in FLOAT_COLUMNS else "long"
        assert column["type"] == expected, f"{column['name']}: {column['type']} != {expected}"
    output = signature.outputs.to_dict()[0]["tensor-spec"]
    assert output["dtype"] == "float64" and list(output["shape"]) == [-1, 2], output


def skops_trusted_types(pipeline) -> list[str]:
    """Types MLflow must trust to load the skops file: our named function (+ sklearn internals).

    For the plain logistic regression this is exactly ["common.preprocessing.clean_education"]
    (as in step 2). With a calibration step, scikit-learn private classes may be listed too.
    Anything outside `common.` and `sklearn.` is refused: we never trust unknown code.
    """
    fallback = ["common.preprocessing.clean_education"]
    try:
        from skops.io import dumps, get_untrusted_types
    except ImportError:
        return fallback
    types = sorted(get_untrusted_types(data=dumps(pipeline)))
    unexpected = [t for t in types if not t.startswith(("common.", "sklearn."))]
    if unexpected:
        raise ValueError(f"refusing to trust unexpected types in the model: {unexpected}")
    return types


def log_to_mlflow(
    result: ReferenceResult,
    tags: dict,
    report_paths: dict,
    tracking_uri: str,
    experiment: str = EXPERIMENT,
    run_name: str | None = None,
    reference_path: Path | None = None,
) -> dict:
    """Log params, metrics, tags, artifacts and the Pipeline as a run artifact.

    reference_path: reference_distribution.json, added INSIDE the folder of the logged model, next
    to MLmodel (MlflowClient.log_model_artifact). Registering the model copies it, so that
    models:/credit_default_model@<alias>/reference_distribution.json works (tested, step 6).

    The model is NOT registered (no registered_model_name) and no alias is touched.
    The URI of the logged model is also written in the run tag `model_uri`, which is how the
    gate and promote.py find the model of a candidate (an `m-...` id in MLflow 3).
    """
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    signature = infer_signature(result.X, result.pipeline.predict_proba(result.X))
    check_signature(signature)
    log_model_params = inspect.signature(mlflow.sklearn.log_model).parameters
    name_argument = "name" if "name" in log_model_params else "artifact_path"  # MLflow 3 vs 2

    with mlflow.start_run(run_name=run_name or f"reference-{result.model_type}") as run:
        mlflow.log_params(result.params)
        mlflow.log_metrics(result.metrics)
        mlflow.set_tags(tags)
        mlflow.log_artifact(str(report_paths["png"]))
        mlflow.log_artifact(str(report_paths["json"]))
        info = mlflow.sklearn.log_model(
            result.pipeline,
            **{name_argument: "model"},
            signature=signature,
            code_paths=["common"],
            skops_trusted_types=skops_trusted_types(result.pipeline),
        )
        if getattr(info, "model_uri", None):
            mlflow.set_tag("model_uri", info.model_uri)
        if reference_path is not None:
            if Path(reference_path).name != REFERENCE_FILE_NAME:
                raise ValueError(f"the reference file must be named {REFERENCE_FILE_NAME}")
            MlflowClient(tracking_uri=tracking_uri).log_model_artifact(
                info.model_id, str(reference_path)
            )
    return {
        "run_id": run.info.run_id,
        "model_uri": getattr(info, "model_uri", None),
        "model_id": getattr(info, "model_id", None),
    }


def write_last_run(logged: dict, tracking_uri: str, path: Path = LAST_RUN_PATH) -> None:
    """Make the id of the run readable by a script (not versioned, see .gitignore)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": logged["run_id"],
        "model_uri": logged["model_uri"],
        "experiment": EXPERIMENT,
        "tracking_uri": tracking_uri,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# --- command line -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and log the reference model.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--model-type", choices=MODEL_TYPES, default=None,
        help="default: train.model_type of --params (params.yaml)",
    )  # fmt: skip
    parser.add_argument("--params", type=Path, default=PARAMS_PATH)
    parser.add_argument(
        "--reference", type=Path, default=None,
        help=f"{REFERENCE_FILE_NAME} to log with the model (default: <data-dir>/{REFERENCE_FILE_NAME})",
    )  # fmt: skip
    parser.add_argument(
        "--metrics-out", type=Path, default=None,
        help="deterministic cv_* metrics file (default: <report-dir>/train_metrics.json)",
    )  # fmt: skip
    parser.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    parser.add_argument(
        "--calibration", choices=["auto", "none", *CALIBRATION_METHODS], default="auto",
        help="auto (default) applies the written rule; none / sigmoid / isotonic force a choice",
    )  # fmt: skip
    parser.add_argument(
        "--no-mlflow", action="store_true", help="compute and print the metrics, log nothing"
    )
    parser.add_argument(
        "--degraded-shuffled-labels", action="store_true",
        help="DEMO ONLY: shuffle the train labels (seed fixed) to build a deliberately bad "
        "candidate for 'make demo-fail-gate'; the run is tagged candidate_kind",
    )  # fmt: skip
    parser.add_argument("--run-name", default=None, help="MLflow run name (default: automatic)")
    parser.add_argument(
        "--train-file", type=Path, default=None,
        help="step 9: train on this file (train + simulated feedback) instead of <data-dir>/train.csv",
    )  # fmt: skip
    parser.add_argument(
        "--test-file", type=Path, default=None,
        help="step 9: the fixed test.csv, only HASHED for the tag test_set_sha256 "
        "(default: <data-dir>/test.csv)",
    )  # fmt: skip
    parser.add_argument(
        "--extra-tag", action="append", default=[], metavar="KEY=VALUE",
        help="step 9: additional MLflow run tag (repeatable), e.g. scenario=promotion",
    )  # fmt: skip
    parser.add_argument(
        "--run-info", type=Path, default=LAST_RUN_PATH,
        help="JSON file where the id of the created run is written (default: %(default)s)",
    )  # fmt: skip
    args = parser.parse_args(argv)

    train_path = args.train_file or args.data_dir / "train.csv"
    if not train_path.exists():
        print(f"ERROR: {train_path} not found. Run 'make pipeline' first.", file=sys.stderr)
        return 1
    extra_tags = {}
    for item in args.extra_tag:
        key, separator, value = item.partition("=")
        if not separator or not key:
            print(f"ERROR: --extra-tag expects KEY=VALUE, got {item!r}", file=sys.stderr)
            return 1
        extra_tags[key] = value
    if not args.no_mlflow and not server_is_up(args.tracking_uri):
        print(f"ERROR: MLflow server not reachable at {args.tracking_uri}. "
              "Run 'make mlflow-up' first.", file=sys.stderr)
        return 1

    reference_path = args.reference or args.data_dir / REFERENCE_FILE_NAME
    if not args.no_mlflow and not reference_path.is_file():
        print(f"ERROR: {reference_path} not found (it is logged with the model). "
              "Run 'make pipeline' (stage `reference`) first.", file=sys.stderr)
        return 1

    calibration = None if args.calibration == "none" else args.calibration
    if args.degraded_shuffled_labels:
        calibration = None  # a deliberately bad candidate: no recalibration of a noise model
        print("DEMO: this candidate is DELIBERATELY DEGRADED (train labels shuffled). "
              "It must be rejected by the gate.")
    try:
        model_type = args.model_type or load_model_type(args.params)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    result = train_reference(
        args.data_dir, args.seed, args.thresholds, model_type=model_type,
        calibration=calibration, shuffle_labels=args.degraded_shuffled_labels,
        train_file=args.train_file,
    )  # fmt: skip
    print("Out-of-fold metrics (cross-validation on train.csv, NOT the test set):")
    for name, value in result.metrics.items():
        print(f"  {name} = {value:.6f}")
    message = plausibility_message(result.metrics)
    if message:
        print(message, file=sys.stderr)
        if message.startswith("STOP"):
            return 2

    report_paths = write_reports(result, args.report_dir)
    metrics_path = args.metrics_out or args.report_dir / "train_metrics.json"
    write_metrics_file(result, metrics_path)
    print(f"Metrics file (deterministic, tracked by DVC): {metrics_path}")
    analysis = result.analysis
    print(f"Calibration: max gap in the threshold zone = {analysis['max_gap_in_zone']:.4f}, "
          f"recalibration needed = {analysis['recalibration_needed']}, "
          f"applied = {result.calibration or 'none'}")

    if args.no_mlflow:
        return 0
    try:
        reference_path = load_reference_for(result, reference_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    tags = {**collect_tags(args.data_dir, test_file=args.test_file), **extra_tags}
    run_name = args.run_name
    if args.degraded_shuffled_labels:
        tags["candidate_kind"] = DEGRADED_KIND
        run_name = run_name or "demo-degraded-shuffled-labels"
    logged = log_to_mlflow(
        result, tags, report_paths, args.tracking_uri, run_name=run_name,
        reference_path=reference_path,
    )  # fmt: skip
    write_last_run(logged, args.tracking_uri, args.run_info)
    print(f"OK: run logged in experiment '{EXPERIMENT}' (not registered, no alias touched)")
    print(f"MLflow URL: {args.tracking_uri}   run id: {logged['run_id']}")
    print(f"Model URI: {logged['model_uri']}")
    print(f"Run id written in {args.run_info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
