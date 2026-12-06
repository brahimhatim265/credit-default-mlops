"""Choice of the final model: logistic regression vs HistGradientBoosting (step 6).

Usage (from the repository root, no MLflow, the test set is NEVER read):
    python -m pipelines.compare_models            # or: make compare-models

It writes reports/model_comparison.md and reports/model_comparison.json and prints the
recommendation. It does NOT edit params.yaml: the person changes `train.model_type` after reading
the report, and records the choice in decisions/decisions.md (#5).

DECISION RULE (written and validated BEFORE any result was seen):
    * Both models are compared ONLY on out-of-fold predictions of train.csv: same 5 folds, seed 42,
      same function as pipelines/train.py (`train_reference`, calibration rule of step 3 included).
    * HistGradientBoosting: 4 fixed combinations, learning_rate in {0.05, 0.1} x max_leaf_nodes in
      {15, 31}, max_iter = 200, no class_weight. The best one by cv_pr_auc is kept (taking the best
      of 4 favours it slightly: the noise rule below compensates).
    * HistGradientBoosting is retained ONLY if the three conditions hold:
        1. gain: delta = cv_pr_auc(HGB) - cv_pr_auc(LR) is > 0 and > 2 sigma, sigma being the
           standard deviation of delta over 1000 PAIRED bootstrap resamplings of the 21 000 train
           rows (same rows for both models, seed 42);
        2. calibration: after the rule of step 3 (recalibration only if conditions A and B), the
           largest |observed - predicted| in the zone 0.2-0.7 (bins of >= 100 rows) is <= 0.05;
        3. review share: with the thresholds of configs/thresholds.yaml, the share of requests
           in the manual-review zone is between 15 % and 25 % (25 % is the imposed capacity).
    * Otherwise, or if the gain is within the noise, the logistic regression is kept.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from pipelines.thresholds import zone_analysis
from pipelines.train import (
    DATA_DIR,
    MAX_GAP,
    REPORT_DIR,
    SEED,
    THRESHOLDS_PATH,
    load_thresholds,
    train_reference,
)

N_BOOTSTRAP = 1000
K_SIGMA = 2.0
REVIEW_RANGE = (0.15, 0.25)
LEARNING_RATES = (0.05, 0.1)
MAX_LEAF_NODES = (15, 31)
MAX_ITER = 200
GRID = [
    {"learning_rate": rate, "max_leaf_nodes": leaves, "max_iter": MAX_ITER}
    for rate in LEARNING_RATES
    for leaves in MAX_LEAF_NODES
]
LR = "logistic_regression"
HGB = "hist_gradient_boosting"
REPORT_MD = "model_comparison.md"
REPORT_JSON = "model_comparison.json"


def paired_bootstrap_delta(y, oof_a, oof_b, n_boot: int = N_BOOTSTRAP, seed: int = SEED):
    """(delta, sigma): PR-AUC of `a` minus PR-AUC of `b`, and its bootstrap standard deviation.

    The SAME resampled rows are used for both models (paired), so the noise of the rows that
    are easy or hard for both models cancels out.
    """
    y, a, b = np.asarray(y), np.asarray(oof_a), np.asarray(oof_b)
    delta = float(average_precision_score(y, a) - average_precision_score(y, b))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        draws[i] = average_precision_score(y[rows], a[rows]) - average_precision_score(
            y[rows], b[rows]
        )
    return delta, float(draws.std(ddof=1))


def bootstrap_sigma(y, oof, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> float:
    """Standard deviation of the PR-AUC of ONE model over bootstrap resamplings of the train rows."""
    y, oof = np.asarray(y), np.asarray(oof)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        draws[i] = average_precision_score(y[rows], oof[rows])
    return float(draws.std(ddof=1))


def describe(result, name: str, thresholds: dict, n_boot: int, seconds: float | None) -> dict:
    """What the report needs about one candidate (everything but the predictions)."""
    after = result.analysis_after or result.analysis  # the calibration of the LOGGED model
    zones = zone_analysis(
        result.y.to_numpy(), result.oof, thresholds["accept_below"], thresholds["reject_from"]
    )
    return {
        "name": name,
        "model_type": result.model_type,
        "hyperparams": result.hyperparams,
        "calibration_applied": result.calibration or "none",
        "calibration_condition_A": result.analysis["condition_A"],
        "max_gap_in_zone": after["max_gap_in_zone"],
        "review_share": zones["share_review"],
        "metrics": result.metrics,
        "pr_auc_sigma": bootstrap_sigma(result.y.to_numpy(), result.oof, n_boot),
        "fit_seconds": None if seconds is None else round(seconds),
    }


def decide(lr: dict, hgb: dict, delta: float, sigma: float) -> dict:
    """The three conditions and the choice. Pure function (tested without any model)."""
    gain_ok = delta > 0 and delta > K_SIGMA * sigma
    gap_ok = hgb["max_gap_in_zone"] <= MAX_GAP
    low, high = REVIEW_RANGE
    share_ok = low <= hgb["review_share"] <= high
    conditions = [
        {"number": 1, "name": "gain_vs_noise", "passed": gain_ok,
         "text": f"delta cv_pr_auc = {delta:.6f} ; 2 sigma = {K_SIGMA * sigma:.6f}"},
        {"number": 2, "name": "calibration", "passed": gap_ok,
         "text": f"ecart maximal en zone 0,2-0,7 = {hgb['max_gap_in_zone']:.4f} (limite {MAX_GAP})"},
        {"number": 3, "name": "review_share", "passed": share_ok,
         "text": f"part d'examen = {hgb['review_share']:.4f} (entre {low} et {high})"},
    ]  # fmt: skip
    chosen = HGB if all(c["passed"] for c in conditions) else LR
    return {"conditions": conditions, "chosen_model_type": chosen, "delta": delta, "sigma": sigma}


def run_comparison(
    data_dir: Path = DATA_DIR,
    thresholds_path: Path = THRESHOLDS_PATH,
    grid: list[dict] | None = None,
    n_boot: int = N_BOOTSTRAP,
    measure_time: bool = True,
) -> dict:
    """measure_time=False: no timing in the report (the reports are then byte-identical)."""
    thresholds = load_thresholds(thresholds_path)

    def timed(model_type: str, **hyperparams):
        start = time.perf_counter()
        result = train_reference(data_dir, SEED, thresholds_path, model_type, **hyperparams)
        return result, (time.perf_counter() - start) if measure_time else None

    lr_result, seconds = timed(LR)
    candidates = [describe(lr_result, "régression logistique", thresholds, n_boot, seconds)]
    results = []
    for index, hyperparams in enumerate(grid or GRID, start=1):
        result, seconds = timed(HGB, **hyperparams)
        results.append(result)
        name = f"HistGradientBoosting #{index}"
        candidates.append(describe(result, name, thresholds, n_boot, seconds))
    best = max(range(len(results)), key=lambda i: results[i].metrics["cv_pr_auc"])
    delta, sigma = paired_bootstrap_delta(
        lr_result.y.to_numpy(), results[best].oof, lr_result.oof, n_boot
    )
    decision = decide(candidates[0], candidates[1 + best], delta, sigma)
    return {
        "n_train_rows": len(lr_result.y), "n_bootstrap": n_boot, "seed": SEED,
        "thresholds": thresholds, "candidates": candidates, "best_hgb": candidates[1 + best]["name"],
        "decision": decision,
    }  # fmt: skip


def _row(c: dict) -> str:
    m = c["metrics"]
    params = ", ".join(f"{k}={v}" for k, v in c["hyperparams"].items())
    return (
        f"| {c['name']} | {params} | {m['cv_pr_auc']:.6f} ± {c['pr_auc_sigma']:.6f} | "
        f"{m['cv_brier']:.6f} | {m['cv_recall_at_threshold']:.4f} | "
        f"{m['cv_precision_at_threshold']:.4f} | {c['calibration_applied']} | "
        f"{c['max_gap_in_zone']:.4f} | {c['review_share']:.4f} | "
        f"{'—' if c['fit_seconds'] is None else c['fit_seconds']} |"
    )


def to_markdown(report: dict) -> str:
    decision = report["decision"]
    kept = "HistGradientBoosting" if decision["chosen_model_type"] == HGB else "régression logistique"
    lines = [
        "# Comparaison des modèles : régression logistique et HistGradientBoosting",
        "",
        "Règle écrite avant tout résultat (voir `pipelines/compare_models.py`). Toutes les valeurs",
        (
            f"sont **out-of-fold sur `train.csv`** ({report['n_train_rows']} lignes, 5 plis, "
            f"graine {report['seed']}) : le jeu de test n'est pas lu."
        ),
        "",
        "## Candidats",
        "",
        (
            "| Modèle | Hyperparamètres | cv_pr_auc ± σ | cv_brier | Rappel au seuil "
            "| Précision au seuil | Recalibration | Écart max (zone 0,2-0,7) | Part d'examen "
            "| Temps (s, approx.) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
        *[_row(c) for c in report["candidates"]],
        "",
        f"Meilleure combinaison HistGradientBoosting (par `cv_pr_auc`) : **{report['best_hgb']}**.",
        "",
        (
            "σ = écart-type de la PR-AUC d'un modèle sur les tirages bootstrap des lignes du train. "
            "Le temps (entraînement des 5 plis, éventuelle recalibration et ajustement final) "
            "dépend de la machine."
        ),
        "",
        "## Test du gain",
        "",
        (
            "Écart delta = `cv_pr_auc`(HGB) − `cv_pr_auc`(régression logistique) = "
            f"**{decision['delta']:.6f}**."
        ),
        (
            f"Bruit sigma (bootstrap apparié, {report['n_bootstrap']} tirages) = "
            f"**{decision['sigma']:.6f}**, donc 2 sigma = {K_SIGMA * decision['sigma']:.6f}."
        ),
        "",
        "## Conditions pour retenir HistGradientBoosting",
        "",
        *[
            f"{c['number']}. [{'OK' if c['passed'] else 'ÉCHEC'}] {c['text']}"
            for c in decision["conditions"]
        ],
        "",
        f"## Décision : **{kept}**",
        "",
    ]
    if decision["chosen_model_type"] == LR:
        failed = [c["number"] for c in decision["conditions"] if not c["passed"]]
        lines.append(
            "HistGradientBoosting n'est pas retenu : la ou les condition(s) "
            f"{failed} ne sont pas remplies. La régression logistique reste le modèle final."
        )
    else:
        lines.append(
            "Les trois conditions sont remplies : HistGradientBoosting est retenu, avec les "
            f"hyperparamètres de la ligne {report['best_hgb']}."
        )
    lines += [
        "",
        (
            "Limites : le choix de la meilleure des 4 combinaisons favorise légèrement HGB (la "
            "règle de 2 sigma en tient compte) ; les chiffres décrivent le jeu d'entraînement, "
            "pas le futur."
        ),
        "",
    ]
    return "\n".join(lines)


def write_reports(report: dict, report_dir: Path = REPORT_DIR) -> dict[str, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {"md": report_dir / REPORT_MD, "json": report_dir / REPORT_JSON}
    paths["md"].write_text(to_markdown(report), encoding="utf-8", newline="\n")
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    paths["json"].write_text(text + "\n", encoding="utf-8", newline="\n")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the logistic regression and HGB.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args(argv)
    if not (args.data_dir / "train.csv").is_file():
        print(f"ERROR: {args.data_dir / 'train.csv'} not found. Run 'make pipeline' first.",
              file=sys.stderr)
        return 1
    report = run_comparison(args.data_dir, args.thresholds, n_boot=args.n_bootstrap)
    paths = write_reports(report, args.report_dir)
    decision = report["decision"]
    for candidate in report["candidates"]:
        print(f"{candidate['name']:28} cv_pr_auc={candidate['metrics']['cv_pr_auc']:.6f}")
    for c in decision["conditions"]:
        print(f"condition {c['number']} [{'OK' if c['passed'] else 'FAIL'}] {c['text']}")
    print(f"RECOMMENDED model_type: {decision['chosen_model_type']}")
    print(f"Reports: {paths['md']} and {paths['json']} (params.yaml is NOT modified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
