"""Decision thresholds from a cost matrix, and quality-gate values (step 4).

Usage (from the repository root, no MLflow needed):
    python -m pipelines.thresholds                      # analysis + reports, nothing in configs/
    python -m pipelines.thresholds --write              # also writes configs/thresholds.yaml and gate.yaml
    python -m pipelines.thresholds --model-type hist_gradient_boosting   # re-check for another model
    (or: make thresholds [MODEL_TYPE=...])

What it does:
    1. reads configs/costs.yaml (ca, cr, cm) and derives the two thresholds:
           accept_below = cm / ca          (accept when the expected cost of accepting is below cm)
           reject_from  = 1 - cm / cr      (refuse when the expected cost of refusing is below cm)
       the review zone only exists if cm < ca*cr/(ca+cr), otherwise the script stops;
    2. recomputes the out-of-fold probabilities of the reference model with the code of
       pipelines/train.py (same function, no second implementation) and checks the step 3
       numbers when the model is the logistic regression;
    3. analyses the three zones, the sensitivity to the thresholds, and the calibration around
       each threshold, on the out-of-fold predictions of the TRAIN set only (the fixed test set
       is never read);
    4. computes the gate values with a rule written BEFORE the numbers (see GATE RULE below).

THE COSTS ARE ASSUMPTIONS, not measurements. The out-of-fold figures describe the reference
model on the train set, never a promise about the future.

GATE RULE (written before looking at any result; step 4). For the reference model, the positive
class is "score >= accept_below" (decision #16). For each metric M the reference value V comes
from the out-of-fold predictions; two noises are estimated by bootstrap (seed 42):
    - sigma_ref : noise of V itself (resampling the 21 000 train rows);
    - sigma_test: noise of a measure on a fixed test set of about 4 500 rows (binomial formula
      for recall and precision, bootstrap with 4 500 rows for PR-AUC, which is the cross-check).
    min_recall, min_precision = V - 2 * sqrt(sigma_ref^2 + sigma_test^2), rounded DOWN to 0.01;
    min_pr_auc  = halfway between the chance level (default rate) and V, rounded DOWN to 0.01:
                  "clearly better than chance", independent of the test noise;
    tolerance_pr_auc = sigma_test of the PR-AUC, rounded DOWN to 0.005 (never 0): the order of
                  the measurement noise, no more (a bigger tolerance would hide real losses).
The margin of 2 standard deviations lets an honest candidate as good as the reference pass about
97 times out of 100 on each metric, while a score without information fails.
"""

import argparse
import itertools
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from pipelines.train import (
    DATA_DIR,
    REPORT_DIR,
    SEED,
    THRESHOLDS_PATH,
    train_reference,
)

COSTS_PATH = Path("configs/costs.yaml")
GATE_PATH = Path("configs/gate.yaml")
MAX_REVIEW_SHARE = 0.25  # capacity of the manual review (share of all requests)
TARGET_REVIEW_RANGE = (0.15, 0.25)
SHIFTS = (-0.02, -0.01, 0.0, 0.01, 0.02)
CAL_WIDTH, CAL_HALF_WIDTH = 0.02, 0.06  # calibration bins around each threshold
MIN_BIN_SIZE = 100  # below: the bin is reported as unreliable
N_BOOTSTRAP = 1000
TEST_ROWS = 4500  # size of the fixed test set (70/15/15 of 30 000 rows)
K_SIGMA = 2.0
# Step 3 reference numbers (reports/calibration_report.md), logistic regression + isotonic.
STEP3_REFERENCE = {"cv_brier": 0.1402, "cv_pr_auc": 0.5018}
REPORT_NAME = "threshold_report.md"


# --- costs -> thresholds ----------------------------------------------------------------------


def load_costs(path: Path = COSTS_PATH) -> dict:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {key: float(values[key]) for key in ("ca", "cr", "cm")}


def thresholds_from_costs(ca: float, cr: float, cm: float) -> dict:
    """accept_below = cm/ca, reject_from = 1 - cm/cr. Stops if there is no review zone."""
    for name, value in (("ca", ca), ("cr", cr), ("cm", cm)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"cost {name} must be a positive number, got {value}")
    limit = ca * cr / (ca + cr)
    if cm >= limit:
        raise ValueError(
            f"no review zone: cm={cm} must be < ca*cr/(ca+cr)={limit:.4f}; "
            "a review that costs this much is worse than deciding right away"
        )
    return {"accept_below": round(cm / ca, 12), "reject_from": round(1 - cm / cr, 12)}


# --- analysis of the three zones --------------------------------------------------------------


def zone_masks(oof, accept_below: float, reject_from: float):
    """accepted: p < accept_below ; refused: p >= reject_from ; review: the rest (decision #16)."""
    oof = np.asarray(oof)
    accepted, refused = oof < accept_below, oof >= reject_from
    return accepted, ~accepted & ~refused, refused


def zone_analysis(y, oof, accept_below: float, reject_from: float) -> dict:
    y, oof = np.asarray(y), np.asarray(oof)
    accepted, review, refused = zone_masks(oof, accept_below, reject_from)
    positive = oof >= accept_below  # positive class of the gate: not accepted automatically
    tp = int((positive & (y == 1)).sum())
    n_default, n_positive = int((y == 1).sum()), int(positive.sum())
    recall = tp / n_default if n_default else 0.0
    precision = tp / n_positive if n_positive else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    result = {"n": len(y), "default_rate": float(y.mean()), "recall": recall,
              "precision": precision, "f1": f1}  # fmt: skip
    for name, mask in (("accepted", accepted), ("review", review), ("refused", refused)):
        result[f"n_{name}"] = int(mask.sum())
        result[f"share_{name}"] = float(mask.mean())
        result[f"default_rate_{name}"] = float(y[mask].mean()) if mask.any() else float("nan")
    return result


def expected_cost(y, oof, ca, cr, cm, accept_below, reject_from) -> float:
    """Mean cost per request of the three-zone policy (accepted defaults, refused good, reviews)."""
    y = np.asarray(y)
    accepted, review, refused = zone_masks(oof, accept_below, reject_from)
    total = ca * ((y == 1) & accepted).sum() + cr * ((y == 0) & refused).sum() + cm * review.sum()
    return float(total / len(y))


def best_no_review_cost(y, oof, ca, cr) -> float:
    """Mean cost of the best two-zone policy: refuse when p > cr/(ca+cr). No review at all."""
    y, oof = np.asarray(y), np.asarray(oof)
    refused = oof > cr / (ca + cr)
    total = ca * ((y == 1) & ~refused).sum() + cr * ((y == 0) & refused).sum()
    return float(total / len(y))


def sensitivity_table(y, oof, accept_below, reject_from, shifts=SHIFTS) -> pd.DataFrame:
    """Review share when accept_below (rows) and reject_from (columns) are shifted."""
    table = pd.DataFrame(index=[f"{s:+.2f}" for s in shifts], columns=[f"{s:+.2f}" for s in shifts])
    for da in shifts:
        for dr in shifts:
            a, r = accept_below + da, reject_from + dr
            share = float("nan") if a >= r else zone_analysis(y, oof, a, r)["share_review"]
            table.loc[f"{da:+.2f}", f"{dr:+.2f}"] = share
    return table.astype(float)


def calibration_around(y, oof, center, width=CAL_WIDTH, half_width=CAL_HALF_WIDTH) -> pd.DataFrame:
    """Observed default rate vs mean prediction in bins around a threshold (threshold = bin edge)."""
    y, oof = np.asarray(y), np.asarray(oof)
    edges = np.round(np.arange(center - half_width, center + half_width + width / 2, width), 10)
    rows = []
    for lo, hi in itertools.pairwise(edges):
        mask = (oof >= lo) & (oof < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        observed, predicted = float(y[mask].mean()), float(oof[mask].mean())
        rows.append({"bin": f"[{lo:.2f}, {hi:.2f})", "n": n, "predicted": predicted,
                     "observed": observed, "gap": observed - predicted,
                     "ci95": 1.96 * float(np.sqrt(observed * (1 - observed) / n)),
                     "reliable": n >= MIN_BIN_SIZE})  # fmt: skip
    return pd.DataFrame(rows)


def overall_calibration(y, oof, width=0.05) -> pd.DataFrame:
    y, oof = np.asarray(y), np.asarray(oof)
    edges = np.round(np.arange(0.0, 1.0 + width, width), 10)
    rows = []
    for lo, hi in itertools.pairwise(edges):
        mask = (oof >= lo) & (oof < hi) if hi < 1 else (oof >= lo)
        if mask.any():
            rows.append({"lo": lo, "hi": hi, "n": int(mask.sum()),
                         "predicted": float(oof[mask].mean()), "observed": float(y[mask].mean())})  # fmt: skip
    return pd.DataFrame(rows)


# --- gate values ------------------------------------------------------------------------------


def round_down(value: float, step: float) -> float:
    return round(float(np.floor(value / step + 1e-9) * step), 6)


def binomial_sd(p: float, n: float) -> float:
    return float(np.sqrt(p * (1 - p) / n))


def point_metrics(y, score, accept_below: float) -> tuple[float, float, float]:
    """(pr_auc, recall, precision) with positive = score >= accept_below."""
    positive = score >= accept_below
    tp = (positive & (y == 1)).sum()
    n_default, n_positive = (y == 1).sum(), positive.sum()
    return (
        float(average_precision_score(y, score)),
        float(tp / n_default) if n_default else 0.0,
        float(tp / n_positive) if n_positive else 0.0,
    )


def bootstrap_metrics(y, oof, accept_below, n_rows, n_boot=N_BOOTSTRAP, seed=SEED) -> pd.DataFrame:
    y, oof = np.asarray(y), np.asarray(oof)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, 3))
    for i in range(n_boot):
        idx = rng.integers(0, len(y), n_rows)
        draws[i] = point_metrics(y[idx], oof[idx], accept_below)
    return pd.DataFrame(draws, columns=["pr_auc", "recall", "precision"])


def gate_values(y, oof, accept_below: float) -> dict:
    """Apply the GATE RULE of the module docstring. Returns the values AND the evidence."""
    y, oof = np.asarray(y), np.asarray(oof)
    prevalence = float(y.mean())
    ref = dict(zip(("pr_auc", "recall", "precision"), point_metrics(y, oof, accept_below), strict=True))
    sigma_ref = bootstrap_metrics(y, oof, accept_below, len(y)).std(ddof=1)
    boot_test = bootstrap_metrics(y, oof, accept_below, TEST_ROWS).std(ddof=1)
    n_default_test = TEST_ROWS * prevalence
    share_positive = float((oof >= accept_below).mean())
    sigma_test = {
        "pr_auc": float(boot_test["pr_auc"]),
        "recall": binomial_sd(ref["recall"], n_default_test),
        "precision": binomial_sd(ref["precision"], TEST_ROWS * share_positive),
    }
    margin = {
        m: K_SIGMA * float(np.sqrt(sigma_ref[m] ** 2 + sigma_test[m] ** 2))
        for m in ("recall", "precision")
    }
    tolerance = max(round_down(sigma_test["pr_auc"], 0.005), 0.005)
    values = {
        "min_recall": round_down(ref["recall"] - margin["recall"], 0.01),
        "min_precision": round_down(ref["precision"] - margin["precision"], 0.01),
        "min_pr_auc": round_down(prevalence + 0.5 * (ref["pr_auc"] - prevalence), 0.01),
        "tolerance_pr_auc": tolerance,
    }
    return {"values": values, "reference": ref, "prevalence": prevalence,
            "sigma_ref": sigma_ref.to_dict(), "sigma_test": sigma_test,
            "sigma_test_bootstrap": boot_test.to_dict(), "margin": margin}  # fmt: skip


def gate_check(values: dict, reference: dict) -> dict:
    return {
        "recall": reference["recall"] >= values["min_recall"],
        "precision": reference["precision"] >= values["min_precision"],
        "pr_auc": reference["pr_auc"] >= values["min_pr_auc"],
    }


def random_candidate(y, accept_below: float, seed: int = SEED) -> dict:
    """A score without information (uniform random): it must fail the gate."""
    score = np.random.default_rng(seed).uniform(size=len(y))
    return dict(zip(("pr_auc", "recall", "precision"), point_metrics(np.asarray(y), score, accept_below), strict=True))


# --- configs ----------------------------------------------------------------------------------


def write_thresholds_yaml(thresholds: dict, costs: dict, path: Path = THRESHOLDS_PATH) -> None:
    path.write_text(
        "version: 1\n"
        f"# Derived from configs/costs.yaml (ca={costs['ca']:g}, cr={costs['cr']:g}, cm={costs['cm']:g}) "
        f"by `python -m pipelines.thresholds --write` on {date.today().isoformat()}; do not edit by hand.\n"
        f"accept_below: {thresholds['accept_below']}   # cm / ca\n"
        f"reject_from: {thresholds['reject_from']}    # 1 - cm / cr\n",
        encoding="utf-8",
    )


def write_gate_yaml(gate: dict, thresholds: dict, path: Path = GATE_PATH) -> None:
    v = gate["values"]
    path.write_text(
        "version: 1\n"
        "# Quality-gate values (docs/contract_model.md section 7.1). Computed by the written rule of\n"
        "# pipelines/thresholds.py (GATE RULE) on the out-of-fold predictions of the reference model;\n"
        f"# written by `python -m pipelines.thresholds --write` on {date.today().isoformat()}.\n"
        "# Positive class of recall / precision: score >= accept_below (decision #16).\n"
        f"positive_definition: \"score >= accept_below ({thresholds['accept_below']})\"\n"
        f"min_recall: {v['min_recall']}\n"
        f"min_precision: {v['min_precision']}\n"
        f"min_pr_auc: {v['min_pr_auc']}\n"
        f"tolerance_pr_auc: {v['tolerance_pr_auc']}\n",
        encoding="utf-8",
    )


# --- figures ----------------------------------------------------------------------------------


def plot_distribution(oof, a, r, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(oof, bins=np.arange(0, 1.0001, 0.01), color="#4c72b0")
    ax.axvspan(0, a, color="green", alpha=0.10, label="accepté")
    ax.axvspan(a, r, color="orange", alpha=0.15, label="examen manuel")
    ax.axvspan(r, 1, color="red", alpha=0.10, label="refusé")
    ax.axvline(a, color="green")
    ax.axvline(r, color="red")
    ax.set(xlabel="Probabilité de défaut (out-of-fold)", ylabel="Nombre de clients",
           title=f"Distribution des scores et zones (accept_below={a:g}, reject_from={r:g})")  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_calibration(y, oof, a, r, path: Path) -> None:
    table = overall_calibration(y, oof)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "k--", label="calibration parfaite")
    ax.plot(table["predicted"], table["observed"], "o-", color="#4c72b0", label="observé")
    for _, row in table.iterrows():
        ax.annotate(f"n={int(row['n'])}", (row["predicted"], row["observed"]), fontsize=6,
                    xytext=(3, -9), textcoords="offset points")  # fmt: skip
    for value, color in ((a, "green"), (r, "red")):
        ax.axvline(value, color=color, alpha=0.6)
    ax.set(xlabel="Probabilité prédite (moyenne par intervalle)", ylabel="Taux de défaut observé",
           title="Calibration out-of-fold avec les seuils", xlim=(0, 1), ylim=(0, 1))  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_review_share(y, oof, a, r, path: Path) -> None:
    grid_a = np.arange(0.05, min(r, 0.40) - 0.004, 0.005)
    grid_r = np.arange(max(a, 0.20) + 0.005, 0.80, 0.005)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    axes[0].plot(grid_a, [zone_analysis(y, oof, x, r)["share_review"] for x in grid_a])
    axes[1].plot(grid_r, [zone_analysis(y, oof, a, x)["share_review"] for x in grid_r])
    for ax, value, label in ((axes[0], a, "accept_below"), (axes[1], r, "reject_from")):
        ax.axhline(MAX_REVIEW_SHARE, color="red", ls="--", label="capacité 25 %")
        ax.axvline(value, color="gray", ls=":", label="valeur retenue")
        ax.set(xlabel=label)
    axes[0].set(ylabel="Part d'examen manuel", title="accept_below varie, reject_from fixé")
    axes[1].set(title="reject_from varie, accept_below fixé")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --- report -----------------------------------------------------------------------------------


def pct(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def cost_comment_lines(path: Path = COSTS_PATH) -> str:
    lines = [ln[1:].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.startswith("#")]
    return "\n".join(f"> {ln}" for ln in lines)


def sensitivity_markdown(sens: pd.DataFrame) -> str:
    rows = ["| accept_below \\ reject_from | " + " | ".join(sens.columns) + " |", "|---" * (len(sens.columns) + 1) + "|"]
    for label, row in sens.iterrows():
        cells = ["–" if np.isnan(x) else pct(x) for x in row]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def calibration_rows(table: pd.DataFrame) -> str:
    rows = ["| Intervalle | n | Prédit | Observé | Écart | ± IC 95 % | Fiable (n ≥ 100) |", "|---|---|---|---|---|---|---|"]
    for _, row in table.iterrows():
        rows.append(f"| {row['bin']} | {row['n']} | {num(row['predicted'])} | {num(row['observed'])} | "
                    f"{row['gap']:+.3f} | {num(row['ci95'])} | {'oui' if row['reliable'] else 'NON'} |")  # fmt: skip
    return "\n".join(rows)


def build_report(ctx: dict) -> str:
    z, a, r, c = ctx["zones"], ctx["thresholds"]["accept_below"], ctx["thresholds"]["reject_from"], ctx["costs"]
    g, sens = ctx["gate"], ctx["sensitivity"]
    worst = float(np.nanmax(sens.to_numpy()))
    n_outside = sum(int((t["gap"].abs() > t["ci95"]).sum()) for t in ctx["calibration"].values())
    unreliable = {k: int((~t["reliable"]).sum()) for k, t in ctx["calibration"].items()}
    n_unreliable = sum(unreliable.values())
    unreliable_where = ("(" + ", ".join(f"{k} : {v}" for k, v in unreliable.items()) + ")") if n_unreliable else ""
    unreliable_where += " : plus l'intervalle est mince, moins la calibration y est établie." if n_unreliable else ""

    shifted_ok = bool((sens.loc[["-0.01", "+0.01"], "+0.00"] <= MAX_REVIEW_SHARE).all()
                      and (sens.loc["+0.00", ["-0.01", "+0.01"]] <= MAX_REVIEW_SHARE).all())  # fmt: skip
    in_range = TARGET_REVIEW_RANGE[0] <= z["share_review"] <= TARGET_REVIEW_RANGE[1]
    v, ref = g["values"], g["reference"]
    sens_md = sensitivity_markdown(sens)
    check = gate_check(v, ref)
    rnd = ctx["random"]
    return f"""# Rapport de l'étape 4 : seuils de décision et valeurs de la gate

Modèle de référence : **{ctx['model_type']}**{' + isotonique' if ctx['calibration_method'] else ''}. Toutes les valeurs sont calculées sur les
prédictions **out-of-fold du jeu d'entraînement** ({z['n']} lignes, taux de défaut {pct(z['default_rate'])}).
Le jeu de test fixe n'est jamais lu. Régénéré par `python -m pipelines.thresholds`.

## 1. Avertissements

- **Les coûts sont des hypothèses de travail**, pas des mesures. Seuls leurs rapports comptent.
- Ces chiffres décrivent le modèle de référence sur le jeu d'entraînement ; ils ne promettent rien
  sur des clients futurs. Les seuils devront être revérifiés si le modèle change (étape 6).
- La capacité d'examen de {pct(MAX_REVIEW_SHARE)} est une contrainte posée, pas un fait mesuré.

## 2. Coûts retenus et seuils dérivés

| Coût | Valeur | Sens |
|---|---|---|
| Ca | {c['ca']:g} | accepter un client qui fait défaut |
| Cr | {c['cr']:g} | refuser un bon client |
| Cm | {c['cm']:g} | un examen manuel |

- `accept_below` = Cm / Ca = **{num(a, 2)}** ; `reject_from` = 1 − Cm / Cr = **{num(r, 2)}**.
- Condition de la zone d'examen : Cm < Ca·Cr/(Ca+Cr) = {num(c['ca'] * c['cr'] / (c['ca'] + c['cr']), 2)} : **respectée**.

Justification (extraite de `configs/costs.yaml`) :

{ctx['cost_comments']}

## 3. Répartition des trois zones (out-of-fold)

| Zone | Clients | Part | Taux de défaut observé |
|---|---|---|---|
| Accepté (p < {num(a, 2)}) | {z['n_accepted']} | {pct(z['share_accepted'])} | {pct(z['default_rate_accepted'])} |
| Examen manuel | {z['n_review']} | {pct(z['share_review'])} | {pct(z['default_rate_review'])} |
| Refusé (p ≥ {num(r, 2)}) | {z['n_refused']} | {pct(z['share_refused'])} | {pct(z['default_rate_refused'])} |

- Part d'examen : **{pct(z['share_review'])}** (capacité {pct(MAX_REVIEW_SHARE)}) : {'respectée' if z['share_review'] <= MAX_REVIEW_SHARE else 'DÉPASSÉE'} ;
  {'dans' if in_range else 'hors de'} la plage visée de {pct(TARGET_REVIEW_RANGE[0])} à {pct(TARGET_REVIEW_RANGE[1])}.
- Score maximum du modèle : {num(ctx['max_score'])} ; part des clients ≥ 0,50 : {pct(ctx['share_ge_05'])} ; ≥ 0,80 : {pct(ctx['share_ge_08'])}.
  Au total {z['n_refused']} clients sont refusés, mais la densité locale autour de `reject_from` = {num(r, 2)} est faible :
  {ctx['window_n']['reject_from']} clients seulement dans [{num(r - CAL_HALF_WIDTH, 2)}, {num(r + CAL_HALF_WIDTH, 2)}) ({pct(ctx['window_n']['reject_from'] / z['n'])}),
  contre {ctx['window_n']['accept_below']} autour de `accept_below` (section 5).
- Classe positive (non acceptée automatiquement, p ≥ {num(a, 2)}) : rappel **{num(z['recall'])}**, précision **{num(z['precision'])}**, F1 {num(z['f1'])}.
- Coût moyen par demande : politique à trois zones **{num(ctx['cost_three'], 2)}** contre **{num(ctx['cost_two'], 2)}** pour la meilleure
  politique sans examen (refuser si p > Cr/(Ca+Cr)) : {pct(1 - ctx['cost_three'] / ctx['cost_two'])} d'économie, sous les hypothèses de coûts.

![Distribution](threshold_score_distribution.png)

## 4. Sensibilité de la part d'examen aux seuils

{sens_md}

- Pire cas de la grille : {pct(worst)}. Un décalage de ±0,01 sur un seul seuil {'garde' if shifted_ok else 'NE garde PAS'} la part d'examen sous {pct(MAX_REVIEW_SHARE)}.
- Attention aux **paliers** : une calibration isotonique met beaucoup de clients sur quelques valeurs identiques ;
  un seuil juste en dessous d'un palier fait exploser la part d'examen (voir la figure).

![Sensibilité](threshold_review_share.png)

## 5. Calibration autour des seuils

Intervalles de largeur {CAL_WIDTH}, seuil au bord d'un intervalle. Un intervalle de moins de {MIN_BIN_SIZE} clients est marqué non fiable.
Intervalles non fiables au total : {n_unreliable}, {unreliable_where}
Intervalles dont l'écart dépasse l'IC 95 % : {n_outside}.

**Autour de accept_below = {num(a, 2)}**

{calibration_rows(ctx['calibration']['accept_below'])}

**Autour de reject_from = {num(r, 2)}**

{calibration_rows(ctx['calibration']['reject_from'])}

Brier out-of-fold global : {num(ctx['brier'], 4)}. Courbe de calibration de l'étape 3 : `calibration_curve.png`.

![Calibration](threshold_calibration.png)

## 6. Valeurs de la gate

Règle écrite avant les chiffres (voir la docstring de `pipelines/thresholds.py`) : marge = 2 écarts-types de bruit
(bruit de la référence + bruit d'une mesure sur environ {TEST_ROWS} lignes), arrondie vers le bas.

| Métrique | Valeur de référence | Bruit référence (σ) | Bruit test (σ) | Contrôle bootstrap {TEST_ROWS} lignes | Valeur retenue |
|---|---|---|---|---|---|
| Rappel (p ≥ {num(a, 2)}) | {num(ref['recall'])} | {num(g['sigma_ref']['recall'], 4)} | {num(g['sigma_test']['recall'], 4)} | {num(g['sigma_test_bootstrap']['recall'], 4)} | `min_recall` = **{v['min_recall']}** |
| Précision (p ≥ {num(a, 2)}) | {num(ref['precision'])} | {num(g['sigma_ref']['precision'], 4)} | {num(g['sigma_test']['precision'], 4)} | {num(g['sigma_test_bootstrap']['precision'], 4)} | `min_precision` = **{v['min_precision']}** |
| PR-AUC | {num(ref['pr_auc'])} | {num(g['sigma_ref']['pr_auc'], 4)} | {num(g['sigma_test']['pr_auc'], 4)} | {num(g['sigma_test_bootstrap']['pr_auc'], 4)} | `min_pr_auc` = **{v['min_pr_auc']}** ; `tolerance_pr_auc` = **{v['tolerance_pr_auc']}** |

- Niveau du hasard pour la PR-AUC : {num(g['prevalence'])} (taux de défaut). `min_pr_auc` est à mi-chemin entre le hasard et la référence.
- Le modèle de référence passe sa propre gate : rappel {'oui' if check['recall'] else 'NON'}, précision {'oui' if check['precision'] else 'NON'}, PR-AUC {'oui' if check['pr_auc'] else 'NON'}.
- Un score aléatoire échoue : rappel {num(rnd['recall'])}, précision {num(rnd['precision'])} (min {v['min_precision']}), PR-AUC {num(rnd['pr_auc'])} (min {v['min_pr_auc']}).

## 7. Limites

- Les coûts sont supposés ; changer leurs rapports change les seuils et les zones.
- Valeurs hors-échantillon sur le jeu d'entraînement ; le jeu de test fixe sert une seule fois par candidat, à l'étape 5.
- Les valeurs de la gate sont fixées pour la logistique recalibrée ; elles ne doivent pas être relâchées pour laisser passer un candidat.
"""


# --- main -------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-type", default="logistic_regression")
    parser.add_argument("--costs", type=Path, default=COSTS_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--write", action="store_true", help="write configs/thresholds.yaml and configs/gate.yaml")
    args = parser.parse_args(argv)

    costs = load_costs(args.costs)
    try:
        thresholds = thresholds_from_costs(**costs)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    a, r = thresholds["accept_below"], thresholds["reject_from"]
    print(f"costs {costs} -> accept_below={a}, reject_from={r}")

    result = train_reference(args.data_dir, SEED, THRESHOLDS_PATH, args.model_type)
    y, oof = result.y.to_numpy(), np.asarray(result.oof)
    print(f"model={args.model_type} calibration={result.calibration} "
          f"cv_brier={result.metrics['cv_brier']:.4f} cv_pr_auc={result.metrics['cv_pr_auc']:.4f}")  # fmt: skip
    if args.model_type == "logistic_regression":
        for key, expected in STEP3_REFERENCE.items():
            if round(result.metrics[key], 4) != expected:
                print(f"ERROR: {key}={result.metrics[key]:.4f} differs from step 3 ({expected})", file=sys.stderr)
                return 3
        print("check: step 3 numbers found again")

    zones = zone_analysis(y, oof, a, r)
    gate = gate_values(y, oof, a)
    ctx = {
        "model_type": args.model_type, "calibration_method": result.calibration,
        "costs": costs, "thresholds": thresholds, "zones": zones, "gate": gate,
        "sensitivity": sensitivity_table(y, oof, a, r),
        "calibration": {"accept_below": calibration_around(y, oof, a), "reject_from": calibration_around(y, oof, r)},
        "cost_three": expected_cost(y, oof, costs["ca"], costs["cr"], costs["cm"], a, r),
        "cost_two": best_no_review_cost(y, oof, costs["ca"], costs["cr"]),
        "max_score": float(oof.max()), "share_ge_05": float((oof >= 0.5).mean()), "share_ge_08": float((oof >= 0.8).mean()),
        "brier": result.metrics["cv_brier"], "random": random_candidate(y, a),
        "cost_comments": cost_comment_lines(args.costs),
    }  # fmt: skip
    ctx["window_n"] = {k: int(t["n"].sum()) for k, t in ctx["calibration"].items()}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    plot_distribution(oof, a, r, args.report_dir / "threshold_score_distribution.png")
    plot_calibration(y, oof, a, r, args.report_dir / "threshold_calibration.png")
    plot_review_share(y, oof, a, r, args.report_dir / "threshold_review_share.png")
    (args.report_dir / REPORT_NAME).write_text(build_report(ctx), encoding="utf-8")
    print(f"zones: accepted {zones['share_accepted']:.3f}, review {zones['share_review']:.3f}, "
          f"refused {zones['share_refused']:.3f}; gate values {gate['values']}")  # fmt: skip
    if zones["share_review"] > MAX_REVIEW_SHARE:
        print(f"ERROR: review share {zones['share_review']:.3f} > {MAX_REVIEW_SHARE}", file=sys.stderr)
        return 4
    if args.write:
        write_thresholds_yaml(thresholds, costs)
        write_gate_yaml(gate, thresholds)
        print(f"written: {THRESHOLDS_PATH}, {GATE_PATH}")
    print(f"report: {args.report_dir / REPORT_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
