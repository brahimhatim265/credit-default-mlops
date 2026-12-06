"""Model card (step 7): generated from SYNTHETIC sources, no MLflow, no DVC, no data/processed/."""

import copy
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipelines import fairness_audit as fa
from pipelines import model_card as mc

ROOT = Path(__file__).resolve().parents[2]
SHA = "c" * 64
TEST_METRICS = {
    "pr_auc": 0.5, "brier": 0.14, "recall_at_threshold": 0.7,
    "precision_at_threshold": 0.45, "f1_at_threshold": 0.55,
}  # fmt: skip

SPLIT_TEXT = """# Rapport de découpage

Données : `data/processed/prepared.csv`, 30000 lignes, 22.12% de défauts. Seed : 42.

| Lot | Lignes | Part | Défauts | Taux de défaut |
|---|---|---|---|---|
| `train` | 21000 | 70.00% | 4645 | 22.12% |
| `test` | 4500 | 15.00% | 995 | 22.11% |

## Limite connue : doublons de contenu

Sur les colonnes de `prepared.csv`, 75 lignes sont identiques à une autre.

- Lignes dont le contenu apparaît dans plusieurs lots : 65
- Lignes du test dont le contenu existe aussi dans le train : 8 / 4500

On le documente sans le corriger.
"""
DECISIONS_TEXT = """# Décisions

## 8. Autre section

| a | b |

## 9. Fonctionnalités simulées ou limitées

| Élément | Nature | Limite |
|---|---|---|
| Dérive (#25a) | Simulée | Pas observée |
| Coûts (#15) | Hypothèses | Pas d'une banque réelle |

## 10. Suite
"""


def fairness_csv_table() -> pd.DataFrame:
    rng = np.random.RandomState(0)
    n = 600
    frame = pd.DataFrame({
        "SEX": rng.choice([1, 2], n), "AGE": rng.randint(21, 70, n),
        "default": rng.binomial(1, 0.22, n),
        "decision": fa.decisions(rng.beta(2, 6, n), 0.18, 0.4),
    })  # fmt: skip
    return pd.read_csv(io.StringIO(fa.table_csv(fa.fairness_table(frame))))


def make_sources() -> dict:
    calibration = {
        "max_gap_in_zone": 0.048, "recalibration_needed": False, "best_method": None,
        "rule": {"A": "max calibration gap in the zone > 0.05"},
    }  # fmt: skip
    conditions = [
        {"name": "pr_auc_floor", "threshold": 0.36, "measured": 0.5},
        {"name": "precision_at_threshold", "threshold": 0.39, "measured": 0.45},
        {"name": "tests_green", "threshold": None, "measured": 1.0},
    ]  # fmt: skip
    return {
        "status": "passed", "test_metrics": dict(TEST_METRICS), "conditions": conditions,
        "test_set_sha256": SHA, "model_type": "hist_gradient_boosting",
        "hyperparams": {"learning_rate": 0.05, "max_iter": 200}, "seed": 42,
        "train_metrics": {"cv_pr_auc": 0.55, "cv_brier": 0.13},
        "calibration": calibration, "pr_auc_sigma": 0.008, "oof_review_share": 0.24,
        "thresholds": {"accept_below": 0.18, "reject_from": 0.4},
        "costs": {"ca": 100, "cr": 30, "cm": 18}, "raw_sha256": "d" * 64,
        "raw_name": "raw.xls", "download_date": "2026-12-02",
        "split": mc.parse_split_report(SPLIT_TEXT),
        "simulated": mc.parse_simulated_table(DECISIONS_TEXT),
        "fairness": fairness_csv_table(),
        "versions": {"python": "3.11.0", "scikit-learn": "1.9.1", "mlflow": "3.18.0",
                     "pandas": "3.1.2", "numpy": "2.4.6"},
    }  # fmt: skip


# --- parsing of the sources -------------------------------------------------------------------------


def test_split_report_is_copied_not_retyped():
    parsed = mc.parse_split_report(SPLIT_TEXT)
    assert parsed["n_rows"] == 30000 and parsed["default_rate"] == "22.12 %"
    assert parsed["lots"][1] == ["test", "4500", "15.00%", "995", "22.11%"]
    assert any("65" in line for line in parsed["duplicates"])


def test_split_report_with_another_structure_is_refused():
    with pytest.raises(mc.ModelCardError):
        mc.parse_split_report("nothing useful")


def test_simulated_table_is_the_table_of_section_9_only():
    rows = mc.parse_simulated_table(DECISIONS_TEXT)
    assert rows[0].startswith("| Élément") and len(rows) == 4
    assert all(row.startswith("|") for row in rows) and "| a | b |" not in rows


def test_real_section_9_of_the_decisions_file_is_reproduced_line_for_line():
    text = (ROOT / "decisions" / "decisions.md").read_text(encoding="utf-8")
    rows = mc.parse_simulated_table(text)
    assert len(rows) >= 8 and all(row in text for row in rows)


def test_sha256sums_line_is_parsed():
    sha, name = mc.parse_sha_sums(f"{'a' * 64}  raw file.xls\n")
    assert sha == "a" * 64 and name == "raw file.xls"
    with pytest.raises(mc.ModelCardError):
        mc.parse_sha_sums("garbage")


# --- the card ---------------------------------------------------------------------------------------


def test_card_has_every_section_and_the_mandatory_limits_and_simulated_part():
    card = mc.render_card(make_sources())
    for title in mc.SECTION_TITLES:
        assert title in card, title
    flat = " ".join(card.split())
    for limit in ("variable du modèle", "effet direct", "proxys", "classe sociale",
                  "ne garantit pas l'équité", "différences de taux de défaut", "Taïwan, 2005",
                  "pas d'analyse croisée", "haut risque", "supervision humaine",
                  "pas un avis juridique"):  # fmt: skip
        assert limit in flat, limit
    assert "| Dérive (#25a) | Simulée | Pas observée |" in card  # copied, not embellished
    assert "Calibration proche de la limite" in card  # 0.048 against a limit of 0.05
    assert "CC BY 4.0" in card and "Yeh" in card and "d" * 64 in card
    assert "`SEX` et `MARRIAGE`" in card and "Pas de date par ligne" in card


def test_card_has_no_hole_and_no_verdict_of_fairness():
    card = mc.render_card(make_sources())
    assert not mc.FORBIDDEN.search(card)
    lowered = card.lower()
    for forbidden in ("modèle équitable", "est équitable", "sans biais", "todo"):
        assert forbidden not in lowered, forbidden
    assert "ni à l'équité ni à son contraire" in " ".join(lowered.split())


def test_card_figures_come_from_the_sources_with_six_decimals():
    src = make_sources()
    card = mc.render_card(src)
    assert "`pr_auc` : 0.500000" in card and "`recall_at_threshold` : 0.700000" in card
    assert "`cv_pr_auc` : 0.550000" in card and "0.008000" in card
    assert "`accept_below` = 0.180000" in card and "100" in card
    src["test_metrics"]["pr_auc"] = 0.123456  # change a source: the card follows
    assert "`pr_auc` : 0.123456" in mc.render_card(src)


def test_the_two_metric_blocks_are_distinct():
    card = mc.render_card(make_sources())
    assert card.index("**Bloc A") < card.index("`cv_pr_auc`") < card.index("**Bloc B")
    assert card.index("**Bloc B") < card.index("`recall_at_threshold`")


def test_fairness_summary_is_generated_from_the_table():
    card = mc.render_card(make_sources())
    section = card.split("## 7.")[1].split("## 8.")[0]
    assert len(re.findall(r"^- `(SEX|AGE)`", section, re.MULTILINE)) == 6
    assert "reports/fairness_report.md" in section


def test_a_missing_source_value_stops_the_card_instead_of_leaving_a_hole():
    src = make_sources()
    src["calibration"].pop("max_gap_in_zone")
    with pytest.raises(mc.ModelCardError, match="max_gap_in_zone"):
        mc.render_card(src)
    src = make_sources()
    src["test_metrics"]["brier"] = float("nan")
    with pytest.raises(mc.ModelCardError):
        mc.render_card(src)


def test_recalibration_wording_follows_the_calibration_report():
    src = make_sources()
    src["calibration"].update({"recalibration_needed": True, "best_method": "isotonic",
                               "max_gap_in_zone": 0.08})  # fmt: skip
    card = mc.render_card(src)
    assert "Recalibration appliquée (méthode `isotonic`)" in card
    assert "Aucune recalibration" not in card and "au-dessus** de la limite" in card


def test_card_is_identical_byte_for_byte_and_has_no_date_or_run_id():
    first, second = mc.render_card(make_sources()), mc.render_card(make_sources())
    assert first == second and first.encode() == second.encode()
    assert not re.search(r"\d{2}:\d{2}:\d{2}|run[_ -]?id|T\d{2}:\d{2}", first)


def test_card_is_about_two_pages():
    assert len(mc.render_card(make_sources()).splitlines()) < 160


def test_card_of_a_rejected_candidate_is_explicit():
    card = mc.render_card({"status": "rejected"})
    assert "model card non produite" in card and not mc.CHECK_PATTERN.search(card)


# --- consistency with a run (used by promote.py) -----------------------------------------------------


def gate_report() -> dict:
    return {"status": "passed", "model_type": "hist_gradient_boosting", "test_set_sha256": SHA,
            "test_metrics": dict(TEST_METRICS)}  # fmt: skip


def test_matching_card_has_no_problem():
    assert mc.check_card_matches_run(mc.render_card(make_sources()), gate_report()) == []


def test_card_of_another_test_set_model_or_metrics_is_refused():
    card = mc.render_card(make_sources())
    other = gate_report() | {"test_set_sha256": "e" * 64}
    assert any("test_set_sha256" in p for p in mc.check_card_matches_run(card, other))
    other = gate_report() | {"model_type": "logistic_regression"}
    assert any("model type" in p for p in mc.check_card_matches_run(card, other))
    other = copy.deepcopy(gate_report())
    other["test_metrics"]["recall_at_threshold"] = 0.7000001
    assert any("recall_at_threshold" in p for p in mc.check_card_matches_run(card, other))


def test_card_without_check_block_or_of_a_rejected_candidate_is_refused():
    assert mc.check_card_matches_run("# hand written card", gate_report())
    assert mc.check_card_matches_run(mc.NOT_PRODUCED_CARD, gate_report())
    assert mc.check_card_matches_run(mc.render_card(make_sources()),
                                     gate_report() | {"status": "rejected"})  # fmt: skip


def test_check_block_holds_no_run_id():
    block = json.loads(mc.CHECK_PATTERN.search(mc.render_card(make_sources())).group(1))
    assert set(block) == {"status", "model_type", "test_set_sha256", "test_metrics"}


# --- load_sources / main on temporary files ------------------------------------------------------------


def test_main_writes_an_explicit_card_for_a_rejected_candidate(tmp_path):
    for name in ("gate_metrics.json", "gate_report.json"):
        (tmp_path / name).write_text(json.dumps({"status": "rejected", "test_metrics": {}}))
    out = tmp_path / "card.md"
    code = mc.main(["--gate-metrics", str(tmp_path / "gate_metrics.json"),
                    "--gate-report", str(tmp_path / "gate_report.json"), "--output", str(out)])  # fmt: skip
    assert code == 0 and "non produite" in out.read_text(encoding="utf-8")


def test_main_exit_code_2_when_a_source_is_missing(tmp_path, capsys):
    code = mc.main(["--gate-metrics", str(tmp_path / "none.json"), "--output", str(tmp_path / "c.md")])
    assert code == 2 and "MODEL CARD ERROR" in capsys.readouterr().err
    assert not (tmp_path / "c.md").exists()


def test_main_refuses_two_gate_files_about_different_evaluations(tmp_path, capsys):
    (tmp_path / "gate_metrics.json").write_text(json.dumps({"status": "passed",
                                                           "test_metrics": TEST_METRICS}))
    other = dict(TEST_METRICS, pr_auc=0.1)
    (tmp_path / "gate_report.json").write_text(json.dumps({"status": "passed",
                                                          "test_metrics": other}))
    code = mc.main(["--gate-metrics", str(tmp_path / "gate_metrics.json"),
                    "--gate-report", str(tmp_path / "gate_report.json"),
                    "--output", str(tmp_path / "c.md")])  # fmt: skip
    assert code == 2 and "not about the same evaluation" in capsys.readouterr().err


def test_card_does_not_read_a_test_file():
    source = (ROOT / "pipelines" / "model_card.py").read_text(encoding="utf-8")
    assert "test.csv" not in source
