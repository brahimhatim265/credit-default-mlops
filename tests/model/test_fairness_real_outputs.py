"""Tests of the REAL outputs of `make audit` / `make model-card` (local only, step 7).

Marked `requires_dvc_outputs`: ignored in the CI (no DVC there) and skipped, with the reason shown,
when the files are absent or are the explicit "not produced" files of a rejected candidate.
"""

from pathlib import Path

import pandas as pd
import pytest

from pipelines import model_card as mc

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "reports" / "fairness_table.csv"
CARD = ROOT / "reports" / "model_card.md"

pytestmark = pytest.mark.requires_dvc_outputs


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    if not TABLE.exists():
        pytest.skip(f"{TABLE.name} absent (run 'make audit' or 'make pipeline')")
    frame = pd.read_csv(TABLE)
    if "variable" not in frame.columns:
        pytest.skip("fairness_table.csv is the 'not produced' file of a rejected candidate")
    return frame


def test_real_table_counts_all_4500_test_clients_in_each_variable(table):
    assert table.loc[table["variable"] == "all", "n"].iloc[0] == 4500
    for variable in ("SEX", "AGE"):
        assert table.loc[table["variable"] == variable, "n"].sum() == 4500, variable


def test_real_table_has_no_missing_value_in_the_counts_and_valid_rates(table):
    assert not table[["n", "n_defaults", "n_accepted", "n_review", "n_refused"]].isna().any().any()
    rates = table[["accept_rate", "review_rate", "refuse_rate"]].sum(axis=1)
    assert ((rates - 1).abs() < 1e-5).all()  # the three zones cover every client


def test_real_card_is_complete_and_free_of_holes():
    if not CARD.exists():
        pytest.skip(f"{CARD.name} absent (run 'make model-card' or 'make pipeline')")
    text = CARD.read_text(encoding="utf-8")
    if not mc.CHECK_PATTERN.search(text):
        pytest.skip("model_card.md is the 'not produced' file of a rejected candidate")
    mc.validate_card(text)
