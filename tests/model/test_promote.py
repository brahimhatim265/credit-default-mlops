"""Tests of scripts/promote.py: NO MLflow server (CI-safe).

The registry is a stand-in (FakeRegistry) that records every call, and the gate result is built
by the real decision code of pipelines/gate.py. The stand-in REFUSES to touch the alias
`production`: if promote.py ever tried, the test would fail.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from pipelines import gate
from pipelines import model_card as card_module
from pipelines.gate import GateError, GateResult
from scripts import promote

REPO_ROOT = Path(__file__).resolve().parents[2]
CFG = {"min_recall": 0.56, "min_precision": 0.39, "min_pr_auc": 0.36, "tolerance_pr_auc": 0.015}
NOW = datetime(2026, 12, 5, 10, 30, tzinfo=UTC)
DUMMY = {"state": "dummy", "version": "1", "run_id": None, "pr_auc": None, "test_set_sha256": None}


def make_result(passed: bool, run_id="run-xyz", degraded=False) -> GateResult:
    metrics = (
        {"pr_auc": 0.5, "brier": 0.14, "recall_at_threshold": 0.7,
         "precision_at_threshold": 0.5, "f1_at_threshold": 0.58}
        if passed
        else {"pr_auc": 0.22, "brier": 0.17, "recall_at_threshold": 0.99,
              "precision_at_threshold": 0.22, "f1_at_threshold": 0.36}
    )  # fmt: skip
    tests = {"passed": True, "returncode": 0, "command": "make test-data test-model"}
    conditions = gate.evaluate_conditions(metrics, CFG, DUMMY, tests)
    status = gate.decide(conditions)
    report = gate.build_report(
        run_id=run_id, model_uri="models:/m-abc", created_at="2026-12-05T10:30:00+00:00",
        git_commit="abc1234", test_sha256="f" * 64,
        thresholds={"accept_below": 0.18, "reject_from": 0.4}, gate=CFG, metrics=metrics,
        reference=DUMMY, conditions=conditions, status=status, tests=tests,
        model_type="logistic_regression",
        candidate_kind="degraded_shuffled_labels" if degraded else None,
    )  # fmt: skip
    return GateResult(status, conditions, metrics, report)


class FakeRegistry:
    def __init__(self, versions=1, aliases=None, loads=True):
        self.n_versions, self.aliases = versions, dict(aliases or {"production": "1"})
        self.version_tags, self.calls, self.loads = {}, [], loads
        self.registered = {}  # run id -> version already made from it

    def get_alias(self, alias):
        return self.aliases.get(alias)

    def version_of_run(self, run_id):
        return self.registered.get(run_id)

    def attach_model_card(self, model_uri, card_path):
        self.calls.append(("attach_card", model_uri, Path(card_path).name))
        self.attached = Path(card_path).read_text(encoding="utf-8")

    def register(self, model_uri, run_id, tags):
        self.calls.append(("register", model_uri, run_id))
        self.n_versions += 1
        self.version_tags[str(self.n_versions)] = dict(tags)
        return str(self.n_versions)

    def set_alias(self, alias, version):
        assert alias != "production", "promote.py must NEVER touch the alias production"
        self.calls.append(("set_alias", alias, version))
        self.aliases[alias] = version

    def verify_loads(self, alias, repo_root):
        self.calls.append(("verify", alias))
        return (True, "fresh-process-ok common p_default=0.200000") if self.loads else (
            False, "ModuleNotFoundError: common"
        )


def card_text(report: dict, **changes) -> str:
    """A card with the machine-readable block of step 7 (the real check block, no figures typed)."""
    block = {"status": "passed", "model_type": report["model_type"],
             "test_set_sha256": report["test_set_sha256"],
             "test_metrics": dict(report["test_metrics"])}  # fmt: skip
    block.update(changes)
    return f"# Model card\n\n{card_module.CHECK_PREFIX}{json.dumps(block, sort_keys=True)} -->\n"


def do_promote(tmp_path, result=None, error=None, registry=None, decision_ref="", verdict_fn=None,
               card="consistent", extra_tags=None):  # fmt: skip
    """card: "consistent" (matches the run), "absent", or the text of the card to write."""
    registry = registry or FakeRegistry()
    card_path = tmp_path / "model_card.md"
    if card == "consistent" and result is not None:
        try:
            evaluated = verdict_fn("run-xyz") if verdict_fn else None  # the verdict that is used
        except GateError:  # a broken verdict: promote.py will refuse before looking at the card
            evaluated = None
        card_path.write_text(card_text((evaluated or result).report), encoding="utf-8")
    elif card not in ("consistent", "absent"):
        card_path.write_text(card, encoding="utf-8")
    seen = []

    def gate_fn(run_id):
        seen.append(run_id)
        if error:
            raise error
        return result

    code = promote.promote(
        "run-xyz", gate_fn=gate_fn, registry=registry, log_path=tmp_path / "acceptance_log.md",
        decision_ref=decision_ref, repo_root=REPO_ROOT, now=NOW, verdict_fn=verdict_fn,
        card_path=card_path, extra_tags=extra_tags,
    )  # fmt: skip
    return code, registry, seen


def log_rows(tmp_path):
    lines = (tmp_path / "acceptance_log.md").read_text(encoding="utf-8").splitlines()
    return [ln for ln in lines if ln.startswith("| ") and "---" not in ln][1:]  # drop header


# --- gate passed -----------------------------------------------------------------------------------


def test_passed_gate_registers_tags_and_sets_staging_only(tmp_path):
    code, registry, seen = do_promote(tmp_path, make_result(True))
    assert code == 0 and seen == ["run-xyz"]
    assert ("register", "models:/m-abc", "run-xyz") in registry.calls
    assert ("set_alias", "staging", "2") in registry.calls
    assert [c for c in registry.calls if c[0] == "set_alias"] == [("set_alias", "staging", "2")]
    assert registry.aliases["production"] == "1"  # untouched
    tags = registry.version_tags["2"]
    assert tags["gate_status"] == "passed"
    assert tags["git_commit"] == "abc1234" and tags["test_set_sha256"] == "f" * 64
    assert "previous_production_version" not in tags  # that is release.py (person B)


def test_scenario_tags_of_step_9_are_written_on_the_version(tmp_path):
    scenario_tags = {key: f"value-{key}" for key in promote.SCENARIO_TAGS}
    code, registry, _ = do_promote(tmp_path, make_result(True), extra_tags=scenario_tags)
    assert code == 0
    tags = registry.version_tags["2"]
    assert all(tags[key] == f"value-{key}" for key in promote.SCENARIO_TAGS)
    assert {"scenario", "simulated_feedback", "n_label_differences"} <= set(promote.SCENARIO_TAGS)
    assert "previous_production_version" not in tags and registry.aliases["production"] == "1"


def test_rejected_scenario_candidate_registers_nothing_and_logs_a_row(tmp_path):
    scenario_tags = {key: "x" for key in promote.SCENARIO_TAGS}
    code, registry, _ = do_promote(tmp_path, make_result(False), extra_tags=scenario_tags)
    assert code == 1 and registry.n_versions == 1  # same number of versions before / after
    assert not [c for c in registry.calls if c[0] in ("register", "set_alias")]
    assert "rejetée" in log_rows(tmp_path)[0]


def test_passed_gate_is_logged_with_version_alias_and_skipped_condition(tmp_path):
    do_promote(tmp_path, make_result(True), decision_ref="#29")
    (row,) = log_rows(tmp_path)
    assert "acceptée" in row and "v2 / staging" in row and "run-xyz" in row and "#29" in row
    assert "sautée(s) : 1" in row
    assert "2026-12-05 10:30:00" in row


def test_previous_staging_is_noted_when_moved(tmp_path):
    registry = FakeRegistry(versions=2, aliases={"production": "1", "staging": "2"})
    code, registry, _ = do_promote(tmp_path, make_result(True), registry=registry)
    assert code == 0 and registry.aliases["staging"] == "3"
    assert "ancien staging : v2" in log_rows(tmp_path)[0]


def test_staging_that_does_not_load_is_reported_loudly(tmp_path, capsys):
    code, _registry, _ = do_promote(tmp_path, make_result(True), registry=FakeRegistry(loads=False))
    assert code == 3
    assert "does NOT load" in capsys.readouterr().err
    assert "ne se charge pas" in log_rows(tmp_path)[0]


# --- gate failed -----------------------------------------------------------------------------------


def test_failed_gate_registers_nothing_and_touches_no_alias(tmp_path, capsys):
    registry = FakeRegistry(aliases={"production": "1", "staging": "2"}, versions=2)
    code, registry, _ = do_promote(tmp_path, make_result(False), registry=registry)
    assert code == 1
    assert registry.calls == []  # no register, no set_alias, not even a load check
    assert registry.n_versions == 2 and registry.aliases == {"production": "1", "staging": "2"}
    out = capsys.readouterr().out
    assert "REJECTED" in out and "condition 4" in out and "condition 2" in out


def test_failed_gate_is_logged_with_the_failed_conditions(tmp_path):
    do_promote(tmp_path, make_result(False, degraded=True))
    (row,) = log_rows(tmp_path)
    assert "rejetée" in row and "non enregistrée" in row
    assert "4. Précision" in row and "0.220000" in row and "2. PR-AUC" in row
    assert "volontairement dégradé" in row


# --- gate error ------------------------------------------------------------------------------------


def test_gate_error_stops_with_code_2_and_registers_nothing(tmp_path, capsys):
    code, registry, seen = do_promote(tmp_path, error=GateError("run already evaluated"))
    assert code == 2 and seen == ["run-xyz"]
    assert registry.calls == []
    assert "GATE ERROR" in capsys.readouterr().err
    assert not (tmp_path / "acceptance_log.md").exists()  # nothing was evaluated


# --- no way around the gate; log file ------------------------------------------------------------------


def test_promote_always_calls_the_gate_and_has_no_bypass_option():
    import inspect

    assert "gate_fn" in inspect.signature(promote.promote).parameters
    source = (REPO_ROOT / "scripts" / "promote.py").read_text(encoding="utf-8")
    for forbidden in ("--skip", "--force", "--no-gate", "--bypass"):
        assert forbidden not in source
    # the alias production is only ever mentioned in comments / docstrings / the never-rule
    assert 'set_alias("production"' not in source and "set_alias('production'" not in source
    tag_lines = [ln for ln in source.splitlines() if "previous_production_version" in ln]
    assert all(ln.lstrip().startswith(("#", "It ", "\"")) or "never writes" in ln
               for ln in tag_lines)  # only mentioned in the docstring, never written


def test_acceptance_log_is_a_markdown_table_that_grows(tmp_path):
    do_promote(tmp_path, make_result(True))
    do_promote(tmp_path, make_result(False, run_id="run-two"))
    text = (tmp_path / "acceptance_log.md").read_text(encoding="utf-8")
    assert text.startswith("# Journal d'acceptation")
    assert "| Date (UTC) | Type de modèle | Run | Statut |" in text
    assert text.count("\n| 2026-12-05") == 2
    assert len(log_rows(tmp_path)) == 2


def test_pipe_characters_do_not_break_the_table(tmp_path):
    promote.append_acceptance_row(tmp_path / "log.md", ["a|b", "c", "d", "e", "f", "g", "h"])
    assert "a/b" in (tmp_path / "log.md").read_text(encoding="utf-8")


def test_registry_error_after_a_passed_gate_is_reported_and_logged(tmp_path, capsys):
    class BrokenRegistry(FakeRegistry):
        def register(self, model_uri, run_id, tags):
            raise RuntimeError("registry down")

    code, registry, _ = do_promote(tmp_path, make_result(True), registry=BrokenRegistry())
    assert code == 3
    assert "registry step failed" in capsys.readouterr().err
    assert "enregistrement en échec" in log_rows(tmp_path)[0]
    assert registry.aliases == {"production": "1"}  # no alias moved


# --- step 6: the verdict already written by the DVC stage `gate` is reused -----------------------


def test_existing_passed_verdict_is_reused_and_the_gate_is_not_called(tmp_path, capsys):
    code, registry, seen = do_promote(
        tmp_path, make_result(False), verdict_fn=lambda rid: make_result(True)
    )
    assert code == 0 and seen == []  # gate_fn never called: the test set is not read again
    assert ("set_alias", "staging", "2") in registry.calls
    assert "verdict is reused" in capsys.readouterr().out
    assert "acceptée (verdict de la gate réutilisé)" in log_rows(tmp_path)[0]


def test_existing_rejected_verdict_is_refused_without_registering(tmp_path):
    code, registry, seen = do_promote(
        tmp_path, make_result(True), verdict_fn=lambda rid: make_result(False)
    )
    assert code == 1 and seen == [] and registry.calls == []
    assert "rejetée (verdict de la gate réutilisé)" in log_rows(tmp_path)[0]


def test_inconsistent_existing_verdict_stops_with_code_2(tmp_path, capsys):
    def broken(rid):
        raise GateError("inconsistent verdict")

    code, registry, seen = do_promote(tmp_path, make_result(True), verdict_fn=broken)
    assert code == 2 and seen == [] and registry.calls == []
    assert "inconsistent verdict" in capsys.readouterr().err


def test_run_never_evaluated_still_goes_through_the_gate(tmp_path):
    code, _registry, seen = do_promote(
        tmp_path, make_result(True), verdict_fn=lambda rid: None
    )
    assert code == 0 and seen == ["run-xyz"]
    assert "réutilisé" not in log_rows(tmp_path)[0]


def test_run_already_registered_is_not_registered_twice(tmp_path, capsys):
    registry = FakeRegistry()
    registry.registered["run-xyz"] = "2"
    code, registry, _seen = do_promote(tmp_path, make_result(True), registry=registry)
    assert code == 2 and registry.calls == []
    assert "already registered as version 2" in capsys.readouterr().err


# --- step 7: the model card is mandatory -------------------------------------------------------------


def test_card_is_attached_to_the_model_before_it_is_registered(tmp_path):
    code, registry, _ = do_promote(tmp_path, make_result(True))
    assert code == 0
    kinds = [c[0] for c in registry.calls]
    assert kinds.index("attach_card") < kinds.index("register") < kinds.index("set_alias")
    assert ("attach_card", "models:/m-abc", "model_card.md") in registry.calls
    assert card_module.CHECK_PREFIX in registry.attached
    assert registry.aliases["production"] == "1"  # still untouched


def test_no_card_means_nothing_is_registered(tmp_path, capsys):
    code, registry, _ = do_promote(tmp_path, make_result(True), card="absent")
    assert code == 2 and registry.calls == [] and registry.n_versions == 1
    assert not (tmp_path / "acceptance_log.md").exists()


def test_refusal_message_tells_what_to_run(tmp_path, capsys):
    do_promote(tmp_path, make_result(True), card="absent")
    err = capsys.readouterr().err
    assert "make audit" in err and "make model-card" in err and "nothing registered" in err


def test_card_of_another_run_is_refused(tmp_path):
    result = make_result(True)
    for changes in ({"test_set_sha256": "0" * 64}, {"model_type": "other_model"},
                    {"test_metrics": {**result.report["test_metrics"], "pr_auc": 0.9}}):  # fmt: skip
        registry = FakeRegistry()
        code, registry, _ = do_promote(tmp_path, result, registry=registry,
                                       card=card_text(result.report, **changes))  # fmt: skip
        assert code == 2 and registry.calls == [], changes


def test_hand_written_card_without_check_block_is_refused(tmp_path):
    code, registry, _ = do_promote(tmp_path, make_result(True), card="# a card typed by hand\n")
    assert code == 2 and registry.calls == []


def test_a_rejected_candidate_needs_no_card_and_is_still_refused_by_the_gate(tmp_path):
    code, registry, _ = do_promote(tmp_path, make_result(False), card="absent")
    assert code == 1 and registry.calls == []


def test_promote_never_touches_production_even_with_the_card(tmp_path):
    _, registry, _ = do_promote(tmp_path, make_result(True))
    assert all(c[:2] != ("set_alias", "production") for c in registry.calls)
