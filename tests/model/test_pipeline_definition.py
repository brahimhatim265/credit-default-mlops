"""dvc.yaml, params.yaml and Makefile (step 6): read as text, DVC is never run (CI-safe)."""

import ast
import json
from pathlib import Path

import yaml

from pipelines.features import MODEL_TYPES
from scripts import pipeline_verdict

ROOT = Path(__file__).resolve().parents[2]
STAGES = ["prepare", "split", "reference", "train", "gate", "audit", "model_card"]


def load_dvc() -> dict:
    return yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


def dep_paths(stage: dict) -> list[str]:
    return [d if isinstance(d, str) else next(iter(d)) for d in stage.get("deps", [])]


def test_dvc_declares_the_seven_stages_in_order():
    """Step 7 adds `audit` then `model_card` AFTER `gate` (they describe a gated model)."""
    assert list(load_dvc()) == STAGES
    order = list(load_dvc())
    assert order.index("gate") < order.index("audit") < order.index("model_card")


def test_audit_and_model_card_stages_are_wired_to_the_gate_and_not_cached():
    stages = load_dvc()
    for name in ("audit", "model_card"):
        assert "reports/gate_metrics.json" in dep_paths(stages[name])
    audit, card = stages["audit"], stages["model_card"]
    assert {"reports/last_train_run.json", "data/processed/test.csv",
            "data/audit/audit_columns.csv", "configs/thresholds.yaml"} <= set(dep_paths(audit))  # fmt: skip
    assert "data/processed/test.csv" not in dep_paths(card)  # the card never reads the test set
    assert "reports/fairness_table.csv" in dep_paths(card)
    outs = lambda stage: {next(iter(o)): o[next(iter(o))] for o in stage["outs"]}
    assert outs(audit) == {"reports/fairness_table.csv": {"cache": False},
                           "reports/fairness_report.md": {"cache": False}}  # fmt: skip
    assert outs(card) == {"reports/model_card.md": {"cache": False}}


def test_train_depends_on_the_model_type_parameter_and_params_file_is_valid():
    assert "train.model_type" in load_dvc()["train"]["params"]
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    assert params["train"]["model_type"] in MODEL_TYPES
    assert list(params) == ["train"] and list(params["train"]) == ["model_type"]  # a single key


def test_stages_are_chained_by_their_files():
    stages = load_dvc()
    outs = {s: [o if isinstance(o, str) else next(iter(o)) for o in v.get("outs", [])]
            for s, v in stages.items()}  # fmt: skip
    assert "data/processed/reference_distribution.json" in outs["reference"]
    assert "data/processed/reference_distribution.json" in dep_paths(stages["train"])
    assert "reports/last_train_run.json" in outs["train"]
    assert "reports/last_train_run.json" in dep_paths(stages["gate"])
    for name in ("train", "gate"):
        assert "data/processed/test.csv" in dep_paths(stages[name])  # hashed / evaluated


def test_metrics_files_are_declared_and_not_cached():
    stages = load_dvc()
    for stage, path in (("train", "reports/train_metrics.json"),
                        ("gate", "reports/gate_metrics.json")):  # fmt: skip
        assert stages[stage]["metrics"] == [{path: {"cache": False}}]


def test_gate_stage_uses_report_only_and_the_run_info_file():
    command = load_dvc()["gate"]["cmd"]
    assert "--report-only" in command and "--run-info reports/last_train_run.json" in command


def local_modules(source_path: Path) -> set[str]:
    """Files of pipelines/ and common/ imported by a module (any import form)."""
    found = set()
    for node in ast.walk(ast.parse(source_path.read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *[f"{node.module}.{a.name}" for a in node.names]]
        for name in names:
            path = ROOT / (name.replace(".", "/") + ".py")
            if name.split(".")[0] in ("pipelines", "common") and path.is_file():
                found.add(path.relative_to(ROOT).as_posix())
    return found


def test_every_python_module_used_by_a_stage_is_declared_as_dependency():
    """A forgotten script or helper would stop DVC from re-running the stage when it changes."""
    for name, stage in load_dvc().items():
        command = stage["cmd"].split()
        module = command[command.index("-m") + 1].replace(".", "/") + ".py"
        todo, seen = [module], set()
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            todo.extend(local_modules(ROOT / current))
        missing = sorted(seen - set(dep_paths(stage)))
        assert not missing, f"stage {name}: undeclared dependencies {missing}"


def test_configuration_files_read_by_a_stage_are_declared():
    stages = load_dvc()
    assert "configs/thresholds.yaml" in dep_paths(stages["train"])
    assert {"configs/thresholds.yaml", "configs/gate.yaml"} <= set(dep_paths(stages["gate"]))
    assert "data/raw/SHA256SUMS" in dep_paths(stages["train"])  # tag data_sha256


def test_make_pipeline_checks_mlflow_runs_dvc_and_prints_the_verdict():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("pipeline:", "pipeline-force:", "promote:"):
        assert target in makefile
    pipeline = makefile.split("pipeline:")[1].split("pipeline-force:")[0]
    assert "make mlflow-up" in pipeline and "dvc repro" in pipeline
    assert "scripts.pipeline_verdict" in pipeline
    assert "dvc repro --force" in makefile.split("pipeline-force:")[1]


def test_no_test_runs_dvc_repro():
    """The gate runs `make test-data test-model` inside `dvc repro`: a test calling DVC would block."""
    this = Path(__file__).name
    for path in (ROOT / "tests").rglob("*.py"):
        if path.name != this:
            assert "dvc repro" not in path.read_text(encoding="utf-8"), path


def write_metrics(folder: Path, status: str) -> Path:
    path = folder / "gate_metrics.json"
    failed = status != "passed"
    path.write_text(json.dumps({
        "status": status,
        "test_metrics": {"pr_auc": 0.5, "recall_at_threshold": 0.7},
        "conditions": [{"number": 2, "name": "pr_auc_floor",
                        "status": "failed" if failed else "passed",
                        "measured": 0.3 if failed else 0.5, "threshold": 0.36}],
    }), encoding="utf-8")  # fmt: skip
    return path


def test_verdict_script_exit_codes(tmp_path, capsys):
    assert pipeline_verdict.main(write_metrics(tmp_path, "passed")) == 0
    assert "PASSED" in capsys.readouterr().out
    assert pipeline_verdict.main(write_metrics(tmp_path, "rejected")) == 1
    assert "REJECTED" in capsys.readouterr().out
    assert pipeline_verdict.main(tmp_path / "absent.json") == 2


def test_makefile_has_the_audit_and_model_card_targets_with_real_tabs():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target, module in (("audit:", "pipelines.fairness_audit"), ("model-card:", "pipelines.model_card")):
        block = makefile.split(f"\n{target}")[1].split("\n\n")[0]
        assert "/health" in block and module in block  # MLflow is checked like the other targets
        assert all(line.startswith("\t") for line in block.splitlines() if line.strip())
    assert "audit model-card" in makefile.split(".PHONY:")[1].split("\n")[0]
