"""Conformity of a registered model version with docs/contract_model.md (step 8, read-only).

Loads the version that carries an alias exactly like the API does (`mlflow.sklearn.load_model`
on a `models:/credit_default_model...` URI) and checks, one message per check:
signature, Pipeline content, prediction on the contract example, artifact files, tags and
parameters, recorded environment (version-skew), loading in a fresh process, and (optional) the
static schema of serving/init_db.sql.

It never sets an alias or a tag and never opens serving.db (decision #42): the SQL file is read
as TEXT only. Exit code 0 = no FAIL, 1 = at least one FAIL (warnings do not fail).

    python -m scripts.check_model_contract --alias staging --sql serving/init_db.sql
"""

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline

from pipelines.reference import ReferenceDistributionError, check_reference
from pipelines.schemas import FEATURE_COLUMNS, FLOAT_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "credit_default_model"
DEFAULT_TRACKING_URI = "http://localhost:5000"
THRESHOLDS_PATH = ROOT / "configs" / "thresholds.yaml"
REQUIREMENTS_PATH = ROOT / "requirements.txt"
PYTHON_VERSION_PATH = ROOT / ".python-version"

INT_FEATURES = [c for c in FEATURE_COLUMNS if c not in FLOAT_COLUMNS]
SENSITIVE_COLUMNS = ("SEX", "MARRIAGE")
# Packages whose version must be identical in training and in the API image (decision #41).
ENV_PACKAGES = ("scikit-learn", "pandas", "numpy", "mlflow", "skops")

# Example of docs/contract_api.md section 3.2 (POST /predict request).
CONTRACT_EXAMPLE = {
    "LIMIT_BAL": 50000.0, "AGE": 35, "EDUCATION": 2,
    "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 12000.0, "BILL_AMT2": 11500.0, "BILL_AMT3": 11000.0,
    "BILL_AMT4": 10500.0, "BILL_AMT5": 10000.0, "BILL_AMT6": 9500.0,
    "PAY_AMT1": 1500.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1400.0,
    "PAY_AMT4": 1400.0, "PAY_AMT5": 1300.0, "PAY_AMT6": 1200.0,
}  # fmt: skip

OK, FAIL, WARN, INFO = "OK", "FAIL", "WARN", "INFO"


@dataclass
class Result:
    name: str
    status: str
    detail: str


def ok(name, detail=""):
    return Result(name, OK, detail)


def fail(name, detail):
    return Result(name, FAIL, detail)


def warn(name, detail):
    return Result(name, WARN, detail)


def info(name, detail):
    return Result(name, INFO, detail)


def exit_code(results: list[Result]) -> int:
    """1 as soon as one check failed (a warning alone does not fail)."""
    return 1 if any(r.status == FAIL for r in results) else 0


def render(results: list[Result], title: str) -> str:
    lines = [title, "=" * len(title)]
    lines += [f"[{r.status:<4}] {r.name}: {r.detail}".rstrip() for r in results]
    failed = sum(r.status == FAIL for r in results)
    warned = sum(r.status == WARN for r in results)
    verdict = "FAILED" if failed else "PASSED"
    lines.append(f"\nRESULT: {verdict} ({len(results)} checks, {failed} failed, {warned} warnings)")
    return "\n".join(lines)


def typed_frame(rows: list[dict]) -> pd.DataFrame:
    """The 21 inputs in canonical order with the dtypes the API builds (int64 / float64)."""
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    return frame.astype({**dict.fromkeys(INT_FEATURES, "int64"),
                         **dict.fromkeys(FLOAT_COLUMNS, "float64")})  # fmt: skip


# --- 1. signature ----------------------------------------------------------------------------


def check_signature(inputs: list[dict], outputs: list[dict]) -> Result:
    """`inputs` / `outputs` = signature.inputs.to_dict() / signature.outputs.to_dict()."""
    name = "signature"
    expected = [
        {"name": c, "type": "long" if c in INT_FEATURES else "double"} for c in FEATURE_COLUMNS
    ]
    actual = [{"name": c.get("name"), "type": c.get("type")} for c in inputs]
    if actual != expected:
        diff = [(e, a) for e, a in itertools.zip_longest(expected, actual) if e != a]
        return fail(name, f"inputs differ from the 21 canonical columns, first difference: {diff[0]}")
    if len(outputs) != 1:
        return fail(name, f"expected one output tensor, got {len(outputs)}")
    tensor = outputs[0].get("tensor-spec", {})
    if tensor.get("dtype") != "float64" or list(tensor.get("shape", [])) != [-1, 2]:
        return fail(name, f"output must be float64 of shape (-1, 2), got {tensor}")
    return ok(name, "21 columns in canonical order (double/long), output float64 (-1, 2)")


# --- 2. pipeline -----------------------------------------------------------------------------


def _walk_params(pipeline) -> dict:
    return pipeline.get_params(deep=True)


def check_pipeline(model) -> list[Result]:
    results = []
    if not isinstance(model, Pipeline):
        return [fail("pipeline", f"loaded object is {type(model).__name__}, not a Pipeline")]
    params = _walk_params(model)
    nested = [k for k, v in params.items() if isinstance(v, Pipeline) and k != ""]
    if nested:
        results.append(fail("pipeline: single Pipeline", f"nested Pipeline found at {nested}"))
    else:
        results.append(ok("pipeline: single Pipeline", f"steps = {[n for n, _ in model.steps]}"))
    lambdas = [k for k, v in params.items() if callable(v) and getattr(v, "__name__", "") == "<lambda>"]
    if lambdas:
        results.append(fail("pipeline: no lambda", f"lambda found in parameters {lambdas}"))
    else:
        results.append(ok("pipeline: no lambda"))
    cleaners = [
        v.func for v in params.values()
        if v.__class__.__name__ == "FunctionTransformer" and v.func is not None
    ]  # fmt: skip
    named = [f for f in cleaners if (f.__module__, f.__name__) == ("common.preprocessing", "clean_education")]
    if named:
        results.append(ok("pipeline: cleaning step", "common.preprocessing.clean_education"))
    else:
        found = [f"{f.__module__}.{f.__name__}" for f in cleaners]
        results.append(fail("pipeline: cleaning step",
                            f"no FunctionTransformer on common.preprocessing.clean_education (found {found})"))  # fmt: skip
    weights = {k: v for k, v in params.items() if k.endswith("class_weight") and v is not None}
    if weights:
        results.append(fail("pipeline: no class_weight", f"class_weight set: {weights} (decision #14)"))
    else:
        results.append(ok("pipeline: no class_weight"))
    return results


# --- 3. prediction ---------------------------------------------------------------------------


def check_prediction(model) -> list[Result]:
    results = []
    frame = typed_frame([CONTRACT_EXAMPLE])
    try:
        proba = np.asarray(model.predict_proba(frame))
    except Exception as exc:  # noqa: BLE001 - any failure of the model is a failed check
        return [fail("prediction: contract example", f"predict_proba raised {type(exc).__name__}: {exc}")]
    if proba.shape != (1, 2) or not np.isfinite(proba).all():
        return [fail("prediction: contract example", f"shape {proba.shape}, finite={np.isfinite(proba).all()}")]
    p = float(proba[0, 1])
    if not 0.0 <= p <= 1.0 or abs(float(proba[0].sum()) - 1.0) > 1e-9:
        return [fail("prediction: contract example", f"probabilities {proba[0].tolist()} are not a distribution")]
    results.append(ok("prediction: contract example", f"shape (1, 2), default_probability = {p:.6f}"))
    scores = {}
    for education in (4, 0, 5, 6):
        row = {**CONTRACT_EXAMPLE, "EDUCATION": education}
        scores[education] = float(np.asarray(model.predict_proba(typed_frame([row])))[0, 1])
    if all(abs(scores[e] - scores[4]) <= 1e-12 for e in (0, 5, 6)):
        results.append(ok("prediction: EDUCATION 0/5/6 = 4", f"score {scores[4]:.6f} for all four"))
    else:
        shown = ", ".join(f"{e}: {s:.6f}" for e, s in scores.items())
        results.append(fail("prediction: EDUCATION 0/5/6 = 4", f"scores differ ({shown})"))
    return results


# --- 4. artifact files -----------------------------------------------------------------------


def check_reference_file(text: str) -> Result:
    name = "artifact: reference_distribution.json"
    try:
        reference = json.loads(text)
        check_reference(reference)
    except (ValueError, KeyError, TypeError, ReferenceDistributionError) as exc:
        return fail(name, f"invalid ({type(exc).__name__}: {exc})")
    return ok(name, f"21 features, proportions sum to 1, n_rows = {reference.get('n_rows')}")


def check_artifact_files(fetch, legacy: bool) -> list[Result]:
    """`fetch(file_name)` returns the text of the file or raises (file absent / not readable).

    legacy = the version predates the files (dummy model, versions made before steps 6 and 7):
    their absence is EXPECTED and reported as INFO, not as an error.
    """
    results = []
    for file_name in ("model_card.md", "reference_distribution.json"):
        name = f"artifact: {file_name}"
        try:
            text = fetch(file_name)
        except Exception as exc:  # noqa: BLE001 - MLflow raises several types for a missing file
            message = f"not downloadable ({type(exc).__name__})"
            results.append(info(name, f"{message}: expected for this version (legacy)") if legacy
                           else fail(name, f"{message}: {exc}"))  # fmt: skip
            continue
        if file_name == "reference_distribution.json":
            results.append(check_reference_file(text))
        elif text.strip():
            results.append(ok(name, f"{len(text.encode('utf-8'))} bytes"))
        else:
            results.append(fail(name, "file is empty"))
    return results


# --- 5. tags and parameters --------------------------------------------------------------------


def check_tags(tags: dict, legacy: bool) -> list[Result]:
    if legacy:
        return [info("tags", f"legacy version, gate tags not required (dummy={tags.get('dummy')}, "
                             f"contract_version={tags.get('contract_version')})")]  # fmt: skip
    results = []
    status = tags.get("gate_status")
    results.append(ok("tag gate_status", "passed") if status == "passed"
                   else fail("tag gate_status", f"expected 'passed', got {status!r}"))  # fmt: skip
    version = tags.get("contract_version")
    results.append(ok("tag contract_version", version) if version
                   else fail("tag contract_version", "missing"))  # fmt: skip
    sha = tags.get("test_set_sha256")
    if sha and sha != "unavailable":
        results.append(ok("tag test_set_sha256", sha))
    else:
        results.append(fail("tag test_set_sha256", f"missing or 'unavailable' ({sha!r})"))
    return results


def check_threshold_params(params: dict, thresholds: dict, legacy: bool) -> Result:
    name = "params accept_below / reject_from"
    missing = [k for k in ("accept_below", "reject_from") if k not in params]
    if missing:
        text = f"missing in the run: {missing}"
        return info(name, text + " (legacy version)") if legacy else fail(name, text)
    diffs = [f"{k}: run {float(params[k]):.6f} vs configs/thresholds.yaml {float(thresholds[k]):.6f}"
             for k in ("accept_below", "reject_from")
             if abs(float(params[k]) - float(thresholds[k])) > 1e-12]  # fmt: skip
    if diffs:
        return warn(name, "the API would apply other thresholds than the training did: " + "; ".join(diffs))
    return ok(name, f"{float(params['accept_below']):.6f} / {float(params['reject_from']):.6f} = configs/thresholds.yaml")


# --- 6. recorded environment (version-skew) ----------------------------------------------------


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(text: str) -> dict[str, str | None]:
    """name -> pinned version ('==' only), None when the line is not an exact pin."""
    pins = {}
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(==\s*([^\s;]+))?", line)
        if match:
            pins[normalise(match.group(1))] = match.group(3)
    return pins


def check_environment(recorded_text: str, recorded_python: str | None, repo_text: str,
                      repo_python: str) -> list[Result]:  # fmt: skip
    """Recorded model environment (requirements.txt, MLmodel) against the repo's requirements.txt."""
    recorded, repo = parse_requirements(recorded_text), parse_requirements(repo_text)
    results = []
    for package in ENV_PACKAGES:
        name = f"environment: {package}"
        want = repo.get(package)
        keys = [package] + (["mlflow-skinny"] if package == "mlflow" else [])
        got = next((recorded[k] for k in keys if k in recorded), "<absent>")
        if got == "<absent>":
            text = "not recorded in the model's requirements"
            results.append(warn(name, text + f" (repo pins {want}; the API image must have it)")
                           if package == "skops" else fail(name, text))  # fmt: skip
        elif got != want:
            results.append(fail(name, f"version-skew: model recorded {got}, requirements.txt pins {want}"))
        else:
            results.append(ok(name, f"{got} (= requirements.txt)"))
    name = "environment: python"
    if not recorded_python:
        results.append(fail(name, "python version not found in the MLmodel file"))
    elif recorded_python == repo_python or recorded_python.startswith(repo_python + "."):
        results.append(ok(name, f"{recorded_python} (repo: {repo_python})"))
    else:
        results.append(fail(name, f"version-skew: model recorded {recorded_python}, repo uses {repo_python}"))
    return results


def recorded_python_version(mlmodel_text: str) -> str | None:
    flavors = (yaml.safe_load(mlmodel_text) or {}).get("flavors", {})
    return flavors.get("python_function", {}).get("python_version")


def check_runtime_environment(repo_text: str) -> Result:
    """Warns when THIS interpreter does not have the versions of requirements.txt."""
    repo = parse_requirements(repo_text)
    diffs = []
    for package in ENV_PACKAGES:
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = "<not installed>"
        if installed != repo.get(package):
            diffs.append(f"{package} {installed} (requirements.txt: {repo.get(package)})")
    if diffs:
        return warn("runtime environment of this script", "differs from requirements.txt: " + "; ".join(diffs))
    return ok("runtime environment of this script", "matches requirements.txt")


# --- 7. fresh process --------------------------------------------------------------------------

FRESH_SCRIPT = textwrap.dedent(
    """
    import sys
    import mlflow, mlflow.sklearn
    import pandas as pd
    mlflow.set_tracking_uri(sys.argv[1])
    row = {example}
    ints = {ints}
    X = pd.DataFrame([row]).astype({{c: "int64" for c in ints}})
    model = mlflow.sklearn.load_model(sys.argv[2])
    proba = model.predict_proba(X)
    assert proba.shape == (1, 2), proba.shape
    import common
    print("fresh-process-ok", common.__file__, "p_default=%.6f" % proba[0, 1])
    """
)


def check_fresh_process(tracking_uri: str, model_uri: str, expected_p: float | None) -> Result:
    """Load the model in a NEW process where only a copy of common/ is importable (like the image)."""
    name = "fresh process (only common/ importable)"
    code = FRESH_SCRIPT.format(example=repr(CONTRACT_EXAMPLE), ints=repr(INT_FEATURES))
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(ROOT / "common", Path(folder) / "common")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run([sys.executable, "-c", code, tracking_uri, model_uri],
                              cwd=folder, env=env, capture_output=True, text=True, check=False)  # fmt: skip
    if done.returncode != 0 or "fresh-process-ok" not in done.stdout:
        return fail(name, f"loading failed: {(done.stderr or done.stdout).strip()[-400:]}")
    match = re.search(r"p_default=([0-9.]+)", done.stdout)
    p = float(match.group(1)) if match else float("nan")
    if expected_p is not None and abs(p - expected_p) > 1e-6:
        return fail(name, f"fresh process gives {p:.6f} but this process gives {expected_p:.6f}")
    return ok(name, f"loaded and predicted in a clean process, p_default = {p:.6f}")


# --- 8. static check of serving/init_db.sql ------------------------------------------------------


def expected_prediction_columns() -> list[tuple[str, str]]:
    features = [(c, "INTEGER" if c in INT_FEATURES else "REAL") for c in FEATURE_COLUMNS]
    return [("request_id", "TEXT"), ("timestamp", "TEXT"), *features,
            ("default_probability", "REAL"), ("decision", "TEXT"), ("model_version", "TEXT")]  # fmt: skip


def parse_predictions_columns(sql_text: str) -> list[tuple[str, str]] | None:
    """(name, TYPE) of each column of CREATE TABLE ... predictions, in file order (None if absent)."""
    text = re.sub(r"--[^\n]*", "", sql_text)
    start = re.search(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?predictions\s*\(", text, re.IGNORECASE)
    if not start:
        return None
    depth, pieces, current = 1, [], []
    for char in text[start.end():]:
        depth += char == "("
        depth -= char == ")"
        if depth == 0:
            break
        if char == "," and depth == 1:
            pieces.append("".join(current))
            current = []
        else:
            current.append(char)
    pieces.append("".join(current))
    columns = []
    for piece in pieces:
        words = piece.split()
        if len(words) >= 2 and words[0].upper() not in {"PRIMARY", "FOREIGN", "CHECK", "UNIQUE", "CONSTRAINT"}:
            columns.append((words[0], words[1].upper()))
    return columns


def check_sql(sql_text: str) -> list[Result]:
    name = "sql: predictions table"
    columns = parse_predictions_columns(sql_text)
    if columns is None:
        return [fail(name, "no CREATE TABLE predictions found in the file")]
    results = []
    sensitive = [c for c, _ in columns if c.upper() in SENSITIVE_COLUMNS]
    if sensitive:
        results.append(fail("sql: no SEX / MARRIAGE", f"sensitive column(s) in predictions: {sensitive} (decision #38)"))
    else:
        results.append(ok("sql: no SEX / MARRIAGE"))
    expected = expected_prediction_columns()
    if [c for c, _ in columns] != [c for c, _ in expected]:
        got, want = [c for c, _ in columns], [c for c, _ in expected]
        first = next((i for i, (g, w) in enumerate(itertools.zip_longest(got, want)) if g != w), 0)
        results.append(fail(name, f"columns differ from the contract (section 6) at position {first + 1}: "
                                  f"file has {got[first:first + 1]}, contract has {want[first:first + 1]}"))  # fmt: skip
        return results
    wrong = [f"{c}: {t} instead of {e}" for (c, t), (_, e) in zip(columns, expected, strict=True) if t != e]
    if wrong:
        results.append(fail(name, "column types differ from the contract: " + "; ".join(wrong)))
    else:
        results.append(ok(name, f"{len(columns)} columns = request_id, timestamp, 21 features, "
                                "default_probability, decision, model_version; types as contract section 6"))  # fmt: skip
    return results


# --- main ----------------------------------------------------------------------------------------


def load_thresholds(path: Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {k: float(data[k]) for k in ("accept_below", "reject_from")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--alias", default="staging", choices=["staging", "production"])
    parser.add_argument("--version", type=int, default=None,
                        help="check this version number instead of an alias (step 9, e.g. after a "
                        "rollback); the thresholds stored in its run are compared with --thresholds")  # fmt: skip
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--sql", type=Path, help="serving/init_db.sql, read as a TEXT file")
    parser.add_argument("--legacy", action="store_true",
                        help="version made before steps 6/7 (e.g. v2, v3): missing files and gate tags are expected")  # fmt: skip
    parser.add_argument("--output", type=Path, help="also write the text report to this file")
    args = parser.parse_args(argv)

    import mlflow
    import mlflow.artifacts
    import mlflow.sklearn
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    target = f"version {args.version}" if args.version else f"alias '{args.alias}'"
    uri = f"models:/{MODEL_NAME}/{args.version}" if args.version else f"models:/{MODEL_NAME}@{args.alias}"
    results: list[Result] = []
    try:
        mv = (client.get_model_version(MODEL_NAME, str(args.version)) if args.version
              else client.get_model_version_by_alias(MODEL_NAME, args.alias))  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - nothing can be checked without the version
        results.append(fail("registry", f"{target} not readable at {args.tracking_uri}: {exc}"))
        return finish(results, uri, args.output)
    tags = dict(mv.tags or {})
    legacy = args.legacy or tags.get("dummy") == "true"
    title = f"Model contract check: {uri} = version {mv.version}" + (" (legacy)" if legacy else "")
    results.append(ok("registry", f"{target} -> version {mv.version}, tracking {args.tracking_uri}"))
    repo_text = REQUIREMENTS_PATH.read_text(encoding="utf-8")
    results.append(check_runtime_environment(repo_text))

    model, expected_p = None, None
    try:
        info_ = mlflow.models.get_model_info(uri)
        signature = info_.signature
        if signature is None or signature.inputs is None or signature.outputs is None:
            results.append(fail("signature", "no complete MLflow signature recorded"))
        else:
            results.append(check_signature(signature.inputs.to_dict(), signature.outputs.to_dict()))
        model = mlflow.sklearn.load_model(uri)
    except Exception as exc:  # noqa: BLE001
        results.append(fail("load", f"mlflow.sklearn.load_model({uri}) failed: {type(exc).__name__}: {exc}"))
    if model is not None:
        results += check_pipeline(model)
        prediction = check_prediction(model)
        results += prediction
        if prediction[0].status == OK:
            expected_p = float(np.asarray(model.predict_proba(typed_frame([CONTRACT_EXAMPLE])))[0, 1])

    with tempfile.TemporaryDirectory() as folder:
        def download(path: str) -> str:
            local = mlflow.artifacts.download_artifacts(artifact_uri=f"{uri}/{path}", dst_path=folder)
            return Path(local).read_text(encoding="utf-8")

        results += check_artifact_files(download, legacy)
        try:
            python_version = recorded_python_version(download("MLmodel"))
            results += check_environment(download("requirements.txt"), python_version, repo_text,
                                         PYTHON_VERSION_PATH.read_text(encoding="utf-8").strip())  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            results.append(fail("environment", f"cannot read MLmodel / requirements.txt of the version: {exc}"))

    results += check_tags(tags, legacy)
    run_id = tags.get("run_id") or mv.run_id
    try:
        params = client.get_run(run_id).data.params
    except Exception as exc:  # noqa: BLE001
        results.append(fail("params", f"run {run_id} not readable: {exc}"))
    else:
        results.append(check_threshold_params(params, load_thresholds(args.thresholds), legacy))
    results.append(check_fresh_process(args.tracking_uri, uri, expected_p))
    if args.sql:
        results += check_sql(args.sql.read_text(encoding="utf-8"))
    return finish(results, title, args.output)


def finish(results: list[Result], title: str, output: Path | None) -> int:
    text = render(results, title)
    print(text)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text + "\n", encoding="utf-8")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
