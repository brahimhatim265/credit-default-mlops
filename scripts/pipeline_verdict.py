"""Print the verdict of the quality gate after `dvc repro` (used by `make pipeline`).

Reads reports/gate_metrics.json (written by the DVC stage `gate`). Exit code: 0 the candidate
passed the gate; 1 it was REJECTED (the pipeline itself ran to the end); 2 no gate result.
"""

import json
import sys
from pathlib import Path

GATE_METRICS = Path("reports/gate_metrics.json")


def main(path: Path = GATE_METRICS) -> int:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print(f"ERROR: {path} not found or unreadable: the stage `gate` did not run.",
              file=sys.stderr)
        return 2
    passed = data["status"] == "passed"
    line = "=" * 64
    print(f"\n{line}\n  QUALITY GATE: {'PASSED' if passed else 'REJECTED'}\n{line}")
    for name, value in data["test_metrics"].items():
        print(f"  {name:24} {value:.6f}")
    for condition in data["conditions"]:
        measured = condition["measured"]
        shown = "-" if measured is None else f"{measured:.6f}"
        print(f"  [{condition['status']:7}] condition {condition['number']} "
              f"({condition['name']}): {shown}")
    if passed:
        print("The candidate may be promoted: make promote")
        return 0
    print("The candidate is REJECTED: nothing can be promoted (see reports/gate_report.md).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
