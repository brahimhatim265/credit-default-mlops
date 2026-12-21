"""Read-only table of the Model Registry for credit_default_model (step 8 proof before/after).

Sets no alias and no tag. Used as a before/after proof of a release (and of a rollback, step 9).

    python -m scripts.show_registry --output evidence/step8/show_registry_before.txt

Step 9: --expect ASSERTION (repeatable) turns the table into a check; exit code 1 with one message
per difference between what is expected and what the registry holds. Assertions:
    production=5                       the alias points to version 5 (alias=none: alias absent)
    previous_production_version@5=4    tag of version 5 (tag@version=none: tag absent or empty)
    aliases@4=production,staging       exact set of aliases of version 4 (aliases@5=none: no alias)
    versions=5                         number of registered versions (non-promotion: unchanged)
    python -m scripts.show_registry --expect production=5 --expect previous_production_version@5=4
"""

import argparse
import contextlib
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

MODEL_NAME = "credit_default_model"
DEFAULT_TRACKING_URI = "http://localhost:5000"
TAG_COLUMNS = ("gate_status", "dummy", "previous_production_version", "git_commit", "contract_version")


def collect_rows(client, model_name: str = MODEL_NAME) -> list[dict]:
    """One dict per version, sorted by version number. Reads the registry only."""
    aliases: dict[str, set] = {}
    with contextlib.suppress(Exception):  # RegisteredModel.aliases: {alias: version}; else per-version
        for alias, version in (client.get_registered_model(model_name).aliases or {}).items():
            aliases.setdefault(str(version), set()).add(alias)
    rows = []
    for mv in client.search_model_versions(f"name='{model_name}'"):
        version = str(mv.version)
        aliases.setdefault(version, set()).update(getattr(mv, "aliases", None) or [])
        tags = dict(mv.tags or {})
        created = getattr(mv, "creation_timestamp", None)
        rows.append({
            "version": version,
            "aliases": sorted(aliases[version]),
            "run_id": tags.get("run_id") or mv.run_id or "",
            "tags": {key: tags.get(key, "") for key in TAG_COLUMNS},
            "all_tags": tags,
            "created": datetime.fromtimestamp(created / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S")
            if created else "",
        })  # fmt: skip
    return sorted(rows, key=lambda r: int(r["version"]))


ALIAS_NAMES = ("production", "staging")


def parse_expectation(text: str) -> tuple[str, str | None, str]:
    """'production=5' -> ('production', None, '5'); 'tag@5=4' -> ('tag', '5', '4')."""
    left, separator, value = text.partition("=")
    if not separator or not left.strip():
        raise ValueError(f"assertion {text!r}: expected KEY=VALUE, KEY@VERSION=VALUE")
    key, _, version = left.strip().partition("@")
    if "@" in left and not version:
        raise ValueError(f"assertion {text!r}: version missing after '@'")
    return key, version or None, value.strip()


def check_expectations(rows: list[dict], expectations: list[str]) -> list[str]:
    """One message per assertion that does not hold (empty list: the registry is as expected)."""
    by_version = {r["version"]: r for r in rows}
    problems = []
    for text in expectations:
        try:
            key, version, value = parse_expectation(text)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        absent = value.lower() in ("none", "-", "")
        if key == "versions" and version is None:
            observed = str(len(rows))
            ok = observed == value
        elif key in ALIAS_NAMES and version is None:
            holders = [r["version"] for r in rows if key in r["aliases"]]
            observed = ",".join(holders) or "none"
            ok = (not holders) if absent else holders == [value]
        elif key == "aliases" and version is not None:
            if version not in by_version:
                problems.append(f"{text}: version {version} does not exist")
                continue
            observed = ",".join(by_version[version]["aliases"]) or "none"
            expected = set() if absent else {a.strip() for a in value.split(",")}
            ok = set(by_version[version]["aliases"]) == expected
        elif version is not None:
            if version not in by_version:
                problems.append(f"{text}: version {version} does not exist")
                continue
            observed = by_version[version]["all_tags"].get(key, "") or "none"
            ok = (observed == "none") if absent else observed == value
        else:
            problems.append(f"{text}: unknown assertion (alias, tag@version, aliases@version, versions)")
            continue
        if not ok:
            problems.append(f"{text}: expected {value!r}, registry holds {observed!r}")
    return problems


def format_table(rows: list[dict], tracking_uri: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    header = ["version", "aliases", "run_id", *TAG_COLUMNS, "created (UTC)"]
    body = [
        [r["version"], ",".join(r["aliases"]) or "-", r["run_id"] or "-",
         *[(r["tags"][k][:10] if k == "git_commit" else r["tags"][k]) or "-" for k in TAG_COLUMNS],
         r["created"] or "-"]
        for r in rows
    ]  # fmt: skip
    widths = [max(len(str(line[i])) for line in [header, *body]) for i in range(len(header))]

    def line(cells):
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths, strict=True)).rstrip()

    out = [f"Registry of {MODEL_NAME} at {tracking_uri} ({now.strftime('%Y-%m-%d %H:%M:%S')} UTC)",
           "", line(header), line(["-" * w for w in widths]), *[line(b) for b in body]]  # fmt: skip
    if not rows:
        out.append("(no version registered)")
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    parser.add_argument("--output", type=Path, help="also write the table to this file")
    parser.add_argument("--expect", action="append", default=[], metavar="ASSERTION",
                        help="assertion on the registry (repeatable), see the module docstring")  # fmt: skip
    args = parser.parse_args(argv)

    from mlflow import MlflowClient

    try:
        rows = collect_rows(MlflowClient(tracking_uri=args.tracking_uri))
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot read the registry at {args.tracking_uri}: {exc}", file=sys.stderr)
        return 1
    text = format_table(rows, args.tracking_uri)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if args.expect:
        problems = check_expectations(rows, args.expect)
        report = [f"REGISTRY CHECK: {'FAILED' if problems else 'PASSED'}, {len(args.expect)} assertion(s)"]
        report += [f"  - {p}" for p in problems] if problems else [f"  ok: {e}" for e in args.expect]
        print("\n".join(report), file=sys.stderr if problems else sys.stdout)
        if args.output:
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(report) + "\n")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
