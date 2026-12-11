"""Read-only table of the Model Registry for credit_default_model (step 8 proof before/after).

Sets no alias and no tag. Used as a before/after proof of a release (and of a rollback, step 9).

    python -m scripts.show_registry --output evidence/step8/show_registry_before.txt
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
            "created": datetime.fromtimestamp(created / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S")
            if created else "",
        })  # fmt: skip
    return sorted(rows, key=lambda r: int(r["version"]))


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
    return 0


if __name__ == "__main__":
    sys.exit(main())
