"""Append-only ledger of agent work on pull requests: who implemented, reviewed and fixed.

Each row is one JSON object in a monthly JSONL file under ``$MLTK_LEDGER_DIR``.
The ledger is opt-in and local: when the variable is unset, or names a directory
that does not exist, every command is a no-op that exits 0. The directory is never
created here, so CI and contributors without a ledger are unaffected.

Row kinds:
  run             one implementer, reviewer or fixer pass on a PR
  pr_open         written by ``preflight.py open`` once the gate has passed
  routing_change  a change to who does which role; requires a ``reason``

Usage:
    python scripts/agent_ledger.py append --kind run --role reviewer --tool codex \\
        --pr 56 --sha dff79b3 --raised 2 --confirmed 2 --rejected 0 --tests-ran yes
    python scripts/agent_ledger.py append --json row.json   # one row or a list
    python scripts/agent_ledger.py report [--since 2026-12-01]
    python scripts/agent_ledger.py validate
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ENV = "MLTK_LEDGER_DIR"
SCHEMA = 1
KINDS = {"run", "pr_open", "routing_change"}
ROLES = {"implementer", "reviewer", "fixer"}
SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SHA = re.compile(r"^[0-9a-f]{7,40}$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FIELDS = {
    "schema", "kind", "date", "recorded_at", "pr", "sha", "role", "tool", "model",
    "findings", "tests_ran", "wall_seconds", "failure", "usage", "check_worker",
    "backfilled", "source", "reason", "change", "note", "url",
}


class LedgerError(ValueError):
    """A row that does not match the ledger schema."""


def ledger_dir(environ: dict[str, str] | None = None) -> Path | None:
    """Return the ledger directory, or None when the ledger is disabled."""
    value = (os.environ if environ is None else environ).get(ENV, "").strip()
    if not value:
        return None
    try:
        path = Path(value).expanduser()
    except RuntimeError:  # "~user" for an unknown user: no such directory
        return None
    return path if path.is_dir() else None


def _require(row: dict[str, Any], name: str) -> Any:
    if row.get(name) in (None, ""):
        raise LedgerError(f"{row.get('kind', 'row')} row requires {name!r}")
    return row[name]


def _optional_int(row: dict[str, Any], name: str) -> None:
    value = row.get(name)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise LedgerError(f"{name!r} must be a non-negative integer or null")


def validate(row: dict[str, Any]) -> dict[str, Any]:
    """Check one row and return it; raise LedgerError on the first problem."""
    if not isinstance(row, dict):
        raise LedgerError("a row must be a JSON object")
    unknown = set(row) - FIELDS
    if unknown:
        raise LedgerError(f"unknown fields: {sorted(unknown)}")
    if row.get("schema") != SCHEMA:
        raise LedgerError(f"schema must be {SCHEMA}")
    kind = _require(row, "kind")
    if not isinstance(kind, str) or kind not in KINDS:
        raise LedgerError(f"kind must be one of {sorted(KINDS)}")
    date = _require(row, "date")
    if not isinstance(date, str) or not DATE.match(date):
        raise LedgerError("date must be YYYY-MM-DD")
    try:
        dt.date.fromisoformat(date)
    except ValueError as exc:
        raise LedgerError(f"date is not a real day: {date}") from exc
    recorded = _require(row, "recorded_at")
    try:
        dt.datetime.fromisoformat(str(recorded))
    except ValueError as exc:
        raise LedgerError("recorded_at must be an ISO timestamp") from exc
    _optional_int(row, "pr")
    sha = row.get("sha")
    if sha is not None and (not isinstance(sha, str) or not SHA.match(sha)):
        raise LedgerError("sha must be 7-40 lowercase hex characters or null")
    for name in ("tool", "failure"):
        value = row.get(name)
        if value is not None and (not isinstance(value, str) or not SLUG.match(value)):
            raise LedgerError(f"{name!r} must be a lowercase slug or null")
    for name in ("model", "usage", "source", "note", "url", "change", "reason"):
        if row.get(name) is not None and not isinstance(row[name], str):
            raise LedgerError(f"{name!r} must be text or null")
    for name in ("tests_ran", "backfilled"):
        if row.get(name) is not None and not isinstance(row[name], bool):
            raise LedgerError(f"{name!r} must be true, false or null")
    wall = row.get("wall_seconds")
    if wall is not None and (isinstance(wall, bool) or not isinstance(wall, (int, float))
                             or not math.isfinite(wall) or wall < 0):
        raise LedgerError("wall_seconds must be a finite non-negative number or null")
    if row.get("check_worker") not in (None, "pass", "fail"):
        raise LedgerError("check_worker must be 'pass', 'fail' or null")
    findings = row.get("findings")
    if findings is not None:
        if not isinstance(findings, dict) or set(findings) != {"raised", "confirmed", "rejected"}:
            raise LedgerError("findings must have exactly raised, confirmed and rejected")
        for name in ("raised", "confirmed", "rejected"):
            _optional_int(findings, name)
        known = [findings[name] for name in ("raised", "confirmed", "rejected")]
        if None not in known and known[1] + known[2] > known[0]:
            raise LedgerError("confirmed + rejected cannot exceed raised")
    role = row.get("role")
    if role is not None and (not isinstance(role, str) or role not in ROLES):
        raise LedgerError(f"role must be one of {sorted(ROLES)}")
    if kind == "run":
        _require(row, "role")
        _require(row, "tool")
        _require(row, "pr")
    elif kind == "pr_open":
        _require(row, "pr")
        _require(row, "sha")
    else:
        for name in ("change", "reason"):
            value = _require(row, name)
            if not isinstance(value, str) or not value.strip():
                raise LedgerError(f"{name!r} must be a non-blank string")
    return row


def new_row(**fields: Any) -> dict[str, Any]:
    """Build a row with schema, today's date and recorded_at filled in."""
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    row: dict[str, Any] = {"schema": SCHEMA, "date": now.date().isoformat(),
                           "recorded_at": now.isoformat(), "backfilled": False}
    row.update({key: value for key, value in fields.items() if value is not None})
    return row


def append_row(row: dict[str, Any], directory: Path | None = None) -> Path | None:
    """Validate and append one row. Return the file written, or None when disabled."""
    validate(row)
    directory = ledger_dir() if directory is None else directory
    if directory is None:
        return None
    target = directory / f"ledger-{row['date'][:7]}.jsonl"
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return target


def read_rows(directory: Path) -> list[dict[str, Any]]:
    """Read and validate every row; raise LedgerError naming the bad line."""
    rows = []
    for path in sorted(directory.glob("ledger-*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise LedgerError(f"{path.name}: not UTF-8 ({exc.reason} at byte {exc.start})") from exc
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(validate(json.loads(line)))
            except (json.JSONDecodeError, LedgerError) as exc:
                raise LedgerError(f"{path.name}:{number}: {exc}") from exc
    return rows


def summarize(rows: list[dict[str, Any]], since: str | None = None) -> dict[str, Any]:
    """Counts per kind, role and tool; review catch rate per tool; failure causes.

    ``failure: "none"`` records a clean run and is not counted as a cause.
    """
    rows = [row for row in rows if since is None or row["date"] >= since]
    runs = [row for row in rows if row["kind"] == "run"]
    catch: dict[str, dict[str, int]] = defaultdict(lambda: {"raised": 0, "confirmed": 0})
    for row in runs:
        findings = row.get("findings") or {}
        # A null count is unknown, not zero: such rows stay out of the rate.
        if (row["role"] == "reviewer" and findings.get("raised") is not None
                and findings.get("confirmed") is not None):
            catch[row["tool"]]["raised"] += findings["raised"]
            catch[row["tool"]]["confirmed"] += findings["confirmed"]
    dates = sorted(row["date"] for row in rows)
    return {
        "rows": len(rows),
        "first": dates[0] if dates else None,
        "last": dates[-1] if dates else None,
        "backfilled": sum(1 for row in rows if row.get("backfilled")),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "role_tool": dict(Counter(f"{row['role']}/{row['tool']}" for row in runs)),
        "tools": sorted({row["tool"] for row in runs}),
        "prs": sorted({row["pr"] for row in rows if row.get("pr") is not None}),
        "review_catch": {
            tool: {**counts, "rate": (round(counts["confirmed"] / counts["raised"], 3)
                                      if counts["raised"] else None)}
            for tool, counts in sorted(catch.items())
        },
        "failures": dict(Counter(row["failure"] for row in runs
                                 if row.get("failure") not in (None, "none"))),
        "check_worker": dict(Counter(row["check_worker"] for row in runs
                                     if row.get("check_worker"))),
    }


def _yes_no(value: str | None) -> bool | None:
    if value is None:
        return None
    if value.lower() in {"yes", "y", "true"}:
        return True
    if value.lower() in {"no", "n", "false"}:
        return False
    raise argparse.ArgumentTypeError("use yes or no")


def _rows_from_args(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.json:
        data = json.loads(Path(args.json).read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        if not all(isinstance(item, dict) for item in items):
            raise LedgerError("--json must hold a row object or a list of row objects")
        stamp = new_row()["recorded_at"]
        return [{"schema": SCHEMA, "recorded_at": stamp, **item} for item in items]
    counts = (args.raised, args.confirmed, args.rejected)
    findings = (None if all(value is None for value in counts) else
                dict(zip(("raised", "confirmed", "rejected"), counts, strict=True)))
    row = new_row(
        kind=args.kind, pr=args.pr, sha=args.sha, role=args.role, tool=args.tool,
        model=args.model, findings=findings, tests_ran=_yes_no(args.tests_ran),
        wall_seconds=args.wall_seconds, failure=args.failure, usage=args.usage,
        check_worker=args.check_worker, source=args.source, reason=args.reason,
        change=args.change, note=args.note, url=args.url,
    )
    if args.date:
        row["date"] = args.date
    if args.backfilled:
        row["backfilled"] = True
    return [row]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("append", help="Validate and append rows")
    add.add_argument("--json", help="File holding one row object or a list of rows")
    add.add_argument("--kind", choices=sorted(KINDS), default="run")
    add.add_argument("--date", help="Event date, YYYY-MM-DD (default: today, UTC)")
    add.add_argument("--pr", type=int)
    add.add_argument("--sha")
    add.add_argument("--role", choices=sorted(ROLES))
    add.add_argument("--tool")
    add.add_argument("--model")
    add.add_argument("--raised", type=int)
    add.add_argument("--confirmed", type=int)
    add.add_argument("--rejected", type=int)
    add.add_argument("--tests-ran", choices=["yes", "no"])
    add.add_argument("--wall-seconds", type=float)
    add.add_argument("--failure")
    add.add_argument("--usage")
    add.add_argument("--check-worker", choices=["pass", "fail"])
    add.add_argument("--source")
    add.add_argument("--reason")
    add.add_argument("--change")
    add.add_argument("--note")
    add.add_argument("--url")
    add.add_argument("--backfilled", action="store_true")
    report = sub.add_parser("report", help="Summarize the ledger as JSON")
    report.add_argument("--since", help="Only rows dated on or after YYYY-MM-DD")
    sub.add_parser("validate", help="Validate every stored row")
    args = parser.parse_args(argv)

    directory = ledger_dir()
    if directory is None:
        print(f"Ledger disabled: set {ENV} to an existing directory.", file=sys.stderr)
        return 0
    try:
        if args.command == "append":
            rows = [validate(row) for row in _rows_from_args(args)]
            for row in rows:
                append_row(row, directory)
            print(f"Appended {len(rows)} row(s) to {directory}")
        elif args.command == "report":
            print(json.dumps(summarize(read_rows(directory), args.since), indent=2))
        else:
            print(f"{len(read_rows(directory))} valid row(s) in {directory}")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, LedgerError,
            argparse.ArgumentTypeError) as exc:
        print(f"Ledger error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
