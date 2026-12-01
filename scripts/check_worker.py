"""Check a delegated worker's output before it is accepted.

Fails when:
  * nothing changed against the base commit (an empty diff never passes);
  * a changed path, including either side of a rename and any untracked file,
    is outside the ``--owned`` globs;
  * a changed ``src/mltk/<pkg>/`` file has no ``tests/test_<pkg>/`` run in
    ``--tests-ran`` (top-level ``src/mltk/<name>.py`` needs ``tests/test_<name>``,
    ``src/mltk/__<name>__.py`` needs ``tests/regression``; ``tests`` covers all);
  * the worker report lacks the ``## Report:`` block from AGENTS.md, or its
    status is not ``done``.

The working tree is compared with the base, so uncommitted worker edits count.

Usage:
    python scripts/check_worker.py <base-sha> --owned 'src/mltk/scan/**' \\
        --owned 'tests/test_scan/**' --tests-ran tests/test_scan --report report.md
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REPORT_FIELDS = ("Status", "Changed", "Verification", "Cross-deps", "Notes")
STATUSES = {"done", "blocked", "partial"}


def glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob: ``**`` spans directories, ``*`` and ``?`` do not."""
    out = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(out) + r"\Z")


def normalize(path: str) -> str:
    text = path.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text.rstrip("/")


def outside_owned(paths: list[str], owned: list[str]) -> list[str]:
    patterns = [glob_regex(normalize(pattern)) for pattern in owned]
    return [path for path in paths if not any(p.match(path) for p in patterns)]


def required_tests(path: str) -> str | None:
    """The test location a changed source path must have run, or None."""
    parts = PurePosixPath(path).parts
    if len(parts) < 3 or parts[:2] != ("src", "mltk"):
        return None
    if len(parts) > 3:
        return f"tests/test_{parts[2]}/"
    name = PurePosixPath(parts[2])
    if name.suffix != ".py":
        return None
    if name.stem.startswith("__") and name.stem.endswith("__"):
        return "tests/regression"
    return f"tests/test_{name.stem.lstrip('_')}"


def covered(required: str, tests_ran: list[str]) -> bool:
    for entry in (normalize(item) for item in tests_ran):
        if entry == "tests":
            return True
        if required.endswith("/"):
            if entry == required.rstrip("/") or entry.startswith(required):
                return True
        elif entry == required or entry.startswith(required):
            # tests/test_rust covers tests/test_rust/ and tests/test_rust_bridge.py
            return True
    return False


def report_problems(text: str | None) -> list[str]:
    if text is None:
        return ["no worker report given (--report)"]
    # The last block is the worker's own; an earlier one may be an echoed template.
    matches = list(re.finditer(r"^## Report: *\S.*$", text, re.MULTILINE))
    if not matches:
        return ["worker report has no '## Report: <task>' block"]
    block = text[matches[-1].end():]
    problems = [f"report block is missing **{field}:**" for field in REPORT_FIELDS
                if not re.search(rf"^\*\*{re.escape(field)}:\*\*", block, re.MULTILINE)]
    # The status line holds one word only, so the unfilled template
    # ("done | blocked | partial") is not read as done.
    status = re.search(r"^\*\*Status:\*\*(.*)$", block, re.MULTILINE)
    if status:
        value = status.group(1).strip().rstrip(".").lower()
        if value not in STATUSES:
            problems.append(f"report status {value!r} is not one of {sorted(STATUSES)}")
        elif value != "done":
            problems.append(f"worker reported status {value!r}")
    return problems


def check(paths: list[str], owned: list[str], tests_ran: list[str],
          report: str | None) -> list[str]:
    """Return every problem found; an empty list means the worker output passes."""
    paths = sorted({normalize(path) for path in paths if normalize(path)})
    if not paths:
        return ["no changes against the base commit"]
    problems = [f"outside owned paths: {path}" for path in outside_owned(paths, owned)]
    needed = sorted({need for need in map(required_tests, paths) if need})
    problems += [f"no recorded test run for {need} (changed source needs it)"
                 for need in needed if not covered(need, tests_ran)]
    return problems + report_problems(report)


def changed_paths(base: str, cwd: Path = ROOT) -> list[str]:
    """Tracked changes (both sides of renames) plus untracked, non-ignored files."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout

    git("rev-parse", "--verify", f"{base}^{{commit}}")
    paths = []
    fields = git("diff", "--name-status", "-z", "-M", base).split("\0")
    index = 0
    while index < len(fields) and fields[index]:
        status = fields[index]
        count = 2 if status[:1] in {"R", "C"} else 1
        paths += fields[index + 1:index + 1 + count]
        index += 1 + count
    paths += [path for path in git("ls-files", "--others", "--exclude-standard", "-z")
              .split("\0") if path]
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base", help="Commit the worker started from")
    parser.add_argument("--owned", action="append", required=True,
                        help="Glob of paths the worker may change (repeatable)")
    parser.add_argument("--tests-ran", action="append", default=[],
                        help="Test path the gate ran on this output (repeatable)")
    parser.add_argument("--report", type=Path, help="The worker's final report file")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args(argv)
    try:
        paths = changed_paths(args.base)
        report = args.report.read_text(encoding="utf-8") if args.report else None
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"check_worker FAILED: {exc}", file=sys.stderr)
        return 2
    problems = check(paths, args.owned, args.tests_ran, report)
    if args.json:
        print(json.dumps({"result": "fail" if problems else "pass",
                          "paths": sorted(set(map(normalize, paths))),
                          "problems": problems}, indent=2))
    elif problems:
        print("check_worker: FAIL")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print(f"check_worker: PASS ({len(set(paths))} path(s))")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
