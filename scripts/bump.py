"""mltk version bump and doc-count refresh tool.

Subcommands:
  refresh              Recompute counts, re-render claim markers (claims.toml),
                       rewrite stale docs in-place, git-add changes.
  verify               Check counts and claim markers for drift, exit non-zero if
                       found (no writes). Used by CI.
  release <version>    Bump version + roll CHANGELOG + run refresh.
  release --dry-run <version>   Preview diff without writing.
  notes <version> [--out FILE]  Print the version's CHANGELOG section as
                       GitHub Release notes; exit 1 if it is missing or empty.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "mltk"
CLI_APP = SRC_ROOT / "cli" / "app.py"
MCP_SERVER = SRC_ROOT / "mcp" / "server.py"
SCANNERS_DIR = SRC_ROOT / "scan" / "scanners"
PYPROJECT = REPO_ROOT / "pyproject.toml"
CARGO_TOML = REPO_ROOT / "rust" / "Cargo.toml"
INIT_PY = SRC_ROOT / "__init__.py"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import claims  # noqa: E402
from generate_skill_index import (  # noqa: E402
    collect_assertions,
    collect_cli_commands,
    collect_cli_groups,
    collect_mcp_tools,
    collect_scanners,
    format_cli_summary,
)

# Files where the prose "v0.9.0" release claim should be updated.
# Deliberately excludes BACKLOG.md (has historical sprint refs like "S74: v0.9.0 release").
PROSE_VERSION_TARGETS: list[str] = [
    "README.md",
    "CLAUDE.md",
    "docs/index.md",
    "docs/guides/demo-script.md",
    "docs/guides/container-deployment.md",
    "charts/mltk/README.md",
]

COUNT_TARGETS: list[str] = [
    "README.md",
    "CLAUDE.md",
    "BACKLOG.md",
    "docs/index.md",
    "docs/roadmap.md",
    "docs/guides/demo-script.md",
    "docs/api/assertion-index.md",
    "docs/api/domain-overview.md",
    "docs/api/test-index.md",
    "docs/api/mcp-server.md",
    "docs/api/llm-judge.md",
    "docs/api/multimodal.md",
    "docs/api/multimodal-rl.md",
]

VERSION_TARGETS: list[str] = [
    "pyproject.toml",
    "rust/Cargo.toml",
    "src/mltk/__init__.py",
]

_VER_RE = re.compile(r'version\s*=\s*"(\d+\.\d+\.\d+)"')
_INIT_VER_RE = re.compile(r'__version__\s*=\s*"(\d+\.\d+\.\d+)"')
_VALID_VER = re.compile(r"^\d+\.\d+\.\d+$")
# Chart.yaml: only appVersion tracks the package; the chart's own `version:`
# is a separate chart-release number and is never touched here.
_CHART_APPVER_RE = re.compile(r'^(appVersion:\s*")\d+\.\d+\.\d+(")', re.MULTILINE)

_CHANGELOG_UNRELEASED = re.compile(
    r"^(##\s*\[Unreleased\]\s*)$", re.MULTILINE
)

_CHANGELOG_STUB = """\
## [Unreleased]

### Added

### Changed

### Fixed

"""

_CHANGELOG_SECTION_HEAD = re.compile(r"^## \[(?P<ver>[^\]]+)\]", re.MULTILINE)

_RELEASE_NOTES_FOOTER = """

---

- **PyPI:** `pip install mlspec=={ver}`
- **Docker:** `ghcr.io/liorrr/mltk:v{ver}` and `ghcr.io/liorrr/mltk:v{ver}-full`, \
mirrored to Docker Hub as `liorcohenil/mltk`
- **All releases:** [CHANGELOG.md](https://github.com/Liorrr/mltk/blob/master/CHANGELOG.md)
"""


@dataclass
class LiveCounts:
    assertions: int
    cli: int  # invocable leaf-path count (debug/legacy)
    cli_summary: str  # honest header, e.g. "19 top-level + 5 groups"
    mcp: int
    scanners: int
    tests: int
    version: str


class CollectionCountError(RuntimeError):
    """pytest did not report a clean collected-test count."""


_COLLECT_TIMEOUT = 300
# Anywhere in the output, not only on the count line: "ERROR tests/x.py",
# "Interrupted: 1 error during collection". Test ids ("tests/...::test_error")
# never start a line with "ERROR " or contain "during collection".
_COLLECTION_ERROR = re.compile(
    r"^ERROR\b|\b(?i:errors?\s+during\s+collection)\b", re.MULTILINE
)
_COUNT_LINE = re.compile(r"(\d[\d,]*)\s+(?:tests?\s+collected|selected)")


def get_test_count() -> int:
    """The number of tests pytest collects; raises CollectionCountError.

    Fails closed: a collection error, a timeout or output without a count line
    raises instead of guessing, because refresh would write the guess into
    every count target.
    """
    # Collect against THIS checkout's src/. Without it, a git worktree imports
    # the editable install's tree (another checkout), so test modules for code
    # that exists only here fail to import and the count silently drops.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO_ROOT / "src"), env.get("PYTHONPATH", "")) if p
    )
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q",
             str(REPO_ROOT / "tests")],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
            timeout=_COLLECT_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise CollectionCountError(
            f"pytest --collect-only did not finish within {_COLLECT_TIMEOUT}s"
        ) from exc
    except OSError as exc:
        raise CollectionCountError(f"could not run pytest: {exc}") from exc
    output = ((result.stdout or "") + (result.stderr or "")).strip()
    tail = "\n".join(output.splitlines()[-5:]) or "(no output)"
    if _COLLECTION_ERROR.search(output):
        raise CollectionCountError(
            f"pytest reported collection errors; the count would be partial:\n{tail}"
        )
    for line in reversed(output.splitlines()):
        m = _COUNT_LINE.search(line)
        if m:
            if re.search(r"\berrors?\b", line, re.IGNORECASE):
                raise CollectionCountError(
                    f"pytest reported collection errors; the count would be partial:\n{tail}"
                )
            return int(m.group(1).replace(",", ""))
    raise CollectionCountError(
        "pytest printed no collected-test count (is pytest installed for "
        f"{sys.executable}? install the dev extras):\n{tail}"
    )


def get_current_version() -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    m = _VER_RE.search(text)
    if not m:
        raise ValueError("Could not find version in pyproject.toml")
    return m.group(1)


_cached_test_count: int | None = None


def get_live_counts(*, skip_tests: bool = False) -> LiveCounts:
    global _cached_test_count
    grouped, total_assertions = collect_assertions(SRC_ROOT)
    cli_cmds = collect_cli_commands(CLI_APP)
    cli_groups = collect_cli_groups(CLI_APP)
    mcp_tools = collect_mcp_tools(MCP_SERVER)
    scanners = collect_scanners(SCANNERS_DIR)
    if skip_tests:
        _cached_test_count = _cached_test_count or 0
    if _cached_test_count is None:
        _cached_test_count = get_test_count()
    return LiveCounts(
        assertions=total_assertions,
        cli=len(cli_cmds),
        cli_summary=format_cli_summary(cli_cmds, cli_groups),
        mcp=len(mcp_tools),
        scanners=len(scanners),
        tests=_cached_test_count,
        version=get_current_version(),
    )


def _has_since_context(text: str, match_start: int) -> bool:
    """Return True if the 30 chars before match_start contain 'Since'."""
    prefix = text[max(0, match_start - 30): match_start]
    return "Since" in prefix


def _replace_counts_in_text(
    text: str, counts: LiveCounts, *, skip_tests: bool = False
) -> str:
    """Apply all count replacements to text, skipping Since: context.

    With ``skip_tests=True`` the test-count and test-badge patterns are
    left untouched — the collected-test total depends on which optional
    extras are installed, so CI verifies only the environment-independent
    AST-based counts (assertions/CLI/MCP/scanners).
    """

    # assertions: e.g. "224 assertions" or "224+ assertions"
    assertion_re = re.compile(r"\b(\d{3,4}\+?)\s+(assertions?)\b")
    def _replace_assertion(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return f"{counts.assertions} {m.group(2)}"
    text = assertion_re.sub(_replace_assertion, text)

    # tests badge: tests-3388%2B- ("tests | 3388+"). The number is the
    # collected count, not a pass count, so the legacy "%20passed" label is
    # rewritten away.
    badge_re = re.compile(r"tests-(\d[\d,]*)%2B(?:%20passed)?-")
    def _replace_badge(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return f"tests-{counts.tests}%2B-"
    if not skip_tests:
        text = badge_re.sub(_replace_badge, text)

    # tests: e.g. "4225+ tests" or "3,388+ tests"
    # Use negative lookbehind for digit/comma to avoid matching inside comma-formatted numbers
    test_re = re.compile(r"(?<![,\d])(\d{1,5}(?:,\d{3})*\+?)\s+(tests?)\b")
    def _replace_tests(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        raw = m.group(1).replace(",", "").rstrip("+")
        try:
            n = int(raw)
        except ValueError:
            return m.group(0)
        if n < 100:
            return m.group(0)
        return f"{counts.tests}+ {m.group(2)}"
    if not skip_tests:
        text = test_re.sub(_replace_tests, text)

    # scanners: e.g. "8 scanners"
    scanner_re = re.compile(r"\b(\d)\s+(scanners?)\b")
    def _replace_scanners(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return f"{counts.scanners} {m.group(2)}"
    text = scanner_re.sub(_replace_scanners, text)

    # MCP tools: e.g. "11 MCP tools"
    mcp_re = re.compile(r"\b(\d{1,2})\s+(MCP\s+tools?)\b")
    def _replace_mcp(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return f"{counts.mcp} {m.group(2)}"
    text = mcp_re.sub(_replace_mcp, text)

    # CLI: legacy "24 CLI commands" OR honest "19 top-level + 5 groups" forms
    cli_legacy_re = re.compile(r"\b(\d{1,3}\+?)\s+(CLI\s+commands?)\b")
    def _replace_cli_legacy(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return f"{counts.cli_summary} CLI"
    text = cli_legacy_re.sub(_replace_cli_legacy, text)

    cli_honest_re = re.compile(
        r"\b\d{1,3}\s+top-level\s+\+\s+\d+\s+groups(?:\s+CLI)?\b"
    )
    def _replace_cli_honest(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        # Preserve trailing " CLI" when present in match
        return (
            f"{counts.cli_summary} CLI"
            if m.group(0).rstrip().endswith("CLI")
            else counts.cli_summary
        )
    text = cli_honest_re.sub(_replace_cli_honest, text)

    return text


_BACKLOG_CURRENT_RE = re.compile(r"^## DONE \(S0-S\d+:.*$", re.MULTILINE)


def _replace_counts_in_target(
    rel: str, text: str, counts: LiveCounts, *, skip_tests: bool = False
) -> str:
    """Apply count replacements to one COUNT_TARGETS file.

    BACKLOG.md is mostly history: done items and older DONE buckets record the
    counts they shipped with ("all 8 scanners wired", "24 CLI commands total").
    Only its current-state line, the topmost ``## DONE (S0-SNN: ...)`` header,
    tracks live counts.
    """
    if rel != "BACKLOG.md":
        return _replace_counts_in_text(text, counts, skip_tests=skip_tests)
    m = _BACKLOG_CURRENT_RE.search(text)
    if not m:
        return text
    line = _replace_counts_in_text(m.group(0), counts, skip_tests=skip_tests)
    return text[:m.start()] + line + text[m.end():]


def _replace_version_in_text(
    text: str, old_ver: str, new_ver: str, file_rel: str
) -> str:
    """Replace version strings, skipping Since: context."""
    if file_rel == "src/mltk/__init__.py":
        def _sub_init(m: re.Match[str]) -> str:
            if _has_since_context(text, m.start()):
                return m.group(0)
            return m.group(0).replace(m.group(1), new_ver)
        return _INIT_VER_RE.sub(_sub_init, text)

    def _sub_ver(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return m.group(0).replace(m.group(1), new_ver)
    return _VER_RE.sub(_sub_ver, text)


_BACKLOG_HEADER_RE = re.compile(
    r"(## DONE \(S0-S\d+:.*?\))\s*—\s*v[\d.]+(?: / v[\d.]+ pending)?"
)


def _bump_chart_app_version(text: str, new_ver: str) -> str:
    """Set the Helm chart's ``appVersion`` (the default image is ``v`` + it)."""
    return _CHART_APPVER_RE.sub(rf"\g<1>{new_ver}\g<2>", text, count=1)


def _update_backlog_header(text: str, new_ver: str) -> str:
    """Replace the current (topmost) DONE header's version suffix.

    count=1 so only the most-recent ``## DONE (S0-SNN: ...) — vX.Y.Z`` bucket
    is bumped; historical DONE buckets keep the version they shipped at.
    """
    return _BACKLOG_HEADER_RE.sub(rf"\1 — v{new_ver}", text, count=1)


def _roll_changelog(text: str, new_ver: str) -> str:
    today = date.today().isoformat()
    new_header = f"## [{new_ver}] — {today}"
    replacement = f"{_CHANGELOG_STUB}{new_header}"
    result, n = _CHANGELOG_UNRELEASED.subn(replacement, text, count=1)
    if n == 0:
        raise ValueError("Could not find '## [Unreleased]' in CHANGELOG.md")
    return result


def _changelog_section(text: str, version: str) -> str:
    """Return the body of the ``## [version]`` CHANGELOG section.

    The body runs from the line after the heading to the next ``## [``
    heading (or the end of the file). Raises ValueError when the section is
    missing or holds only sub-headings, so a tag without release notes stops
    the Release workflow before anything is published.
    """
    heads = list(_CHANGELOG_SECTION_HEAD.finditer(text))
    for i, head in enumerate(heads):
        if head.group("ver") != version:
            continue
        line_end = text.find("\n", head.end())
        start = len(text) if line_end == -1 else line_end + 1
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[start:end].strip()
        entries = [
            line for line in body.splitlines() if line.strip() and not line.startswith("#")
        ]
        if not entries:
            raise ValueError(f"The '## [{version}]' section in CHANGELOG.md has no entries")
        return body
    raise ValueError(f"No '## [{version}]' section in CHANGELOG.md")


def _release_notes(text: str, version: str) -> str:
    """GitHub Release notes: the CHANGELOG section plus install pointers.

    *version* may be a tag name (``v1.2.3``) or a bare version.
    """
    ver = version.removeprefix("v")
    return _changelog_section(text, ver) + _RELEASE_NOTES_FOOTER.format(ver=ver)


def _replace_prose_version_in_text(text: str, old_ver: str, new_ver: str) -> str:
    """Replace prose 'v0.9.0' references, skipping Since: context."""
    pattern = re.compile(r"v" + re.escape(old_ver))

    def _sub(m: re.Match[str]) -> str:
        if _has_since_context(text, m.start()):
            return m.group(0)
        return f"v{new_ver}"

    return pattern.sub(_sub, text)


def _unified_diff(path: Path, old: str, new: str) -> str:
    try:
        rel = path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = path.as_posix()
    lines = list(difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{rel}",
        tofile=f"b/{rel}",
    ))
    return "".join(lines)


def _print_utf8(text: str) -> None:
    """Print text to stdout, forcing UTF-8 on Windows to avoid cp1252 errors."""
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def _fetch(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def _bump_formula(text: str, url: str, sha256: str) -> str:
    stale_match = re.search(
        r"^  (?:version |revision |mirror |bottle do\b).*$",
        text,
        re.MULTILINE,
    )
    if stale_match:
        raise ValueError(
            f"formula needs a manual update for line: {stale_match.group(0).strip()}"
        )
    url_re = re.compile(r'^  url "[^"\r\n]*"', re.MULTILINE)
    sha_re = re.compile(r'^  sha256 "[^"\r\n]*"', re.MULTILINE)
    url_matches = list(url_re.finditer(text))
    sha_matches = list(sha_re.finditer(text))
    if len(url_matches) != 1:
        raise ValueError("formula must contain exactly one top-level url line")
    if len(sha_matches) != 1:
        raise ValueError("formula must contain exactly one top-level sha256 line")
    text = url_re.sub(lambda _m: f'  url "{url}"', text, count=1)
    return sha_re.sub(lambda _m: f'  sha256 "{sha256}"', text, count=1)


def _read_preserving_line_endings(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _write_preserving_line_endings(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def cmd_homebrew(version: str, *, tap: Path | None = None, dry_run: bool = False) -> int:
    version = version.removeprefix("v")
    if not _VALID_VER.match(version):
        print(f"error: invalid version format '{version}'. Expected X.Y.Z", file=sys.stderr)
        return 1

    tap = tap or REPO_ROOT.parent / "homebrew-mltk"
    formula = tap / "Formula" / "mltk.rb"
    if not formula.exists():
        print(
            f"error: formula not found: {formula} "
            "(pass --tap <dir> to point at your homebrew-mltk clone)",
            file=sys.stderr,
        )
        return 1

    try:
        original = _read_preserving_line_endings(formula)
    except OSError as exc:
        print(f"error: could not read formula: {exc}", file=sys.stderr)
        return 1

    metadata_url = f"https://pypi.org/pypi/mlspec/{version}/json"
    try:
        metadata = json.loads(_fetch(metadata_url).decode("utf-8"))
        sdists = [entry for entry in metadata["urls"] if entry.get("packagetype") == "sdist"]
        if len(sdists) != 1:
            raise ValueError(f"expected exactly one sdist, found {len(sdists)}")
        sdist = sdists[0]
        if sdist.get("yanked"):
            reason = sdist.get("yanked_reason") or "no reason provided"
            raise ValueError(f"version {version} is yanked: {reason}")
        sdist_url = sdist["url"]
        expected_sha256 = sdist["digests"]["sha256"]
        filename = posixpath.basename(unquote(urlsplit(sdist_url).path))
        expected_filename = f"mlspec-{version}.tar.gz"
        if filename != expected_filename:
            raise ValueError(f"sdist filename is '{filename}', expected '{expected_filename}'")
        sdist_bytes = _fetch(sdist_url)
        actual_sha256 = hashlib.sha256(sdist_bytes).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError("downloaded sdist sha256 does not match PyPI metadata")
        updated = _bump_formula(original, sdist_url, expected_sha256)
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: could not fetch PyPI data: {exc}", file=sys.stderr)
        return 1

    if updated == original:
        print(f"The formula is already at {version}.")
        return 0
    if dry_run:
        _print_utf8(_unified_diff(formula, original, updated))
        return 0

    _write_preserving_line_endings(formula, updated)
    print(f"Updated {formula} to {version}.")
    print(
        f"In the tap, create branch bump-{version} and commit: "
        f"chore: bump mltk formula to {version}"
    )
    print(
        "Open a pull request (never push to main: on a push, "
        "brew test-bot builds and tests nothing)."
    )
    print(
        "Read the brew test step output itself; a failed or skipped "
        "step still leaves the check green."
    )
    return 0


def _git_add(files: list[Path]) -> None:
    try:
        subprocess.run(
            ["git", "add"] + [str(f) for f in files],
            cwd=str(REPO_ROOT),
            capture_output=True,
        )
    except FileNotFoundError:
        pass


def cmd_refresh(dry_run: bool = False, counts: LiveCounts | None = None) -> list[Path]:
    """Rewrite stale count docs and claim markers. Returns the modified paths.

    Raises ClaimsError or CollectionCountError before writing anything.
    """
    # Validate the claim markers first, so a broken one stops the refresh
    # before any count target is written.
    claims.refresh(REPO_ROOT, dry_run=True)
    if counts is None:
        counts = get_live_counts()
    modified: list[Path] = []

    for rel in COUNT_TARGETS:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        original = path.read_text(encoding="utf-8")
        updated = _replace_counts_in_target(rel, original, counts)
        if updated != original:
            modified.append(path)
            if not dry_run:
                path.write_text(updated, encoding="utf-8")

    # Claim markers (claims.toml); raises ClaimsError and then writes nothing.
    for path in claims.refresh(REPO_ROOT, dry_run=dry_run):
        if path not in modified:
            modified.append(path)
    return modified


def cmd_verify(*, skip_tests: bool = False, today: date | None = None) -> int:
    counts = get_live_counts(skip_tests=skip_tests)
    drift: list[tuple[str, str, str]] = []

    for rel in COUNT_TARGETS:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        original = path.read_text(encoding="utf-8")
        updated = _replace_counts_in_target(rel, original, counts, skip_tests=skip_tests)
        if updated != original:
            diff = _unified_diff(path, original, updated)
            drift.append((rel, "", diff))

    claim_errors, claim_warnings = claims.verify(REPO_ROOT, today=today)
    for warning in claim_warnings:
        _print_utf8(f"WARNING: {warning}")
    if drift or claim_errors:
        for rel, _, diff in drift:
            _print_utf8(f"DRIFT: {rel}")
            _print_utf8(diff)
        for error in claim_errors:
            _print_utf8(f"CLAIM: {error}")
        return 1
    print("OK — all counts and claims current.")
    return 0


def cmd_release(new_ver: str, dry_run: bool) -> int:
    if not _VALID_VER.match(new_ver):
        print(f"ERROR: invalid version format '{new_ver}'. Expected X.Y.Z")
        return 1

    old_ver = get_current_version()
    counts = get_live_counts()
    counts.version = new_ver

    diffs: list[str] = []
    # Pending content per path. Steps read through it, so a later step (count
    # refresh) builds on an earlier one (BACKLOG header) instead of re-reading
    # the unchanged file from disk and overwriting it.
    writes: dict[Path, str] = {}

    def _read(path: Path) -> str:
        if path in writes:
            return writes[path]
        return path.read_text(encoding="utf-8")

    # Version file updates
    for rel in VERSION_TARGETS:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        original = _read(path)
        updated = _replace_version_in_text(original, old_ver, new_ver, rel)
        if updated != original:
            diffs.append(_unified_diff(path, original, updated))
            writes[path] = updated

    # Helm chart appVersion (tests/test_charts pins it to pyproject's version).
    # Resolved under REPO_ROOT at call time, like every other target, so a
    # caller that repoints REPO_ROOT never reads or diffs the real chart.
    chart_yaml = REPO_ROOT / "charts" / "mltk" / "Chart.yaml"
    if chart_yaml.exists():
        chart_orig = _read(chart_yaml)
        chart_new = _bump_chart_app_version(chart_orig, new_ver)
        if chart_new != chart_orig:
            diffs.append(_unified_diff(chart_yaml, chart_orig, chart_new))
            writes[chart_yaml] = chart_new

    # CHANGELOG roll
    changelog_orig = _read(CHANGELOG)
    try:
        changelog_new = _roll_changelog(changelog_orig, new_ver)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    if changelog_new != changelog_orig:
        diffs.append(_unified_diff(CHANGELOG, changelog_orig, changelog_new))
        writes[CHANGELOG] = changelog_new

    # BACKLOG DONE header version
    backlog_path = REPO_ROOT / "BACKLOG.md"
    if backlog_path.exists():
        backlog_orig = _read(backlog_path)
        backlog_new = _update_backlog_header(backlog_orig, new_ver)
        if backlog_new != backlog_orig:
            diffs.append(_unified_diff(backlog_path, backlog_orig, backlog_new))
            writes[backlog_path] = backlog_new

    # Count refresh + prose version bump for doc targets
    count_modified_paths: list[Path] = []
    prose_ver_set = set(PROSE_VERSION_TARGETS)
    for rel in COUNT_TARGETS:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        original = _read(path)
        updated = _replace_counts_in_target(rel, original, counts)
        if rel in prose_ver_set:
            updated = _replace_prose_version_in_text(updated, old_ver, new_ver)
        if updated != original:
            diffs.append(_unified_diff(path, original, updated))
            writes[path] = updated
            count_modified_paths.append(path)

    # Prose-version targets that carry no counts (the loop above only walks
    # COUNT_TARGETS, so these were never bumped before).
    count_set = set(COUNT_TARGETS)
    for rel in PROSE_VERSION_TARGETS:
        if rel in count_set:
            continue
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        original = _read(path)
        updated = _replace_prose_version_in_text(original, old_ver, new_ver)
        if updated != original:
            diffs.append(_unified_diff(path, original, updated))
            writes[path] = updated

    if dry_run:
        for diff in diffs:
            _print_utf8(diff)
        return 0

    # Apply all writes
    all_changed: list[Path] = []
    for path, content in writes.items():
        path.write_text(content, encoding="utf-8")
        all_changed.append(path)

    _git_add(all_changed)

    changed_names = " ".join(p.relative_to(REPO_ROOT).as_posix() for p in all_changed)
    print(f"Refreshed: {changed_names}" if all_changed else "No changes needed.")
    print(f"Remember: git commit && git tag v{new_ver}")
    print(f"Once PyPI has published {new_ver}, run: python scripts/bump.py homebrew {new_ver}")
    return 0


def cmd_notes(version: str, out: Path | None = None) -> int:
    """Print or write the GitHub Release notes for *version*."""
    try:
        notes = _release_notes(CHANGELOG.read_text(encoding="utf-8"), version)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if out is None:
        _print_utf8(notes)
    else:
        out.write_text(notes, encoding="utf-8")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("refresh", help="Recompute counts and rewrite stale docs.")
    ver_p = sub.add_parser("verify", help="Check for drift without writing (CI mode).")
    ver_p.add_argument(
        "--skip-test-count",
        action="store_true",
        help="Skip the collected-test-count check (env-dependent); "
        "verify only AST-based counts.",
    )

    rel_p = sub.add_parser("release", help="Bump version, roll CHANGELOG, refresh counts.")
    rel_p.add_argument("version", help="New version e.g. 1.0.0")
    rel_p.add_argument("--dry-run", action="store_true", help="Preview diff without writing.")

    homebrew_p = sub.add_parser("homebrew", help="Bump the Homebrew tap formula to a PyPI release.")
    homebrew_p.add_argument("version", help="Version or tag, e.g. 1.0.0 or v1.0.0")
    homebrew_p.add_argument("--tap", type=Path, help="Homebrew tap directory.")
    homebrew_p.add_argument("--dry-run", action="store_true", help="Preview diff without writing.")

    notes_p = sub.add_parser("notes", help="Print a version's CHANGELOG section as release notes.")
    notes_p.add_argument("version", help="Version or tag, e.g. 1.0.0 or v1.0.0")
    notes_p.add_argument("--out", type=Path, help="Write the notes to this file.")

    args = parser.parse_args()
    try:
        _run(args)
    except CollectionCountError as exc:
        _print_utf8(f"error: cannot count the tests: {exc}")
        sys.exit(1)
    except claims.ClaimsError as exc:
        for error in exc.errors:
            _print_utf8(f"CLAIM: {error}")
        _print_utf8("error: claim markers not refreshed; nothing was written for them.")
        sys.exit(1)


def _run(args: argparse.Namespace) -> None:
    if args.cmd == "refresh":
        modified = cmd_refresh()
        if modified:
            _git_add(modified)
            names = " ".join(p.relative_to(REPO_ROOT).as_posix() for p in modified)
            print(f"Refreshed: {names}")
        else:
            print("No changes needed.")
        sys.exit(0)

    elif args.cmd == "verify":
        sys.exit(cmd_verify(skip_tests=args.skip_test_count))

    elif args.cmd == "release":
        sys.exit(cmd_release(args.version, args.dry_run))

    elif args.cmd == "notes":
        sys.exit(cmd_notes(args.version, args.out))

    elif args.cmd == "homebrew":
        sys.exit(cmd_homebrew(args.version, tap=args.tap, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
