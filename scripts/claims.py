"""Doc numbers bound to their sources: claims.toml plus claim markers.

A number in README.md or docs/ that comes from a recorded benchmark run, or
from someone else's documentation, is written between two HTML comments:

    the fallback took <!-- claim:drift-fallback-list -->2.9 to 8.1<!-- /claim --> times as long

The comments are invisible on GitHub, PyPI and the docs site. The id names an
entry in claims.toml, which says where the value comes from and how to print
it. ``bump.py refresh`` rewrites every marker body from its entry and
``bump.py verify`` fails when one has drifted. ``check_claims.py`` accepts a
speed or comparison claim only inside a marker that is bound this way.

claims.toml:

    [results]                      # recorded runs, each named once
    bench = "benchmarks/results/<file>.json"

    [claim.<id>]
    kind = "results"
    results = "bench"              # a name from [results]
    path = "mltk.version"          # one value, by dotted key path, or ...
    rows = "sections.drift.comparisons"   # ... a list of rows,
    where = { input = "numpy", function = ["psi", "kl_divergence"] }
    field = "fallback_over_rust_median"   # one numeric field per row,
    agg = "range"                  # "min", "max" or "range"
    digits = 1                     # decimals; required for rows and floats
    format = "{min} to {max}"      # optional; fields: value, min, max, url, file

    [claim.<id>]
    kind = "dated_source"
    url = "https://..."
    checked = 2026-12-01           # a TOML date; expires after 180 days
    value = "..."
    format = "{value}"             # optional; fields: value, url, checked

Rounding: a single path value rounds to nearest. An aggregate rounds outward:
a minimum rounds down and a maximum up, so a stated range always contains
every measured value.

Markers: the opening and closing comments each sit on one line and do not
nest. Inside fenced code blocks and inline code spans they are plain text.
Indented (four-space) code blocks are not detected, because list continuation
lines look the same; write example markers in a fenced block or inline code. A
body may wrap across lines; it is compared with whitespace collapsed. Markers
are honoured only in README.md, charts/mltk/README.md and docs/ (outside
docs/research/), never in CHANGELOG.md or in Python files.
"""
from __future__ import annotations

import json
import math
import re
import string
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path, PurePosixPath

import tomllib

REGISTRY = "claims.toml"
RESULTS_DIR = "benchmarks/results"
BLOB_URL = "https://github.com/Liorrr/mltk/blob/master/"
MAX_AGE_DAYS = 180
WARN_AGE_DAYS = 150

RESULTS = "results"
DATED = "dated_source"

_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_OPEN = re.compile(r"<!--[ \t]*claim:(?P<id>[^\s>]*?)[ \t]*-->")
_CLOSE = re.compile(r"<!--[ \t]*/claim[ \t]*-->")
# Anything that looks like a claim delimiter. Each hit must be a well-formed
# opening or closing comment, so a typo or a delimiter split across lines is
# an error instead of a marker that is silently never checked.
_LOOSE = re.compile(r"<!--\s*/?\s*claim\b", re.IGNORECASE)
_FENCE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
_INLINE_CODE = re.compile(r"(?<!`)(?P<ticks>`+)(?!`).+?(?<!`)(?P=ticks)(?!`)")
_RESULTS_FILE = re.compile(rf"{RESULTS_DIR}/[\w.-]+\.json")

_COMMON_KEYS = {"kind", "format"}
_KEYS = {
    RESULTS: _COMMON_KEYS | {"results", "path", "rows", "where", "field", "agg", "digits"},
    DATED: _COMMON_KEYS | {"url", "checked", "value"},
}
_AGGS = ("min", "max", "range")


class ClaimsError(Exception):
    """One or more problems with claims.toml or the markers; one per line."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("\n".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Marker:
    id: str
    line: int  # 1-based line of the opening comment
    start: int  # offset of "<!--" of the opening comment
    body_start: int
    body_end: int
    end: int  # offset just past the closing comment
    body: str


@dataclass(frozen=True)
class Registry:
    results: dict[str, str]  # name -> repository-relative results file
    claims: dict[str, dict]  # id -> entry


def latest_date() -> date:
    """Today's date in the earliest time zone (UTC+14).

    A source checked "today" by someone east of the CI runner is not in the
    future, so the comparison uses the furthest-ahead calendar date on Earth.
    """
    return (datetime.now(timezone.utc) + timedelta(hours=14)).date()


def normalize(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

def is_marker_file(path: str) -> bool:
    """Return True for a repository-relative POSIX path whose markers count."""
    if path in {"README.md", "charts/mltk/README.md"}:
        return True
    parts = PurePosixPath(path).parts
    return (len(parts) >= 2 and parts[0] == "docs" and path.endswith(".md")
            and parts[1] != "research")


def marker_files(root: Path) -> list[str]:
    """README, the chart README and every published docs page, as POSIX paths.

    The filesystem, not git: mkdocs publishes whatever is under docs/.
    """
    found = [name for name in ("README.md", "charts/mltk/README.md") if (root / name).is_file()]
    docs = root / "docs"
    if docs.is_dir():
        found += [
            path.relative_to(root).as_posix() for path in docs.rglob("*.md")
            if path.is_file() and is_marker_file(path.relative_to(root).as_posix())
        ]
    return sorted(found)


def _code_ranges(text: str) -> list[tuple[int, int]]:
    """Fenced code blocks and one-line inline code spans: literal text, not markers."""
    ranges: list[tuple[int, int]] = []
    offset, opened, start = 0, "", 0
    for line in text.splitlines(keepends=True):
        match = _FENCE.match(line)
        if match:
            fence = match.group("fence")
            if not opened:
                opened, start = fence, offset
            elif fence[0] == opened[0] and len(fence) >= len(opened) and (
                not line[match.end():].strip()
            ):
                ranges.append((start, offset + len(line)))
                opened = ""
        elif not opened:
            ranges += [(offset + span.start(), offset + span.end())
                       for span in _INLINE_CODE.finditer(line)]
        offset += len(line)
    if opened:
        ranges.append((start, len(text)))
    return ranges


def parse(text: str) -> tuple[list[Marker], list[str]]:
    """Return the markers in ``text`` and any structural errors ("line N: ...")."""
    fenced = _code_ranges(text)

    def in_fence(position: int) -> bool:
        return any(start <= position < end for start, end in fenced)

    def line_of(position: int) -> int:
        return text.count("\n", 0, position) + 1

    markers: list[Marker] = []
    errors: list[str] = []
    current: re.Match[str] | None = None
    for loose in _LOOSE.finditer(text):
        at = loose.start()
        if in_fence(at):
            continue
        opening, closing = _OPEN.match(text, at), _CLOSE.match(text, at)
        if not opening and not closing:
            errors.append(f"line {line_of(at)}: malformed claim marker; write "
                          "<!-- claim:<id> --> and <!-- /claim -->, each on one line")
            continue
        if opening:
            if current is not None:
                errors.append(f"line {line_of(at)}: claim marker opened inside the one "
                              f"opened on line {line_of(current.start())} (markers do not nest)")
                continue
            if not _ID.fullmatch(opening.group("id")):
                errors.append(f"line {line_of(at)}: invalid claim id "
                              f"{opening.group('id')!r} (use lowercase letters, digits, '-')")
            current = opening
            continue
        if current is None:
            errors.append(f"line {line_of(at)}: <!-- /claim --> without an opening marker")
            continue
        assert closing is not None
        body = text[current.end():closing.start()]
        if "<!--" in body:
            errors.append(f"line {line_of(current.start())}: a claim body may not contain "
                          "another HTML comment")
        elif _ID.fullmatch(current.group("id")):
            markers.append(Marker(
                id=current.group("id"), line=line_of(current.start()), start=current.start(),
                body_start=current.end(), body_end=closing.start(), end=closing.end(),
                body=body,
            ))
        current = None
    if current is not None:
        errors.append(f"line {line_of(current.start())}: claim marker is never closed")
    return markers, errors


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _is_scalar(value: object) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _validate(claim_id: str, entry: object, results: dict[str, str]) -> list[str]:
    where = f"claim {claim_id!r}"
    if not isinstance(entry, dict):
        return [f"{where}: must be a table"]
    kind = entry.get("kind")
    if kind not in _KEYS:
        return [f"{where}: kind must be {RESULTS!r} or {DATED!r}, not {kind!r}"]
    errors = [f"{where}: unknown key {key!r}" for key in sorted(set(entry) - _KEYS[kind])]
    if "format" in entry and not isinstance(entry["format"], str):
        errors.append(f"{where}: format must be a string")
    if kind == DATED:
        url = entry.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            errors.append(f"{where}: url must be an https:// URL")
        checked = entry.get("checked")
        if not isinstance(checked, date) or isinstance(checked, datetime):
            errors.append(f"{where}: checked must be a date (checked = 2026-12-01)")
        if not isinstance(entry.get("value"), str) or not entry["value"].strip():
            errors.append(f"{where}: value must be a non-empty string")
        return errors

    if entry.get("results") not in results:
        errors.append(f"{where}: results must name an entry of [results] "
                      f"({', '.join(sorted(results)) or 'none defined'})")
    if isinstance(entry.get("format"), str):
        # Every number a results claim prints must come from the file, so the
        # literal text of its format holds no digits ("~{value}ms", not "~50ms").
        try:
            parts = list(string.Formatter().parse(entry["format"]))
        except ValueError as error:
            errors.append(f"{where}: format is not a valid format string ({error})")
        else:
            if any(char.isdigit() for literal, *_ in parts for char in literal):
                errors.append(f"{where}: the literal text of a results format may not "
                              "contain digits; numbers must come from the results file")
            if not any(name is not None for _, name, _, _ in parts):
                errors.append(f"{where}: format must use at least one field "
                              "({value}, {min}, {max}, {url} or {file})")
    has_path, has_rows = "path" in entry, "rows" in entry
    digits = entry.get("digits")
    if digits is not None and (not isinstance(digits, int) or isinstance(digits, bool)
                               or not 0 <= digits <= 6):
        errors.append(f"{where}: digits must be an integer from 0 to 6")
    if has_path and has_rows:
        errors.append(f"{where}: set path or rows, not both")
    elif has_path:
        if not isinstance(entry["path"], str) or not entry["path"]:
            errors.append(f"{where}: path must be a dotted key path")
        errors += [f"{where}: {key!r} needs rows, not path"
                   for key in ("where", "field", "agg") if key in entry]
    elif has_rows:
        if not isinstance(entry["rows"], str) or not entry["rows"]:
            errors.append(f"{where}: rows must be a dotted key path")
        if not isinstance(entry.get("field"), str) or not entry.get("field"):
            errors.append(f"{where}: rows needs a field")
        if entry.get("agg") not in _AGGS:
            errors.append(f"{where}: agg must be one of {', '.join(_AGGS)}")
        if digits is None:
            errors.append(f"{where}: rows needs digits")
        condition = entry.get("where", {})
        if not isinstance(condition, dict):
            errors.append(f"{where}: where must be a table")
        else:
            for key, value in condition.items():
                values = value if isinstance(value, list) else [value]
                if not values or not all(_is_scalar(item) or isinstance(item, bool)
                                         for item in values):
                    errors.append(f"{where}: where.{key} must be a value or a non-empty "
                                  "list of values")
    else:
        if "format" not in entry:
            errors.append(f"{where}: without path or rows, format is required "
                          "(it can use {url} and {file})")
        errors += [f"{where}: {key!r} needs rows" for key in ("where", "field", "agg")
                   if key in entry]
    return errors


def load(root: Path) -> Registry:
    """Read and validate claims.toml; a missing file is an empty registry."""
    path = root / REGISTRY
    if not path.is_file():
        return Registry({}, {})
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ClaimsError([f"{REGISTRY}: cannot be read ({error})"]) from error
    errors = [f"{REGISTRY}: unknown top-level key {key!r}"
              for key in sorted(set(data) - {"results", "claim"})]
    results = data.get("results", {})
    claims = data.get("claim", {})
    if not isinstance(results, dict) or not isinstance(claims, dict):
        raise ClaimsError(errors + [f"{REGISTRY}: [results] and [claim] must be tables"])
    for name, file in sorted(results.items()):
        if not isinstance(file, str) or not _RESULTS_FILE.fullmatch(file):
            errors.append(f"results {name!r}: must be a path like "
                          f"{RESULTS_DIR}/<file>.json, not {file!r}")
    for claim_id, entry in sorted(claims.items()):
        if not _ID.fullmatch(claim_id):
            errors.append(f"claim {claim_id!r}: invalid id (use lowercase letters, digits, '-')")
        errors += _validate(claim_id, entry, results)
    if errors:
        raise ClaimsError(errors)
    return Registry(dict(results), dict(claims))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _dig(data: object, dotted: str, claim_id: str, file: str) -> object:
    value = data
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ClaimsError([f"claim {claim_id!r}: key {dotted!r} not found in {file}"])
        value = value[key]
    return value


def _number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _round(value: float, digits: int, mode: str) -> str:
    quantum = Decimal(1).scaleb(-digits)
    return str(Decimal(repr(value)).quantize(quantum, rounding=mode))


def _load_json(root: Path, file: str, claim_id: str, cache: dict[str, object]) -> object:
    if file not in cache:
        path = root / file
        if not path.is_file():
            raise ClaimsError([f"claim {claim_id!r}: results file {file} does not exist"])
        try:
            cache[file] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise ClaimsError([f"claim {claim_id!r}: cannot read {file} ({error})"]) from error
    return cache[file]


def _results_fields(claim_id: str, entry: dict, registry: Registry, root: Path,
                    cache: dict[str, object]) -> tuple[dict[str, str], str]:
    file = registry.results[entry["results"]]
    fields = {"file": file, "url": BLOB_URL + file}
    digits = entry.get("digits")
    if "path" in entry:
        value = _dig(_load_json(root, file, claim_id, cache), entry["path"], claim_id, file)
        if isinstance(value, str):
            fields["value"] = value
        elif _number(value):
            if isinstance(value, float) and digits is None:
                raise ClaimsError([f"claim {claim_id!r}: {entry['path']} is a float; set digits"])
            fields["value"] = (_round(value, digits, ROUND_HALF_UP) if digits is not None
                               else str(value))
        else:
            raise ClaimsError([f"claim {claim_id!r}: {entry['path']} in {file} is not a "
                               "string or a finite number"])
        return fields, "{value}"
    if "rows" not in entry:
        return fields, ""

    rows = _dig(_load_json(root, file, claim_id, cache), entry["rows"], claim_id, file)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ClaimsError([f"claim {claim_id!r}: {entry['rows']} in {file} is not a list "
                           "of rows"])
    condition = {key: value if isinstance(value, list) else [value]
                 for key, value in entry.get("where", {}).items()}
    matched = [row for row in rows
               if all(key in row and row[key] in values for key, values in condition.items())]
    if not matched:
        raise ClaimsError([f"claim {claim_id!r}: no row of {entry['rows']} matches "
                           f"where {entry.get('where', {})}"])
    values = []
    for row in matched:
        value = row.get(entry["field"])
        if not _number(value):
            raise ClaimsError([f"claim {claim_id!r}: a matched row of {entry['rows']} has no "
                               f"finite number in {entry['field']!r} ({row!r:.120})"])
        values.append(value)
    low = _round(min(values), digits, ROUND_FLOOR)
    high = _round(max(values), digits, ROUND_CEILING)
    agg = entry["agg"]
    fields.update({"min": low, "max": high})
    if agg != "range":
        fields["value"] = low if agg == "min" else high
    return fields, "{min} to {max}" if agg == "range" else "{value}"


def render(claim_id: str, registry: Registry, root: Path,
           cache: dict[str, object] | None = None) -> str:
    """The text a marker with this id must hold; raises ClaimsError."""
    cache = {} if cache is None else cache
    entry = registry.claims.get(claim_id)
    if entry is None:
        raise ClaimsError([f"unknown claim id {claim_id!r} (not in {REGISTRY})"])
    if entry["kind"] == DATED:
        fields = {"value": entry["value"], "url": entry["url"],
                  "checked": entry["checked"].isoformat()}
        default = "{value}"
    else:
        fields, default = _results_fields(claim_id, entry, registry, root, cache)
    template = entry.get("format", default)
    try:
        text = template.format(**fields)
    except (KeyError, IndexError, ValueError) as error:
        raise ClaimsError([f"claim {claim_id!r}: format {template!r} cannot be filled "
                           f"from {sorted(fields)} ({error!r})"]) from error
    if not text.strip() or "\n" in text or "<!--" in text or "-->" in text or "|" in text:
        raise ClaimsError([f"claim {claim_id!r}: renders to {text!r}; a claim must be one "
                           "non-empty line without '|' or HTML comments"])
    return text


def age_problems(claim_id: str, entry: dict, today: date) -> tuple[list[str], list[str]]:
    """(errors, warnings) for a dated source's age on ``today``."""
    if entry["kind"] != DATED:
        return [], []
    age = (today - entry["checked"]).days
    where = f"claim {claim_id!r}: checked {entry['checked'].isoformat()}"
    if age < 0:
        return [f"{where} is in the future"], []
    if age > MAX_AGE_DAYS:
        return [f"{where} is {age} days old (limit {MAX_AGE_DAYS}); re-check the "
                "source and update checked"], []
    if age >= WARN_AGE_DAYS:
        return [], [f"{where} is {age} days old; it expires after {MAX_AGE_DAYS} days"]
    return [], []


def bound(root: Path, today: date | None = None) -> dict[str, tuple[str, str]]:
    """id -> (kind, rendered text) for every claim that renders and is in date.

    Fails closed: an invalid registry binds nothing.
    """
    today = today or latest_date()
    try:
        registry = load(root)
    except ClaimsError:
        return {}
    cache: dict[str, object] = {}
    result: dict[str, tuple[str, str]] = {}
    for claim_id, entry in registry.claims.items():
        try:
            text = render(claim_id, registry, root, cache)
        except ClaimsError:
            continue
        if not age_problems(claim_id, entry, today)[0]:
            result[claim_id] = (entry["kind"], text)
    return result


# ---------------------------------------------------------------------------
# refresh and verify
# ---------------------------------------------------------------------------

def _read(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _write(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def refresh(root: Path, *, dry_run: bool = False) -> list[Path]:
    """Rewrite every marker body from claims.toml; raises ClaimsError.

    Nothing is written when any file or entry has a problem, so a broken
    registry never leaves the docs half-refreshed.
    """
    registry = load(root)
    cache: dict[str, object] = {}
    rendered: dict[str, str] = {}
    errors: list[str] = []
    updates: dict[Path, str] = {}
    for rel in marker_files(root):
        path = root / rel
        text = _read(path)
        markers, problems = parse(text)
        errors += [f"{rel}: {problem}" for problem in problems]
        pieces, position = [], 0
        for marker in markers:
            if marker.id not in rendered:
                try:
                    rendered[marker.id] = render(marker.id, registry, root, cache)
                except ClaimsError as error:
                    errors += [f"{rel}:{marker.line}: {message}" for message in error.errors]
                    continue
            if normalize(marker.body) != rendered[marker.id]:
                pieces += [text[position:marker.body_start], rendered[marker.id]]
                position = marker.body_end
        if pieces:
            updates[path] = "".join(pieces) + text[position:]
    if errors:
        raise ClaimsError(errors)
    if not dry_run:
        for path, text in updates.items():
            _write(path, text)
    return sorted(updates)


def verify(root: Path, *, today: date | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for claims.toml and every marker."""
    today = today or latest_date()
    try:
        registry = load(root)
    except ClaimsError as error:
        return error.errors, []
    errors: list[str] = []
    warnings: list[str] = []
    cache: dict[str, object] = {}
    rendered: dict[str, str] = {}
    for claim_id, entry in sorted(registry.claims.items()):
        try:
            rendered[claim_id] = render(claim_id, registry, root, cache)
        except ClaimsError as error:
            errors += error.errors
        expired, warned = age_problems(claim_id, entry, today)
        errors += expired
        warnings += warned

    used: set[str] = set()
    for rel in marker_files(root):
        markers, problems = parse(_read(root / rel))
        errors += [f"{rel}: {problem}" for problem in problems]
        for marker in markers:
            used.add(marker.id)
            if marker.id not in registry.claims:
                errors.append(f"{rel}:{marker.line}: unknown claim id {marker.id!r} "
                              f"(not in {REGISTRY})")
            elif marker.id in rendered and normalize(marker.body) != rendered[marker.id]:
                errors.append(f"{rel}:{marker.line}: claim {marker.id!r} reads "
                              f"{normalize(marker.body)!r}, its source gives "
                              f"{rendered[marker.id]!r}; run python scripts/bump.py refresh")
    changelog = root / "CHANGELOG.md"
    if changelog.is_file():
        markers, problems = parse(_read(changelog))
        if markers or problems:
            errors.append("CHANGELOG.md: claim markers are not allowed in the changelog; "
                          "state the change without the number, or link the docs page")
    errors += [f"claim {claim_id!r}: no README or docs page uses it; remove the entry"
               for claim_id in sorted(set(registry.claims) - used)]
    return errors, warnings
