"""Fail on unbacked performance and comparison claims in published text.

Scope (tracked files only, so local runs match CI):
  README.md (also the PyPI long description), charts/mltk/README.md, every
  mkdocs-published docs/**/*.md except the gitignored docs/research/, the
  [Unreleased] section of CHANGELOG.md (it becomes the GitHub Release notes),
  and src/**/*.py plus demo/**/*.py (docstrings, comments, printed strings).
  Released CHANGELOG sections are a historical record and are not checked.

Rules:
  speed             "50x faster", "10-100x speedup", "faster than", "under a
                    second", "runs in 0 ms", "~14ms per pair", "from ~30s to
                    <5s", "took 2.9 to 8.0 times as long", "less time than",
                    and approximate timings in table cells ("~50ms").
  competitive       "no other ... tool", "competitors", "first-mover", "the
                    only ... library that ...", "<tool> cannot/lacks/does not".
  comparison-table  a Markdown table that sets another tool beside mltk, has a
                    "competitor" column, or gives another tool Yes/No verdicts.
  competitor-count  another tool named next to a count ("DeepEval has ~50
                    metrics").

How a claim passes:
  Only inside a claim marker bound to claims.toml (see scripts/claims.py):
      ... took <!-- claim:<id> -->2.9 to 8.1<!-- /claim --> times as long ...
  The marker's entry must render, its body must match the rendered text, and
  a dated source must not have expired. A flagged phrase passes when every
  number in it lies inside such a body, or when the whole phrase does.
  Speed claims accept a results or a dated_source entry; competitive claims,
  comparison tables and competitor counts accept only a dated_source entry.
  A comparison table passes when its caption (the paragraph directly after
  it) or every body row carries a bound dated_source marker.
  Markers count only in README.md, charts/mltk/README.md and docs/. In
  CHANGELOG.md and in Python files a flagged claim always fails: state the
  mechanism without the number, or point to the docs.

There is no exemption list and no inline opt-out. A false positive is fixed by
narrowing a rule, together with a test that the real claim of the same shape
still fails (scripts/tests/test_check_claims.py).
"""
from __future__ import annotations

import argparse
import bisect
import html
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims  # noqa: E402
from claims import latest_date  # noqa: E402,F401  (re-exported)

ROOT = Path(__file__).resolve().parents[1]

SPEED = "speed"
COMPETITIVE = "competitive"
TABLE = "comparison-table"
COUNT = "competitor-count"

# Other testing, evaluation and observability tools that the docs have compared
# mltk against. Case-sensitive on purpose: "Evidently" the tool, not the adverb;
# "HELM" the benchmark, not the Helm chart.
COMPETITORS = (
    "Great Expectations", "Deepchecks", "Evidently", "DeepEval", "Giskard",
    "Arize Phoenix", "Phoenix", "Promptfoo", "Garak", "RAGAS", "Ragas", "NannyML",
    "TruLens", "whylogs", "WhyLogs", "Whylogs", "Inspect AI", "Braintrust",
    "LangSmith", "HELM", "PyRIT", "DeepTeam", "Kolena", "Langfuse", "Datadog",
)
_NAMES = "|".join(re.escape(name) for name in sorted(COMPETITORS, key=len, reverse=True))
NAME = rf"\b(?:{_NAMES})\b"
_NAME_RE = re.compile(NAME)

_NOUN = (r"(?:tools?|toolkits?|frameworks?|librar(?:y|ies)|providers?|generators?"
         r"|platforms?|products?|packages?|solutions?)")
_UNITS = r"(?:µs|us|ms|milliseconds?|s|secs?|seconds?)"
_TIME_UNITS = r"(?:µs|us|ms|milliseconds?|s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?)"
_RANGE = r"(?:\s*(?:[-–]|to)\s*\d+(?:\.\d+)?)?"  # "2.9 to 8.0", "2-3"
_SERIES = (  # "2.9", "2.9 to 8.0", "4.1 to 8.1 and 4.8 to 5.7", "2, 3 or 4"
    rf"\d+(?:\.\d+)?{_RANGE}(?:(?:\s*,\s*|(?:\s*,)?\s+(?:and|or)\s+)\d+(?:\.\d+)?{_RANGE})*"
)

_SPEED_RULES = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(?<![\w.])\d+(?:\.\d+)?\s*(?:[-–]\s*\d+(?:\.\d+)?\s*)?[x×]\s*"
    r"(?:faster|quicker|slower|speed-?ups?)\b",
    # A range, or a series of them ("4.1 to 8.1 and 4.8 to 5.7 times as long"), is
    # part of the claim, so every one of its numbers must be bound.
    rf"\b{_SERIES}\s+times\s+(?:faster|quicker|slower)\b",
    # A measured ratio: "took 2.9 to 8.0 times as long as Rust". "Repeat 200 times"
    # and "appears 5 times in a row" are counts, not timings.
    rf"\b{_SERIES}\s+times\s+as\s+(?:long|fast|quick|slow)\b",
    r"\b(?:less|more)\s+time\s+than\b",
    r"\bspeed-?ups?\s+of\s+(?:up\s+to\s+)?~?\d",
    r"\b(?:faster|quicker|slower)\s+than\b",
    r"\bunder\s+a\s+second\b",
    r"\bsub-?second\b",
    r"\bfraction\s+of\s+a\s+second\b",
    r"\borders?\s+of\s+magnitude\s+(?:faster|quicker|slower)\b",
    r"\b(?:blazing(?:ly)?|lightning|super|ultra)[- ]fast\b",
    r"\b(?:significantly|much|dramatically|substantially|considerably|vastly|far|way)"
    r"\s+(?:faster|quicker|slower)\b",
    # "runs in 0 ms" states a timing; "must complete in < 100ms" sets a budget.
    rf"(?<!\bmust\s)(?<!\bshould\s)(?<!\bto\s)"
    rf"\b(?:runs?|takes?|completes?|finish(?:es)?|executes?)\s+in\s+"
    rf"(?:~|about\s+|under\s+|less\s+than\s+|<\s*)?\d+(?:\.\d+)?\s*{_UNITS}\b",
    # A verb, not the noun: "for the entire run in milliseconds" is a field description.
    r"\b(?:runs|completes|finishes|executes)\s+in\s+(?:micro|milli)seconds\b",
    # A rate: "~14ms per pair", "~1s/pair", "14ms-per-pair".
    rf"(?<![\w.])[~≈<]?\s*\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*{_TIME_UNITS}"
    r"\s*(?:/|-?\s*per[-\s]+)(?:pair|text|call|item|sample|row|request|query|document"
    r"|chunk|evaluation|assertion|test|span)s?\b",
    # A workload timing: "~2-4 seconds for 500 samples".
    rf"(?<![\w.])[~≈]\s*\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*{_TIME_UNITS}\s+"
    r"(?:for|on|with)\s+[\d,.]+[KkMm]?\s+[a-z]",
    # A before/after timing with an estimate: "from ~30s to <5s". A story with
    # exact figures ("the total jumped from 45s to 180s") is an example, not a claim.
    rf"\bfrom\s+[~≈<>]\s*\d+(?:\.\d+)?\s*{_TIME_UNITS}\s+to\s+[~≈<>]?\s*\d+(?:\.\d+)?"
    rf"\s*{_TIME_UNITS}\b",
    rf"\bfrom\s+\d+(?:\.\d+)?\s*{_TIME_UNITS}\s+to\s+[~≈<>]\s*\d+(?:\.\d+)?\s*{_TIME_UNITS}\b",
)]

_COMPETITIVE_RULES = [re.compile(pattern, re.IGNORECASE) for pattern in (
    rf"\bno\s+(?:other|competing|existing|open[- ]source)\b(?:[\s-]+[\w-]+){{0,3}}?"
    rf"[\s-]+{_NOUN}\b",
    r"(?<![-/])\bcompetitors?\b(?![-./]\w)",  # not a file name like x-competitors.md
    # Not bare "competing": "a competing script", "complementary, not competing".
    r"\bcompeting\s+(?:tools?|toolkits?|frameworks?|librar(?:y|ies)|products?|platforms?"
    r"|solutions?|vendors?)\b",
    r"\bcompetitive\s+(?:comparison|advantage|position(?:ing)?|landscape|analysis|edge|gap)\b",
    r"\bfirst[- ]movers?\b",
    # "nobody validates/offers ..." describes the market; "nobody notices" does not.
    r"\bnobody\s+(?:else\s+)?(?:validates|tests|offers|ships|provides|supports|covers)\b",
    r"\bonly\s+provider\b",
    r"\bunique\s+(?:position|contribution|selling|to\s+mltk)\b",
    r"(?<![\w.])\(unique\)",  # "Yes (unique)", not len(unique)
    rf"\b(?:mltk|this|we)(?:'s|'re|\s+is|\s+are|\s+was|\s+remains)\s+the\s+(?:first|only)"
    rf"(?:\s+and\s+only)?\s+(?:[\w-]+\s+){{0,3}}?{_NOUN}\b(?!\s+calls?\b)",
    rf"\bthe\s+(?:first|only)(?:\s+and\s+only)?\s+(?:[\w-]+\s+){{0,3}}?{_NOUN}\s+"
    r"(?:where|that\s+(?:ships?|offers?|provides?|supports?|combines?|exposes?|validates?"
    r"|tests?|integrates?|lets?|gives?|does|has|can)|to\s+(?:offer|ship|provide|support"
    r"|combine|expose|validate|test|integrate|package)|shipping|offering|providing"
    r"|supporting|combining|exposing)\b",
    r"\bmltk\s+is\s+the\s+(?:first|only)\b",
    rf"\bonly\s+[\w-]+(?:\s+[\w-]+){{0,2}}\s+in\s+any\s+(?:[\w-]+\s+){{0,2}}{_NOUN}\b",
    # "all other platforms require", not "check all three (compliance) frameworks".
    r"\ball\s+(?:other|the\s+other)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:competitors|tools|toolkits|frameworks|libraries|platforms|products|generators)\b",
    r"\ball\s+(?:two|three|four|five|both)\s+competitors\b",
)] + [re.compile(pattern) for pattern in (
    # Another tool as the subject of a negative claim, or a "vs" comparison.
    # Not "never": "so Phoenix never sees an unhandled error" describes mltk.
    rf"{NAME}(?:'s)?(?:\s+[\w-]+){{0,3}}?\s+(?i:cannot|can't|can\s+not|lacks?|lacking"
    r"|has\s+no|have\s+no|doesn't|does\s+not|don't|do\s+not|offers?\s+no"
    r"|provides?\s+no|supports?\s+no)\b",
    rf"(?i:\b(?:vs\.?|versus))\s+(?:the\s+)?{NAME}",
    rf"{NAME}\s+(?i:vs\.?|versus)\b",
)]

_COUNT_NOUNS = (
    r"(?:metrics?|plugins?|probes?|assertions?|tests?|checks?|expectations?|methods?"
    r"|scorers?|evaluators?|attacks?|payloads?|scanners?|detectors?|integrations?"
    r"|dependencies|stars?|downloads?|users?|contributors?|templates?|strategies"
    r"|vulnerabilities|connectors?|calls?|features?|guardrails?)"
)
_COUNT_RE = re.compile(
    rf"(?<![\w.\-/])[~≈]?\d[\d,]*(?:\.\d+)?[KkMm]?\+?\s+(?:[\w-]+\s+){{0,2}}?{_COUNT_NOUNS}\b",
    re.IGNORECASE,
)
_COUNT_BEFORE = 20  # characters a count may start before the tool's name
_COUNT_AFTER = 60  # characters a count may start after the tool's name

_VERDICT_RE = re.compile(
    r"^(?:yes|no|nobody|only|limited|partial|none|weak|✓|✗|✔|✘|✅|❌)"
    r"(?:\s*(?:\(.*\)|[—–:;,-].*))?$",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(  # "~50ms", "<1ms", "~5-10s (model download)", "~14ms/pair"
    rf"^[~<>≈≤]\s*\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*{_TIME_UNITS}"
    r"(?:\s*(?:/|per\s+)\w+)?(?:\s*\(.*\))?$",
    re.IGNORECASE,
)
_SEPARATOR_CELL = re.compile(r"^:?-+:?$")
_SEPARATOR_LINE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$")
_COMPARE_HEADER = re.compile(r"\b(?:competitors?|who\s+leads)\b", re.IGNORECASE)
_MLTK = re.compile(r"\bmltk\b", re.IGNORECASE)

# A claim marker, once bound, becomes one of these control characters around its
# body, so the body travels through line cleaning and joining. They never occur
# in Markdown or Python source text.
_OPEN_RESULTS = "\x01"  # bound to a results entry
_OPEN_DATED = "\x04"  # bound to a dated_source entry
_CLOSE = "\x02"
_SENTINELS = {_OPEN_RESULTS: claims.RESULTS, _OPEN_DATED: claims.DATED}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_COMMENT = re.compile(r"<!--[^\n]*?-->")
_NO_SENTINELS = {ord(char): None for char in ("\x01", "\x02", "\x04")}
_SENTINEL_SPLIT = re.compile("([\x01\x02\x04])")
# An inline HTML tag ("<b>", "</span>", "<br/>"): a letter right after "<", so a
# bound such as "<1ms" or "< 2 min" is text, not a tag.
_INLINE_TAG = re.compile(r"</?[A-Za-z][\w-]*(?:\s[^<>\n]*)?/?>")
# An inline or reference link (or image) reads as its text: "[text](url)", "[text][ref]".
_LINK = re.compile(r"!?\[(?P<text>[^\[\]\n]*)\](?:\([^()\n]*\)|\[[^\[\]\n]*\])")
_PIPE_ENTITY = re.compile(r"&(?:#124|#[xX]7[cC]|vert|verbar|VerticalLine);")

_LEADING_MARKUP = re.compile(r"^\s*(?:(?:#+|>+|[-*+]|\d+[.)])\s+|#+(?=\S))*")
_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")
_UNRELEASED = re.compile(r"^##\s*\[Unreleased\]", re.IGNORECASE)
_RELEASE_HEADING = re.compile(r"^##\s*\[")


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    rule: str
    excerpt: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.excerpt}"


@dataclass
class _Unit:
    lines: list[tuple[int, str]]
    table: bool

    @property
    def first(self) -> int:
        return self.lines[0][0]

    @property
    def last(self) -> int:
        return self.lines[-1][0]

    @property
    def raw(self) -> str:
        return "\n".join(text for _, text in self.lines)


def in_scope(path: str) -> bool:
    """Return True for a repository-relative POSIX path the gate checks."""
    if path in {"README.md", "CHANGELOG.md", "charts/mltk/README.md"}:
        return True
    parts = PurePosixPath(path).parts
    suffix = PurePosixPath(path).suffix
    if parts[0] == "docs" and suffix == ".md":
        return len(parts) < 3 or parts[1] != "research"
    return parts[0] in {"src", "demo"} and suffix == ".py"


def files_in_scope(root: Path) -> list[str]:
    # Decode strictly: a path that cannot be decoded raises (UnicodeDecodeError)
    # instead of being replaced and then skipped as a missing file.
    output = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(
        name for name in output.split("\0")
        if name and in_scope(name) and (root / name).is_file()
    )


def _clean(line: str) -> str:
    """Drop Markdown and comment markup that would split a phrase."""
    line = _LEADING_MARKUP.sub("", line)
    return re.sub(r"[*`]+", "", line).strip()


def _cells(raw: str) -> list[str]:
    text = raw.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip() for cell in text.split("|")]


def _plain_cell(cell: str) -> str:
    return re.sub(r"[*`]+", "", cell).replace("\ufe0f", "").strip()


def _is_verdict(cell: str) -> bool:
    text = _NAME_RE.sub("", _plain_cell(cell)).strip()
    if text.startswith("(") and text.endswith(")"):  # "Promptfoo (partial)"
        text = text[1:-1].strip()
    return bool(_VERDICT_RE.match(text))


def _bind_markers(text: str, path: str, bound: dict[str, tuple[str, str]]) -> str:
    """Replace each bound marker's comments with sentinels; drop unbound ones.

    A file whose markers do not parse binds nothing (fail closed), and markers
    outside the marker files (CHANGELOG, Python) are left as plain text.
    """
    if not claims.is_marker_file(path):
        return text
    markers, errors = claims.parse(text)
    if errors:
        return text
    pieces, position = [], 0
    for marker in markers:
        kind, rendered = bound.get(marker.id, ("", None))
        pieces.append(text[position:marker.start])
        if rendered is not None and claims.normalize(marker.body) == rendered:
            opener = _OPEN_RESULTS if kind == claims.RESULTS else _OPEN_DATED
            pieces += [opener, marker.body, _CLOSE]
        else:
            pieces.append(marker.body)
        position = marker.end
    return "".join(pieces) + text[position:]


def _visible(line: str, *, markdown: bool) -> str:
    """The line as a reader sees it, so markup cannot split a flagged phrase.

    Drops invisible format characters (zero-width space, soft hyphen, ...)
    everywhere. In Markdown it also decodes HTML entities ("f&#8203;aster")
    and drops inline tags ("f<b></b>aster"). Sentinels pass through untouched,
    and a control character produced by decoding ("&#1;") is dropped, so text
    cannot forge a bound marker.
    """
    pieces = []
    for piece in _SENTINEL_SPLIT.split(line):
        if piece in _SENTINELS or piece == _CLOSE:
            pieces.append(piece)
            continue
        if markdown:
            piece = _LINK.sub(r"\g<text>", piece)  # "f[aster](url)" reads "faster"
            piece = _INLINE_TAG.sub("", piece)
            # An escaped pipe is cell text, not a column break; keep it one.
            piece = html.unescape(_PIPE_ENTITY.sub("¦", piece))
            piece = _INLINE_TAG.sub("", piece)
        pieces.append("".join(
            " " if char in "\r\n\t" else char for char in piece
            if unicodedata.category(char) not in {"Cf", "Cc"} or char in "\r\n\t"
        ))
    return "".join(pieces)


def _unbind(text: str, state: str = "") -> tuple[str, list[str], str]:
    """Strip sentinels: (plain text, kind per character, open kind at the end)."""
    plain: list[str] = []
    kinds: list[str] = []
    for char in text:
        if char in _SENTINELS:
            state = _SENTINELS[char]
        elif char == _CLOSE:
            state = ""
        else:
            plain.append(char)
            kinds.append(state)
    return "".join(plain), kinds, state


def _accepted(rule: str) -> set[str]:
    return {claims.RESULTS, claims.DATED} if rule == SPEED else {claims.DATED}


def _covered(rule: str, text: str, kinds: list[str], start: int, end: int) -> bool:
    """A match passes when all its numbers lie in bound bodies, or (for a dated
    source, whose value is quoted text) when the whole phrase does.

    A results body backs numbers only: its words come from claims.toml, not
    from the results file.
    """
    accepted = _accepted(rule)
    if end > start and all(kind == claims.DATED and kind in accepted
                           for kind in kinds[start:end]):
        return True
    numbers = list(_NUMBER.finditer(text, start, end))
    return bool(numbers) and all(
        kind in accepted for number in numbers for kind in kinds[number.start():number.end()]
    )


def _carries(rule: str, raw: str) -> bool:
    """True when this raw text (a caption or a row) holds a bound marker for ``rule``."""
    return any(opener in raw for opener, kind in _SENTINELS.items()
               if kind in _accepted(rule))


def _table_lines(lines: list[str]) -> set[int]:
    """Indexes of Markdown table rows, with or without the outer pipes (GFM)."""
    rows: set[int] = set()
    for index, line in enumerate(lines):
        if line.lstrip().startswith("|"):
            rows.add(index)
        elif _SEPARATOR_LINE.match(line) and index and "|" in lines[index - 1]:
            rows.update((index - 1, index))
            following = index + 1
            while following < len(lines) and lines[following].strip() and (
                "|" in lines[following]
            ):
                rows.add(following)
                following += 1
    return rows


def _units(lines: list[str], markdown: bool) -> list[_Unit]:
    units: list[_Unit] = []
    current: list[tuple[int, str]] = []
    in_table = False
    table_lines = _table_lines(lines) if markdown else set()
    for number, raw in enumerate(lines, start=1):
        if not raw.strip():
            if current:
                units.append(_Unit(current, in_table))
            current = []
            continue
        row = number - 1 in table_lines
        if current and row != in_table:
            units.append(_Unit(current, in_table))
            current = []
        current.append((number, raw))
        in_table = row
    if current:
        units.append(_Unit(current, in_table))
    return units


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _text_matches(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, rule) for each speed, competitive and count match."""
    found: list[tuple[int, int, str]] = []
    for rule, patterns in ((SPEED, _SPEED_RULES), (COMPETITIVE, _COMPETITIVE_RULES)):
        spans = [match.span() for pattern in patterns for match in pattern.finditer(text)]
        found += [(start, end, rule) for start, end in _merge(spans)]
    start = 0
    for end_match in [*_SENTENCE_END.finditer(text), None]:
        end = end_match.start() if end_match else len(text)
        sentence = text[start:end]
        counts = [match.span() for match in _COUNT_RE.finditer(sentence)]
        for name in _NAME_RE.finditer(sentence):
            # The count has to sit next to the name ("DeepEval has ~50 metrics",
            # "All 7 DeepEval metrics"), not anywhere in a long list sentence.
            near = [(at, to) for at, to in counts
                    if name.start() - _COUNT_BEFORE <= at <= name.end() + _COUNT_AFTER]
            if near:
                # The match spans the name and its count, so a marker on the
                # number ("DeepEval has <marker>~50</marker> metrics") can back it.
                at, to = near[0]
                found.append((start + min(name.start(), at), start + max(name.end(), to),
                              COUNT))
                break
        start = end_match.end() if end_match else len(text)
    return found


def _scan_paragraph(unit: _Unit, report) -> None:
    pieces, kinds, starts, offset, state = [], [], [], 0, ""
    for number, raw in unit.lines:
        if pieces:
            kinds.append(state)  # the joining space, inside a body that wraps
        cleaned, line_kinds, state = _unbind(_clean(raw), state)
        starts.append((offset, number))
        pieces.append(cleaned)
        kinds += line_kinds
        offset += len(cleaned) + 1
    text = " ".join(pieces)
    offsets = [start for start, _ in starts]
    for start, end, rule in _text_matches(text):
        if not _covered(rule, text, kinds, start, end):
            line = starts[bisect.bisect_right(offsets, start) - 1][1]
            report(line, rule, text[start:end])


def _scan_table(unit: _Unit, caption: str, report) -> None:
    # Cells keep their sentinels for coverage; structure checks use plain text.
    rows = [(number, raw, [_unbind(cell)[0] for cell in _cells(raw)], _cells(raw))
            for number, raw in unit.lines]
    header = None
    if len(rows) > 1 and rows[1][2] and all(
        _SEPARATOR_CELL.match(cell) for cell in rows[1][2]
    ):
        header = rows[0]
        body = rows[2:]
    else:
        body = rows
    for number, _raw, _plain, bound_cells in rows:
        text, kinds, _ = _unbind(" | ".join(_clean(cell) for cell in bound_cells))
        matches = _text_matches(text)
        for start, end, rule in matches:
            if not _covered(rule, text, kinds, start, end):
                report(number, rule, text[start:end])
        # An approximate timing ("~50ms") in a table cell is a measurement; one is
        # enough. A bare bound ("< 2 min") is a budget unless the row also estimates.
        timings = []
        for cell in bound_cells:
            plain, cell_kinds, _ = _unbind(_plain_cell(cell))
            if _DURATION_RE.match(plain):
                timings.append((plain, cell_kinds))
        timed = any(plain.startswith(("~", "≈")) for plain, _ in timings)
        already = any(rule == SPEED for _, _, rule in matches)
        unbound = any(not _covered(SPEED, plain, cell_kinds, 0, len(plain))
                      for plain, cell_kinds in timings)
        if timed and not already and unbound:
            report(number, SPEED, text)

    verdicts = any(_is_verdict(cell) for _, _, cells, _ in body for cell in cells[1:])
    compared = False
    if header is not None:
        columns = header[2]
        named = [cell for cell in columns[1:] if _NAME_RE.search(cell)]
        mltk_columns = {i for i, cell in enumerate(columns) if i and _MLTK.search(cell)}
        other_columns = set(range(1, len(columns))) - mltk_columns
        # mltk beside another column that gets Yes/No verdicts is a comparison,
        # whatever the other tool is called.
        verdicts_beside_mltk = bool(mltk_columns) and any(
            _is_verdict(cells[i])
            for _, _, cells, _ in body for i in other_columns if i < len(cells)
        )
        compared = any(_COMPARE_HEADER.search(cell) for cell in columns) or bool(
            named and (mltk_columns or len(named) >= 2 or verdicts)
        ) or verdicts_beside_mltk
    rows_compared = any(
        _NAME_RE.search(cells[0]) and any(_is_verdict(cell) for cell in cells[1:])
        for _, _, cells, _ in body
    )
    if compared or rows_compared:
        number, raw, cells, _ = header or rows[0]
        # Sourced by the caption (or header), or by every body row; one cited row
        # does not back the verdicts in the others.
        backed = _carries(TABLE, f"{raw}\n{caption}") or bool(body) and all(
            _carries(TABLE, row_raw) for _, row_raw, _, _ in body
        )
        if not backed:
            report(number, TABLE, " | ".join(_clean(cell) for cell in cells))


def _unreleased_only(lines: list[str]) -> list[str]:
    kept, inside = [], False
    for line in lines:
        if _RELEASE_HEADING.match(line):
            inside = bool(_UNRELEASED.match(line))
        kept.append(line if inside else "")
    return kept


def scan_text(
    text: str, path: str, root: Path, *, today: date | None = None,
    bound: dict[str, tuple[str, str]] | None = None,
) -> list[Finding]:
    """Return the unbacked claims in one file's text; ``path`` is its repo path.

    ``bound`` maps claim ids to (kind, rendered text), as from claims.bound();
    by default it is read from ``root``'s claims.toml for ``today``.
    """
    if bound is None:
        bound = claims.bound(root, today)
    # A one-line HTML comment is invisible, so it must not split a phrase:
    # "8.0<!-- x --> times as long" reads "8.0 times as long". Comments that span
    # lines stay in the text (an unclosed "<!--" must not hide the prose after it).
    lines = [
        _visible(line, markdown=path.endswith(".md"))
        # Raw sentinel characters in the source are dropped first, so only a
        # bound marker can ever produce one.
        for line in _COMMENT.sub(
            "", _bind_markers(text.translate(_NO_SENTINELS), path, bound)
        ).splitlines()
    ]
    if path == "CHANGELOG.md":
        lines = _unreleased_only(lines)
    findings: list[Finding] = []

    def report(line: int, rule: str, excerpt: str) -> None:
        excerpt = " ".join(excerpt.split())
        if len(excerpt) > 120:
            excerpt = excerpt[:117] + "..."
        findings.append(Finding(path, line, rule, excerpt))

    units = _units(lines, markdown=path.endswith(".md"))
    for index, unit in enumerate(units):
        if unit.table:
            following = units[index + 1] if index + 1 < len(units) else None
            caption = ""
            if following and not following.table and following.first <= unit.last + 2:
                caption = following.raw
            _scan_table(unit, caption, report)
        else:
            _scan_paragraph(unit, report)
    return sorted(findings)


def scan_file(
    root: Path, path: str, *, today: date | None = None,
    bound: dict[str, tuple[str, str]] | None = None,
) -> list[Finding]:
    text = (root / path).read_text(encoding="utf-8")
    return scan_text(text, PurePosixPath(Path(path).as_posix()).as_posix(), root,
                     today=today, bound=bound)


def scan_repo(root: Path, *, today: date | None = None) -> list[Finding]:
    bound = claims.bound(root, today)
    return [
        finding
        for path in files_in_scope(root)
        for finding in scan_file(root, path, bound=bound)
    ]


HINT = """\
How to pass:
  Put the number between <!-- claim:<id> --> and <!-- /claim --> and add the
  entry to claims.toml (kind "results" for a recorded run in benchmarks/results/,
  kind "dated_source" for another project's documentation), then run
  python scripts/bump.py refresh. Speed claims take either kind; competitive,
  comparison-table and competitor-count claims need a dated_source. A link or a
  "(checked YYYY-MM-DD)" note alone does not count.
  Markers work in README.md, charts/mltk/README.md and docs/ only. In
  CHANGELOG.md and Python files, describe the mechanism without the number.
  See "Claims and Sources" in CONTRIBUTING.md.
There is no exemption list; fix a false positive by narrowing the rule with a mirror test."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "paths", nargs="*", help="files relative to --root (default: every file in scope)",
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
    try:
        paths = args.paths or files_in_scope(root)
    except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as error:
        print(f"check_claims: cannot list the tracked files under {root} ({error}). "
              "Run it in a git checkout, or pass the files to check.")
        return 2
    try:
        claims.load(root)
    except claims.ClaimsError as error:
        # Every marker then binds nothing; say why before the findings it causes.
        print("check_claims: claims.toml is invalid, so no claim marker counts:")
        for message in error.errors:
            print(f"  {message}")
    bound = claims.bound(root)
    findings = [finding for path in paths for finding in scan_file(root, path, bound=bound)]
    for finding in findings:
        print(finding)
    if findings:
        print(f"\n{len(findings)} unbacked claim(s) in {len({f.path for f in findings})} "
              f"file(s).\n{HINT}")
        return 1
    print(f"check_claims: no unbacked claims in {len(paths)} file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
