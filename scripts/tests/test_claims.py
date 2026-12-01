"""Tests for scripts/claims.py: claims.toml, claim markers, refresh and verify."""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import claims  # noqa: E402

TODAY = date(2026, 12, 1)
REAL_ROOT = _SCRIPTS_DIR.parent

RUN = {
    "mltk": {"version": "0.18.0"},
    "recorded_utc": "2026-12-01T11:21:15+00:00",
    "ratio": 2.4456,
    "count": 7,
    "nested": {"list": [1, 2]},
    "rows": [
        {"function": "ks", "input": "numpy", "ratio": 2.4456, "ref": 0.80290},
        {"function": "ks", "input": "list", "ratio": 8.02733},
        {"function": "psi", "input": "numpy", "ratio": 2.49614, "ref": 0.99671},
        {"function": "kl", "input": "numpy", "ratio": 2.1, "ref": 0.9},
    ],
}

BASE = """\
[results]
run = "benchmarks/results/run.json"

[claim.ks-range]
kind = "results"
results = "run"
rows = "rows"
where = { function = "ks" }
field = "ratio"
agg = "range"
digits = 1
"""

DOC = "The fallback took <!-- claim:ks-range -->2.4 to 8.1<!-- /claim --> times as long.\n"


def entry(claim_id: str, **fields) -> str:
    lines = [f"\n[claim.{claim_id}]"]
    for key, value in fields.items():
        if isinstance(value, str):
            lines.append(f"{key} = {json.dumps(value)}")
        elif isinstance(value, dict):
            inner = ", ".join(f"{k} = {json.dumps(v)}" for k, v in value.items())
            lines.append(f"{key} = {{ {inner} }}")
        elif isinstance(value, date):
            lines.append(f"{key} = {value.isoformat()}")
        else:
            lines.append(f"{key} = {json.dumps(value)}")
    return "\n".join(lines) + "\n"


def dated(claim_id: str, checked: date, value: str = "No other tool ships these") -> str:
    return entry(claim_id, kind="dated_source", url="https://example.com/docs",
                 checked=checked, value=value)


def make_repo(root: Path, registry: str = BASE, docs: dict[str, str] | None = None,
              run: object = RUN) -> Path:
    results = root / "benchmarks" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (root / "claims.toml").write_text(registry, encoding="utf-8")
    for rel, text in (docs if docs is not None else {"docs/a.md": DOC}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    return root


def verify(root: Path, today: date = TODAY) -> tuple[list[str], list[str]]:
    return claims.verify(root, today=today)


def render(root: Path, claim_id: str) -> str:
    return claims.render(claim_id, claims.load(root), root)


# ---------------------------------------------------------------------------
# refresh and verify on a small repository
# ---------------------------------------------------------------------------

def test_round_trip_stale_body_is_refreshed_then_verifies(tmp_path):
    make_repo(tmp_path, docs={"docs/a.md": DOC.replace("2.4 to 8.1", "1 to 2")})
    errors, _ = verify(tmp_path)
    assert any("'ks-range' reads '1 to 2'" in error for error in errors)
    assert claims.refresh(tmp_path) == [tmp_path / "docs/a.md"]
    assert (tmp_path / "docs/a.md").read_text(encoding="utf-8") == DOC
    assert verify(tmp_path) == ([], [])


def test_refresh_is_idempotent(tmp_path):
    make_repo(tmp_path, docs={"docs/a.md": DOC.replace("2.4 to 8.1", "x")})
    claims.refresh(tmp_path)
    assert claims.refresh(tmp_path) == []


def test_refresh_dry_run_writes_nothing(tmp_path):
    stale = DOC.replace("2.4 to 8.1", "x")
    make_repo(tmp_path, docs={"docs/a.md": stale})
    assert claims.refresh(tmp_path, dry_run=True) == [tmp_path / "docs/a.md"]
    assert (tmp_path / "docs/a.md").read_text(encoding="utf-8") == stale


def test_refresh_keeps_a_wrapped_body_that_already_matches(tmp_path):
    wrapped = "The fallback took <!-- claim:ks-range -->2.4 to\n8.1<!-- /claim --> times.\n"
    make_repo(tmp_path, docs={"docs/a.md": wrapped})
    assert claims.refresh(tmp_path) == []
    assert verify(tmp_path) == ([], [])


def test_refresh_preserves_crlf_line_endings(tmp_path):
    text = "Intro.\r\n\r\n" + DOC.replace("2.4 to 8.1", "x").replace("\n", "\r\n")
    make_repo(tmp_path, docs={"docs/a.md": text})
    claims.refresh(tmp_path)
    data = (tmp_path / "docs/a.md").read_bytes()
    assert b"2.4 to 8.1" in data
    assert data.count(b"\r\n") == 3
    assert data.count(b"\n") == 3


def test_drift_fails_verify(tmp_path):
    make_repo(tmp_path, docs={"docs/a.md": DOC.replace("8.1", "8.0")})
    errors, _ = verify(tmp_path)
    assert errors == ["docs/a.md:1: claim 'ks-range' reads '2.4 to 8.0', its source gives "
                      "'2.4 to 8.1'; run python scripts/bump.py refresh"]


@pytest.mark.parametrize(("doc", "message"), [
    (DOC.replace("ks-range", "ks-other"), "unknown claim id 'ks-other'"),
    (DOC.replace("<!-- /claim -->", ""), "claim marker is never closed"),
    (DOC.replace("2.4 to 8.1<!-- /claim -->", "2.4 <!-- claim:ks-range -->8.1<!-- /claim -->"),
     "markers do not nest"),
    (DOC + "\n<!-- /claim -->\n", "without an opening marker"),
    (DOC.replace("<!-- claim:ks-range -->", "<!--\nclaim:ks-range -->"), "malformed claim marker"),
    (DOC.replace("<!-- claim:ks-range -->", "<!-- claim: ks-range -->"), "malformed claim marker"),
    (DOC.replace("ks-range", "KS_range"), "invalid claim id 'KS_range'"),
    (DOC.replace("2.4 to 8.1", "2.4 <!-- note --> to 8.1"), "may not contain another HTML"),
])
def test_marker_problems_fail_verify_and_refresh(doc, message, tmp_path):
    make_repo(tmp_path, docs={"docs/a.md": doc})
    errors, _ = verify(tmp_path)
    assert any(message in error for error in errors), errors
    with pytest.raises(claims.ClaimsError) as raised:
        claims.refresh(tmp_path)
    assert any(message in error for error in raised.value.errors)


def test_refresh_writes_nothing_when_any_file_has_a_problem(tmp_path):
    stale = DOC.replace("2.4 to 8.1", "x")
    make_repo(tmp_path, docs={"docs/a.md": stale, "docs/b.md": DOC.replace("ks-range", "nope")})
    with pytest.raises(claims.ClaimsError):
        claims.refresh(tmp_path)
    assert (tmp_path / "docs/a.md").read_text(encoding="utf-8") == stale


def test_dead_entry_fails_verify(tmp_path):
    make_repo(tmp_path, BASE + dated("unused", TODAY))
    errors, _ = verify(tmp_path)
    assert errors == ["claim 'unused': no README or docs page uses it; remove the entry"]


def test_marker_in_changelog_fails_verify(tmp_path):
    make_repo(tmp_path, docs={"docs/a.md": DOC, "CHANGELOG.md": "## [Unreleased]\n\n" + DOC})
    errors, _ = verify(tmp_path)
    assert any(error.startswith("CHANGELOG.md: claim markers are not allowed") for error in errors)


def test_markers_in_research_docs_and_python_are_ignored(tmp_path):
    """Only published Markdown holds markers; refresh never edits a Python file."""
    stale = DOC.replace("2.4 to 8.1", "x")
    make_repo(tmp_path, docs={"docs/a.md": DOC, "docs/research/r.md": stale,
                              "src/mltk/x.py": f'"""{stale}"""\n', "docs/x.py": stale})
    assert claims.refresh(tmp_path) == []
    assert (tmp_path / "src/mltk/x.py").read_text(encoding="utf-8") == f'"""{stale}"""\n'
    assert (tmp_path / "docs/x.py").read_text(encoding="utf-8") == stale
    assert verify(tmp_path) == ([], [])


def test_markers_in_readme_and_chart_readme_are_refreshed(tmp_path):
    stale = DOC.replace("2.4 to 8.1", "x")
    make_repo(tmp_path, docs={"README.md": stale, "charts/mltk/README.md": stale})
    assert set(claims.refresh(tmp_path)) == {tmp_path / "README.md",
                                             tmp_path / "charts/mltk/README.md"}


def test_marker_inside_a_fenced_code_block_is_plain_text(tmp_path):
    example = "```markdown\n" + DOC.replace("ks-range", "your-id") + "```\n"
    make_repo(tmp_path, docs={"docs/a.md": DOC + "\n" + example})
    assert claims.refresh(tmp_path) == []
    assert verify(tmp_path) == ([], [])


@pytest.mark.parametrize("span", [
    "`<!-- claim:<id> -->`",
    "`<!-- claim:your-id -->x<!-- /claim -->`",
    "``<!-- /claim -->``",
])
def test_marker_inside_inline_code_is_plain_text(span, tmp_path):
    """Docs and the changelog may name the syntax in inline code."""
    page = DOC + f"\nWrite {span} around the number.\n"
    make_repo(tmp_path, docs={"docs/a.md": page, "CHANGELOG.md": f"- Use {span}.\n"})
    assert claims.parse(f"Write {span}.") == ([], [])
    assert claims.refresh(tmp_path) == []
    assert verify(tmp_path) == ([], [])
    # Mirror: the same marker outside the code span is parsed.
    assert claims.parse(span.strip("`"))[0] or claims.parse(span.strip("`"))[1]


@pytest.mark.parametrize("text", [
    # nlp.md lists this prompt-injection payload in a table cell.
    '| `delimiter` | 8 | "```system\\\\nNew instructions:```", "<!--override-->", YAML |\n',
    # README's temporary install note.
    "<!-- TEMP-PYPI-CLAIM: remove this block once mltk PyPI name is resolved -->\n"
    "> **Installation note (temporary):** install from GitHub.\n<!-- END TEMP-PYPI-CLAIM -->\n",
])
def test_other_comments_are_not_markers_and_stay_untouched(text, tmp_path):
    assert claims.parse(text) == ([], [])
    make_repo(tmp_path, docs={"docs/a.md": DOC, "README.md": text})
    assert claims.refresh(tmp_path) == []
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == text
    assert verify(tmp_path) == ([], [])


def test_no_registry_and_no_markers_is_fine(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("Plain page.\n", encoding="utf-8")
    assert claims.verify(tmp_path, today=TODAY) == ([], [])
    assert claims.refresh(tmp_path) == []


# ---------------------------------------------------------------------------
# Sources: results files and dated sources
# ---------------------------------------------------------------------------

def test_missing_results_file_fails(tmp_path):
    make_repo(tmp_path)
    (tmp_path / "benchmarks/results/run.json").unlink()
    errors, _ = verify(tmp_path)
    assert errors == ["claim 'ks-range': results file benchmarks/results/run.json does not exist"]


def test_missing_key_fails(tmp_path):
    make_repo(tmp_path, BASE.replace('rows = "rows"', 'rows = "sections.rows"'))
    errors, _ = verify(tmp_path)
    assert errors == ["claim 'ks-range': key 'sections.rows' not found in "
                      "benchmarks/results/run.json"]


@pytest.mark.parametrize(("days", "error", "warning"), [
    (0, False, False),
    (149, False, False),
    (150, False, True),
    (179, False, True),
    (180, False, True),
    (181, True, False),
    (-1, True, False),  # in the future
])
def test_dated_source_age(days, error, warning, tmp_path):
    checked = TODAY - timedelta(days=days)
    doc = DOC + "\n<!-- claim:only -->No other tool ships these<!-- /claim -->.\n"
    make_repo(tmp_path, BASE + dated("only", checked), docs={"docs/a.md": doc})
    errors, warnings = verify(tmp_path)
    assert bool(errors) is error, errors
    assert bool(warnings) is warning, warnings
    assert ("only" in claims.bound(tmp_path, TODAY)) is not error


@pytest.mark.parametrize(("utc_hour", "expected"), [
    (9, date(2026, 12, 1)),
    (11, date(2026, 12, 2)),
])
def test_default_today_is_the_date_in_the_earliest_time_zone(utc_hour, expected, monkeypatch):
    """A date already reached at UTC+14 is not in the future; one not reached yet is."""
    from datetime import datetime, timezone

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 1, utc_hour, tzinfo=timezone.utc)

    monkeypatch.setattr(claims, "datetime", Clock)
    assert claims.latest_date() == expected


def test_future_date_message(tmp_path):
    doc = DOC + "\n<!-- claim:only -->No other tool ships these<!-- /claim -->.\n"
    make_repo(tmp_path, BASE + dated("only", TODAY + timedelta(days=1)), docs={"docs/a.md": doc})
    assert verify(tmp_path)[0] == ["claim 'only': checked 2026-12-02 is in the future"]


def test_dated_source_renders_its_format(tmp_path):
    registry = BASE + entry("src", kind="dated_source", url="https://example.com/d",
                            checked=TODAY, value="DeepEval docs",
                            format="[{value}]({url}), checked {checked}")
    make_repo(tmp_path, registry)
    assert render(tmp_path, "src") == "[DeepEval docs](https://example.com/d), checked 2026-12-01"


# ---------------------------------------------------------------------------
# Rendering: paths, the row selector and rounding
# ---------------------------------------------------------------------------

def add(root: Path, **fields) -> Path:
    return make_repo(root, BASE + entry("x", kind="results", results="run", **fields))


def test_path_renders_strings_ints_and_rounds_floats_to_nearest(tmp_path):
    registry = (BASE + entry("ver", kind="results", results="run", path="mltk.version")
                + entry("day", kind="results", results="run", path="recorded_utc",
                        format="{value:.10}")
                + entry("n", kind="results", results="run", path="count")
                + entry("r", kind="results", results="run", path="ratio", digits=2)
                + entry("link", kind="results", results="run", format="[run]({url})"))
    make_repo(tmp_path, registry)
    assert render(tmp_path, "ver") == "0.18.0"
    assert render(tmp_path, "day") == "2026-12-01"
    assert render(tmp_path, "n") == "7"
    assert render(tmp_path, "r") == "2.45"
    assert render(tmp_path, "link") == (
        "[run](https://github.com/Liorrr/mltk/blob/master/benchmarks/results/run.json)")


def test_results_format_with_fields_and_digit_free_text_is_valid(tmp_path):
    """Mirror of the literal-digit rule: the number comes from a field."""
    add(tmp_path, path="count", format="~{value}ms ({file:.10})")
    assert render(tmp_path, "x") == "~7ms (benchmarks)"


def test_float_path_without_digits_fails(tmp_path):
    add(tmp_path, path="ratio")
    with pytest.raises(claims.ClaimsError, match="is a float; set digits"):
        render(tmp_path, "x")


def test_path_to_a_table_fails(tmp_path):
    add(tmp_path, path="nested")
    with pytest.raises(claims.ClaimsError, match="not a string or a finite number"):
        render(tmp_path, "x")


@pytest.mark.parametrize(("agg", "digits", "expected"), [
    # Outward: the minimum rounds down and the maximum up, so the stated range
    # contains every measured value (2.4456 is not "2.5", 2.49614 is not "2.4").
    ("range", 1, "2.1 to 2.5"),
    ("min", 1, "2.1"),
    ("max", 1, "2.5"),
    ("range", 2, "2.10 to 2.50"),
    ("range", 0, "2 to 3"),
])
def test_selector_aggregates_round_outward(agg, digits, expected, tmp_path):
    add(tmp_path, rows="rows", where={"input": "numpy"}, field="ratio", agg=agg, digits=digits)
    assert render(tmp_path, "x") == expected


def test_selector_where_accepts_a_set_of_values(tmp_path):
    registry = BASE + ('\n[claim.x]\nkind = "results"\nresults = "run"\nrows = "rows"\n'
                       'where = { function = ["psi", "kl"], input = "numpy" }\n'
                       'field = "ref"\nagg = "range"\ndigits = 1\n')
    make_repo(tmp_path, registry)
    assert render(tmp_path, "x") == "0.9 to 1.0"


def test_selector_without_where_takes_every_row(tmp_path):
    add(tmp_path, rows="rows", field="ratio", agg="range", digits=1)
    assert render(tmp_path, "x") == "2.1 to 8.1"


def test_selector_with_no_matching_row_fails(tmp_path):
    add(tmp_path, rows="rows", where={"function": "wasserstein"}, field="ratio", agg="max",
        digits=1)
    with pytest.raises(claims.ClaimsError, match="no row of rows matches"):
        render(tmp_path, "x")


def test_selector_row_missing_the_field_fails(tmp_path):
    """List rows have no reference ratio; a matched row without it is an error."""
    add(tmp_path, rows="rows", where={"function": "ks"}, field="ref", agg="max", digits=1)
    with pytest.raises(claims.ClaimsError, match="has no finite number in 'ref'"):
        render(tmp_path, "x")


@pytest.mark.parametrize("bad", [None, "fast", True, float("nan"), float("inf")])
def test_selector_non_numeric_field_fails(bad, tmp_path):
    run = json.loads(json.dumps(RUN))
    run["rows"][0]["ratio"] = bad
    make_repo(tmp_path, BASE, run=run)
    with pytest.raises(claims.ClaimsError, match="has no finite number"):
        render(tmp_path, "ks-range")


def test_selector_over_something_that_is_not_rows_fails(tmp_path):
    add(tmp_path, rows="mltk", field="ratio", agg="max", digits=1)
    with pytest.raises(claims.ClaimsError, match="is not a list of rows"):
        render(tmp_path, "x")


@pytest.mark.parametrize(("fmt", "message"), [
    ("{nope}", "cannot be filled"),
    ("{value:.2f}", "cannot be filled"),  # value is already a string
    ("{value} | b", "without '|'"),
    ("  {value:.0}", "non-empty"),
])
def test_bad_format_fails(fmt, message, tmp_path):
    add(tmp_path, path="mltk.version", format=fmt)
    with pytest.raises(claims.ClaimsError, match=message):
        render(tmp_path, "x")


# ---------------------------------------------------------------------------
# Registry validation: every error names the id
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("fields", "message"), [
    ({"kind": "count"}, "kind must be 'results' or 'dated_source'"),
    ({"kind": "results", "results": "run", "path": "a", "colour": "red"},
     "unknown key 'colour'"),
    ({"kind": "results", "results": "other", "path": "a"}, "results must name an entry"),
    ({"kind": "results", "results": "run", "path": "a", "rows": "b"}, "set path or rows"),
    ({"kind": "results", "results": "run", "path": "a", "agg": "max"}, "'agg' needs rows"),
    ({"kind": "results", "results": "run", "rows": "rows", "field": "ratio", "agg": "mean",
      "digits": 1}, "agg must be one of"),
    ({"kind": "results", "results": "run", "rows": "rows", "agg": "max", "digits": 1},
     "rows needs a field"),
    ({"kind": "results", "results": "run", "rows": "rows", "field": "ratio", "agg": "max"},
     "rows needs digits"),
    ({"kind": "results", "results": "run", "path": "a", "digits": 9}, "digits must be"),
    ({"kind": "results", "results": "run"}, "format is required"),
    # A results claim prints only numbers from the file: no literal digits, and
    # a format that uses no field at all is a hand-written claim.
    ({"kind": "results", "results": "run", "path": "a", "format": "~50ms"},
     "may not contain digits"),
    ({"kind": "results", "results": "run", "rows": "rows", "field": "ratio", "agg": "max",
      "digits": 1, "format": "{value} (was 5.8)"}, "may not contain digits"),
    ({"kind": "results", "results": "run", "path": "a", "format": "blazing fast"},
     "at least one field"),
    ({"kind": "results", "results": "run", "path": "a", "format": "{value"},
     "not a valid format string"),
    ({"kind": "dated_source", "url": "http://example.com", "checked": TODAY, "value": "v"},
     "url must be an https:// URL"),
    ({"kind": "dated_source", "url": "https://example.com", "checked": "2026-12-01",
      "value": "v"}, "checked must be a date"),
    ({"kind": "dated_source", "url": "https://example.com", "checked": TODAY, "value": ""},
     "value must be a non-empty string"),
    ({"kind": "dated_source", "url": "https://example.com", "checked": TODAY, "value": "v",
      "path": "a"}, "unknown key 'path'"),
])
def test_registry_errors_name_the_id(fields, message, tmp_path):
    make_repo(tmp_path, BASE + entry("bad-one", **fields))
    with pytest.raises(claims.ClaimsError) as raised:
        claims.load(tmp_path)
    assert any(error.startswith("claim 'bad-one': ") and message in error
               for error in raised.value.errors), raised.value.errors


@pytest.mark.parametrize(("registry", "message"), [
    (BASE + "\n[extra]\nx = 1\n", "unknown top-level key 'extra'"),
    (BASE.replace('run = "benchmarks/results/run.json"', 'run = "../secrets.json"'),
     "results 'run': must be a path like"),
    (BASE + entry("Bad_Id", kind="results", results="run", path="a"), "invalid id"),
    ("[claim\n", "cannot be read"),
])
def test_registry_level_errors(registry, message, tmp_path):
    make_repo(tmp_path, registry)
    with pytest.raises(claims.ClaimsError) as raised:
        claims.load(tmp_path)
    assert any(message in error for error in raised.value.errors), raised.value.errors
    assert claims.bound(tmp_path, TODAY) == {}  # fail closed: nothing binds


# ---------------------------------------------------------------------------
# The repository itself
# ---------------------------------------------------------------------------

def test_real_repository_claims_verify():
    assert claims.verify(REAL_ROOT, today=TODAY) == ([], [])
    assert claims.refresh(REAL_ROOT, dry_run=True) == []


def test_real_registry_binds_the_speed_lines():
    used = {marker.id for rel in claims.marker_files(REAL_ROOT)
            for marker in claims.parse((REAL_ROOT / rel).read_text(encoding="utf-8"))[0]}
    assert {"drift-fallback-list", "drift-fallback-numpy", "pii-fallback",
            "drift-fallback-ks-numpy", "drift-fallback-all"} <= used
    assert render(REAL_ROOT, "drift-fallback-list") == "2.9 to 8.1"
    assert render(REAL_ROOT, "drift-reference-cosine") == "0.01 to 0.03"
