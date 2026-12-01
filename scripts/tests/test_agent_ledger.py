"""Tests for the opt-in agent ledger."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_ledger as ledger  # noqa: E402

STAMP = "2026-12-01T09:00:00+00:00"


def row(**changes):
    """A review run shaped like a real one: Codex, read-only, two findings both fixed."""
    base = {
        "schema": 1, "kind": "run", "date": "2026-12-01", "recorded_at": STAMP,
        "pr": 56, "sha": "dff79b3", "role": "reviewer", "tool": "codex",
        "model": "gpt-5.6-luna", "findings": {"raised": 2, "confirmed": 2, "rejected": 0},
        "tests_ran": False, "wall_seconds": None, "failure": None, "backfilled": False,
    }
    base.update(changes)
    return {key: value for key, value in base.items() if value is not ...}


# Rows each writer can actually produce: a review run, the open gate, a backfill
# with unknown counts, an inline fix, and a routing decision.
WRITER_ROWS = [
    row(),
    {"schema": 1, "kind": "pr_open", "date": "2026-12-01", "recorded_at": STAMP,
     "pr": 57, "sha": "e948f10", "source": "preflight-open"},
    row(pr=55, sha="ff61049", date="2026-11-19", findings={
        "raised": None, "confirmed": None, "rejected": None}, model=None, backfilled=True),
    row(role="fixer", tool="claude", findings=None, tests_ran=True, model=None),
    {"schema": 1, "kind": "routing_change", "date": "2026-12-01", "recorded_at": STAMP,
     "change": "reviews move to codex; fixes stay inline", "reason": "reviewer differs from fixer"},
]


@pytest.mark.parametrize("item", WRITER_ROWS)
def test_rows_from_every_writer_validate(item):
    assert ledger.validate(item) is item


@pytest.mark.parametrize(("changes", "message"), [
    ({"kind": "routing_change", "change": "x"}, "reason"),
    ({"role": "approver"}, "role must be"),
    ({"role": ...}, "requires 'role'"),
    ({"tool": ...}, "requires 'tool'"),
    ({"pr": ...}, "requires 'pr'"),
    ({"pr": -1}, "non-negative"),
    ({"pr": True}, "non-negative"),
    ({"sha": "XYZ"}, "sha must be"),
    ({"date": "2026-02-30"}, "real day"),
    ({"date": "12/01/2026"}, "YYYY-MM-DD"),
    ({"recorded_at": "yesterday"}, "ISO timestamp"),
    ({"schema": 2}, "schema must be"),
    ({"tool": "Codex CLI"}, "slug"),
    ({"tests_ran": "yes"}, "true, false or null"),
    ({"wall_seconds": -3}, "wall_seconds"),
    ({"check_worker": "ok"}, "check_worker"),
    ({"findings": {"raised": 1, "confirmed": 1, "rejected": 1}}, "cannot exceed"),
    ({"findings": {"raised": 1}}, "exactly raised"),
    ({"hostname": "box"}, "unknown fields"),
])
def test_invalid_rows_are_rejected(changes, message):
    with pytest.raises(ledger.LedgerError, match=message):
        ledger.validate(row(**changes))


def test_routing_change_needs_a_reason_but_not_a_role():
    item = {"schema": 1, "kind": "routing_change", "date": "2026-12-01",
            "recorded_at": STAMP, "change": "default reviewer is codex"}
    with pytest.raises(ledger.LedgerError, match="reason"):
        ledger.validate(item)
    ledger.validate({**item, "reason": "higher confirmed-finding rate"})


@pytest.mark.parametrize(("changes", "message"), [
    ({"reason": " "}, "'reason' must be a non-blank string"),
    ({"reason": 0}, "'reason' must be"),
    ({"change": "\t"},"'change' must be a non-blank string"),
])
def test_routing_change_rejects_blank_or_non_text_reason(changes, message):
    item = {"schema": 1, "kind": "routing_change", "date": "2026-12-01",
            "recorded_at": STAMP, "change": "default reviewer is codex", "reason": "rate"}
    with pytest.raises(ledger.LedgerError, match=message):
        ledger.validate({**item, **changes})


def test_ledger_is_disabled_when_unset_or_missing(tmp_path):
    assert ledger.ledger_dir({}) is None
    assert ledger.ledger_dir({ledger.ENV: "  "}) is None
    missing = tmp_path / "absent"
    assert ledger.ledger_dir({ledger.ENV: str(missing)}) is None
    assert not missing.exists()
    assert ledger.ledger_dir({ledger.ENV: str(tmp_path)}) == tmp_path


def test_append_without_a_ledger_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ledger.append_row(row()) is None
    assert list(tmp_path.iterdir()) == []


def test_append_validates_before_writing(tmp_path):
    with pytest.raises(ledger.LedgerError):
        ledger.append_row(row(role="approver"), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_append_writes_monthly_jsonl_and_reads_back(tmp_path):
    first = ledger.append_row(row(), tmp_path)
    ledger.append_row(row(date="2026-11-19", pr=55), tmp_path)
    assert first == tmp_path / "ledger-2026-12.jsonl"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "ledger-2026-11.jsonl", "ledger-2026-12.jsonl"]
    assert [item["pr"] for item in ledger.read_rows(tmp_path)] == [55, 56]


def test_read_rows_names_the_bad_line(tmp_path):
    (tmp_path / "ledger-2026-12.jsonl").write_text(
        json.dumps(row()) + "\n" + json.dumps(row(role="boss")) + "\n", encoding="utf-8")
    with pytest.raises(ledger.LedgerError, match=r"ledger-2026-12.jsonl:2"):
        ledger.read_rows(tmp_path)


def test_new_row_keeps_event_date_separate_from_recorded_at():
    item = ledger.new_row(kind="run", role="reviewer", tool="codex", pr=1, model=None)
    stamp = item["recorded_at"]
    item.update(date="2026-11-19", backfilled=True)
    ledger.validate(item)
    assert item["recorded_at"] == stamp
    assert "model" not in item


def test_summarize_counts_roles_tools_catch_rate_and_failures():
    rows = [
        row(),
        row(findings={"raised": 3, "confirmed": 1, "rejected": 2}),
        row(tool="claude-subagent", findings={"raised": 4, "confirmed": 4, "rejected": 0}),
        row(role="fixer", tool="claude", findings=None),
        row(role="implementer", tool="codex", findings=None, failure="usage-limit",
            check_worker="fail"),
        row(findings={"raised": None, "confirmed": None, "rejected": None}, backfilled=True,
            failure="none"),
        WRITER_ROWS[1],
        row(date="2026-10-01", pr=40),
    ]
    summary = ledger.summarize(rows, since="2026-11-01")
    assert summary["rows"] == 7
    assert summary["first"] == "2026-12-01"
    assert summary["kinds"] == {"run": 6, "pr_open": 1}
    assert summary["role_tool"] == {"reviewer/codex": 3, "reviewer/claude-subagent": 1,
                                    "fixer/claude": 1, "implementer/codex": 1}
    assert summary["tools"] == ["claude", "claude-subagent", "codex"]
    assert summary["review_catch"]["codex"] == {"raised": 5, "confirmed": 3, "rate": 0.6}
    assert summary["review_catch"]["claude-subagent"]["rate"] == 1.0
    assert summary["failures"] == {"usage-limit": 1}
    assert summary["check_worker"] == {"fail": 1}
    assert summary["backfilled"] == 1
    assert summary["prs"] == [56, 57]


def test_cli_is_a_noop_without_a_ledger(capsys):
    assert ledger.main(["append", "--role", "reviewer", "--tool", "codex", "--pr", "1"]) == 0
    assert "Ledger disabled" in capsys.readouterr().err


def test_cli_append_and_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(ledger.ENV, str(tmp_path))
    assert ledger.main([
        "append", "--role", "reviewer", "--tool", "codex", "--pr", "56", "--sha", "dff79b3",
        "--raised", "2", "--confirmed", "1", "--rejected", "1", "--tests-ran", "no",
        "--date", "2026-12-01",
    ]) == 0
    assert ledger.main(["append", "--role", "fixer", "--tool", "claude", "--pr", "56",
                        "--date", "2026-12-01", "--backfilled"]) == 0
    capsys.readouterr()
    assert ledger.main(["report"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["rows"] == 2
    assert report["backfilled"] == 1
    assert report["review_catch"]["codex"]["rate"] == 0.5


def test_cli_rejects_a_routing_change_without_reason(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(ledger.ENV, str(tmp_path))
    assert ledger.main(["append", "--kind", "routing_change", "--change", "x"]) == 1
    assert "reason" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_cli_json_batch_is_all_or_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(ledger.ENV, str(tmp_path))
    good = {key: value for key, value in row().items() if key not in {"schema", "recorded_at"}}
    batch = tmp_path.parent / f"{tmp_path.name}-batch.json"
    batch.write_text(json.dumps([good, {**good, "role": "boss"}]), encoding="utf-8")
    assert ledger.main(["append", "--json", str(batch)]) == 1
    assert list(tmp_path.iterdir()) == []
    batch.write_text(json.dumps([good, {**good, "pr": 55}]), encoding="utf-8")
    assert ledger.main(["append", "--json", str(batch)]) == 0
    assert len(ledger.read_rows(tmp_path)) == 2


@pytest.mark.parametrize("field", sorted(ledger.FIELDS))
@pytest.mark.parametrize("value", [[], {}, 1.5, True, "x"])
def test_any_field_type_is_a_ledger_error_or_valid(field, value):
    """Malformed input never escapes as TypeError or another non-ledger error."""
    for base in (row(), WRITER_ROWS[1], WRITER_ROWS[4]):
        try:
            ledger.validate({**base, field: value})
        except ledger.LedgerError:
            pass


@pytest.mark.parametrize("field", sorted(ledger.FIELDS))
@pytest.mark.parametrize("value", [[], {}])
def test_no_field_accepts_a_list_or_object_of_the_wrong_shape(field, value):
    """Every field is type-checked on every row kind, not only where it is required."""
    for base in (row(), WRITER_ROWS[1], WRITER_ROWS[4]):
        with pytest.raises(ledger.LedgerError):
            ledger.validate({**base, field: value})


@pytest.mark.parametrize("value", [[], {}, 1.5, True])
def test_text_fields_must_be_text(value):
    with pytest.raises(ledger.LedgerError, match="text or null"):
        ledger.validate(row(model=value))


@pytest.mark.parametrize("payload", [[1], ["row"], [None], "row", [{"kind": []}]])
def test_cli_json_rejects_non_object_items_cleanly(tmp_path, monkeypatch, capsys, payload):
    monkeypatch.setenv(ledger.ENV, str(tmp_path))
    batch = tmp_path.parent / f"{tmp_path.name}-bad.json"
    batch.write_text(json.dumps(payload), encoding="utf-8")
    assert ledger.main(["append", "--json", str(batch)]) == 1
    assert "Ledger error" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_undecodable_ledger_file_is_an_error_not_a_crash(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(ledger.ENV, str(tmp_path))
    (tmp_path / "ledger-2026-12.jsonl").write_bytes(b"\xff\xfe{}\n")
    assert ledger.main(["validate"]) == 1
    assert "Ledger error" in capsys.readouterr().err


@pytest.mark.parametrize("wall", [float("nan"), float("inf"), float("-inf"), -0.5])
def test_wall_seconds_must_be_finite_and_non_negative(wall):
    with pytest.raises(ledger.LedgerError, match="finite non-negative"):
        ledger.validate(row(wall_seconds=wall))


@pytest.mark.parametrize("wall", [0, 0.0, 1.5, 176])
def test_finite_wall_seconds_pass(wall):
    ledger.validate(row(wall_seconds=wall))


def test_cli_rejects_nan_wall_seconds(tmp_path, monkeypatch):
    monkeypatch.setenv(ledger.ENV, str(tmp_path))
    assert ledger.main(["append", "--role", "reviewer", "--tool", "codex", "--pr", "1",
                        "--wall-seconds", "nan"]) == 1
    assert list(tmp_path.iterdir()) == []


def test_catch_rate_skips_rows_with_unknown_confirmed_count():
    """A null count is unknown; counting it as zero would lower the tool's rate."""
    rows = [row(findings={"raised": 2, "confirmed": 2, "rejected": 0}),
            row(findings={"raised": 3, "confirmed": None, "rejected": None}),
            row(findings={"raised": 2, "confirmed": 1, "rejected": None})]
    assert ledger.summarize(rows)["review_catch"]["codex"] == {
        "raised": 4, "confirmed": 3, "rate": 0.75}


def test_unknown_home_in_the_ledger_path_disables_the_ledger(monkeypatch):
    """On POSIX, "~user" for an unknown user makes expanduser raise RuntimeError."""
    def no_such_user(self):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(ledger.Path, "expanduser", no_such_user)
    assert ledger.ledger_dir({ledger.ENV: "~no-such-user/ledger"}) is None


def test_read_rows_reports_undecodable_file_as_ledger_error(tmp_path):
    (tmp_path / "ledger-2026-12.jsonl").write_bytes(b"\xff\xfe{}\n")
    with pytest.raises(ledger.LedgerError, match=r"ledger-2026-12.jsonl: not UTF-8"):
        ledger.read_rows(tmp_path)
