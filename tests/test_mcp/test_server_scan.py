"""Tests for the mltk_scan MCP tool.

Covers file/directory scanning, JSON report parsing,
scanner selection, error responses, and response structure.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from ._helpers import (
    assert_error,
    assert_ok,
    assert_valid_json,
    call_tool,
    call_tool_raw,
)


def _patch_scan():
    """Context manager that mocks mltk.scan.ScanConfig and ScanEngine."""
    mock_config = MagicMock(name="ScanConfig")
    mock_engine = MagicMock(name="ScanEngine")
    return patch.multiple(
        "mltk.scan",
        ScanConfig=mock_config,
        ScanEngine=mock_engine,
        create=True,
    )


class TestMltkScan:
    """Tests for the mltk_scan tool."""

    def test_scan_valid_file(self, tmp_path):
        # SCENARIO: Request mltk_scan for a real .py file
        # WHY: A Python path alone is only enough for static listing
        # EXPECTED: status=ok, no scan performed, file is listed
        py_file = tmp_path / "model.py"
        py_file.write_text("x = 1\n")

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(py_file))

        assert_ok(result)
        assert result["scan_performed"] is False
        assert "static file listing" in result["message"]
        assert "model + data" in result["message"]
        assert "python_files" in result
        assert "model.py" in result["python_files"]

    def test_scan_valid_file_does_not_construct_engine(self, tmp_path):
        # SCENARIO: Request mltk_scan for a Python file
        # WHY: The MCP tool cannot run ML/data scanners from path alone
        # EXPECTED: ScanEngine is not constructed for static listing
        py_file = tmp_path / "model.py"
        py_file.write_text("x = 1\n")
        mock_engine = MagicMock(name="ScanEngine")

        with patch.multiple(
            "mltk.scan",
            ScanConfig=MagicMock(name="ScanConfig"),
            ScanEngine=mock_engine,
            create=True,
        ):
            result = call_tool("mltk_scan", path=str(py_file))

        assert_ok(result)
        assert result["scan_performed"] is False
        mock_engine.assert_not_called()

    def test_scan_nonexistent_path(self, tmp_path):
        # SCENARIO: Scan a path that does not exist
        # WHY: Should fail before lazy import with a clear error
        # EXPECTED: status=error, no mock needed
        result = call_tool(
            "mltk_scan",
            path=str(tmp_path / "missing" / "model.py"),
        )
        assert_error(result)
        assert "not found" in result["error"].lower()

    def test_scan_specific_scanners(self, tmp_path):
        # SCENARIO: Pass specific built-in scanner names
        # WHY: Mirror of the unknown-name refusal -- valid names are
        #      still split, validated and echoed
        # EXPECTED: status=ok, enabled is exactly the validated list
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        with _patch_scan():
            result = call_tool(
                "mltk_scan",
                path=str(py_file),
                scanners=" drift , bias,drift",
            )

        assert_ok(result)
        assert result["enabled"] == ["drift", "bias"]

    def test_scan_unknown_scanner_refused(self, tmp_path):
        # SCENARIO: Listing branch with an unknown scanner name
        # WHY: Echoing unknown names back as "enabled" claims a scanner
        #      that does not exist (GH #57)
        # EXPECTED: status=error naming the bad value and the valid names
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        result = call_tool(
            "mltk_scan",
            path=str(py_file),
            scanners="drift,nosuch",
        )

        assert_error(result)
        assert "nosuch" in result["error"]
        assert "'drift'" not in result["error"].split("Valid")[0]
        for name in ("data", "drift", "bias", "leakage"):
            assert name in result["error"]
        assert result["recoverable"] is True

    def test_scan_names_are_case_sensitive(self, tmp_path):
        # SCENARIO: A built-in name in the wrong case ("Drift")
        # WHY: Names match exactly, as the scan engine matches them;
        #      only the 'all' sentinel is case-insensitive
        # EXPECTED: status=error naming 'Drift'
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        result = call_tool(
            "mltk_scan", path=str(py_file), scanners="Drift",
        )

        assert_error(result)
        assert "'Drift'" in result["error"]

    def test_scan_substring_of_names_refused(self, tmp_path):
        # SCENARIO: Pass a fragment of the old comma-joined name string
        # WHY: A substring test against "data, drift, ..." would accept it
        # EXPECTED: status=error
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        result = call_tool(
            "mltk_scan", path=str(py_file), scanners="rift",
        )

        assert_error(result)
        assert "rift" in result["error"]

    def test_scan_empty_selection_refused(self, tmp_path):
        # SCENARIO: scanners is "" or only commas
        # WHY: An empty selection is not "all"; it selects nothing
        # EXPECTED: status=error suggesting 'all' or a name list
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        for value in ("", " , ,"):
            result = call_tool(
                "mltk_scan", path=str(py_file), scanners=value,
            )
            assert_error(result)
            assert "all" in result["error"]

    def test_scan_all_case_insensitive(self, tmp_path):
        # SCENARIO: Mirror -- "ALL" with surrounding spaces
        # WHY: The sentinel is case-insensitive and stripped
        # EXPECTED: status=ok, enabled == "all"
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        result = call_tool(
            "mltk_scan", path=str(py_file), scanners="  ALL ",
        )

        assert_ok(result)
        assert result["enabled"] == "all"

    def test_scanners_available_unchanged(self, tmp_path):
        # SCENARIO: Inspect scanners_available in the listing branch
        # WHY: The field stays a comma-joined string for compatibility
        # EXPECTED: the same string the docs quote
        py_file = tmp_path / "app.py"
        py_file.write_text("pass\n")

        result = call_tool("mltk_scan", path=str(py_file))

        assert_ok(result)
        assert result["scanners_available"] == (
            "data, drift, bias, overfit, calibration, "
            "robustness, leakage, slice"
        )

    def test_builtin_scanner_names_match_engine(self):
        # SCENARIO: Compare the MCP constant with the engine's registry
        # WHY: The server keeps its own tuple to stay import-light;
        #      it must not drift from BUILTIN_SCANNERS
        # EXPECTED: same names, any order
        from mltk.mcp import server
        from mltk.scan.scanners import BUILTIN_SCANNERS

        assert isinstance(server._BUILTIN_SCANNER_NAMES, tuple)
        assert sorted(server._BUILTIN_SCANNER_NAMES) == sorted(
            cls.name for cls in BUILTIN_SCANNERS
        )

    def test_scan_all_scanners(self, tmp_path):
        # SCENARIO: Pass scanners="all" explicitly
        # WHY: "all" is a special sentinel, not a scanner name
        # EXPECTED: status=ok, enabled is the string "all"
        py_file = tmp_path / "train.py"
        py_file.write_text("pass\n")

        with _patch_scan():
            result = call_tool(
                "mltk_scan",
                path=str(py_file),
                scanners="all",
            )

        assert_ok(result)
        assert result["enabled"] == "all"

    def test_scan_directory(self, tmp_path):
        # SCENARIO: Request mltk_scan for a directory with .py files
        # WHY: Directory mode lists Python files without running scanners
        # EXPECTED: status=ok, no scan performed, file_count > 0
        (tmp_path / "a.py").write_text("pass\n")
        (tmp_path / "b.py").write_text("pass\n")

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(tmp_path))

        assert_ok(result)
        assert result["scan_performed"] is False
        assert "static file listing" in result["message"]
        assert result["file_count"] > 0
        assert len(result["python_files"]) >= 2

    def test_scan_json_report(self, tmp_path):
        # SCENARIO: Scan a .json report file
        # WHY: JSON mode parses existing findings instead of scanning
        # EXPECTED: status=ok, response has findings key
        report = tmp_path / "report.json"
        report.write_text(json.dumps({
            "findings": [{"type": "drift"}],
            "scanners_run": ["drift"],
            "duration_ms": 42,
        }))

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(report))

        assert_ok(result)
        assert result["scan_performed"] is True
        assert "findings" in result
        assert len(result["findings"]) == 1
        assert result["findings"][0]["type"] == "drift"
        assert result["scanners_filter"] == "all"
        assert result["scanners_not_in_report"] == []

    def test_scan_has_suggested_next_step(self, tmp_path):
        # SCENARIO: Any successful scan response
        # WHY: All ok responses must include suggested_next_step
        # EXPECTED: suggested_next_step is a non-empty string
        py_file = tmp_path / "check.py"
        py_file.write_text("pass\n")

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(py_file))

        assert_ok(result)
        assert "suggested_next_step" in result
        assert isinstance(result["suggested_next_step"], str)
        assert len(result["suggested_next_step"]) > 0

    def test_scan_error_has_recoverable(self):
        # SCENARIO: Error response structure check
        # WHY: Every error must declare whether it is recoverable
        # EXPECTED: recoverable is a bool
        result = call_tool(
            "mltk_scan",
            path="/no/such/path.py",
        )
        assert_error(result)
        assert isinstance(result["recoverable"], bool)

    def test_scan_error_has_suggested_action(self):
        # SCENARIO: Error response structure check
        # WHY: Every error must give the agent a suggested action
        # EXPECTED: suggested_action is a non-empty string
        result = call_tool(
            "mltk_scan",
            path="/no/such/path.py",
        )
        assert_error(result)
        assert isinstance(result["suggested_action"], str)
        assert len(result["suggested_action"]) > 0

    def test_scan_returns_valid_json(self, tmp_path):
        # SCENARIO: Raw output format validation
        # WHY: MCP tools must always return well-formed JSON
        # EXPECTED: Raw string parses as JSON with status key
        py_file = tmp_path / "valid.py"
        py_file.write_text("pass\n")

        with _patch_scan():
            raw = call_tool_raw("mltk_scan", path=str(py_file))

        data = assert_valid_json(raw)
        assert data["status"] == "ok"

    def test_scan_default_scanners_is_all(self, tmp_path):
        # SCENARIO: Omit scanners parameter entirely
        # WHY: Default should be "all", not empty or error
        # EXPECTED: enabled is "all"
        py_file = tmp_path / "default.py"
        py_file.write_text("pass\n")

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(py_file))

        assert_ok(result)
        assert result["enabled"] == "all"

    def test_scan_empty_directory(self, tmp_path):
        # SCENARIO: Scan a directory with no .py files
        # WHY: Empty dirs should succeed with file_count=0
        # EXPECTED: status=ok, file_count=0, python_files is empty
        (tmp_path / "readme.txt").write_text("nothing here\n")

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(tmp_path))

        assert_ok(result)
        assert result["file_count"] == 0
        assert result["python_files"] == []

    def test_scan_file_cap_50(self, tmp_path):
        # SCENARIO: Directory with >50 .py files
        # WHY: Server caps python_files at [:50]
        # EXPECTED: file_count == 50 even with 55 files
        for i in range(55):
            (tmp_path / f"mod_{i:03d}.py").write_text(f"x = {i}\n")

        with _patch_scan():
            result = call_tool("mltk_scan", path=str(tmp_path))

        assert_ok(result)
        assert result["file_count"] == 50


def _write_report(tmp_path, payload=None):
    """Write a saved scan report with findings from two scanners."""
    report = tmp_path / "report.json"
    report.write_text(json.dumps(payload or {
        "findings": [
            {"name": "drift_check", "severity": "critical",
             "scanner_name": "drift"},
            {"name": "bias_check", "severity": "warning",
             "scanner_name": "bias"},
            {"name": "custom_check", "severity": "info",
             "scanner_name": "latency"},
        ],
        "scanners_run": ["drift", "bias", "latency"],
        "scanners_skipped": ["overfit"],
        "scanners_errored": {"robustness": "boom"},
        "duration_ms": 7,
    }))
    return report


class TestMltkScanReportFilter:
    """The scanners filter on the saved-report (JSON) branch."""

    def test_filter_applies_to_findings(self, tmp_path):
        # SCENARIO: Saved report, scanners="bias"
        # WHY: The JSON branch used to ignore the filter entirely
        # EXPECTED: only bias findings; scanners_run filtered the same way
        report = _write_report(tmp_path)

        result = call_tool("mltk_scan", path=str(report), scanners="bias")

        assert_ok(result)
        assert [f["scanner_name"] for f in result["findings"]] == ["bias"]
        assert result["scanners_run"] == ["bias"]
        assert result["scanners_filter"] == ["bias"]
        assert result["scanners_not_in_report"] == []
        # Next step follows the filtered findings (warning, not critical).
        assert result["suggested_next_step"].startswith("Warnings")

    def test_custom_scanner_from_report_accepted(self, tmp_path):
        # SCENARIO: Filter by a custom scanner name present in the report
        # WHY: Mirror -- names the report ran stay valid even though
        #      they are not built-ins
        # EXPECTED: status=ok, only that scanner's findings
        report = _write_report(tmp_path)

        result = call_tool(
            "mltk_scan", path=str(report), scanners="latency",
        )

        assert_ok(result)
        assert [f["name"] for f in result["findings"]] == ["custom_check"]
        assert result["scanners_filter"] == ["latency"]

    def test_names_from_skipped_and_errored_accepted(self, tmp_path):
        # SCENARIO: Filter by names seen only in skipped/errored lists
        # WHY: They are names the report knows about, so they are valid,
        #      but the report has no findings for them
        # EXPECTED: status=ok, no findings; each is reported as skipped or
        #           errored (with the error), not as absent from the report
        report = _write_report(tmp_path, {
            "findings": [],
            "scanners_run": [],
            "scanners_skipped": ["my_skip"],
            "scanners_errored": {"my_err": "boom"},
        })

        result = call_tool(
            "mltk_scan", path=str(report), scanners="my_skip,my_err",
        )

        assert_ok(result)
        assert result["findings"] == []
        assert result["scanners_not_in_report"] == []
        assert result["scanners_skipped"] == ["my_skip"]
        assert result["scanners_errored"] == {"my_err": "boom"}
        step = result["suggested_next_step"]
        assert "my_err: boom" in step
        assert "skipped" in step
        assert "Only informational" not in step

    def test_scanner_with_findings_but_absent_from_scanners_run(self, tmp_path):
        # SCENARIO: An older or hand-written report has a drift finding
        #           but no scanners_run list
        # WHY: The finding proves the scanner ran; saying it "did not run"
        #      would contradict the findings returned
        # EXPECTED: finding returned, drift not listed as not in report
        report = _write_report(tmp_path, {
            "findings": [{
                "name": "a", "severity": "critical",
                "scanner_name": "drift",
            }],
        })

        result = call_tool("mltk_scan", path=str(report), scanners="drift")

        assert_ok(result)
        assert [f["name"] for f in result["findings"]] == ["a"]
        assert result["scanners_not_in_report"] == []
        assert "did not run" not in result["suggested_next_step"]

    def test_non_object_findings_refused(self, tmp_path):
        # SCENARIO: findings holds non-object items
        # WHY: They used to vanish silently under a filter
        # EXPECTED: error naming the findings shape, for 'all' and a filter
        report = _write_report(tmp_path, {
            "findings": [1, "x"], "scanners_run": ["data"],
        })

        for scanners in ("all", "data"):
            result = call_tool(
                "mltk_scan", path=str(report), scanners=scanners,
            )
            assert_error(result)
            assert "list of JSON objects" in result["error"]

    def test_null_severity_does_not_crash(self, tmp_path):
        # Mirror of the shape check: a well-formed finding with a null
        # severity is still returned, with a normal next step.
        report = _write_report(tmp_path, {
            "findings": [{"name": "a", "severity": None, "scanner_name": ""}],
            "scanners_run": ["data"],
        })

        result = call_tool("mltk_scan", path=str(report), scanners="data")

        assert_ok(result)
        assert len(result["unattributed_findings"]) == 1

    def test_builtin_not_run_reported(self, tmp_path):
        # SCENARIO: Filter by a built-in the report did not run
        # WHY: An empty result must say the scanner did not run, not
        #      read as a clean pass for it
        # EXPECTED: status=ok, no findings, name in scanners_not_in_report
        report = _write_report(tmp_path)

        result = call_tool(
            "mltk_scan", path=str(report), scanners="drift,calibration",
        )

        assert_ok(result)
        assert [f["scanner_name"] for f in result["findings"]] == ["drift"]
        assert result["scanners_run"] == ["drift"]
        assert result["scanners_not_in_report"] == ["calibration"]

    def test_unattributed_findings_returned_under_filter(self, tmp_path):
        # SCENARIO: Findings with no / empty scanner_name, filter "drift"
        # WHY: They cannot be attributed to the selection, but dropping
        #      them made the response read as clean
        # EXPECTED: attributed ones in findings, the rest in
        #      unattributed_findings, next step counts them and says so
        report = _write_report(tmp_path, {
            "findings": [
                {"name": "a", "severity": "info",
                 "scanner_name": "drift"},
                {"name": "b", "severity": "critical"},
                {"name": "c", "severity": "info", "scanner_name": ""},
            ],
            "scanners_run": ["drift"],
        })

        result = call_tool("mltk_scan", path=str(report), scanners="drift")

        assert_ok(result)
        assert [f["name"] for f in result["findings"]] == ["a"]
        assert [f["name"] for f in result["unattributed_findings"]] == [
            "b", "c",
        ]
        assert result["scanners_run"] == ["drift"]
        step = result["suggested_next_step"]
        assert step.startswith("Critical")
        assert "no scanner name" in step
        assert "not filtered" in step

    def test_filter_without_unattributed_has_empty_list(self, tmp_path):
        # SCENARIO: Filter on a report whose findings are all attributed
        # WHY: Mirror -- the key is stable and empty, no extra text
        # EXPECTED: unattributed_findings == [], no "no scanner name" text
        report = _write_report(tmp_path)

        result = call_tool("mltk_scan", path=str(report), scanners="bias")

        assert_ok(result)
        assert result["unattributed_findings"] == []
        assert "no scanner name" not in result["suggested_next_step"]

    def test_all_keeps_unattributed_findings_inline(self, tmp_path):
        # SCENARIO: scanners="all" on a report with an unnamed finding
        # WHY: Mirror -- no filter, nothing is moved
        # EXPECTED: all findings in order, no unattributed_findings key
        report = _write_report(tmp_path, {
            "findings": [
                {"name": "a", "severity": "info", "scanner_name": "drift"},
                {"name": "b", "severity": "warning"},
            ],
            "scanners_run": ["drift"],
        })

        result = call_tool("mltk_scan", path=str(report), scanners="all")

        assert_ok(result)
        assert [f["name"] for f in result["findings"]] == ["a", "b"]
        assert "unattributed_findings" not in result
        assert result["suggested_next_step"].startswith("Warnings")

    def test_not_run_scanner_next_step_says_so(self, tmp_path):
        # SCENARIO: Filter only by a built-in the report did not run
        # WHY: "Only informational findings" would read as a clean pass
        # EXPECTED: next step says it did not run and suggests a re-run
        report = _write_report(tmp_path)

        result = call_tool(
            "mltk_scan", path=str(report), scanners="calibration",
        )

        assert_ok(result)
        assert result["findings"] == []
        step = result["suggested_next_step"]
        assert "calibration" in step
        assert "did not run" in step
        assert "re-run" in step
        assert "Only informational" not in step

    def test_not_run_scanner_mentioned_with_findings(self, tmp_path):
        # SCENARIO: Filter by one scanner that ran and one that did not
        # WHY: The normal next step must not hide the missing scanner
        # EXPECTED: critical next step plus a not-run note for calibration
        report = _write_report(tmp_path)

        result = call_tool(
            "mltk_scan", path=str(report), scanners="drift,calibration",
        )

        assert_ok(result)
        step = result["suggested_next_step"]
        assert step.startswith("Critical")
        assert "calibration" in step
        assert "did not run" in step

    def test_report_not_object_refused(self, tmp_path):
        # SCENARIO: report.json holds a JSON array
        # WHY: Only an object can be a scan report
        # EXPECTED: status=error naming the object requirement
        report = tmp_path / "report.json"
        report.write_text("[1, 2]")

        result = call_tool("mltk_scan", path=str(report))

        assert_error(result)
        assert "must be a JSON object" in result["error"]

    def test_unknown_name_refused(self, tmp_path):
        # SCENARIO: Saved report, a name neither built-in nor in the report
        # WHY: Unknown names must be refused, never silently dropped
        # EXPECTED: status=error naming the value and listing valid names
        report = _write_report(tmp_path)

        result = call_tool(
            "mltk_scan", path=str(report), scanners="bias,nosuch",
        )

        assert_error(result)
        assert "nosuch" in result["error"]
        assert "latency" in result["error"]
        assert "calibration" in result["error"]

    def test_all_uppercase_returns_everything(self, tmp_path):
        # SCENARIO: Saved report, scanners="ALL"
        # WHY: Mirror -- the case-insensitive sentinel disables the filter
        # EXPECTED: every finding, scanners_filter == "all"
        report = _write_report(tmp_path)

        result = call_tool("mltk_scan", path=str(report), scanners="ALL")

        assert_ok(result)
        assert len(result["findings"]) == 3
        assert result["scanners_run"] == ["drift", "bias", "latency"]
        assert result["scanners_filter"] == "all"
        assert result["scanners_not_in_report"] == []
        assert result["suggested_next_step"].startswith("Critical")

    def test_empty_selection_refused(self, tmp_path):
        # SCENARIO: Saved report, scanners=","
        # WHY: An empty selection must not mean "all"
        # EXPECTED: status=error
        report = _write_report(tmp_path)

        result = call_tool("mltk_scan", path=str(report), scanners=",")

        assert_error(result)
        assert "all" in result["error"]


class TestMltkScanAllOnEmptyReport:
    """scanners='all' on a report where nothing ran is not a clean result."""

    def test_nothing_ran_next_step_says_so(self, tmp_path):
        report = _write_report(tmp_path, {
            "findings": [], "scanners_run": [],
            "scanners_skipped": ["calibration"],
        })

        result = call_tool("mltk_scan", path=str(report), scanners="all")

        assert_ok(result)
        step = result["suggested_next_step"]
        assert "No scanner ran" in step
        assert "calibration" in step
        assert "Only informational" not in step

    def test_errored_scanner_named_with_error(self, tmp_path):
        report = _write_report(tmp_path, {
            "findings": [], "scanners_run": ["data"],
            "scanners_errored": {"drift": "boom"},
        })

        result = call_tool("mltk_scan", path=str(report), scanners="all")

        assert_ok(result)
        assert "drift: boom" in result["suggested_next_step"]

    def test_clean_report_keeps_informational_step(self, tmp_path):
        # Mirror: a scanner ran, nothing errored, no findings -> clean.
        report = _write_report(tmp_path, {
            "findings": [], "scanners_run": ["data"],
        })

        result = call_tool("mltk_scan", path=str(report), scanners="all")

        assert_ok(result)
        assert result["suggested_next_step"].startswith("Only informational")
