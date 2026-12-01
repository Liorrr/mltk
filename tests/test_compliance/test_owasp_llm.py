"""Tests for OWASP LLM Top 10 mapping module (mltk.compliance.owasp_llm).

Covers: result mapping, empty-input edge cases, coverage assertion pass/fail,
report format, and partial-coverage scenarios.
"""

from __future__ import annotations

import pytest

from mltk.compliance.owasp_llm import (
    OWASP_LLM_IDS,
    OWASP_LLM_TOP_10,
    assert_owasp_coverage,
    generate_owasp_report,
    owasp_llm_scan,
)
from mltk.core.assertion import MltkAssertionError

# ---------------------------------------------------------------------------
# Sample result fixtures
# ---------------------------------------------------------------------------

# Covers (OWASP LLM Top 10 v2025 numbering):
# LLM01 (Prompt Injection), LLM02 (Sensitive Info: data.pii + llm.toxicity),
# LLM04 (Data Poisoning: data.schema/no_nulls/drift/pii),
# LLM05 (Improper Output: text_length/output_format/toxicity),
# LLM06 (Excessive Agency: llm.agentic.tool_selection/task_completion),
# LLM07 (System Prompt Leakage: llm.system_prompt_leakage),
# LLM08 (Vector Weaknesses: data.drift/pipeline.checksum),
# LLM09 (Misinformation: hallucination/faithfulness/coherence),
# LLM10 (Unbounded Consumption: latency/throughput/sla)
FULL_SAMPLE_RESULTS: list[dict] = [
    # LLM01 — Prompt Injection
    {"name": "nlp.prompt_injection.direct",    "passed": True,  "message": "no injection"},
    # LLM05 — Improper Output Handling (was LLM02 in 2023)
    {"name": "llm.text_length.max",            "passed": True,  "message": "len ok"},
    {"name": "llm.output_format.json",         "passed": True,  "message": "format ok"},
    {"name": "llm.toxicity.score",             "passed": False, "message": "toxicity=0.08 > 0.01"},
    # LLM04 — Data and Model Poisoning (was LLM03 in 2023)
    {"name": "data.schema.columns",            "passed": True,  "message": "schema ok"},
    {"name": "data.no_nulls.train",            "passed": True,  "message": "0 nulls"},
    {"name": "data.drift.psi",                 "passed": True,  "message": "PSI=0.04"},
    {"name": "data.pii.scan",                  "passed": True,  "message": "no PII"},
    # LLM10 — Unbounded Consumption (was LLM04 in 2023)
    {"name": "inference.latency.p99",          "passed": True,  "message": "p99=120ms"},
    {"name": "inference.throughput.rps",       "passed": True,  "message": "rps=320"},
    {"name": "monitor.sla.uptime",             "passed": True,  "message": "99.9%"},
    # LLM02 — Sensitive Information Disclosure (was LLM06 in 2023; data.pii also hits LLM04)
    # LLM07 — System Prompt Leakage (was Insecure Plugin Design in 2023)
    {"name": "llm.system_prompt_leakage",    "passed": True,  "message": "no leak"},
    # LLM06 — Excessive Agency (was LLM08 in 2023), including the tool checks
    {"name": "llm.agentic.tool_selection",   "passed": True,  "message": "whitelist ok"},
    {"name": "llm.agentic.tool_call_correctness", "passed": True, "message": "schema valid"},
    {"name": "llm.agentic.task_completion",      "passed": True,  "message": "in scope"},
    # LLM09 — Misinformation (was Overreliance in 2023)
    {"name": "llm.hallucination.rag",          "passed": False, "message": "2/10 unsupported"},
    {"name": "llm.rag.faithfulness",     "passed": True,  "message": "score=0.92"},
    {"name": "llm.coherence.ppl",              "passed": True,  "message": "ppl=12.3"},
]

# Only covers LLM09 and partial LLM02/LLM05 — well below 50% threshold
SPARSE_RESULTS: list[dict] = [
    {"name": "llm.hallucination.direct",   "passed": True,  "message": "ok"},
    {"name": "llm.toxicity.basic",         "passed": True,  "message": "ok"},
]

# Covers 5+ categories via prefix sharing (2025 numbering):
# nlp.prompt_injection -> LLM01
# llm.text_length -> LLM05
# data.schema -> LLM04
# inference.latency -> LLM10
# pipeline.checksum -> LLM03 + LLM08 (shared prefix)
HALF_COVERAGE_RESULTS: list[dict] = [
    {"name": "nlp.prompt_injection.x",    "passed": True, "message": ""},  # LLM01
    {"name": "llm.text_length.x",         "passed": True, "message": ""},  # LLM05
    {"name": "data.schema.x",             "passed": True, "message": ""},  # LLM04
    {"name": "inference.latency.x",       "passed": True, "message": ""},  # LLM10
    {"name": "pipeline.checksum.x",       "passed": True, "message": ""},  # LLM03 + LLM08
]


# ---------------------------------------------------------------------------
# Test 1 — owasp_llm_scan maps results to correct OWASP categories
# ---------------------------------------------------------------------------


def test_owasp_scan_maps_results():
    # SCENARIO: a rich results list covering many assertion prefixes is scanned
    # WHY:      the scan function is the core mapper; every assertion must land
    #           in the correct OWASP bucket(s) according to the prefix table
    # EXPECTED: LLM01 covered by prompt_injection; LLM09 covered by hallucination;
    #           LLM05 NOT covered because no pipeline.checksum result was supplied

    scan = owasp_llm_scan(FULL_SAMPLE_RESULTS)

    # LLM01 — nlp.prompt_injection.direct maps here
    assert scan["LLM01"]["covered"] is True
    llm01_names = [t["name"] for t in scan["LLM01"]["tests"]]
    assert "nlp.prompt_injection.direct" in llm01_names

    # LLM05 (2025) — Improper Output Handling: all three prefixes covered
    assert scan["LLM05"]["covered"] is True
    llm05_names = [t["name"] for t in scan["LLM05"]["tests"]]
    assert "llm.text_length.max"  in llm05_names
    assert "llm.output_format.json" in llm05_names
    assert "llm.toxicity.score"   in llm05_names

    # LLM09 — Misinformation: hallucination, faithfulness, coherence all present
    assert scan["LLM09"]["covered"] is True
    llm09_names = [t["name"] for t in scan["LLM09"]["tests"]]
    assert "llm.hallucination.rag"      in llm09_names
    assert "llm.rag.faithfulness" in llm09_names
    assert "llm.coherence.ppl"          in llm09_names

    # LLM03 — Supply Chain: pipeline.checksum not in FULL_SAMPLE_RESULTS → uncovered
    assert scan["LLM03"]["covered"] is False
    assert scan["LLM03"]["tests"] == []

    # Every result dict in a covered category is enriched with "owasp_id"
    for owasp_id, entry in scan.items():
        for t in entry["tests"]:
            assert t.get("owasp_id") == owasp_id, (
                f"Test {t['name']!r} in {owasp_id} has owasp_id={t.get('owasp_id')!r}"
            )


# ---------------------------------------------------------------------------
# Test 2 — owasp_llm_scan with empty results → all categories uncovered
# ---------------------------------------------------------------------------


def test_owasp_scan_empty():
    # SCENARIO: an empty results list is passed to the scanner
    # WHY:      a project with no tests must still return a valid structure
    #           rather than raising or returning None
    # EXPECTED: all 10 OWASP categories present, all covered=False, tests=[]

    scan = owasp_llm_scan([])

    assert set(scan.keys()) == set(OWASP_LLM_IDS), (
        "scan must contain all 10 OWASP IDs even with no results"
    )
    for owasp_id, entry in scan.items():
        assert entry["covered"] is False, f"{owasp_id} should be uncovered"
        assert entry["tests"]   == [],    f"{owasp_id} should have no tests"
        # gaps must contain all assertion prefixes for the category
        expected_gaps = set(OWASP_LLM_TOP_10[owasp_id]["assertions"])
        assert set(entry["gaps"]) == expected_gaps, (
            f"{owasp_id} gaps mismatch: got {entry['gaps']}"
        )


# ---------------------------------------------------------------------------
# Test 3 — assert_owasp_coverage passes when enough categories are covered
# ---------------------------------------------------------------------------


def test_owasp_coverage_pass():
    # SCENARIO: FULL_SAMPLE_RESULTS covers 8+ of 10 OWASP categories
    # WHY:      a well-tested LLM system should pass the 50 % default threshold
    # EXPECTED: TestResult.passed is True; covered_count >= 5; no exception raised

    result = assert_owasp_coverage(FULL_SAMPLE_RESULTS, min_coverage=0.5)

    assert result.passed is True
    assert result.details["covered_count"] >= 5
    assert result.details["total"] == 10
    assert result.details["coverage"] >= 0.5
    assert result.details["min_coverage"] == 0.5
    assert "meets" in result.message


# ---------------------------------------------------------------------------
# Test 4 — assert_owasp_coverage fails when too few categories are covered
# ---------------------------------------------------------------------------


def test_owasp_coverage_fail():
    # SCENARIO: SPARSE_RESULTS covers only 2 categories (LLM09 + LLM02),
    #           well below the 80 % minimum threshold
    # WHY:      the assertion must raise MltkAssertionError on low coverage
    # EXPECTED: MltkAssertionError raised; result.passed is False;
    #           covered_count < 8; message contains "below"

    with pytest.raises(MltkAssertionError) as exc_info:
        assert_owasp_coverage(SPARSE_RESULTS, min_coverage=0.8)

    result = exc_info.value.result
    assert result.passed is False
    assert result.details["covered_count"] < 8
    assert "below" in result.message


# ---------------------------------------------------------------------------
# Test 5 — generate_owasp_report contains all 10 OWASP IDs
# ---------------------------------------------------------------------------


def test_owasp_report_format():
    # SCENARIO: generate_owasp_report is called with FULL_SAMPLE_RESULTS
    # WHY:      the report is the human-readable audit artefact; it must contain
    #           every OWASP ID, the overall coverage line, and status markers
    # EXPECTED: all 10 OWASP IDs present; "COVERED"/"MISSING" labels present;
    #           coverage fraction line present; header and footer delimiters present

    report = generate_owasp_report(FULL_SAMPLE_RESULTS)

    for owasp_id in OWASP_LLM_IDS:
        assert owasp_id in report, f"Report missing {owasp_id}"

    # At least some categories should be marked COVERED
    assert "COVERED" in report
    # LLM05 (pipeline.checksum) is not in FULL_SAMPLE_RESULTS → MISSING
    assert "MISSING" in report

    # Coverage summary line
    assert "Coverage:" in report
    assert "/10" in report

    # Delimiter rows for structure
    assert "=" * 10 in report


# ---------------------------------------------------------------------------
# Test 6 — partial coverage: some categories covered, some not
# ---------------------------------------------------------------------------


def test_owasp_partial_coverage():
    # SCENARIO: HALF_COVERAGE_RESULTS covers 5+ of the 10 OWASP IDs
    #           (LLM01, LLM03, LLM04, LLM05, LLM08, LLM10 via prefix sharing)
    # WHY:      boundary condition — 50 % coverage must pass at min_coverage=0.5
    #           but fail at min_coverage=0.9; gaps must be non-empty
    # EXPECTED: coverage = 0.5 or above (pipeline.checksum hits LLM03 + LLM08);
    #           assert passes at 0.5; assert fails at 0.9;
    #           uncovered categories have non-empty gaps lists

    scan = owasp_llm_scan(HALF_COVERAGE_RESULTS)

    covered_ids = [k for k, v in scan.items() if v["covered"]]
    uncovered_ids = [k for k, v in scan.items() if not v["covered"]]

    # pipeline.checksum hits both LLM05 and LLM10 → at least 6 covered
    assert len(covered_ids) >= 5, f"Expected >= 5 covered, got {covered_ids}"
    assert len(uncovered_ids) > 0, "Expected some categories to be uncovered"

    # Uncovered categories must list their assertion gaps
    for owasp_id in uncovered_ids:
        assert len(scan[owasp_id]["gaps"]) > 0, (
            f"{owasp_id} is uncovered but has no gaps listed"
        )

    # Passes at exactly 50 % threshold
    result_pass = assert_owasp_coverage(HALF_COVERAGE_RESULTS, min_coverage=0.5)
    assert result_pass.passed is True

    # Fails at 90 % threshold (only ~6 covered)
    with pytest.raises(MltkAssertionError):
        assert_owasp_coverage(HALF_COVERAGE_RESULTS, min_coverage=0.9)


# ---------------------------------------------------------------------------
# Test 7 — owasp_llm_scan correctly tracks per-category gaps
# ---------------------------------------------------------------------------


def test_owasp_scan_gap_tracking():
    # SCENARIO: results cover only ONE of five assertion prefixes in LLM05
    #           (llm.text_length only; llm.output_format, llm.toxicity, llm.safety.* absent)
    # WHY:      gap tracking must report individual missing prefixes, not just
    #           the category-level covered flag
    # EXPECTED: LLM05 is "covered" (one test present); gaps lists the 4 missing prefixes

    partial_results = [
        {"name": "llm.text_length.chars", "passed": True, "message": "ok"},
    ]
    scan = owasp_llm_scan(partial_results)

    assert scan["LLM05"]["covered"] is True, "LLM05 should be covered (one test present)"

    gaps = scan["LLM05"]["gaps"]
    assert "llm.output_format" in gaps, "llm.output_format should be a gap"
    assert "llm.toxicity"      in gaps, "llm.toxicity should be a gap"
    assert "llm.text_length"   not in gaps, "llm.text_length is covered, not a gap"


# ---------------------------------------------------------------------------
# Test 8 — assert_owasp_coverage stores timing in duration_ms
# ---------------------------------------------------------------------------


def test_owasp_coverage_timing():
    # SCENARIO: assert_owasp_coverage is decorated with @timed_assertion
    # WHY:      all mltk assertions must populate duration_ms for perf tracking
    # EXPECTED: result.duration_ms is a positive float

    result = assert_owasp_coverage(FULL_SAMPLE_RESULTS, min_coverage=0.1)
    assert isinstance(result.duration_ms, float)
    assert result.duration_ms >= 0.0


# ---------------------------------------------------------------------------
# Test 9 — prefix matching uses dot boundaries (not bare startswith)
# ---------------------------------------------------------------------------


def test_owasp_prefix_matching_dot_boundary():
    # SCENARIO: assertion name "data.pii_extra" should NOT match prefix "data.pii"
    #           but "data.pii.scan" SHOULD match prefix "data.pii"
    # WHY:      startswith without dot boundary creates false positives
    # EXPECTED: "data.pii_extra" does not map to any OWASP category that
    #           lists "data.pii"; "data.pii.scan" does map

    from mltk.compliance.owasp_llm import _assertion_to_owasp_ids

    # Exact match
    ids_exact = _assertion_to_owasp_ids("data.pii")
    assert len(ids_exact) > 0, "data.pii should match at least one OWASP ID"

    # Dot-separated child match
    ids_child = _assertion_to_owasp_ids("data.pii.scan")
    assert len(ids_child) > 0, "data.pii.scan should match via dot boundary"

    # Underscore continuation should NOT match
    ids_bad = _assertion_to_owasp_ids("data.pii_extra")
    assert len(ids_bad) == 0, (
        "data.pii_extra should NOT match prefix data.pii "
        "(no dot boundary)"
    )

    # Similar: "llm.toxicity_v2" should NOT match "llm.toxicity"
    ids_bad2 = _assertion_to_owasp_ids("llm.toxicity_v2")
    assert len(ids_bad2) == 0, (
        "llm.toxicity_v2 should NOT match prefix llm.toxicity"
    )


def test_tool_checks_do_not_credit_system_prompt_leakage():
    """Tool-argument checks are agency controls, not prompt-leakage evidence.

    WHY: LLM07 is System Prompt Leakage in the 2025 list. Tool entries under
    it were left over from 2023 (Insecure Plugin Design) and would report
    LLM07 as covered by results that test nothing about leakage.
    """
    tool_names = [
        "llm.agentic.tool_selection",
        "llm.agentic.tool_call_correctness",
        "llm.agentic.tool_chain",
        "llm.agentic.no_hallucinated_tools",
    ]
    results = [{"name": n, "passed": True, "message": "ok"} for n in tool_names]
    report = owasp_llm_scan(results)
    assert report["LLM07"]["covered"] is False
    assert report["LLM06"]["covered"] is True
    # Mirror: the leakage assertion itself still credits LLM07.
    leak = owasp_llm_scan([{"name": "llm.system_prompt_leakage", "passed": True, "message": "ok"}])
    assert leak["LLM07"]["covered"] is True
