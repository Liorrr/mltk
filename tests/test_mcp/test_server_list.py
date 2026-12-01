"""Tests for mltk_list MCP tool.

Validates assertion discovery, filtering by text and domain,
response schema, and edge cases (empty results).
"""
from __future__ import annotations

import re
from unittest.mock import patch

from ._helpers import (
    assert_error,
    assert_ok,
    assert_valid_json,
    call_tool,
    call_tool_raw,
)

# ----------------------------------------------------------
# Shared mock data
# ----------------------------------------------------------

MOCK_ALL = {
    "data": [
        {"name": "assert_no_drift", "doc": "Detect distribution drift"},
        {"name": "assert_no_nulls", "doc": "Check for null values"},
    ],
    "model": [
        {"name": "assert_metric", "doc": "Validate model metric"},
    ],
    "llm": [
        {"name": "assert_faithfulness", "doc": "Check RAG faithfulness"},
    ],
}

MOCK_DRIFT_ONLY = {
    "data": [
        {"name": "assert_no_drift", "doc": "Detect distribution drift"},
    ],
}

MOCK_MODEL_ONLY = {
    "model": [
        {"name": "assert_metric", "doc": "Validate model metric"},
    ],
}

MOCK_LLM_ONLY = {
    "llm": [
        {"name": "assert_faithfulness", "doc": "Check RAG faithfulness"},
    ],
}

MOCK_EMPTY: dict = {}

_PATCH_TARGET = "mltk.cli._discovery.discover_assertions"


class TestMltkList:
    """mltk_list tool — assertion discovery and filtering."""

    def test_list_all(self) -> None:
        # SCENARIO: Call with no filters.
        # WHY: Default invocation should return every assertion.
        # EXPECTED: status=ok, assertions list is non-empty.
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            result = call_tool("mltk_list")
        assert_ok(result)
        assert len(result["assertions"]) > 0

    def test_list_filter_text(self) -> None:
        # SCENARIO: Pass filter_text="drift".
        # WHY: Text filter narrows results to matching entries.
        # EXPECTED: status=ok, only drift-related assertions returned.
        with patch(_PATCH_TARGET, return_value=MOCK_DRIFT_ONLY):
            result = call_tool("mltk_list", filter_text="drift")
        assert_ok(result)
        assert all(
            "drift" in a["name"] or "drift" in a["description"].lower()
            for a in result["assertions"]
        )

    def test_list_filter_domain(self) -> None:
        # SCENARIO: Pass domain="model" with no text filter.
        # WHY: Domain filter restricts to a single category.
        # EXPECTED: status=ok, only model-domain assertions returned.
        with patch(_PATCH_TARGET, return_value=MOCK_MODEL_ONLY):
            result = call_tool("mltk_list", domain="model")
        assert_ok(result)
        assert all(
            a["domain"] == "model" for a in result["assertions"]
        )

    def test_list_empty_filter_returns_all(self) -> None:
        # SCENARIO: Explicitly pass filter_text="".
        # WHY: Empty string should behave like no filter.
        # EXPECTED: status=ok, full set returned.
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            result = call_tool("mltk_list", filter_text="")
        assert_ok(result)
        assert result["total"] == 4

    def test_response_has_total_count(self) -> None:
        # SCENARIO: Inspect the total field.
        # WHY: Agents use total to decide if results are complete.
        # EXPECTED: total matches len(assertions).
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            result = call_tool("mltk_list")
        assert_ok(result)
        assert result["total"] == len(result["assertions"])

    def test_response_has_assertions_array(self) -> None:
        # SCENARIO: Verify assertions is a list.
        # WHY: Downstream code iterates over assertions.
        # EXPECTED: assertions key exists and is a list.
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            result = call_tool("mltk_list")
        assert_ok(result)
        assert isinstance(result["assertions"], list)

    def test_each_assertion_has_name(self) -> None:
        # SCENARIO: Check every assertion entry has a name.
        # WHY: Name is required for referencing assertions in tests.
        # EXPECTED: All entries have a non-empty "name" string.
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            result = call_tool("mltk_list")
        assert_ok(result)
        for a in result["assertions"]:
            assert "name" in a
            assert isinstance(a["name"], str)
            assert len(a["name"]) > 0

    def test_each_assertion_has_description(self) -> None:
        # SCENARIO: Check every assertion entry has a description.
        # WHY: Descriptions help agents pick the right assertion.
        # EXPECTED: All entries have a "description" string.
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            result = call_tool("mltk_list")
        assert_ok(result)
        for a in result["assertions"]:
            assert "description" in a
            assert isinstance(a["description"], str)

    def test_filter_drift_matches(self) -> None:
        # SCENARIO: Filter for "drift" and inspect returned names.
        # WHY: Confirms text filter surfaces the right assertions.
        # EXPECTED: Every returned name contains "drift".
        with patch(_PATCH_TARGET, return_value=MOCK_DRIFT_ONLY):
            result = call_tool("mltk_list", filter_text="drift")
        assert_ok(result)
        names = [a["name"] for a in result["assertions"]]
        assert len(names) > 0
        assert all("drift" in n for n in names)

    def test_domain_llm(self) -> None:
        # SCENARIO: Filter by domain="llm".
        # WHY: LLM assertions are a distinct category.
        # EXPECTED: All returned entries have domain="llm".
        with patch(_PATCH_TARGET, return_value=MOCK_LLM_ONLY):
            result = call_tool("mltk_list", domain="llm")
        assert_ok(result)
        assert all(
            a["domain"] == "llm" for a in result["assertions"]
        )

    def test_returns_valid_json(self) -> None:
        # SCENARIO: Validate the raw JSON output string.
        # WHY: MCP transport requires well-formed JSON.
        # EXPECTED: Parseable JSON with a "status" field.
        with patch(_PATCH_TARGET, return_value=MOCK_ALL):
            raw = call_tool_raw("mltk_list")
        assert_valid_json(raw)

    def test_no_results_returns_empty(self) -> None:
        # SCENARIO: Mock returns empty dict (no matches).
        # WHY: Edge case — no assertions match the filter.
        # EXPECTED: status=ok, total=0, assertions=[].
        with patch(_PATCH_TARGET, return_value=MOCK_EMPTY):
            result = call_tool("mltk_list", filter_text="nonexistent")
        assert_ok(result)
        assert result["total"] == 0
        assert result["assertions"] == []

    def test_discover_raises_error(self) -> None:
        # SCENARIO: discover_assertions raises an exception.
        # WHY: Server must catch and return a JSON error.
        # EXPECTED: status=error, not an unhandled exception.
        with patch(
            _PATCH_TARGET,
            side_effect=RuntimeError("discovery failed"),
        ):
            result = call_tool("mltk_list")
        assert_error(result)


# ----------------------------------------------------------
# Domain as a real filter (GH #57)
# ----------------------------------------------------------

_EXPECTED_DOMAINS = (
    "data", "model", "container", "cost", "eval", "llm", "nlp", "cv",
    "speech", "tabular", "rl", "multimodal", "recommendation", "codegen",
    "healthcare", "monitor", "inference", "pipeline", "training",
    "testing", "parity", "compliance",
)


class TestMltkListDomain:
    """domain= restricts discovery to one target and refuses unknowns."""

    def test_domain_keys_derived_from_targets(self) -> None:
        # SCENARIO: Inspect the domain mapping in _discovery
        # WHY: Keys are derived from _SCAN_TARGETS, never typed by hand
        # EXPECTED: exactly the 22 short keys, unique, one per target
        from mltk.cli import _discovery

        assert set(_discovery.DOMAIN_KEYS) == set(_EXPECTED_DOMAINS)
        assert len(_discovery.DOMAIN_KEYS) == len(_discovery._SCAN_TARGETS)
        assert len(set(_discovery.DOMAIN_KEYS)) == len(_discovery.DOMAIN_KEYS)
        for key, target in _discovery.DOMAIN_TARGETS.items():
            assert target.rsplit(".", 1)[-1] == key
        # Every domain has its own label; none overwrote another.
        assert len(_discovery._LABEL_TO_DOMAIN) == len(_discovery.DOMAIN_KEYS)

    def test_known_domain_without_extras_is_empty(self) -> None:
        # SCENARIO: A known domain whose package cannot be imported
        # WHY: Missing optional extras are not an unknown domain
        # EXPECTED: empty result, no error; only that target is scanned
        from mltk.cli import _discovery

        with patch.object(
            _discovery, "_collect_from_package", return_value=[],
        ) as collect:
            result = _discovery.discover_assertions(domain="nlp")
        assert result == {}
        collect.assert_called_once_with("mltk.domains.nlp")

    def test_resolve_domain(self) -> None:
        # SCENARIO: Resolve short keys, labels, case and unknown values
        # WHY: The resolver is the single gate for the domain parameter
        # EXPECTED: key or label (any case) -> key; unknown -> None
        from mltk.cli._discovery import resolve_domain

        assert resolve_domain("llm") == "llm"
        assert resolve_domain(" LLM ") == "llm"
        assert resolve_domain("LLM Evaluation") == "llm"
        assert resolve_domain("llm evaluation") == "llm"
        assert resolve_domain("Data Quality") == "data"
        assert resolve_domain("drift") is None
        assert resolve_domain("domains.llm") is None
        assert resolve_domain("") is None

    def test_discover_unknown_domain_raises(self) -> None:
        # SCENARIO: Call discover_assertions directly with a bad domain
        # WHY: Falling back to every domain is the bug class GH #57 targets
        # EXPECTED: ValueError naming the value
        import pytest

        from mltk.cli._discovery import discover_assertions

        with pytest.raises(ValueError, match="drift"):
            discover_assertions(domain="drift")

    def test_domain_llm_unmocked(self) -> None:
        # SCENARIO: Real discovery with domain="llm"
        # WHY: domain must filter by category, not match "llm" as text
        # EXPECTED: non-empty, every entry in the LLM Evaluation domain
        result = call_tool("mltk_list", domain="llm")
        assert_ok(result)
        assert result["total"] > 0
        assert result["domains"] == ["LLM Evaluation"]
        assert all(
            a["domain"] == "LLM Evaluation" for a in result["assertions"]
        )

    def test_domain_label_form_unmocked(self) -> None:
        # SCENARIO: Mirror -- the display label instead of the short key
        # WHY: Agents read labels from mltk_list output and pass them back
        # EXPECTED: same result set as domain="llm"
        by_key = call_tool("mltk_list", domain="llm")
        by_label = call_tool("mltk_list", domain="LLM Evaluation")
        assert_ok(by_label)
        assert by_label["total"] == by_key["total"] > 0
        assert by_label["domains"] == ["LLM Evaluation"]

    def test_domain_with_filter_text_unmocked(self) -> None:
        # SCENARIO: domain="data" plus filter_text="drift"
        # WHY: filter_text stays a keyword filter inside the chosen domain
        # EXPECTED: non-empty, all Data Quality, every entry matches "drift"
        result = call_tool("mltk_list", domain="data", filter_text="drift")
        whole_domain = call_tool("mltk_list", domain="data")
        assert_ok(result)
        assert 0 < result["total"] < whole_domain["total"]
        for a in result["assertions"]:
            assert a["domain"] == "Data Quality"
        assert any("drift" in a["name"] for a in result["assertions"])

    def test_unknown_domain_refused(self) -> None:
        # SCENARIO: domain="drift" (a keyword, not a domain)
        # WHY: It used to be concatenated into the keyword search
        # EXPECTED: status=error naming the value and listing valid keys
        result = call_tool("mltk_list", domain="drift")
        assert_error(result)
        assert "drift" in result["error"]
        assert "llm" in result["error"]
        assert "compliance" in result["error"]
        assert result["recoverable"] is True

    def test_unknown_domain_refused_before_discovery(self) -> None:
        # SCENARIO: Unknown domain with discovery mocked
        # WHY: Refusal happens before any package is scanned
        # EXPECTED: status=error, discover_assertions never called
        with patch(_PATCH_TARGET, return_value=MOCK_ALL) as mock:
            result = call_tool("mltk_list", domain="vision")
        assert_error(result)
        mock.assert_not_called()

    def test_domain_passed_as_argument(self) -> None:
        # SCENARIO: domain + filter_text with discovery mocked
        # WHY: The domain must reach discovery as its own argument,
        #      not concatenated into the keyword
        # EXPECTED: called with keyword "drift" and domain="data"
        with patch(_PATCH_TARGET, return_value=MOCK_DRIFT_ONLY) as mock:
            result = call_tool(
                "mltk_list", filter_text="drift", domain=" Data Quality ",
            )
        assert_ok(result)
        mock.assert_called_once_with("drift", domain="data")

    def test_blank_domain_lists_all(self) -> None:
        # SCENARIO: Mirror -- domain is whitespace
        # WHY: Blank means no domain filter
        # EXPECTED: discovery called with domain=None
        with patch(_PATCH_TARGET, return_value=MOCK_ALL) as mock:
            result = call_tool("mltk_list", domain="   ")
        assert_ok(result)
        mock.assert_called_once_with("", domain=None)

    def test_docstring_lists_every_domain(self) -> None:
        # SCENARIO: Read the tool docstring agents see
        # WHY: The documented choice list must match what is accepted
        # EXPECTED: every short key appears in the domain arg description
        from ._helpers import registered_tools

        doc = registered_tools["mltk_list"].__doc__ or ""
        domain_doc = doc.split("domain:", 1)[1]
        for key in _EXPECTED_DOMAINS:
            assert re.search(rf"\b{key}\b", domain_doc), key
