"""``mltk list --domain`` filters the listing to one domain."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    code = (
        "import sys; "
        f"sys.argv = ['mltk'] + {list(args)!r}; "
        "from mltk.cli.app import main; main()"
    )
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"},
    )


def test_unknown_domain_refused() -> None:
    result = _run_cli("list", "--domain", "nope")

    assert result.returncode == 1, result.stdout + result.stderr
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    assert "nope" in lines[0]
    from mltk.cli._discovery import DOMAIN_KEYS

    for key in DOMAIN_KEYS:
        assert key in lines[0]


def test_known_domain_lists_only_that_category() -> None:
    result = _run_cli("list", "--domain", "llm")

    assert result.returncode == 0, result.stdout + result.stderr
    headers = [
        ln for ln in result.stdout.splitlines()
        if ln and not ln.startswith((" ", "mltk assertions"))
    ]
    assert len(headers) == 1
    assert headers[0].startswith("LLM Evaluation (")


def test_domain_accepts_label_case_insensitive() -> None:
    by_key = _run_cli("list", "--domain", "llm")
    by_label = _run_cli("list", "--domain", "llm evaluation")
    upper = _run_cli("list", "--domain", "LLM")

    assert by_key.returncode == by_label.returncode == upper.returncode == 0
    assert by_key.stdout == by_label.stdout == upper.stdout


def test_domain_with_keyword() -> None:
    result = _run_cli("list", "drift", "--domain", "data")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Data Quality (" in result.stdout
    assert "Monitoring (" not in result.stdout
    assert "assert_no_drift" in result.stdout


def test_domain_json_format() -> None:
    result = _run_cli("list", "--domain", "llm", "--format", "json")

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert list(payload["modules"]) == ["LLM Evaluation"]
    assert payload["total"] == len(payload["modules"]["LLM Evaluation"])


def test_unknown_domain_refused_with_json_format() -> None:
    result = _run_cli("list", "--domain", "nope", "--format", "json")

    assert result.returncode == 1
    assert "nope" in result.stdout


def test_default_output_unchanged_and_spans_domains() -> None:
    plain = _run_cli("list")
    blank = _run_cli("list", "--domain", "")

    assert plain.returncode == 0
    assert "Data Quality (" in plain.stdout
    assert "LLM Evaluation (" in plain.stdout
    assert blank.stdout == plain.stdout


@pytest.mark.parametrize("key", ["data", "llm", "nlp"])
def test_each_key_mirror(key: str) -> None:
    result = _run_cli("list", "--domain", key, "--format", "json")

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["total"] >= 0
