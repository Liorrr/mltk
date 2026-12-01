"""``mltk test`` reports a suite that fails to load as one error line (#57).

The YAML loader refuses unknown keys. The command must turn that refusal
into a short message and exit code 1, not a traceback.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run_test_command(suite: Path) -> subprocess.CompletedProcess[str]:
    code = (
        "import sys; "
        f"sys.argv = ['mltk', 'test', {str(suite)!r}]; "
        "from mltk.cli.app import main; main()"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_unknown_key_is_one_line_error(tmp_path: Path) -> None:
    data = tmp_path / "data.csv"
    data.write_text("a\n1\n2\n", encoding="utf-8")
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"data_source: {data.as_posix()}\n"
        "tests:\n"
        "  - assertion: no_nulls\n"
        "    parms: {columns: [a]}\n",
        encoding="utf-8",
    )
    result = _run_test_command(suite)
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert "Traceback" not in output
    assert "parms" in output
    assert "assertion, name, params" in output


def test_valid_suite_still_runs(tmp_path: Path) -> None:
    # Mirror: the same suite with the right key loads and passes.
    data = tmp_path / "data.csv"
    data.write_text("a\n1\n2\n", encoding="utf-8")
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        f"data_source: {data.as_posix()}\n"
        "tests:\n"
        "  - assertion: no_nulls\n"
        "    params: {columns: [a]}\n",
        encoding="utf-8",
    )
    result = _run_test_command(suite)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1/1 passed" in result.stdout


def test_unset_env_reference_is_one_line_error(tmp_path: Path) -> None:
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "data_source: env:MLTK_TEST_SURELY_UNSET_VAR\n"
        "tests:\n"
        "  - assertion: no_nulls\n",
        encoding="utf-8",
    )
    result = _run_test_command(suite)
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert "Traceback" not in output
    assert "MLTK_TEST_SURELY_UNSET_VAR" in output


def test_invalid_yaml_is_one_line_error(tmp_path: Path) -> None:
    suite = tmp_path / "suite.yaml"
    suite.write_text("tests: [\n", encoding="utf-8")
    result = _run_test_command(suite)
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert "Traceback" not in output
    assert "Invalid test suite" in output
