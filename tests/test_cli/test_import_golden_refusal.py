"""``mltk import`` refuses golden-only options given without ``--golden``."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\x1b\]8;[^\x1b]*\x1b\\")
REPO_ROOT = Path(__file__).parents[2]
TINY_CSV_REL = "tests/test_importer/fixtures/tiny.csv"


def _run_cli(*args: str, cwd: Path | None = None):
    code = (
        "import sys; "
        f"sys.argv = ['mltk'] + {list(args)!r}; "
        "from mltk.cli.app import main; main()"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(cwd or REPO_ROOT),
        env={**os.environ, "COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"},
    )
    result.stdout = ANSI_RE.sub("", result.stdout)
    result.stderr = ANSI_RE.sub("", result.stderr)
    return result


def _out(result) -> str:
    return result.stdout + result.stderr


@pytest.mark.parametrize(
    ("args", "named"),
    [
        (["--judge"], ["--judge"]),
        (["--golden-key", "id"], ["--golden-key"]),
        (["--golden-key-column", "id"], ["--golden-key-column"]),
        (["--golden-target-column", "gold"], ["--golden-target-column"]),
    ],
)
def test_orphan_option_refused(args, named, tmp_path: Path) -> None:
    out = tmp_path / "test_out.py"
    result = _run_cli(
        "import", TINY_CSV_REL, *args, "--output", str(out)
    )

    assert result.returncode == 1, _out(result)
    text = _out(result)
    for opt in named:
        assert opt in text
    assert "--golden" in text
    assert "require" in text
    assert "no effect" not in text.lower()
    assert not out.exists()


def test_multiple_orphans_named_on_one_line(tmp_path: Path) -> None:
    out = tmp_path / "test_out.py"
    result = _run_cli(
        "import", TINY_CSV_REL, "--judge", "--golden-key", "id",
        "--output", str(out),
    )

    assert result.returncode == 1, _out(result)
    lines = [ln for ln in result.stdout.splitlines() if "--judge" in ln]
    assert len(lines) == 1
    assert "--golden-key" in lines[0]
    assert not out.exists()


def test_refusal_writes_nothing_and_skips_registration(tmp_path: Path) -> None:
    result = _run_cli(
        "import", TINY_CSV_REL, "--judge", "--register",
        cwd=tmp_path,
    )
    # cwd is a scratch dir; the fixture path is resolved from the repo root.
    assert result.returncode == 1, _out(result)
    assert list(tmp_path.iterdir()) == []


def test_options_still_work_with_golden(tmp_path: Path) -> None:
    golden = tmp_path / "golden.csv"
    golden.write_text("id,gold\n1,Paris\n3,Tokyo\n", encoding="utf-8")
    out = tmp_path / "test_golden.py"

    result = _run_cli(
        "import", TINY_CSV_REL,
        "--golden", str(golden),
        "--golden-target-column", "gold",
        "--golden-key", "id",
        "--golden-key-column", "id",
        "--judge",
        "--output", str(out),
    )

    assert result.returncode == 0, _out(result)
    assert out.exists()
    assert "requires" not in result.stdout.lower()


def test_no_golden_options_unchanged(tmp_path: Path) -> None:
    result = _run_cli("import", TINY_CSV_REL, "--no-emit")

    assert result.returncode == 0, _out(result)


def test_empty_golden_counts_as_unset(tmp_path: Path) -> None:
    # --golden "" is not a golden file; the options that need one are
    # refused, as in the mltk_import MCP tool.
    out = tmp_path / "test_out.py"
    result = _run_cli(
        "import", TINY_CSV_REL, "--judge", "--golden", "", "--output", str(out)
    )

    assert result.returncode == 1, _out(result)
    assert "--judge requires --golden" in _out(result)
    assert not out.exists()
