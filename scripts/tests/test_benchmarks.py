"""Smoke tests for the benchmark harness in benchmarks/.

The harness must keep running (the non-blocking bench workflow is the only
other place it executes), must refuse a source install unless told otherwise,
and must never write host or user identity into results that get committed.
"""
from __future__ import annotations

import getpass
import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
SCRIPTS = ["bench_drift", "bench_pii", "bench_assertions"]

rust = pytest.importorskip("mltk._rust")
needs_rust = pytest.mark.skipif(not rust.RUST_AVAILABLE, reason="Rust extension not built")


def _run(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    # -I as in the bench workflow; the dev environment's mltk is importable
    # because it is installed, not because of the working directory.
    return subprocess.run(
        [sys.executable, "-I", str(BENCH / f"{script}.py"), *args],
        cwd=cwd, capture_output=True, text=True, timeout=600,
    )


@needs_rust
def test_quick_run_writes_all_sections(tmp_path):
    out = tmp_path / "run.json"
    for script in SCRIPTS:
        result = _run(script, "--quick", "--allow-source", "--out", str(out), cwd=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data["sections"]) == {"drift", "pii", "assertions"}

    drift = data["sections"]["drift"]
    engines = {(r["function"], r["input"], r["engine"]) for r in drift["results"]}
    for function in ("ks_test", "psi", "kl_divergence", "js_divergence", "wasserstein",
                     "cosine_similarity"):
        assert {(function, "numpy", e) for e in ("rust", "fallback", "reference")} <= engines
        assert {(function, "list", e) for e in ("rust", "fallback")} <= engines
    for comparison in drift["comparisons"]:
        assert comparison["fallback_over_rust_median"] > 0
        assert comparison["max_abs_statistic_diff"] < 1e-6
    # The engine order alternates, so neither engine always runs first.
    assert {c["order"][0] for c in drift["comparisons"]} == {"rust", "fallback", "reference"}

    assert data["sections"]["pii"]["summary"]["all_matches_identical"] is True
    assert data["sections"]["assertions"]["all_passed"] is True
    assert all("median_s" in r for r in data["sections"]["assertions"]["results"])


@needs_rust
def test_source_install_is_rejected_without_flag(tmp_path):
    result = _run("bench_pii", "--quick", cwd=tmp_path)
    if result.returncode == 0 and "(wheel," in result.stdout:  # pragma: no cover
        pytest.skip("mltk is installed from a wheel here")
    assert result.returncode != 0
    assert "source or editable install" in result.stderr


@needs_rust
def test_wrong_version_is_rejected(tmp_path):
    result = _run("bench_pii", "--quick", "--allow-source", "--expect-version", "0.0.0",
                  cwd=tmp_path)
    assert result.returncode != 0
    assert "expected 0.0.0" in result.stderr


@needs_rust
def test_results_carry_no_host_or_user_identity(tmp_path):
    out = tmp_path / "run.json"
    result = _run("bench_pii", "--quick", "--allow-source", "--out", str(out), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    data = json.loads(out.read_text(encoding="utf-8"))

    def strings(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from strings(value)
        elif isinstance(node, list):
            for value in node:
                yield from strings(value)
        elif isinstance(node, str):
            yield node.lower()

    values = list(strings(data))
    for secret in {platform.node(), getpass.getuser(), str(Path.home())}:
        if len(secret) >= 3:
            assert not any(secret.lower() in value for value in values), secret
    assert set(data["environment"]) == {
        "python", "implementation", "numpy", "scipy", "pandas", "os", "os_release",
        "machine", "cpu_model", "cpu_count",
    }
