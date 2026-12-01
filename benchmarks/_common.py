"""Shared helpers for the benchmark scripts: timing, run metadata, results JSON.

The scripts load this file by path (see ``load_common`` in each script), so they
work under ``python -I``, which does not put the script's directory on sys.path.

Run metadata never records a host name, user name or home path: results are
committed to a public repository.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import timeit
from collections.abc import Callable
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_REPEAT = 7
DIST_NAME = "mlspec"


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--out", type=Path,
        help="Results JSON to create or update (each script writes its own section).",
    )
    parser.add_argument(
        "--expect-version",
        help="Fail unless the imported mltk has this version (e.g. 0.18.0).",
    )
    parser.add_argument(
        "--release-sha",
        help="Commit of the release tag the wheel was built from (git rev-parse v<ver>^{commit}).",
    )
    parser.add_argument(
        "--allow-source", action="store_true",
        help="Allow an editable/source install. Such runs are for harness checks, "
             "not for publishing.",
    )
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT)
    parser.add_argument(
        "--quick", action="store_true",
        help="Tiny sizes and repeats; for smoke tests of the harness only.",
    )


def mltk_install() -> dict[str, Any]:
    """Describe the imported mltk: version, install kind, wheel tag."""
    import mltk

    info: dict[str, Any] = {"version": mltk.__version__}
    try:
        dist = metadata.distribution(DIST_NAME)
    except metadata.PackageNotFoundError:
        info["install"] = "source"
        return info
    direct_url = dist.read_text("direct_url.json")
    editable = False
    if direct_url:
        editable = bool(json.loads(direct_url).get("dir_info", {}).get("editable"))
    module_path = Path(mltk.__file__).resolve()
    in_dist = any(
        part in {"site-packages", "dist-packages"} for part in module_path.parts
    )
    info["install"] = "wheel" if (in_dist and not editable) else "source"
    tags = [
        line.split(":", 1)[1].strip()
        for line in (dist.read_text("WHEEL") or "").splitlines()
        if line.startswith("Tag:")
    ]
    info["wheel_tags"] = tags
    return info


def check_target(args: argparse.Namespace) -> dict[str, Any]:
    """Refuse to benchmark anything but the requested released wheel with Rust loaded."""
    from mltk import _rust

    info = mltk_install()
    problems = []
    if not _rust.RUST_AVAILABLE:
        problems.append("the Rust extension is not loaded (mltk._rust.RUST_AVAILABLE is False)")
    if args.expect_version and info["version"] != args.expect_version:
        problems.append(f"mltk {info['version']} imported, expected {args.expect_version}")
    if info["install"] != "wheel" and not args.allow_source:
        problems.append(
            "mltk is imported from a source or editable install; benchmark the released "
            "wheel, or pass --allow-source for a harness check"
        )
    if problems:
        sys.exit("Benchmark target rejected: " + "; ".join(problems))
    info["release_sha"] = args.release_sha
    return info


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def cpu_model() -> str | None:
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, check=True,
            )
            return out.stdout.strip() or None
        elif system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return platform.processor() or None


def environment() -> dict[str, Any]:
    """Interpreter, library and hardware facts. No host, user or path values."""
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": _version("numpy"),
        "scipy": _version("scipy"),
        "pandas": _version("pandas"),
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
    }


def ci_context() -> dict[str, Any] | None:
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return None
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    return {
        "provider": "github-actions",
        "workflow": os.environ.get("GITHUB_WORKFLOW"),
        "event": os.environ.get("GITHUB_EVENT_NAME"),
        "run_id": run_id,
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "run_url": f"{server}/{repo}/actions/runs/{run_id}" if repo and run_id else None,
        # On pull_request events GITHUB_SHA is the test merge commit, so the
        # workflow passes the commit whose benchmark scripts ran.
        "workflow_sha": os.environ.get("GITHUB_SHA"),
        "harness_sha": os.environ.get("MLTK_BENCH_HARNESS_SHA"),
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
    }


def time_call(fn: Callable[[], object], repeat: int,
              number: int | None = None) -> dict[str, Any]:
    """Time *fn* with timeit: autorange picks the loop count, then *repeat* runs.

    *number* pins the loop count instead (quick smoke runs only).
    Returns per-call seconds: every repeat, plus their median and min.
    """
    timer = timeit.Timer(fn)
    if number is None:
        number, _ = timer.autorange()
    per_call = [total / number for total in timer.repeat(repeat=repeat, number=number)]
    return {
        "number": number,
        "repeat": repeat,
        "median_s": statistics.median(per_call),
        "min_s": min(per_call),
        "per_call_s": per_call,
    }


def write_section(path: Path | None, section: str, payload: dict[str, Any],
                  target: dict[str, Any]) -> None:
    """Create or update the results JSON with one script's section."""
    if path is None:
        return
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        previous = data.get("mltk", {})
        if previous and (previous.get("version"), previous.get("install")) != (
            target.get("version"), target.get("install"),
        ):
            sys.exit(f"{path} holds results for a different mltk install; use a new file")
    data["schema"] = SCHEMA_VERSION
    data["mltk"] = target
    data["environment"] = environment()
    data["ci"] = ci_context()
    data.setdefault("sections", {})[section] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote section '{section}' to {path}")


def header(title: str, target: dict[str, Any]) -> None:
    env = environment()
    print(f"\n{title}")
    print(
        f"mltk {target['version']} ({target['install']}, "
        f"{', '.join(target.get('wheel_tags') or ['no wheel tag'])}) | "
        f"Python {env['python']} | numpy {env['numpy']} | scipy {env['scipy']} | "
        f"{env['os']} {env['machine']} | {env['cpu_model']}"
    )
