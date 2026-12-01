"""mltk MCP server -- expose ML testing tools to AI agents.

Tools (13): mltk_scan, mltk_test, mltk_list, mltk_eval,
mltk_dataset, mltk_report, mltk_suggest, mltk_experiment,
mltk_workflow, mltk_create_pr, mltk_create_issue,
mltk_container_scan, mltk_import.

Usage: ``python -m mltk.mcp``
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mltk import __version__
from mltk.mcp._paths import PathOutsideRootError, confine_path

# The MCP SDK renamed FastMCP to MCPServer in 2.0. Version 1.x's FastMCP
# takes no ``version`` or ``description`` argument, and passing one raises
# TypeError, so the constructor call depends on the major version.
_MCP_IMPORT_ERROR: ImportError | None = None
_MCP_SDK_V2 = False
try:
    from mcp.server.fastmcp import FastMCP
except ImportError as _v1_exc:
    try:
        from mcp.server.mcpserver import (  # type: ignore[no-redef]
            MCPServer as FastMCP,
        )
        _MCP_SDK_V2 = True
    except ImportError:
        FastMCP = None  # type: ignore[assignment,misc]
        _MCP_IMPORT_ERROR = _v1_exc

_SERVER_DESCRIPTION = (
    "ML Test Kit -- pytest for ML. Scan, test, evaluate, and report."
)

__all__ = ["create_server", "run_server"]

# Built-in scanner names. A test pins this to
# ``mltk.scan.scanners.BUILTIN_SCANNERS``; the copy lives here so the
# server module does not import ``mltk.scan`` when it loads.
_BUILTIN_SCANNER_NAMES: tuple[str, ...] = (
    "data", "drift", "bias", "overfit", "calibration",
    "robustness", "leakage", "slice",
)
# Comma-joined form kept for the ``scanners_available`` response field.
_SCANNER_NAMES = ", ".join(_BUILTIN_SCANNER_NAMES)

# ``FixSuggestion`` categories (``mltk.scan.finding``); pinned by a test.
_FIX_CATEGORIES: tuple[str, ...] = ("code", "config", "data", "process")

# ``mltk_experiment`` ranking strategies; the first is the default.
_RANK_STRATEGIES: tuple[str, ...] = ("passed", "delta", "composite")

# ``mltk_create_issue`` config_json keys each tracker reads.
_ISSUE_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "github": ("repo", "token"),
    "jira": ("url", "email", "token"),
    "asana": ("token", "workspace_gid"),
    "linear": ("api_key", "team_id"),
}

# Finding severities ``_finding_from_json`` accepts (any case).
_FINDING_SEVERITIES: tuple[str, ...] = ("critical", "warning", "info")

_IMPORT_LOCAL_EXTENSIONS = {".csv", ".json", ".parquet", ".pq"}


def _parse_scanner_selection(scanners: str) -> list[str] | None:
    """Parse the ``mltk_scan`` ``scanners`` argument.

    Returns ``None`` for ``"all"`` (any case, surrounding whitespace
    ignored), meaning no filter. Otherwise returns the comma-separated
    names, stripped, in order, without duplicates. Names are matched
    exactly, as the scan engine matches them.

    Raises:
        ValueError: the value names no scanner (e.g. ``""`` or ``","``).
    """
    raw = scanners or ""
    if raw.strip().lower() == "all":
        return None
    names = list(dict.fromkeys(
        part.strip() for part in raw.split(",") if part.strip()
    ))
    if not names:
        raise ValueError(
            f"scanners={scanners!r} selects no scanner. Pass 'all' or a "
            f"comma-separated list of scanner names ({_SCANNER_NAMES})."
        )
    return names


def _unknown_scanners_error(
    selected: list[str], valid: list[str],
) -> str | None:
    """Return an error response if *selected* has names not in *valid*."""
    unknown = [name for name in selected if name not in valid]
    if not unknown:
        return None
    return _error(
        "Unknown scanner name(s): "
        + ", ".join(repr(name) for name in unknown)
        + f". Valid names: {', '.join(valid)}.",
        suggested_action=(
            "Use names from the valid list, or scanners='all'."
        ),
    )


def _report_scanner_names(report: dict[str, Any]) -> list[str]:
    """Return every scanner name a saved scan report mentions.

    Collects ``scanners_run``, ``scanners_skipped``, the keys of
    ``scanners_errored`` and each finding's ``scanner_name``, so custom
    scanners recorded in the report are valid filter names.
    """
    names: list[str] = []
    for key in ("scanners_run", "scanners_skipped"):
        value = report.get(key)
        if isinstance(value, list):
            names.extend(n for n in value if isinstance(n, str) and n)
    errored = report.get("scanners_errored")
    if isinstance(errored, dict):
        names.extend(n for n in errored if isinstance(n, str) and n)
    findings = report.get("findings")
    if isinstance(findings, list):
        for finding in findings:
            if isinstance(finding, dict):
                name = finding.get("scanner_name")
                if isinstance(name, str) and name:
                    names.append(name)
    return list(dict.fromkeys(names))


def _filter_scan_report(
    report: dict[str, Any], selected: list[str] | None,
) -> dict[str, Any]:
    """Apply a scanner selection to a saved report's findings.

    ``selected=None`` returns the findings and ``scanners_run``
    unchanged, with no ``unattributed_findings`` key. Otherwise only
    findings whose ``scanner_name`` is selected are kept in
    ``findings``, and ``scanners_run``, ``scanners_errored`` and
    ``scanners_skipped`` are filtered the same way. Findings with a
    missing or empty ``scanner_name`` cannot be attributed to any
    scanner, so they are never dropped: they come back in
    ``unattributed_findings``. ``scanners_not_in_report`` lists selected
    names the report does not mention at all: not run, not errored, not
    skipped and with no findings.
    """
    findings = report.get("findings", [])
    scanners_run = report.get("scanners_run", [])
    if selected is None:
        return {
            "findings": findings,
            "scanners_run": scanners_run,
            "scanners_filter": "all",
            "scanners_not_in_report": [],
        }
    chosen = set(selected)
    run_list = [
        n for n in (scanners_run if isinstance(scanners_run, list) else [])
        if isinstance(n, str)
    ]
    dict_findings = [
        f for f in (findings if isinstance(findings, list) else [])
        if isinstance(f, dict)
    ]

    def _name(f: dict[str, Any]) -> str:
        value = f.get("scanner_name")
        return value.strip() if isinstance(value, str) else ""

    raw_errored = report.get("scanners_errored")
    errored = {
        str(k): str(v) for k, v in raw_errored.items()
    } if isinstance(raw_errored, dict) else {}
    raw_skipped = report.get("scanners_skipped")
    skipped = [
        n for n in raw_skipped if isinstance(n, str)
    ] if isinstance(raw_skipped, list) else []
    mentioned = {
        *run_list, *errored, *skipped,
        *(_name(f) for f in dict_findings),
    }
    return {
        "findings": [f for f in dict_findings if _name(f) in chosen],
        "unattributed_findings": [
            f for f in dict_findings if not _name(f)
        ],
        "scanners_run": [n for n in run_list if n in chosen],
        "scanners_errored": {
            n: errored[n] for n in selected if n in errored
        },
        "scanners_skipped": [n for n in selected if n in skipped],
        "scanners_filter": list(selected),
        "scanners_not_in_report": [
            n for n in selected if n not in mentioned
        ],
    }


def _is_local_import_source(source: str) -> bool:
    """Return True when an import source names something on the local disk.

    Anything that exists on disk counts as local, files and directories
    alike, because a directory handed to the hub loader is read from disk.
    So do absolute paths, home-relative paths (``~/...``) and names with a
    local data-file extension. Only URLs and hub dataset ids (``squad``,
    ``org/name``) that do not exist locally are left unconfined.
    """
    if source.startswith("http://") or source.startswith("https://"):
        return False
    if source.startswith("~"):
        return True
    path = Path(source)
    return (
        path.exists()
        or path.is_absolute()
        or path.suffix.lower() in _IMPORT_LOCAL_EXTENSIONS
    )


def _log(msg: str) -> None:
    """Write a diagnostic message to stderr."""
    print(f"[mltk-mcp] {msg}", file=sys.stderr)


def _ok(payload: dict[str, Any]) -> str:
    """Wrap a successful response with status=ok."""
    payload["status"] = "ok"
    return json.dumps(payload, indent=2, default=str)


def _error(
    msg: str, *,
    recoverable: bool = True,
    suggested_action: str = "",
    fallback_parameters: dict[str, Any] | None = None,
) -> str:
    """Build a JSON error response."""
    payload: dict[str, Any] = {
        "status": "error",
        "error": msg,
        "recoverable": recoverable,
        "suggested_action": (
            suggested_action
            or "Check the error message and retry."
        ),
    }
    if fallback_parameters is not None:
        payload["fallback_parameters"] = fallback_parameters
    return json.dumps(payload, indent=2)


def _resolve_eval_model(
    model_mode: str = "passthrough",
    model_ref: str = "",
) -> tuple[Any, str, str]:
    """Resolve ``mltk_eval`` model callable and honesty labels.

    Supported modes:
    - ``passthrough`` / ``identity`` (default): echo the prompt.
    - ``module``: import ``model_ref`` as ``package.module:callable``.

    ``module`` mode is gated by the ``MLTK_MCP_MODEL_MODULES`` environment
    variable — a comma-separated list of allowed module prefixes. It is
    empty by default, so the mode is disabled unless an operator opts in.
    The gate is checked *before* import, because importing runs the target
    module's top-level code.

    Returns:
        ``(model_fn, normalized_mode, model_label)``

    Raises:
        ValueError: unknown mode, missing/invalid ``model_ref``, a module
            outside the allowlist, or import/attribute failures (honest
            refuse — no silent facade).
        TypeError: resolved object is not callable.
    """
    import importlib
    from collections.abc import Callable

    mode = (model_mode or "passthrough").strip().lower()
    ref = (model_ref or "").strip()

    if mode in ("passthrough", "identity", ""):
        if ref:
            raise ValueError(
                "model_ref is only valid with model_mode='module'; "
                f"got model_mode={mode!r} with model_ref={ref!r}"
            )

        def _passthrough(prompt: str) -> str:
            return prompt

        return _passthrough, "passthrough", "identity_passthrough"

    if mode == "module":
        if not ref:
            raise ValueError(
                "model_mode='module' requires model_ref as "
                "'package.module:callable_name'"
            )
        if ":" not in ref:
            raise ValueError(
                "model_ref must be 'package.module:callable_name' "
                f"(got {ref!r})"
            )
        mod_path, fn_name = ref.rsplit(":", 1)
        if not mod_path or not fn_name:
            raise ValueError(
                "model_ref must be 'package.module:callable_name' "
                f"(got {ref!r})"
            )
        # Gate before importing: `importlib.import_module` executes the
        # target module's top-level code, so an un-allowlisted ref must be
        # refused here rather than after resolution. Without this, any
        # importable dotted path resolves (`os:system`), and GenerateSolver
        # feeds each dataset `input` row to it as the argument — so dataset
        # content, which can arrive from `mltk_import`, reaches a call sink.
        allowed = tuple(
            p.strip()
            for p in os.environ.get("MLTK_MCP_MODEL_MODULES", "").split(",")
            if p.strip()
        )
        if not allowed:
            raise ValueError(
                "model_mode='module' is disabled. Set MLTK_MCP_MODEL_MODULES "
                "to a comma-separated list of allowed module prefixes "
                "(e.g. 'myorg.models') to enable trusted model injection."
            )
        if not any(mod_path == p or mod_path.startswith(p + ".") for p in allowed):
            raise ValueError(
                f"Module {mod_path!r} is not in the MLTK_MCP_MODEL_MODULES "
                f"allowlist {list(allowed)}."
            )
        try:
            mod = importlib.import_module(mod_path)
        except ImportError as exc:
            raise ValueError(
                f"Cannot import model module {mod_path!r}: {exc}"
            ) from exc
        try:
            fn = getattr(mod, fn_name)
        except AttributeError as exc:
            raise ValueError(
                f"Module {mod_path!r} has no attribute {fn_name!r}"
            ) from exc
        if not callable(fn):
            raise TypeError(
                f"model_ref {ref!r} resolved to non-callable "
                f"{type(fn).__name__}"
            )
        model_fn: Callable[[str], str] = fn  # type: ignore[assignment]
        return model_fn, "module", ref

    raise ValueError(
        f"Unknown model_mode={model_mode!r}. "
        "Supported: 'passthrough' (default), 'module' "
        "(with model_ref='package.module:callable')."
    )


# Components that exist in mltk.eval but cannot be built from the MCP
# surface, mapped to why. Every MCP parameter is a string, so anything
# needing a caller-supplied callable or structured value has no way to
# receive one. These refuse with their own reason rather than the
# generic unknown-value error, because the name is real and documented
# — the caller has not made a typo.
_MCP_UNAVAILABLE_SCORERS: dict[str, str] = {
    "llm_judge": (
        "'llm_judge' requires a judge_fn callable, which cannot be "
        "passed over MCP (every tool parameter is a string). Use the "
        "Python API instead: EvalTask(scorers=LLMJudgeScorer(judge_fn=...))."
    ),
}

_MCP_UNAVAILABLE_SOLVERS: dict[str, str] = {
    "few_shot": (
        "'few_shot' requires an examples list of (input, output) pairs, "
        "which cannot be passed over MCP (every tool parameter is a "
        "string). Use the Python API instead: "
        "EvalTask(solver=FewShotSolver(examples=[...]))."
    ),
}


def _resolve_eval_components(
    solver: str, scorer: str,
) -> tuple[Any, Any, str, str]:
    """Resolve solver/scorer names to classes, refusing unknown values.

    Returns ``(solver_cls, scorer_cls, normalized_solver,
    normalized_scorer)``. The normalized names are what the caller
    should echo back, and after this function they are guaranteed to
    describe what actually ran.

    Raises:
        ValueError: unknown solver or scorer name, or a component that
            exists but is unusable over MCP (honest refuse — never a
            silent fallback to a different solver or scorer).
    """
    from mltk.eval import (
        ChainOfThoughtSolver,
        ExactMatchScorer,
        GenerateSolver,
        IncludesScorer,
        PatternScorer,
    )

    solver_map = {
        "generate": GenerateSolver,
        "chain_of_thought": ChainOfThoughtSolver,
    }
    scorer_map = {
        "exact_match": ExactMatchScorer,
        "includes": IncludesScorer,
        "pattern": PatternScorer,
    }

    # An omitted/blank value means "use the documented default", which
    # matches how model_mode treats "". An unrecognized value does not.
    sk = (solver or "").strip().lower() or "generate"
    rk = (scorer or "").strip().lower() or "exact_match"

    if sk in _MCP_UNAVAILABLE_SOLVERS:
        raise ValueError(_MCP_UNAVAILABLE_SOLVERS[sk])
    if sk not in solver_map:
        raise ValueError(
            f"Unknown solver={solver!r}. Supported: "
            f"{', '.join(sorted(solver_map))}."
        )
    if rk in _MCP_UNAVAILABLE_SCORERS:
        raise ValueError(_MCP_UNAVAILABLE_SCORERS[rk])
    if rk not in scorer_map:
        raise ValueError(
            f"Unknown scorer={scorer!r}. Supported: "
            f"{', '.join(sorted(scorer_map))}."
        )

    return solver_map[sk], scorer_map[rk], sk, rk


# ----- Workflow hints for agent orchestration -----

_WORKFLOW_HINTS: dict[str, dict[str, Any]] = {
    "mltk_scan": {
        "position": "start",
        "next_tools": [
            "mltk_suggest", "mltk_test", "mltk_report",
        ],
    },
    "mltk_test": {
        "position": "middle",
        "next_tools": ["mltk_report"],
    },
    "mltk_list": {
        "position": "start",
        "next_tools": ["mltk_eval"],
    },
    "mltk_eval": {
        "position": "middle",
        "next_tools": ["mltk_report"],
    },
    "mltk_dataset": {
        "position": "info",
        "next_tools": ["mltk_eval"],
    },
    "mltk_report": {
        "position": "end",
        "next_tools": [],
    },
    "mltk_suggest": {
        "position": "middle",
        "next_tools": [
            "mltk_experiment", "mltk_create_issue",
        ],
    },
    "mltk_experiment": {
        "position": "middle",
        "next_tools": ["mltk_create_pr"],
    },
    "mltk_create_pr": {
        "position": "late",
        "next_tools": ["mltk_create_issue"],
    },
    "mltk_create_issue": {
        "position": "end",
        "next_tools": [],
    },
    "mltk_workflow": {
        "position": "info",
        "next_tools": ["mltk_scan", "mltk_list"],
    },
    "mltk_container_scan": {
        "position": "start",
        "next_tools": ["mltk_report", "mltk_create_issue"],
    },
    "mltk_import": {
        "position": "start",
        "next_tools": ["mltk_dataset", "mltk_eval", "mltk_test"],
    },
}


def _with_hint(
    tool_name: str, payload: dict[str, Any],
) -> dict[str, Any]:
    """Inject workflow_hint into a payload dict."""
    hint = _WORKFLOW_HINTS.get(tool_name)
    if hint:
        payload["workflow_hint"] = hint
    return payload


def _scan_next_step(findings: list[dict[str, Any]]) -> str:
    """Return severity-conditional suggested_next_step."""
    severities = {
        str(f.get("severity") or "").lower() for f in findings
    }
    if "critical" in severities:
        return (
            "Critical findings detected. Run mltk_suggest "
            "on each critical finding, then mltk_experiment "
            "to rank fixes, and mltk_create_pr to apply."
        )
    if "warning" in severities:
        return (
            "Warnings found. Run mltk_suggest for fix ideas, "
            "then mltk_create_issue to track remediation."
        )
    return (
        "Only informational findings. Run mltk_report "
        "to document results."
    )


def _report_scan_next_step(
    report: dict[str, Any], findings: list[dict[str, Any]],
) -> str:
    """Return suggested_next_step for a whole saved report ('all').

    A report where no scanner ran checked nothing, and an errored
    scanner checked nothing for its part; neither reads as clean.
    """
    run = report.get("scanners_run")
    raw_errored = report.get("scanners_errored")
    errored = raw_errored if isinstance(raw_errored, dict) else {}
    raw_skipped = report.get("scanners_skipped")
    skipped = raw_skipped if isinstance(raw_skipped, list) else []
    error_note = (
        " Scanner(s) errored in this report: "
        + "; ".join(f"{n}: {e}" for n, e in errored.items()) + "."
        if errored else ""
    )
    if not run and not findings:
        skipped_note = (
            f" (skipped: {', '.join(str(n) for n in skipped)})"
            if skipped else ""
        )
        return (
            f"No scanner ran in this report{skipped_note}, so it "
            "checked nothing. Re-run the scan with the inputs the "
            "scanners need (mltk scan CLI or the Python API)."
            + error_note
        )
    return _scan_next_step(findings) + error_note


def _filtered_scan_next_step(view: dict[str, Any]) -> str:
    """Return suggested_next_step for a filtered saved-report view.

    Severity follows the selected findings plus the unattributed ones.
    Unattributed findings and selected scanners that did not run are
    called out in the text.
    """
    unattributed = view.get("unattributed_findings", [])
    not_run = view.get("scanners_not_in_report", [])
    considered = [*view["findings"], *unattributed]
    rerun = (
        "re-run the scan with them (mltk scan CLI or the Python API)"
    )
    errored = view.get("scanners_errored", {})
    skipped = view.get("scanners_skipped", [])
    notes = []
    if errored:
        notes.append(
            "Selected scanner(s) errored in this report: "
            + "; ".join(f"{n}: {e}" for n, e in errored.items())
            + "."
        )
    if skipped:
        notes.append(
            "Selected scanner(s) were skipped in this report "
            "(missing inputs): " + ", ".join(skipped) + "."
        )
    if not considered and (not_run or errored or skipped):
        parts = list(notes)
        if not_run:
            parts.append(
                "Selected scanner(s) did not run in this report: "
                + ", ".join(not_run) + "."
            )
        return " ".join(parts) + f" No findings exist for them; {rerun}."
    step = _scan_next_step(considered)
    if notes:
        step += " " + " ".join(notes)
    if unattributed:
        step += (
            f" {len(unattributed)} finding(s) carry no scanner name "
            "and were not filtered; see unattributed_findings."
        )
    if not_run:
        step += (
            " Selected scanner(s) did not run in this report: "
            + ", ".join(not_run) + f"; {rerun}."
        )
    return step


def create_server() -> FastMCP:
    """Create and configure the mltk MCP server."""
    if FastMCP is None:
        detail = f" ({_MCP_IMPORT_ERROR})" if _MCP_IMPORT_ERROR else ""
        raise ImportError(
            "The 'mcp' package (1.21.1 or later) is required. "
            "Install with: pip install \"mlspec[mcp]\"" + detail
        )
    if _MCP_SDK_V2:
        mcp = FastMCP(
            "mltk", version=__version__, description=_SERVER_DESCRIPTION,
        )
    else:
        mcp = FastMCP("mltk", instructions=_SERVER_DESCRIPTION)
    _register_tools(mcp)
    return mcp


def _register_tools(mcp: FastMCP) -> None:  # noqa: C901
    """Register all mltk tools on the server."""

    @mcp.tool()
    def mltk_scan(path: str, scanners: str = "all") -> str:
        """Return findings from a JSON scan report or a static Python file listing.

        Python files and directories return a static file listing only;
        no ML/data scan is performed because scans require model + data
        inputs via the CLI.

        For a JSON report, ``scanners`` keeps only findings from the
        selected scanners and adds ``scanners_filter`` and
        ``scanners_not_in_report`` to the response. Findings that carry
        no scanner name are never dropped by a filter: they are returned
        in ``unattributed_findings``.

        Args:
            path: Path to Python file, directory, or
                JSON scan report to load.
            scanners: 'all' (any case) or comma-separated scanner names:
                data, drift, bias, overfit, calibration, robustness,
                leakage, slice. For a JSON report, scanner names
                recorded in the report are also accepted. Unknown
                names and an empty list are refused.
        """
        try:
            target = confine_path(path)
            if not target.exists():
                return _error(
                    f"Path not found: {path}",
                    suggested_action="Provide a valid path.",
                )
            try:
                selected = _parse_scanner_selection(scanners)
            except ValueError as exc:
                return _error(
                    str(exc),
                    suggested_action=(
                        "Pass scanners='all' or a comma-separated "
                        "list of scanner names."
                    ),
                )
            if target.suffix == ".json":
                raw = json.loads(
                    target.read_text(encoding="utf-8")
                )
                if not isinstance(raw, dict):
                    return _error(
                        "Scan report must be a JSON object.",
                        suggested_action=(
                            "Pass a report written by ScanReport.to_json()."
                        ),
                    )
                report_findings = raw.get("findings", [])
                if not isinstance(report_findings, list) or not all(
                    isinstance(f, dict) for f in report_findings
                ):
                    return _error(
                        "Scan report 'findings' must be a list of JSON "
                        "objects.",
                        suggested_action=(
                            "Pass a report written by ScanReport.to_json()."
                        ),
                    )
                if selected is not None:
                    refusal = _unknown_scanners_error(
                        selected,
                        list(dict.fromkeys((
                            *_BUILTIN_SCANNER_NAMES,
                            *_report_scanner_names(raw),
                        ))),
                    )
                    if refusal is not None:
                        return refusal
                view = _filter_scan_report(raw, selected)
                return _ok(_with_hint("mltk_scan", {
                    "scan_performed": True,
                    **view,
                    "duration_ms": raw.get("duration_ms", 0),
                    "suggested_next_step": (
                        _report_scan_next_step(raw, view["findings"])
                        if selected is None
                        else _filtered_scan_next_step(view)
                    ),
                }))
            if selected is not None:
                refusal = _unknown_scanners_error(
                    selected, list(_BUILTIN_SCANNER_NAMES),
                )
                if refusal is not None:
                    return refusal
            files: list[str] = []
            if target.is_dir():
                files = [
                    str(f.relative_to(target))
                    for f in sorted(
                        target.rglob("*.py")
                    )
                ][:50]
            else:
                files = [target.name]
            return _ok(_with_hint("mltk_scan", {
                "path": str(target),
                "scan_performed": False,
                "message": (
                    "No ML/data scan was performed; returned a "
                    "static file listing only. A real scan requires "
                    "the mltk CLI with model + data."
                ),
                "scanners_available": _SCANNER_NAMES,
                "enabled": selected if selected is not None else "all",
                "python_files": files,
                "file_count": len(files),
                "suggested_next_step": (
                    "Run mltk scan CLI with model + "
                    "data for full scan: mltk scan -h"
                ),
            }))
        except PathOutsideRootError as exc:
            return _error(
                str(exc),
                suggested_action="Set MLTK_MCP_ROOTS to include the requested path.",
            )
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_test(
        suite_path: str, verbose: bool = False,
    ) -> str:
        """Run .py tests via pytest, or parse a YAML suite (no execution).

        YAML/.yml paths are parse-only: tests are loaded and returned with
        status ``parsed``, ``passed=0``, ``failed=0``. They are not executed.
        ``.py`` paths run ``python -m pytest`` as a subprocess and return
        real pass/fail counts from pytest output.

        Args:
            suite_path: Path to .yaml suite (parse only) or .py file (pytest).
            verbose: Include detailed per-test output / full pytest log.
        """
        try:
            target = confine_path(suite_path)
            if not target.exists():
                return _error(
                    f"Suite not found: {suite_path}",
                    suggested_action=(
                        "Provide a .yaml or .py path."
                    ),
                )
            suffix = target.suffix.lower()
            if suffix in (".yaml", ".yml"):
                import yaml
                raw = yaml.safe_load(
                    target.read_text(encoding="utf-8")
                )
                if not isinstance(raw, dict):
                    return _error(
                        "YAML must be a mapping.",
                    )
                tests = raw.get("tests", [])
                results = [
                    {"name": t.get("name", f"test_{i}"),
                     "definition": t, "status": "parsed"}
                    for i, t in enumerate(tests)
                ]
                return _ok(_with_hint("mltk_test", {
                    "suite": raw.get("name", target.stem),
                    "total": len(tests),
                    "passed": 0, "failed": 0,
                    "mode": "parse_only",
                    "results": results if verbose else [],
                    "suggested_next_step": (
                        "Run with pytest: pytest "
                        + str(target)
                    ),
                }))
            if suffix == ".py":
                args = [
                    sys.executable, "-m", "pytest",
                    str(target), "--tb=short", "-q",
                ]
                if verbose:
                    args.append("-v")
                proc = subprocess.run(
                    args, capture_output=True,
                    text=True, timeout=120,
                )
                output = proc.stdout + proc.stderr
                lines = output.strip().splitlines()
                passed = failed = 0
                for ln in reversed(lines):
                    lo = ln.lower()
                    if "passed" in lo or "failed" in lo:
                        pm = re.search(r"(\d+)\s+passed", lo)
                        fm = re.search(r"(\d+)\s+failed", lo)
                        if pm:
                            passed = int(pm.group(1))
                        if fm:
                            failed = int(fm.group(1))
                        break
                return _ok(_with_hint("mltk_test", {
                    "total": passed + failed,
                    "passed": passed, "failed": failed,
                    "mode": "pytest",
                    "exit_code": proc.returncode,
                    "output": (
                        output if verbose else lines[-5:]
                    ),
                    "suggested_next_step": (
                        "Fix failures and re-run."
                        if failed
                        else "All passed. Run mltk_scan "
                        "for more coverage."
                    ),
                }))
            return _error(
                f"Unsupported type: {suffix}",
                suggested_action="Use .yaml or .py.",
            )
        except PathOutsideRootError as exc:
            return _error(
                str(exc),
                suggested_action="Set MLTK_MCP_ROOTS to include the requested path.",
            )
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_list(
        filter_text: str = "", domain: str = "",
    ) -> str:
        """List available mltk assertions for ML testing.

        Args:
            filter_text: Keyword filter (e.g. 'drift'), matched against
                name, module and description within the chosen domain.
            domain: Restrict the listing to one domain. Valid keys:
                data, model, container, cost, eval, llm, nlp, cv,
                speech, tabular, rl, multimodal, recommendation,
                codegen, healthcare, monitor, inference, pipeline,
                training, testing, parity, compliance. The display
                label (e.g. 'LLM Evaluation') is also accepted; case
                does not matter. Empty = all domains. Unknown values
                are refused. A domain whose optional extras are not
                installed lists nothing.
        """
        try:
            from mltk.cli._discovery import (
                DOMAIN_KEYS,
                discover_assertions,
                resolve_domain,
            )
            domain_key: str | None = None
            if domain.strip():
                domain_key = resolve_domain(domain)
                if domain_key is None:
                    return _error(
                        f"Unknown domain {domain!r}. Valid domains: "
                        f"{', '.join(DOMAIN_KEYS)}.",
                        suggested_action=(
                            "Pass one of the listed domains (or its "
                            "display label), or leave domain empty to "
                            "list every domain. Use filter_text for a "
                            "keyword search."
                        ),
                    )
            entries = discover_assertions(
                filter_text.strip(), domain=domain_key,
            )
            total = sum(len(v) for v in entries.values())
            assertions: list[dict[str, str]] = []
            domains_found: list[str] = []
            for cat, items in sorted(entries.items()):
                domains_found.append(cat)
                for e in items:
                    assertions.append({
                        "name": e["name"],
                        "domain": cat,
                        "description": e["doc"],
                    })
            return _ok(_with_hint("mltk_list", {
                "total": total,
                "assertions": assertions,
                "domains": domains_found,
                "domain_filter": domain_key or "all",
                "suggested_next_step": (
                    "Pick an assertion for your tests, "
                    "or run mltk_scan to auto-generate."
                ),
            }))
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_eval(
        dataset_path: str,
        scorer: str = "exact_match",
        solver: str = "generate",
        model_mode: str = "passthrough",
        model_ref: str = "",
    ) -> str:
        """Run a scorer-pipeline eval with an explicit model mode.

        Default ``model_mode='passthrough'`` uses an identity model
        (prompt echoed unchanged). Metrics then reflect scorer behavior
        against passthrough only — not real model quality.

        For a real model without baking a vendor SDK into MCP, pass
        ``model_mode='module'`` and ``model_ref='package.module:callable'``
        where the callable is ``(prompt: str) -> str``. Only load trusted
        callables (local import). Unknown modes refuse honestly.

        Unknown ``solver``/``scorer`` values refuse with a recoverable
        error listing the supported names — they are never silently
        replaced by a default, so the ``solver``/``scorer`` echoed in the
        response always names what actually ran.

        Args:
            dataset_path: Path to CSV/JSON with 'input'
                and 'target' columns.
            scorer: exact_match, includes, or pattern. ``llm_judge``
                is not available here — it needs a judge callable.
            solver: generate or chain_of_thought. ``few_shot`` is not
                available here — it needs an examples list.
            model_mode: ``passthrough`` (default) or ``module``.
            model_ref: Required for ``module`` —
                ``package.module:callable_name``.
        """
        try:
            from mltk.eval.task import (
                EvalTask,
                load_dataset,
            )
            target = confine_path(dataset_path)
            if not target.exists():
                return _error(
                    f"Not found: {dataset_path}",
                    suggested_action="Provide .csv/.json.",
                )
            samples = load_dataset(str(target))
            if not samples:
                return _error("Dataset is empty.")

            try:
                solver_cls, scorer_cls, sk, rk = (
                    _resolve_eval_components(
                        solver=solver, scorer=scorer,
                    )
                )
            except ValueError as exc:
                return _error(
                    str(exc),
                    suggested_action=(
                        "Pass a supported solver/scorer name, or use "
                        "the Python EvalTask API for components that "
                        "need a callable or an examples list."
                    ),
                )

            try:
                model_fn, norm_mode, model_label = (
                    _resolve_eval_model(
                        model_mode=model_mode,
                        model_ref=model_ref,
                    )
                )
            except (ValueError, TypeError) as exc:
                return _error(
                    str(exc),
                    suggested_action=(
                        "Use model_mode='passthrough' or "
                        "model_mode='module' with "
                        "model_ref='package.module:callable'."
                    ),
                )

            task = EvalTask(
                name="mcp-eval",
                solver=solver_cls(),
                scorers=scorer_cls(),
                dataset=samples,
            )
            result = task.run(model_fn)
            next_step = (
                "Review metrics. For a non-passthrough model, "
                "re-run with model_mode='module' and "
                "model_ref='package.module:callable', or use "
                "the Python EvalTask API."
                if norm_mode == "passthrough"
                else (
                    "Review metrics from the injected model. "
                    "Compare against passthrough baseline if needed."
                )
            )
            return _ok(_with_hint("mltk_eval", {
                "metrics": result.metrics,
                "errors": result.errors,
                "sample_count": result.total_samples,
                "duration_ms": result.duration_ms,
                "solver": sk, "scorer": rk,
                "model_mode": norm_mode,
                "model": model_label,
                "model_ref": (
                    model_ref.strip() if norm_mode == "module" else ""
                ),
                "suggested_next_step": next_step,
            }))
        except PathOutsideRootError as exc:
            return _error(
                str(exc),
                suggested_action="Set MLTK_MCP_ROOTS to include the requested path.",
            )
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_dataset(
        name: str, version: str = "",
    ) -> str:
        """Get info about a registered evaluation dataset with quality metrics.

        Args:
            name: Dataset name in the registry.
            version: Version to inspect (empty=latest).
        """
        try:
            from mltk.eval.dataset import DatasetRegistry
            registry = DatasetRegistry()
            ver = version.strip() or None
            if not registry.exists(name, ver):
                avail = registry.list()
                names = [i.name for i in avail]
                return _error(
                    f"Dataset '{name}' not found"
                    + (f" v{ver}" if ver else "")
                    + ".",
                    suggested_action=(
                        "Available: "
                        + (", ".join(names) or "none")
                        + ". Use DatasetRegistry.save()."
                    ),
                )
            ds = registry.load(name, ver)
            inp = [s.input for s in ds.samples]
            n, u = len(inp), len(set(inp))
            dup = round(1.0 - u / n, 4) if n else 0.0
            return _ok(_with_hint("mltk_dataset", {
                "info": {
                    "name": ds.name, "version": ds.version,
                    "card": ds.card.to_dict(),
                },
                "quality": {
                    "sample_count": ds.sample_count,
                    "target_coverage": round(
                        ds.target_coverage, 4),
                    "duplicate_rate": dup,
                    "categories": ds.categories,
                    "fingerprint": ds.fingerprint[:16] + "...",
                },
                "versions": registry.versions(name),
                "suggested_next_step": (
                    "Run mltk_eval with this dataset."
                ),
            }))
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_report(
        title: str,
        description: str = "",
        results_json: str = "",
    ) -> str:
        """Generate a formatted ML test report from scan or test results.

        Args:
            title: Report title.
            description: What was tested.
            results_json: JSON object (one result) or array of results.
                Other JSON values are refused.
        """
        try:
            results: list[dict[str, Any]] = []
            if results_json.strip():
                parsed = json.loads(results_json)
                if isinstance(parsed, list):
                    bad = [
                        i for i, item in enumerate(parsed)
                        if not isinstance(item, dict)
                    ]
                    if bad:
                        return _error(
                            "results_json items must be JSON objects; "
                            f"item {bad[0]} is "
                            f"{type(parsed[bad[0]]).__name__}.",
                            suggested_action=(
                                "Pass a result object or a list of them."
                            ),
                        )
                    results = parsed
                elif isinstance(parsed, dict):
                    results = [parsed]
                else:
                    return _error(
                        "results_json must be a JSON object or array, "
                        f"got {type(parsed).__name__}.",
                        suggested_action=(
                            "Pass a result object or a list of them."
                        ),
                    )
            now = datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            lines = [f"# {title}", "", f"Generated: {now}"]
            if description:
                lines += ["", f"**Description:** {description}"]
            lines.append("")
            def _is_pass(r: dict[str, Any]) -> bool:
                return bool(
                    r.get("passed") or r.get("status") == "ok"
                )
            if not results:
                lines.append("*No results yet.*")
            else:
                t, p = len(results), sum(1 for r in results if _is_pass(r))
                lines += [
                    "## Summary", "",
                    "| Metric | Value |", "|--------|-------|",
                    f"| Total  | {t} |", f"| Passed | {p} |",
                    f"| Failed | {t - p} |", "", "## Results", "",
                ]
                for i, r in enumerate(results):
                    nm = r.get("name", f"Result {i+1}")
                    st = "PASS" if _is_pass(r) else "FAIL"
                    msg = r.get("message", r.get("error", ""))
                    tag = f": {msg}" if msg else ""
                    lines.append(f"- **{nm}** [{st}]{tag}")
            lines += ["", "---", f"*mltk v{__version__}*"]
            report_text = "\n".join(lines)
            n = len(results)
            p = sum(1 for r in results if _is_pass(r))
            summary = (
                f"{n} results: {p} passed, {n-p} failed"
                if n else "No results provided."
            )
            return _ok(_with_hint("mltk_report", {
                "report_text": report_text,
                "summary": summary,
                "suggested_next_step": (
                    "Share in PR or CI. Run mltk_scan "
                    "for fresh results."
                ),
            }))
        except json.JSONDecodeError as exc:
            return _error(
                f"Invalid results_json: {exc}",
                suggested_action="Pass valid JSON.",
            )
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_suggest(
        finding_json: str,
        category: str = "",
        max_results: int = 5,
    ) -> str:
        """Get fix suggestions already attached to a finding JSON.

        Re-exports and optionally filters the ``suggested_fixes`` list on the
        input finding. Does not generate new fixes — if the finding has none,
        the result is empty. Fixes originate from scanners or prior reports.

        Args:
            finding_json: JSON string of a single scan finding
                (as produced by mltk_scan or ScanReport.to_json()).
            category: Filter by category: code, config, data,
                process (any case). Empty = all categories. Unknown
                values are refused.
            max_results: Maximum number of suggestions to return.
        """
        try:
            if not finding_json.strip():
                return _error(
                    "Empty finding_json.",
                    suggested_action=(
                        "Provide a JSON object from mltk_scan."
                    ),
                )
            try:
                parsed = json.loads(finding_json)
            except json.JSONDecodeError as exc:
                return _error(
                    f"Invalid finding_json: {exc}",
                    suggested_action="Pass valid JSON.",
                )
            if isinstance(parsed, list):
                return _error(
                    "finding_json must be a single object, "
                    "not an array.",
                    suggested_action=(
                        "Pass one finding at a time."
                    ),
                )
            cat = (category or "").strip().lower()
            if cat and cat not in _FIX_CATEGORIES:
                return _error(
                    f"Unknown category {category!r}. Valid categories: "
                    f"{', '.join(_FIX_CATEGORIES)} (empty = all).",
                    suggested_action=(
                        "Pass one of the listed categories, or leave "
                        "category empty for all suggestions."
                    ),
                )
            fixes = parsed.get("suggested_fixes", [])
            if not fixes:
                return _ok(_with_hint("mltk_suggest", {
                    "suggestions": [],
                    "total": 0,
                    "filtered_by": cat or "none",
                    "suggested_next_step": (
                        "No suggestions available for this "
                        "finding. Run mltk_scan with more "
                        "scanners for deeper analysis."
                    ),
                }))
            if cat:
                fixes = [
                    f for f in fixes
                    if f.get("category", "").lower() == cat
                ]
            limit = max(1, min(max_results, 50))
            fixes = fixes[:limit]
            suggestions = [
                {
                    "category": f.get("category", ""),
                    "title": f.get("title", ""),
                    "description": f.get("description", ""),
                    "confidence": f.get("confidence", ""),
                    "code_snippet": f.get("code_snippet", ""),
                }
                for f in fixes
            ]
            return _ok(_with_hint("mltk_suggest", {
                "suggestions": suggestions,
                "total": len(suggestions),
                "filtered_by": cat or "none",
                "suggested_next_step": (
                    "Apply the highest-confidence fix first, "
                    "then re-scan to verify."
                ),
            }))
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_experiment(
        finding_json: str,
        rank_by: str = "passed",
        max_results: int = 5,
        sandbox: bool = False,
    ) -> str:
        """Rank fix suggestions for a finding using heuristic scoring.

        Scores each fix based on category actionability, confidence level,
        and code snippet availability. Use after mltk_suggest to prioritize
        which fix to try first.

        When ``sandbox=True``, returns an unsupported-mode error because
        findings passed as JSON do not carry replayable assertion identity.

        Args:
            finding_json: JSON string of a single scan finding
                (from mltk_scan or ScanReport.to_json()).
            rank_by: Strategy: "passed" (confidence-first, default),
                "delta" (actionability-first), "composite" (balanced).
                Any case; empty means "passed". Unknown values are
                refused.
            max_results: Maximum results to return (1-50).
            sandbox: If True, return an unsupported-mode error. Use False
                for heuristic ranking.
        """
        try:
            if not finding_json.strip():
                return _error(
                    "Empty finding_json.",
                    suggested_action=(
                        "Provide a JSON object from mltk_scan."
                    ),
                )
            try:
                parsed = json.loads(finding_json)
            except json.JSONDecodeError as exc:
                return _error(
                    f"Invalid finding_json: {exc}",
                    suggested_action="Pass valid JSON.",
                )
            if isinstance(parsed, list):
                return _error(
                    "finding_json must be a single object, "
                    "not an array.",
                    suggested_action=(
                        "Pass one finding at a time."
                    ),
                )

            # Blank is the omitted value and means the documented default,
            # as for mltk_eval's solver/scorer. Any other unknown name is
            # refused rather than ranked by a strategy nobody asked for.
            strategy = (
                (rank_by or "").strip().lower() or _RANK_STRATEGIES[0]
            )
            if strategy not in _RANK_STRATEGIES:
                return _error(
                    f"Unknown rank_by {rank_by!r}. Valid strategies: "
                    f"{', '.join(_RANK_STRATEGIES)}.",
                    suggested_action=(
                        "Pass one of the listed strategies, or omit "
                        "rank_by for the default ('passed')."
                    ),
                )

            if sandbox:
                return _error(
                    "sandbox=True is not supported for findings passed as JSON: "
                    "they carry no replayable assertion, so a fix cannot be confirmed.",
                    suggested_action=(
                        "Call mltk_experiment with sandbox=False for heuristic ranking."
                    ),
                )

            fixes = parsed.get("suggested_fixes", [])
            if not fixes:
                return _ok(_with_hint("mltk_experiment", {
                    "ranked_fixes": [],
                    "total": 0,
                    "strategy": strategy,
                    "suggested_next_step": (
                        "No fixes available for this finding. "
                        "Run mltk_suggest first to generate "
                        "fix suggestions."
                    ),
                }))
            confidence_map = {
                "high": 3, "medium": 2, "low": 1,
            }
            category_map = {
                "code": 4, "config": 3, "data": 2,
                "process": 1,
            }

            scored: list[dict[str, Any]] = []
            for f in fixes:
                conf = f.get("confidence", "").lower()
                cat = f.get("category", "").lower()
                snippet = f.get("code_snippet", "")
                conf_score = confidence_map.get(conf, 1)
                cat_score = category_map.get(cat, 1)
                snip_score = 1 if snippet else 0
                scored.append({
                    **f,
                    "_conf": conf_score,
                    "_cat": cat_score,
                    "_snip": snip_score,
                })

            if strategy == "delta":
                scored.sort(
                    key=lambda x: (
                        x["_cat"], x["_conf"], x["_snip"],
                    ),
                    reverse=True,
                )
            elif strategy == "composite":
                scored.sort(
                    key=lambda x: (
                        x["_conf"] * 0.4
                        + x["_cat"] * 0.3
                        + x["_snip"] * 0.3
                    ),
                    reverse=True,
                )
            else:  # "passed"
                scored.sort(
                    key=lambda x: (
                        x["_conf"], x["_cat"], x["_snip"],
                    ),
                    reverse=True,
                )

            limit = max(1, min(max_results, 50))
            scored = scored[:limit]

            ranked: list[dict[str, Any]] = []
            for rank, entry in enumerate(scored, start=1):
                score = round(
                    entry["_conf"] * 0.4
                    + entry["_cat"] * 0.3
                    + entry["_snip"] * 0.3,
                    2,
                )
                clean = {
                    k: v for k, v in entry.items()
                    if not k.startswith("_")
                }
                clean["score"] = score
                clean["rank"] = rank
                ranked.append(clean)

            return _ok(_with_hint("mltk_experiment", {
                "ranked_fixes": ranked,
                "total": len(ranked),
                "strategy": strategy,
                "suggested_next_step": (
                    "Apply the top-ranked fix and re-scan "
                    "to verify improvement."
                ),
            }))
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_workflow() -> str:
        """Return the canonical mltk agent workflow.

        Call this first to understand the available tools and
        recommended execution order before starting an ML
        testing workflow.  Returns pipeline paths for different
        severity levels and a decision tree for routing.
        """
        return _ok(_with_hint("mltk_workflow", {
            "pipeline": {
                "critical_path": [
                    "mltk_scan", "mltk_suggest",
                    "mltk_experiment", "mltk_create_pr",
                    "mltk_create_issue",
                ],
                "medium_path": [
                    "mltk_scan", "mltk_suggest",
                    "mltk_create_issue",
                ],
                "low_path": [
                    "mltk_scan", "mltk_report",
                ],
                "eval_path": [
                    "mltk_list", "mltk_eval",
                    "mltk_report",
                ],
                "test_path": [
                    "mltk_scan", "mltk_test",
                    "mltk_report",
                ],
            },
            "decision_tree": (
                "1. Call mltk_scan on the target path.\n"
                "2. If findings have severity=critical: "
                "mltk_suggest -> mltk_experiment -> "
                "mltk_create_pr -> mltk_create_issue.\n"
                "3. If findings have severity=warning: "
                "mltk_suggest -> mltk_create_issue.\n"
                "4. If findings are informational only: "
                "mltk_report.\n"
                "5. For evaluation workflows: "
                "mltk_list -> mltk_eval -> mltk_report."
            ),
            "tool_count": 13,
            "suggested_next_step": (
                "Call mltk_scan to begin."
            ),
        }))

    @mcp.tool()
    def mltk_create_pr(
        finding_json: str,
        fix_json: str,
        repo: str,
        base_branch: str = "main",
        draft: bool = True,
    ) -> str:
        """Create a GitHub PR with a fix for a scan finding.

        Takes a scan finding and a fix suggestion, creates an isolated
        git branch with the fix applied, pushes to remote, and opens
        a pull request via the GitHub REST API.

        Args:
            finding_json: JSON string of a scan finding
                (from mltk_scan output).
            fix_json: JSON string of a fix suggestion
                (from mltk_suggest or mltk_experiment output).
            repo: GitHub repository in ``owner/name`` format.
            base_branch: Target branch for the PR (default ``"main"``).
            draft: Create as draft PR when ``True`` (default).
        """
        try:
            return _create_pr_impl(
                finding_json, fix_json, repo,
                base_branch, draft,
            )
        except RuntimeError as exc:
            _log(traceback.format_exc())
            return _error(
                str(exc),
                suggested_action=(
                    "Create an issue instead of a PR."
                ),
                fallback_parameters={
                    "tool": "mltk_create_issue",
                },
            )
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_create_issue(
        finding_json: str,
        tracker: str = "github",
        project: str = "",
        config_json: str = "{}",
        pr_url: str = "",
    ) -> str:
        """Create an issue ticket from a scan finding.

        Supports GitHub Issues, Jira, Asana, and Linear backends.
        Applies deduplication to avoid creating duplicate tickets
        for the same finding.
        Optionally links an existing PR to the created issue.

        Args:
            finding_json: JSON string of a scan finding
                (from mltk_scan output).
            tracker: Backend tracker: ``"github"``, ``"jira"``,
                ``"asana"``, or ``"linear"``.
            project: Project key or ID (required for Jira and Asana;
                used by Linear when ``team_id`` is omitted; ignored
                for GitHub).
            config_json: JSON with adapter credentials.
                Must be a JSON object; keys other than the ones listed
                for the tracker are refused.
                GitHub: ``{"repo": "owner/name", "token": "ghp_..."}``
                Jira: ``{"url": "https://...", "email": "...", "token": "..."}``
                Asana: ``{"token": "...", "workspace_gid": "..."}``
                Linear: ``{"api_key": "...", "team_id": "..."}``
            pr_url: Optional PR URL to link to the created issue.
        """
        try:
            return _create_issue_impl(
                finding_json, tracker, project,
                config_json, pr_url,
            )
        except Exception as exc:
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_container_scan(
        image: str,
        max_critical: int = 0,
        max_high: int = 0,
    ) -> str:
        """Scan a container image for vulnerabilities and secrets using Trivy.

        Args:
            image: Container image reference (e.g. ``"alpine:3.18"``).
            max_critical: Maximum allowed CRITICAL severity CVEs.
            max_high: Maximum allowed HIGH severity CVEs.
        """
        try:
            from mltk.container.assertions import (  # noqa: PLC0415
                assert_container_vulnerabilities,
                assert_no_secrets_in_image,
            )
            from mltk.core.assertion import MltkAssertionError  # noqa: PLC0415
        except ImportError as exc:
            return _error(
                str(exc),
                recoverable=True,
                suggested_action="Install the container extra: pip install mlspec[container]",
            )
        try:
            # Run both assertions.  MltkAssertionError = policy threshold exceeded
            # (scan ran fine, image just failed).  Any other exception = infra error.
            try:
                vuln = assert_container_vulnerabilities(
                    image, max_critical=max_critical, max_high=max_high,
                )
            except MltkAssertionError as exc:
                vuln = exc.result
            try:
                secret = assert_no_secrets_in_image(image)
            except MltkAssertionError as exc:
                secret = exc.result
            return _ok(_with_hint("mltk_container_scan", {
                "image": image,
                "passed": vuln.passed and secret.passed,
                "vulnerabilities": {
                    "passed": vuln.passed,
                    "message": vuln.message,
                    "details": vuln.details,
                },
                "secrets": {
                    "passed": secret.passed,
                    "message": secret.message,
                    "details": secret.details,
                },
                "suggested_next_step": (
                    "Run mltk_report to export results to HTML, "
                    "or add assert_container_vulnerabilities to your pytest suite."
                ),
            }))
        except Exception as exc:  # noqa: BLE001
            _log(traceback.format_exc())
            return _error(str(exc))

    @mcp.tool()
    def mltk_import(
        source: str,
        split: str = "",
        input_column: str = "",
        target_column: str = "",
        name: str = "",
        golden_path: str = "",
        golden_target_column: str = "",
        golden_key: str = "",
        golden_key_column: str = "",
        judge: bool = False,
        register: bool = False,
        output_path: str = "",
    ) -> str:
        """Import a dataset into an mltk pytest suite and eval dataset.

        Maps columns, classifies the task, builds a suite, and generates a
        committable pytest scaffold.  Returns the mapping preview, task type,
        and generated code as a string; writes the file to disk only when
        ``output_path`` is set.  Optionally binds a golden reference file and
        registers the dataset behind a blocking quality gate.

        Args:
            source: Local file path or HuggingFace dataset id.
            split: Dataset split for HuggingFace sources.
            input_column: Force-map this column as the eval input.
            target_column: Force-map this column as the eval target.
            name: Dataset name for the generated eval dataset.
            golden_path: Golden/reference file to bind (CSV/TSV/JSON/JSONL).
            golden_target_column: Golden column holding the reference answer
                (required with ``golden_path``).
            golden_key: Sample-side join key -- ``"input"`` or a metadata
                field name; empty binds by row order.
            golden_key_column: Golden-side key column if it differs from
                ``golden_key``.
            judge: Emit an LLM-judge fallback test for unmatched samples
                (requires ``golden_path``).
            register: Save the dataset to the local registry after a blocking
                quality gate.
            output_path: If set, write the generated pytest file to this path.
        """
        try:
            from mltk.importer.classify import classify_task
            from mltk.importer.codegen import generate_pytest
            from mltk.importer.golden import (
                GoldenSpec,
                bind_golden,
                load_golden,
            )
            from mltk.importer.loader import DatasetImporter
            from mltk.importer.registry import register_dataset
            from mltk.importer.schema import ColumnRole
            from mltk.importer.suite_gen import build_suite
        except ImportError as exc:
            return _error(
                str(exc),
                recoverable=True,
                suggested_action=(
                    "Install the importer extra: pip install mlspec[importer]"
                ),
            )

        if not golden_path:
            orphans = [
                opt for opt, given in (
                    ("judge", judge),
                    ("golden_target_column", golden_target_column),
                    ("golden_key", golden_key),
                    ("golden_key_column", golden_key_column),
                ) if given
            ]
            if orphans:
                return _error(
                    ", ".join(orphans)
                    + (" requires" if len(orphans) == 1 else " require")
                    + " golden_path, which was not set.",
                    suggested_action=(
                        "Pass golden_path, or drop the option."
                    ),
                )

        try:
            confined_source = (
                str(confine_path(source))
                if _is_local_import_source(source)
                else source
            )
            confined_golden = (
                str(confine_path(golden_path)) if golden_path else ""
            )
            confined_output = (
                str(confine_path(output_path)) if output_path else ""
            )
            load_kwargs = {
                k: v
                for k, v in {
                    "split": split or None,
                    "input_column": input_column or None,
                    "target_column": target_column or None,
                }.items()
                if v is not None
            }
            result = DatasetImporter.load(confined_source, **load_kwargs)
            # The generated file reloads ``result.source``: keep the path as
            # the caller gave it (relative stays relative), not this machine's
            # absolute path. ``~`` is expanded, since the loaders do not.
            result.source = os.path.expanduser(source)
            if not result.mapping.columns_with_role(ColumnRole.INPUT):
                return _error(
                    "No column could be mapped to the eval INPUT role.",
                    suggested_action=(
                        "Pass input_column=... to force a mapping."
                    ),
                )

            task_type = classify_task(result.mapping)
            task_value = getattr(task_type, "value", str(task_type))
            dataset_name = name or (Path(source.rstrip("/\\")).stem or "dataset")
            eval_dataset = result.to_eval_dataset(name=dataset_name)

            golden_spec = None
            golden_summary = None
            if confined_golden:
                if not golden_target_column:
                    return _error(
                        "golden_path requires golden_target_column.",
                    )
                golden_rows = load_golden(confined_golden)
                eval_dataset, golden_report = bind_golden(
                    eval_dataset,
                    golden_rows,
                    target_column=golden_target_column,
                    key=golden_key or None,
                    golden_key=golden_key_column or None,
                )
                golden_summary = golden_report.summary()
                golden_spec = GoldenSpec(
                    path=os.path.expanduser(golden_path),
                    target_column=golden_target_column,
                    key=golden_key or None,
                    golden_key=golden_key_column or None,
                    judge=judge,
                )

            suite = build_suite(eval_dataset, result.mapping, task_type)
            code = generate_pytest(
                result,
                task_type,
                dataset_name=dataset_name,
                output_path=confined_output or None,
                load_kwargs=load_kwargs or None,
                golden_spec=golden_spec,
            )

            payload: dict[str, Any] = {
                "mapping_preview": result.mapping.preview(),
                "task_type": task_value,
                "dataset_name": dataset_name,
                "sample_count": eval_dataset.sample_count,
                "assertion_count": len(suite),
                "generated_code": code,
                "file_written": confined_output or None,
                "suggested_next_step": (
                    "Review the generated pytest. Set MLTK_PREDICT_FN to "
                    "un-skip Tier 2 tests, or set register=true to save."
                ),
            }
            if golden_summary is not None:
                payload["golden_binding"] = golden_summary
            if register:
                reg = register_dataset(eval_dataset)
                payload["registration"] = {
                    "saved": reg.saved,
                    "quality_passed": reg.quality_passed,
                    "reason": reg.reason,
                    "path": reg.path,
                }

            return _ok(_with_hint("mltk_import", payload))
        except PathOutsideRootError as exc:
            return _error(
                str(exc),
                suggested_action="Set MLTK_MCP_ROOTS to include the requested path.",
            )
        except FileNotFoundError as exc:
            return _error(
                str(exc),
                suggested_action="Check the source and golden file paths.",
            )
        except (ValueError, NotImplementedError) as exc:
            return _error(str(exc))
        except Exception as exc:  # noqa: BLE001
            _log(traceback.format_exc())
            return _error(str(exc))



def _finding_from_json(
    finding_data: dict[str, Any],
    fixes: list[Any] | None = None,
) -> Any:
    """Build a ScanFinding from parsed JSON.

    Shared by ``_create_pr_impl`` and ``_create_issue_impl``
    to avoid duplicating the Severity-map + TestResult
    construction.

    Raises:
        ValueError: the finding names a severity other than critical,
            warning or info.
    """
    from mltk.core.result import Severity, TestResult
    from mltk.scan.finding import ScanFinding

    result_data = finding_data.get("result")
    if not isinstance(result_data, dict):
        result_data = finding_data
    _sev_map = {
        "critical": Severity.CRITICAL,
        "warning": Severity.WARNING,
        "info": Severity.INFO,
    }
    # A missing severity keeps the "warning" default; a given one must be
    # a known name.
    severity_raw = result_data.get("severity", "warning")
    severity = _sev_map.get(str(severity_raw).strip().lower())
    if severity is None:
        raise ValueError(
            f"Unknown finding severity {severity_raw!r}. Valid values: "
            + ", ".join(_FINDING_SEVERITIES) + " (any case)."
        )
    details = result_data.get("details", {})
    if not isinstance(details, dict):
        details = {}
    try:
        duration_ms = float(result_data.get("duration_ms", 0.0) or 0.0)
    except (TypeError, ValueError):
        duration_ms = 0.0
    _baseline = TestResult(
        name=result_data.get("name", ""),
        passed=bool(result_data.get("passed", False)),
        severity=severity,
        message=str(result_data.get("message", "")),
        details=details,
        duration_ms=duration_ms,
    )
    return ScanFinding(
        result=_baseline,
        assertion_fn=lambda: _baseline,
        assertion_args=(),
        assertion_kwargs={},
        scanner_name=finding_data.get("scanner_name", ""),
        suggested_fixes=fixes or [],
    )


def _create_pr_impl(
    finding_json: str,
    fix_json: str,
    repo: str,
    base_branch: str,
    draft: bool,
) -> str:
    """Implementation for mltk_create_pr tool.

    Validates inputs, checks git availability, constructs domain
    objects, and delegates to :class:`PullRequestGenerator`.
    """
    if not finding_json.strip():
        return _error(
            "Empty finding_json.",
            suggested_action="Provide a JSON object from mltk_scan.",
        )
    if not fix_json.strip():
        return _error(
            "Empty fix_json.",
            suggested_action="Provide a JSON object from mltk_suggest.",
        )

    try:
        finding_data = json.loads(finding_json)
    except json.JSONDecodeError as exc:
        return _error(
            f"Invalid finding_json: {exc}",
            suggested_action="Pass valid JSON.",
        )

    try:
        fix_data = json.loads(fix_json)
    except json.JSONDecodeError as exc:
        return _error(
            f"Invalid fix_json: {exc}",
            suggested_action="Pass valid JSON.",
        )

    from mltk.experiment.worktree import (
        find_git_root,
        git_available,
    )

    if not git_available():
        return _error(
            "Git CLI not found; PR creation requires git.",
            suggested_action="Install git or create the PR manually.",
        )

    try:
        repo_root = find_git_root()
    except FileNotFoundError:
        return _error(
            "Not in a git repository; PR creation requires a git repo.",
            suggested_action="Run from inside a git repository.",
        )

    from mltk.integrations.github_adapter import GitHubIssuesAdapter
    from mltk.integrations.pr_generator import PullRequestGenerator
    from mltk.scan.finding import FixSuggestion

    fix_obj = FixSuggestion(
        category=fix_data.get("category", "code"),
        title=fix_data.get("title", ""),
        description=fix_data.get("description", ""),
        confidence=fix_data.get("confidence", "low"),
        code_snippet=fix_data.get("code_snippet", ""),
    )

    try:
        finding_obj = _finding_from_json(finding_data, fixes=[fix_obj])
    except ValueError as exc:
        return _error(
            str(exc),
            suggested_action=(
                "Set severity to one of: "
                + ", ".join(_FINDING_SEVERITIES) + "."
            ),
        )

    github = GitHubIssuesAdapter(repo)
    if not github.token:
        return _error(
            "No GitHub token found. Set GITHUB_TOKEN env var "
            "or pass a token.",
            suggested_action=(
                "Export GITHUB_TOKEN=ghp_... before running."
            ),
        )
    generator = PullRequestGenerator(
        github=github, repo_root=repo_root,
    )
    pr_result = generator.create_pr(
        finding=finding_obj,
        fix=fix_obj,
        base_branch=base_branch,
        draft=draft,
    )

    return _ok(_with_hint("mltk_create_pr", {
        "url": pr_result.url,
        "branch": pr_result.branch,
        "number": pr_result.number,
        "draft": pr_result.draft,
        "suggested_next_step": (
            "PR created. Link it to an issue with "
            "mltk_create_issue(pr_url=...) or review manually."
        ),
    }))


def _create_issue_impl(
    finding_json: str,
    tracker: str,
    project: str,
    config_json: str,
    pr_url: str,
) -> str:
    """Implementation for mltk_create_issue tool.

    Validates inputs, constructs the appropriate adapter, and
    delegates to :class:`IssueLinker`.
    """
    if not finding_json.strip():
        return _error(
            "Empty finding_json.",
            suggested_action="Provide a JSON object from mltk_scan.",
        )

    try:
        finding_data = json.loads(finding_json)
    except json.JSONDecodeError as exc:
        return _error(
            f"Invalid finding_json: {exc}",
            suggested_action="Pass valid JSON.",
        )

    try:
        config = json.loads(config_json)
    except json.JSONDecodeError as exc:
        return _error(
            f"Invalid config_json: {exc}",
            suggested_action="Pass valid JSON with adapter credentials.",
        )
    if not isinstance(config, dict):
        return _error(
            "config_json must be a JSON object, got "
            f"{type(config).__name__}.",
            suggested_action="Pass an object such as {'repo': 'o/n'}.",
        )

    tracker_lower = tracker.strip().lower()
    supported_trackers = ("github", "jira", "asana", "linear")
    if tracker_lower not in supported_trackers:
        return _error(
            f"Unsupported tracker: {tracker!r}. "
            "Use 'github', 'jira', 'asana', or 'linear'.",
            suggested_action=(
                "Set tracker to 'github', 'jira', 'asana', or 'linear'."
            ),
        )

    accepted = _ISSUE_CONFIG_KEYS[tracker_lower]
    unknown = [key for key in config if key not in accepted]
    if unknown:
        return _error(
            f"Unknown config_json key(s) for tracker {tracker_lower!r}: "
            + ", ".join(repr(key) for key in unknown)
            + f". Accepted keys: {', '.join(accepted)}.",
            suggested_action="Use only the accepted keys.",
        )

    try:
        finding_obj = _finding_from_json(finding_data)
    except ValueError as exc:
        return _error(
            str(exc),
            suggested_action=(
                "Set severity to one of: "
                + ", ".join(_FINDING_SEVERITIES) + "."
            ),
        )

    from mltk.integrations.issue_linker import IssueLinker

    # Build adapter
    if tracker_lower == "github":
        from mltk.integrations.github_adapter import (
            GitHubIssuesAdapter,
        )
        adapter = GitHubIssuesAdapter(
            repo=config.get("repo", ""),
            token=config.get("token"),
        )
    elif tracker_lower == "jira":
        from mltk.integrations.jira_adapter import JiraAdapter
        adapter = JiraAdapter(
            instance_url=config.get("url", ""),
            email=config.get("email", ""),
            api_token=config.get("token", ""),
        )
    elif tracker_lower == "asana":
        from mltk.integrations.asana_adapter import AsanaAdapter
        adapter = AsanaAdapter(
            token=config.get("token"),
            workspace_gid=config.get("workspace_gid"),
        )
    else:
        from mltk.integrations.linear_adapter import LinearAdapter
        adapter = LinearAdapter(
            api_key=config.get("api_key"),
            team_id=config.get("team_id"),
        )

    linker = IssueLinker(adapter)
    issue_key = linker.create_from_finding(
        finding_obj, project or "",
    )

    linked = ""
    if pr_url and issue_key:
        linker.link_pr(str(issue_key), pr_url)
        linked = pr_url

    return _ok(_with_hint("mltk_create_issue", {
        "issue_key": str(issue_key) if issue_key else None,
        "issue_url": str(issue_key) if issue_key else None,
        "linked_pr": linked,
        "suggested_next_step": (
            "Issue created. Review and assign priority."
            if issue_key
            else "Issue skipped by dedup. A similar ticket "
            "already exists — search your tracker."
        ),
    }))


def run_server() -> None:
    """Run the MCP server on stdio transport."""
    server = create_server()
    _log("mltk MCP server starting (stdio)")
    server.run(transport="stdio")
