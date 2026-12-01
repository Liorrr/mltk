"""Scan engine -- orchestrates scanners and produces reports.

The engine is the core of ``mltk scan``.  It:

1. **Builds context** -- auto-detects model type, column types,
   sensitive columns, and samples data down to a manageable
   size.
2. **Filters scanners** -- checks each scanner's ``requires``
   set against the context.  Scanners whose requirements are
   not met are skipped gracefully.
3. **Runs scanners** -- executes each scanner with per-scanner
   timeout and error isolation.  A crashing scanner never
   takes down the scan.
4. **Collects findings** -- aggregates all
   :class:`~mltk.scan.finding.ScanFinding` objects into a
   :class:`ScanReport`.

The report can then be exported to pytest code, HTML, JUnit
XML, or run directly as an :class:`~mltk.core.suite.MltkSuite`.

Usage::

    from mltk.scan.engine import ScanEngine
    from mltk.scan.config import ScanConfig

    engine = ScanEngine(ScanConfig(seed=42))
    report = engine.scan(model.predict, X_test, y_test)
    print(report.summary())
    report.to_test_file("tests/test_scan.py")
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mltk.core.result import Severity
from mltk.core.suite import MltkSuite
from mltk.scan.config import ScanConfig, ScanContext
from mltk.scan.detect import _MAX_AUTO_GROUPS, _is_sensitive_name
from mltk.scan.finding import ScanFinding
from mltk.scan.scanners import BUILTIN_SCANNERS
from mltk.scan.scanners.base import Scanner

# Values ScanConfig.sample_strategy accepts.  Any value other than
# "stratified" used to fall through to random sampling silently.
_SAMPLE_STRATEGIES = ("stratified", "random")

__all__ = ["ScanEngine", "ScanReport"]

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_PROBE_TIMEOUT = 5.0

# Sensitive column name keywords for auto-detection.


# ---------------------------------------------------------------
# ScanReport
# ---------------------------------------------------------------


@dataclass
class ScanReport:
    """Aggregated output of a scan run.

    Contains every finding from every scanner that ran,
    plus metadata about which scanners ran, which were
    skipped, which errored, and how long the scan took.

    The report is the gateway to all output formats:

    - ``to_suite()`` -- runnable :class:`MltkSuite`
    - ``to_test_file()`` -- self-contained pytest file
    - ``to_html()`` -- interactive HTML report
    - ``to_junit()`` -- CI/CD-compatible XML
    - ``summary()`` -- console-friendly text

    Attributes:
        findings: All issues found across all scanners.
        scanners_run: Names of scanners that executed
            successfully.
        scanners_skipped: Names of scanners skipped due
            to missing requirements.
        scanners_errored: Mapping of scanner name to
            error message for scanners that crashed.
        duration_ms: Total wall-clock time in milliseconds.
        model_type: Detected model type (``"classifier"``,
            ``"regressor"``, or ``"unknown"``).
        n_samples: Number of rows scanned (after sampling).
        n_features: Number of feature columns.
        config: The :class:`ScanConfig` used for this run.
    """

    findings: list[ScanFinding] = field(
        default_factory=list,
    )
    scanners_run: list[str] = field(default_factory=list)
    scanners_skipped: list[str] = field(
        default_factory=list,
    )
    scanners_errored: dict[str, str] = field(
        default_factory=dict,
    )
    duration_ms: float = 0.0
    model_type: str = "unknown"
    n_samples: int = 0
    n_features: int = 0
    config: ScanConfig = field(default_factory=ScanConfig)

    # -- output methods ------------------------------------

    def to_suite(self) -> MltkSuite:
        """Build a runnable MltkSuite from findings.

        Each finding's ``assertion_fn`` + ``assertion_args``
        + ``assertion_kwargs`` are registered as pending
        assertions.  Calling ``suite.run()`` replays every
        finding.

        Returns:
            An :class:`MltkSuite` ready to ``.run()``.
        """
        suite = MltkSuite("scan")
        for f in self.findings:
            suite.add(
                f.assertion_fn,
                *f.assertion_args,
                **f.assertion_kwargs,
            )
        return suite

    def to_test_file(
        self,
        path: str,
        *,
        model_path: str | None = None,
        data_path: str | None = None,
        target_col: str | None = None,
        train_data_path: str | None = None,
        allow_pickle: bool = False,
    ) -> str:
        """Generate a runnable pytest file reproducing these findings.

        Delegates all code generation and contract validation to
        :func:`mltk.scan.codegen.generate_test_file` and returns the
        absolute path to the written file.
        """
        from mltk.scan.codegen import generate_test_file

        out = Path(path).resolve()
        generate_test_file(
            self.findings,
            model_path=model_path,
            data_path=data_path,
            target_col=target_col,
            output_path=str(out),
            train_data_path=train_data_path,
            allow_pickle=allow_pickle,
        )
        return str(out)

    def to_html(self, path: str) -> str:
        """Generate an HTML report from findings.

        Delegates to :func:`mltk.report.generate_report`.

        Args:
            path: Destination HTML file path.

        Returns:
            Absolute path to the generated HTML file.
        """
        from mltk.report.generator import generate_report

        out = Path(path)
        report_results: list[dict[str, Any]] = []
        for f in self.findings:
            report_results.append({
                "nodeid": f.result.name,
                "outcome": (
                    "passed" if f.result.passed
                    else "failed"
                ),
                "duration": f.result.duration_ms / 1000.0,
                "ml_result": f.result,
            })

        generated = generate_report(
            results=report_results,
            output_dir=str(out.parent),
            title="mltk scan",
        )
        return str(generated.resolve())

    def to_junit(self, path: str) -> str:
        """Export findings as JUnit XML for CI/CD systems.

        Delegates to :func:`mltk.report.junit.export_junit_xml`.

        Args:
            path: Destination XML file path.

        Returns:
            Absolute path to the written XML file.
        """
        from mltk.report.junit import export_junit_xml

        records: list[dict[str, Any]] = []
        for f in self.findings:
            r = f.result
            records.append({
                "name": r.name,
                "passed": r.passed,
                "severity": r.severity.value,
                "message": r.message,
                "details": r.details,
                "duration_ms": r.duration_ms,
                "timestamp": r.timestamp.isoformat(),
            })

        return export_junit_xml(
            results=records,
            output_path=path,
            suite_name="mltk-scan",
        )

    def to_json(
        self, path: str | None = None,
    ) -> str:
        """Serialize report as JSON.

        Produces a machine-readable representation of the
        scan report including all findings, scanner stats,
        and metadata.

        Args:
            path: Optional file path.  When provided the
                JSON is written to disk in addition to being
                returned.

        Returns:
            JSON string of the full report.
        """

        class _Enc(json.JSONEncoder):
            """Handle numpy / enum types."""

            def default(self, o: Any) -> Any:
                if isinstance(o, Severity):
                    return o.value
                if isinstance(o, np.integer):
                    return int(o)
                if isinstance(o, np.floating):
                    return float(o)
                if isinstance(o, np.ndarray):
                    return o.tolist()
                return super().default(o)

        findings_list: list[dict[str, Any]] = []
        for f in self.findings:
            r = f.result
            finding: dict[str, Any] = {
                "name": r.name,
                "passed": r.passed,
                "severity": r.severity,
                "message": r.message,
                "scanner_name": f.scanner_name,
                "duration_ms": r.duration_ms,
                "details": r.details,
                "suggested_test": f.suggested_test,
                "suggested_fixes": [
                    {
                        "category": fix.category,
                        "title": fix.title,
                        "description": fix.description,
                        "confidence": fix.confidence,
                        "code_snippet": fix.code_snippet,
                    }
                    for fix in f.suggested_fixes
                ],
            }
            findings_list.append(finding)

        payload: dict[str, Any] = {
            "findings": findings_list,
            "scanners_run": self.scanners_run,
            "scanners_skipped": self.scanners_skipped,
            "scanners_errored": self.scanners_errored,
            "model_type": self.model_type,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "duration_ms": self.duration_ms,
            "exit_code": self.exit_code,
        }

        text = json.dumps(
            payload, cls=_Enc, indent=2,
        )

        if path is not None:
            out = Path(path)
            out.parent.mkdir(
                parents=True, exist_ok=True,
            )
            out.write_text(text, encoding="utf-8")

        return text

    def summary(self) -> str:
        """Return a console-friendly text summary.

        Includes scanner stats, each finding with severity,
        and a footer with counts and a pytest hint.

        Returns:
            Multi-line string suitable for ``print()``.
        """
        lines: list[str] = []

        # Header
        total_scanners = (
            len(self.scanners_run)
            + len(self.scanners_skipped)
            + len(self.scanners_errored)
        )
        skipped_note = ""
        if self.scanners_skipped:
            skipped_note = (
                f" ({', '.join(self.scanners_skipped)}"
                f" skipped)"
            )

        lines.append(
            f"mltk scan | {self.model_type} | "
            f"{self.n_samples:,} samples | "
            f"{self.n_features} features"
        )
        lines.append(
            f"Scanners: {len(self.scanners_run)}"
            f"/{total_scanners} run"
            f"{skipped_note} | "
            f"{self.duration_ms:.1f}ms"
        )
        if not self.scanners_run:
            lines.append(
                "No scanner ran: the scan checked nothing"
                " (exit code 2)."
            )
        lines.append("")

        # Findings
        critical = 0
        warnings = 0
        info = 0

        for f in self.findings:
            sev = f.result.severity
            if sev == Severity.CRITICAL:
                marker = "CRITICAL"
                critical += 1
            elif sev == Severity.WARNING:
                marker = "WARNING "
                warnings += 1
            else:
                marker = "INFO    "
                info += 1

            passed_mark = "  " if f.result.passed else "X "
            lines.append(
                f"  {passed_mark}{marker}  "
                f"{f.result.message}  "
                f"[{f.scanner_name}]"
            )

        # Errored scanners
        for name, err in self.scanners_errored.items():
            lines.append(
                f"  !  ERROR    {name}: {err}"
            )

        # Fix suggestion count
        n_fixes = sum(
            len(f.suggested_fixes)
            for f in self.findings
        )

        lines.append("")
        lines.append(
            f"Summary: {critical} critical, "
            f"{warnings} warnings, {info} info"
        )

        if n_fixes:
            lines.append(
                f"Fix suggestions: {n_fixes}"
                f" (run with --verbose to see details)"
            )

        if self.findings:
            lines.append(
                "-> Run: pytest tests/"
                "test_scan_results.py"
            )

        return "\n".join(lines)

    @property
    def exit_code(self) -> int:
        """Process exit code for CLI usage.

        Returns:
            - ``0`` -- at least one scanner ran and nothing was
              found (clean scan).
            - ``1`` -- findings were discovered.
            - ``2`` -- at least one scanner errored, or no scanner
              ran (every selected scanner was skipped), so the
              scan checked nothing.
        """
        if self.scanners_errored:
            return 2
        if self.findings:
            return 1
        if not self.scanners_run:
            return 2
        return 0


# ---------------------------------------------------------------
# ScanEngine
# ---------------------------------------------------------------


class ScanEngine:
    """Orchestrates scanners and produces a ScanReport.

    The engine is stateless between scans -- you can call
    ``scan()`` multiple times with different models/data.

    Args:
        config: Scan configuration.  If ``None``, uses
            :class:`ScanConfig` defaults.
        extra_scanners: Additional scanner classes to run
            alongside the built-in ones.

    Raises:
        ValueError: If two different scanner classes share a
            name, or if the config names a scanner that is
            neither built in nor in ``extra_scanners`` (in
            ``enabled_scanners``, ``disabled_scanners`` or
            ``scanner_config``), gives a scanner an override
            key it does not read, sets both scanner filters,
            passes an empty ``enabled_scanners`` list, or uses
            an unknown ``sample_strategy``.
        TypeError: If a scanner filter is a string rather than
            a list of names, or a ``scanner_config`` entry is not
            a mapping.

    Example::

        engine = ScanEngine()
        report = engine.scan(model.predict, X_test, y_test)
        print(report.summary())
    """

    def __init__(
        self,
        config: ScanConfig | None = None,
        extra_scanners: Sequence[type[Scanner]] | None = None,
    ) -> None:
        self._config = config or ScanConfig()
        self._scanner_classes: list[type[Scanner]] = list(
            BUILTIN_SCANNERS
        )
        if extra_scanners:
            for cls in extra_scanners:
                if cls not in self._scanner_classes:
                    self._scanner_classes.append(cls)
        self._check_unique_names()
        self._validate_config()

    def _check_unique_names(self) -> None:
        """Refuse two different scanner classes with the same name.

        A name selects a scanner in the filters and in
        ``scanner_config``; with a clash, one name would select both.
        """
        seen: dict[str, type[Scanner]] = {}
        for cls in self._scanner_classes:
            other = seen.setdefault(cls.name, cls)
            if other is not cls:
                raise ValueError(
                    f"Two scanners share the name {cls.name!r}: "
                    f"{other.__qualname__} and {cls.__qualname__}. "
                    "Scanner names must be unique."
                )

    def _validate_config(self) -> None:
        """Refuse config values that would otherwise be ignored.

        A misspelled scanner name used to match nothing, so the
        scan ran fewer scanners (or none) and still reported a
        clean result.
        """
        cfg = self._config
        valid = sorted({cls.name for cls in self._scanner_classes})
        valid_str = ", ".join(valid)

        for field_name in ("enabled_scanners", "disabled_scanners"):
            names = getattr(cfg, field_name)
            if names is None:
                continue
            if isinstance(names, str) or not isinstance(
                names, (list, tuple, set, frozenset),
            ):
                raise TypeError(
                    f"ScanConfig.{field_name} must be a list of "
                    f"scanner names, got {type(names).__name__}. "
                    f"Valid names: {valid_str}"
                )
            unknown = sorted(
                {str(n) for n in names} - set(valid)
            )
            if unknown:
                raise ValueError(
                    f"Unknown scanner name(s) in "
                    f"ScanConfig.{field_name}: "
                    f"{', '.join(unknown)}. "
                    f"Valid names: {valid_str}"
                )

        if (
            cfg.enabled_scanners is not None
            and cfg.disabled_scanners is not None
        ):
            raise ValueError(
                "ScanConfig.enabled_scanners and "
                "ScanConfig.disabled_scanners are mutually "
                "exclusive; set only one."
            )
        if cfg.enabled_scanners is not None and not cfg.enabled_scanners:
            raise ValueError(
                "ScanConfig.enabled_scanners is empty, so no "
                "scanner would run. Omit it to run every "
                f"scanner, or name some: {valid_str}"
            )

        unknown_cfg = sorted(
            {str(k) for k in cfg.scanner_config} - set(valid)
        )
        if unknown_cfg:
            raise ValueError(
                f"Unknown scanner name(s) in "
                f"ScanConfig.scanner_config: "
                f"{', '.join(unknown_cfg)}. "
                f"Valid names: {valid_str}"
            )
        by_name = {cls.name: cls for cls in self._scanner_classes}
        for name, overrides in cfg.scanner_config.items():
            if not isinstance(overrides, dict):
                raise TypeError(
                    f"ScanConfig.scanner_config[{name!r}] must be "
                    f"a mapping of override keys to values, got "
                    f"{type(overrides).__name__}."
                )
            accepted = by_name[name].config_keys
            if accepted is None:
                by_name[name].validate_config(overrides)
                continue
            bad = sorted({str(k) for k in overrides} - accepted)
            if bad:
                accepted_str = (
                    ", ".join(sorted(accepted))
                    if accepted
                    else "none (this scanner reads no overrides)"
                )
                raise ValueError(
                    f"Unknown override key(s) for scanner "
                    f"{name!r} in ScanConfig.scanner_config: "
                    f"{', '.join(bad)}. Accepted keys: "
                    f"{accepted_str}"
                )
            by_name[name].validate_config(overrides)

        if cfg.sample_strategy not in _SAMPLE_STRATEGIES:
            raise ValueError(
                f"Unknown ScanConfig.sample_strategy "
                f"{cfg.sample_strategy!r}. Valid values: "
                f"{', '.join(_SAMPLE_STRATEGIES)}"
            )

    def scan(
        self,
        model_fn: Callable[..., Any] | None,
        X: pd.DataFrame,
        y: Any | None = None,
        sensitive_columns: Sequence[str] | None = None,
        X_train: pd.DataFrame | None = None,
        y_train: Any | None = None,
    ) -> ScanReport:
        """Run all applicable scanners and return a report.

        Args:
            model_fn: Prediction function ``f(X) -> y_pred``.
                Pass ``None`` to run data-only scanners.
            X: Feature DataFrame.
            y: Ground-truth labels/values (optional).
            sensitive_columns: Column names for bias testing.
                If ``None``, auto-detected from column names.
            X_train: Training features for overfitting checks.
            y_train: Training labels for overfitting checks.

        Returns:
            :class:`ScanReport` with all findings, stats, and
            export methods.
        """
        start = time.perf_counter()

        ctx = self._build_context(
            model_fn=model_fn,
            X=X,
            y=y,
            sensitive_columns=sensitive_columns,
            X_train=X_train,
            y_train=y_train,
        )

        scanners = self._resolve_scanners()
        available = ctx.available_fields

        all_findings: list[ScanFinding] = []
        scanners_run: list[str] = []
        scanners_skipped: list[str] = []
        scanners_errored: dict[str, str] = {}

        budget_start = time.perf_counter()

        for scanner in scanners:
            # Check time budget
            elapsed = time.perf_counter() - budget_start
            if elapsed >= self._config.time_budget_seconds:
                logger.info(
                    "Time budget exhausted (%.1fs); "
                    "stopping scan.",
                    elapsed,
                )
                remaining = [
                    s.name for s in scanners
                    if s.name not in scanners_run
                    and s.name not in scanners_skipped
                    and s.name not in scanners_errored
                ]
                scanners_skipped.extend(remaining)
                break

            # Check requirements
            missing = scanner.requires - available
            if missing:
                logger.debug(
                    "Skipping %s: missing %s",
                    scanner.name,
                    missing,
                )
                scanners_skipped.append(scanner.name)
                continue

            # Check sensitive_columns requirement
            if (
                "sensitive_columns" in scanner.requires
                and not ctx.sensitive_columns
            ):
                logger.debug(
                    "Skipping %s: no sensitive columns",
                    scanner.name,
                )
                scanners_skipped.append(scanner.name)
                continue

            # Run with timeout and error isolation
            findings = self._run_scanner(
                scanner, ctx, scanners_errored,
            )
            if findings is not None:
                all_findings.extend(findings)
                scanners_run.append(scanner.name)

        duration_ms = (
            (time.perf_counter() - start) * 1000
        )

        return ScanReport(
            findings=all_findings,
            scanners_run=scanners_run,
            scanners_skipped=scanners_skipped,
            scanners_errored=scanners_errored,
            duration_ms=duration_ms,
            model_type=ctx.model_type,
            n_samples=len(ctx.X),
            n_features=len(ctx.X.columns),
            config=self._config,
        )

    # -----------------------------------------------------------
    # Internal: context building
    # -----------------------------------------------------------

    def _build_context(
        self,
        model_fn: Callable[..., Any] | None,
        X: pd.DataFrame,
        y: Any | None,
        sensitive_columns: Sequence[str] | None,
        X_train: pd.DataFrame | None,
        y_train: Any | None,
    ) -> ScanContext:
        """Build a ScanContext from raw user inputs.

        Auto-detects:
        - Model type (classifier vs regressor)
        - Column types (numeric vs categorical)
        - Sensitive columns (if not provided)
        - predict_proba function (if available)
        - Samples data if too large
        """
        cfg = self._config
        rng = np.random.RandomState(cfg.seed)

        # Convert y to numpy
        y_arr: np.ndarray | None = None
        if y is not None:
            y_arr = np.asarray(y)

        y_train_arr: np.ndarray | None = None
        if y_train is not None:
            y_train_arr = np.asarray(y_train)

        # Sample if needed
        X_sampled, y_sampled = self._maybe_sample(
            X, y_arr, rng,
        )

        # Detect column types
        numeric_cols = self._detect_numeric(
            X_sampled,
        )
        categorical_cols = self._detect_categorical(
            X_sampled,
        )

        # Detect sensitive columns
        if sensitive_columns is not None:
            sens = list(sensitive_columns)
        else:
            sens = self._detect_sensitive(X_sampled)

        # Detect model type
        model_type = self._detect_model_type(
            model_fn,
            X_sampled,
            y_sampled,
            probe_timeout=self._model_probe_timeout(),
        )

        # Detect predict_proba
        proba_fn = self._detect_proba(model_fn)

        return ScanContext(
            model_fn=model_fn,
            predict_proba_fn=proba_fn,
            X=X_sampled,
            y=y_sampled,
            y_train=y_train_arr,
            X_train=X_train,
            sensitive_columns=sens,
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            model_type=model_type,
            config=cfg,
            seed=cfg.seed,
        )

    def _maybe_sample(
        self,
        X: pd.DataFrame,
        y: np.ndarray | None,
        rng: np.random.RandomState,
    ) -> tuple[pd.DataFrame, np.ndarray | None]:
        """Sample data down to max_scan_rows if needed.

        Uses stratified sampling for classifiers
        (preserving class proportions) and quantile-binned
        stratification for regressors.
        """
        cfg = self._config
        n = len(X)
        if n <= cfg.max_scan_rows:
            return X, y

        if (
            y is not None
            and cfg.sample_strategy == "stratified"
        ):
            indices = self._stratified_sample(
                y, cfg.max_scan_rows, rng,
            )
        else:
            indices = rng.choice(
                n, size=cfg.max_scan_rows, replace=False,
            )

        indices = np.sort(indices)
        X_sampled = X.iloc[indices].reset_index(drop=True)
        y_sampled = y[indices] if y is not None else None
        return X_sampled, y_sampled

    @staticmethod
    def _stratified_sample(
        y: np.ndarray,
        n_samples: int,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        """Stratified sampling preserving label distribution.

        For continuous targets (regressors), bins y into
        quantiles first to approximate stratification.
        """
        unique_vals = np.unique(y)
        # If many unique values, treat as regression target
        # and bin into quantile groups.
        if len(unique_vals) > 20:
            try:
                bins = np.quantile(
                    y,
                    np.linspace(0, 1, 11),
                )
                bins = np.unique(bins)
                labels = np.digitize(y, bins[1:-1])
            except Exception:
                return rng.choice(
                    len(y),
                    size=n_samples,
                    replace=False,
                )
        else:
            labels = y

        # Per-class proportional sampling
        unique_labels = np.unique(labels)
        indices: list[int] = []
        for label in unique_labels:
            label_idx = np.where(labels == label)[0]
            n_label = max(
                1,
                int(
                    len(label_idx)
                    / len(y)
                    * n_samples
                ),
            )
            n_label = min(n_label, len(label_idx))
            chosen = rng.choice(
                label_idx, size=n_label, replace=False,
            )
            indices.extend(chosen.tolist())

        return np.array(indices[:n_samples])

    def _detect_numeric(
        self, X: pd.DataFrame,
    ) -> list[str]:
        """Identify numeric columns in the DataFrame."""
        return [
            col for col in X.columns
            if pd.api.types.is_numeric_dtype(X[col])
        ]

    def _detect_categorical(
        self, X: pd.DataFrame,
    ) -> list[str]:
        """Identify categorical columns in the DataFrame.

        A column is categorical if:
        - It is not numeric, OR
        - It is numeric but has <= categorical_threshold
          unique values.
        """
        threshold = self._config.categorical_threshold
        result: list[str] = []
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                result.append(col)
            elif X[col].nunique() <= threshold:
                result.append(col)
        return result

    @staticmethod
    def _detect_sensitive(
        X: pd.DataFrame,
    ) -> list[str]:
        """Auto-detect whole-token sensitive columns within the group cap.

        Whole-token matching avoids incidental substring matches, but names
        where a keyword is only part of a longer word (plurals, run-together
        names) must be specified explicitly.
        """
        found: list[str] = []
        for col in X.columns:
            if (
                _is_sensitive_name(col)
                and X[col].nunique(dropna=False) <= _MAX_AUTO_GROUPS
            ):
                found.append(str(col))
        return found

    def _model_probe_timeout(self) -> float:
        """Return the timeout used for model-type probing."""
        timeout = getattr(
            self._config,
            "per_scanner_timeout",
            None,
        )
        if timeout is None:
            return _DEFAULT_MODEL_PROBE_TIMEOUT
        try:
            timeout_value = float(timeout)
        except (TypeError, ValueError):
            return _DEFAULT_MODEL_PROBE_TIMEOUT
        if timeout_value <= 0:
            return _DEFAULT_MODEL_PROBE_TIMEOUT
        return timeout_value

    @staticmethod
    def _detect_model_type(
        model_fn: Callable[..., Any] | None,
        X: pd.DataFrame,
        y: np.ndarray | None,
        *,
        probe_timeout: float | None = None,
    ) -> str:
        """Detect whether the model is a classifier or regressor.

        Heuristic: if y has few unique values relative to
        its size, it is classification.  Otherwise regression.
        Falls back to probing model output if y is absent.
        """
        if model_fn is None:
            return "unknown"

        if y is not None:
            unique = np.unique(y)
            if len(unique) <= 20:
                return "classifier"
            # Float labels with many unique -> regression
            if np.issubdtype(y.dtype, np.floating):
                return "regressor"
            return "classifier"

        # Probe model output on a small sample
        try:
            sample = X.head(min(10, len(X)))
            preds = ScanEngine._run_model_probe(
                model_fn,
                sample,
                probe_timeout,
            )
            if preds is None:
                return "unknown"
            if preds.ndim == 1:
                unique_preds = np.unique(preds)
                if len(unique_preds) <= 20:
                    return "classifier"
                return "regressor"
        except Exception:
            pass

        return "unknown"

    @staticmethod
    def _run_model_probe(
        model_fn: Callable[..., Any],
        sample: pd.DataFrame,
        timeout: float | None,
    ) -> np.ndarray | None:
        """Run model output probing under an optional timeout."""
        if timeout is None:
            return np.asarray(model_fn(sample))

        result_holder: list[np.ndarray | None] = [None]
        error_holder: list[Exception | None] = [None]

        def _target() -> None:
            try:
                result_holder[0] = np.asarray(model_fn(sample))
            except Exception as exc:
                error_holder[0] = exc

        thread = threading.Thread(
            target=_target,
            daemon=True,
        )
        thread.start()
        thread.join(timeout=timeout)

        if thread.is_alive():
            logger.warning(
                "Model type probe timed out after %.1fs",
                timeout,
            )
            return None

        if error_holder[0] is not None:
            raise error_holder[0]

        return result_holder[0]

    @staticmethod
    def _detect_proba(
        model_fn: Callable[..., Any] | None,
    ) -> Callable[..., Any] | None:
        """Extract predict_proba if model_fn has one."""
        if model_fn is None:
            return None

        # Check if model_fn is a bound method and the
        # underlying object has predict_proba
        obj = getattr(model_fn, "__self__", None)
        if obj is not None:
            proba = getattr(obj, "predict_proba", None)
            if callable(proba):
                return proba

        return None

    # -----------------------------------------------------------
    # Internal: scanner resolution and execution
    # -----------------------------------------------------------

    def _resolve_scanners(self) -> list[Scanner]:
        """Instantiate and filter scanner classes.

        Applies ``enabled_scanners`` and ``disabled_scanners``
        filters from the config.
        """
        cfg = self._config
        instances: list[Scanner] = []

        for cls in self._scanner_classes:
            scanner = cls()
            name = scanner.name

            if cfg.enabled_scanners is not None:
                if name not in cfg.enabled_scanners:
                    continue

            if cfg.disabled_scanners is not None:
                if name in cfg.disabled_scanners:
                    continue

            instances.append(scanner)

        return instances

    def _run_scanner(
        self,
        scanner: Scanner,
        ctx: ScanContext,
        errors: dict[str, str],
    ) -> list[ScanFinding] | None:
        """Run a single scanner with timeout and error isolation.

        Returns:
            List of findings on success, or None if the
            scanner errored (error is recorded in *errors*).
        """
        timeout = self._config.per_scanner_timeout
        result_holder: list[list[ScanFinding] | None] = [
            None,
        ]
        error_holder: list[BaseException | None] = [None]

        def _target() -> None:
            try:
                result_holder[0] = scanner.scan(ctx)
            except Exception as exc:
                error_holder[0] = exc

        thread = threading.Thread(
            target=_target, daemon=True,
        )
        thread.start()
        thread.join(timeout=timeout)

        if thread.is_alive():
            # Python has no safe thread kill. A timed-out daemon scanner
            # may keep running best-effort after this timeout is recorded.
            logger.warning(
                "Scanner %s timed out after %.1fs",
                scanner.name,
                timeout,
            )
            errors[scanner.name] = (
                f"Timed out after {timeout:.1f}s"
            )
            return None

        if error_holder[0] is not None:
            exc = error_holder[0]
            logger.warning(
                "Scanner %s errored: %s",
                scanner.name,
                exc,
                exc_info=exc,
            )
            errors[scanner.name] = str(exc)
            return None

        findings = result_holder[0]
        # Name the scanner on each finding it left unnamed, so a saved
        # report can be filtered by scanner.
        for finding in findings or []:
            if not finding.scanner_name:
                finding.scanner_name = scanner.name
        return findings
