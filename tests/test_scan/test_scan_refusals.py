"""Scan configuration refuses values it would otherwise ignore (#57).

Each refusal has a mirror test: the same option with a valid value is
still accepted, so narrowing the input never blocks the real use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mltk.scan import ScanConfig, ScanEngine, register_scanner, scan
from mltk.scan.engine import ScanReport
from mltk.scan.scanners import BUILTIN_SCANNERS
from mltk.scan.scanners.base import Scanner

BUILTIN_NAMES = sorted(cls.name for cls in BUILTIN_SCANNERS)


def _data(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.integers(0, 3, size=n),
    })


class _CustomScanner(Scanner):
    name = "custom_probe"
    category = "custom"
    requires = {"X"}

    def scan(self, ctx):  # noqa: ARG002
        return []


class TestScannerNames:
    """enabled_scanners / disabled_scanners must name real scanners."""

    @pytest.mark.parametrize("field", ["enabled_scanners", "disabled_scanners"])
    def test_unknown_name_refused_with_valid_list(self, field: str) -> None:
        cfg = ScanConfig(**{field: ["data", "dirft"]})
        with pytest.raises(ValueError, match="Unknown scanner") as exc:
            ScanEngine(cfg)
        msg = str(exc.value)
        assert "dirft" in msg
        for name in BUILTIN_NAMES:
            assert name in msg

    @pytest.mark.parametrize("field", ["enabled_scanners", "disabled_scanners"])
    def test_every_builtin_name_accepted(self, field: str) -> None:
        # Mirror: each real name passes the check.
        for name in BUILTIN_NAMES:
            ScanEngine(ScanConfig(**{field: [name]}))

    def test_bare_string_refused(self) -> None:
        # "data" as a string would be a substring match per character.
        with pytest.raises(TypeError, match="list"):
            ScanEngine(ScanConfig(enabled_scanners="data"))  # type: ignore[arg-type]

    def test_empty_enabled_list_refused(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            ScanEngine(ScanConfig(enabled_scanners=[]))

    def test_empty_disabled_list_accepted(self) -> None:
        # Mirror: disabling nothing is a no-op, not a mistake.
        ScanEngine(ScanConfig(disabled_scanners=[]))

    def test_enabled_and_disabled_together_refused(self) -> None:
        cfg = ScanConfig(
            enabled_scanners=["data"], disabled_scanners=["drift"],
        )
        with pytest.raises(ValueError, match="mutually exclusive"):
            ScanEngine(cfg)

    def test_extra_scanner_name_accepted(self) -> None:
        # Mirror: names come from the engine's full scanner list,
        # so a custom scanner passed to the engine is valid.
        cfg = ScanConfig(enabled_scanners=["custom_probe"])
        report = ScanEngine(cfg, extra_scanners=[_CustomScanner]).scan(
            None, _data(),
        )
        assert report.scanners_run == ["custom_probe"]

    def test_registered_scanner_name_accepted_by_scan(self) -> None:
        from mltk.scan import _SCANNER_REGISTRY

        @register_scanner
        class _Registered(_CustomScanner):
            name = "registered_probe"

        try:
            report = scan(
                None, _data(),
                config=ScanConfig(enabled_scanners=["registered_probe"]),
            )
        finally:
            _SCANNER_REGISTRY.remove(_Registered)
        assert report.scanners_run == ["registered_probe"]

    def test_custom_name_unknown_without_extra_scanner(self) -> None:
        with pytest.raises(ValueError, match="custom_probe"):
            ScanEngine(ScanConfig(enabled_scanners=["custom_probe"]))

    def test_filter_still_applies(self) -> None:
        report = ScanEngine(
            ScanConfig(enabled_scanners=["data"]),
        ).scan(None, _data())
        assert report.scanners_run == ["data"]


class TestScannerConfigKeys:
    def test_unknown_scanner_config_key_refused(self) -> None:
        cfg = ScanConfig(scanner_config={"calibraton": {"n_bins": 5}})
        with pytest.raises(ValueError, match="scanner_config") as exc:
            ScanEngine(cfg)
        assert "calibraton" in str(exc.value)
        assert "calibration" in str(exc.value)

    def test_known_scanner_config_key_accepted(self) -> None:
        ScanEngine(ScanConfig(scanner_config={"calibration": {"n_bins": 5}}))


class TestSampleStrategy:
    def test_unknown_strategy_refused(self) -> None:
        with pytest.raises(ValueError, match="sample_strategy") as exc:
            ScanEngine(ScanConfig(sample_strategy="stratifed"))
        assert "stratified" in str(exc.value)
        assert "random" in str(exc.value)

    @pytest.mark.parametrize("strategy", ["stratified", "random"])
    def test_valid_strategies_accepted(self, strategy: str) -> None:
        ScanEngine(ScanConfig(sample_strategy=strategy))


class TestNoScannerRan:
    """A scan where no scanner ran is not a clean scan."""

    def test_empty_report_exit_code_is_error(self) -> None:
        assert ScanReport().exit_code == 2

    def test_all_skipped_exit_code_is_error(self) -> None:
        # calibration needs a model; with model_fn=None it is skipped.
        report = ScanEngine(
            ScanConfig(enabled_scanners=["calibration"]),
        ).scan(None, _data())
        assert report.scanners_run == []
        assert report.scanners_skipped == ["calibration"]
        assert report.exit_code == 2

    def test_clean_scan_with_a_scanner_run_is_zero(self) -> None:
        # Mirror: one scanner ran and found nothing -> clean.
        report = ScanReport(scanners_run=["data"])
        assert report.exit_code == 0

    def test_summary_says_no_scanner_ran(self) -> None:
        assert "no scanner ran" in ScanReport().summary().lower()

    def test_summary_silent_when_a_scanner_ran(self) -> None:
        summary = ScanReport(scanners_run=["data"]).summary().lower()
        assert "no scanner ran" not in summary


def _keys_read_from_scanner_cfg(cls: type[Scanner]) -> set[str]:
    """Keys a scanner reads with ``scanner_cfg.get("<key>", ...)``.

    Derived from the scanner's source, so ``config_keys`` cannot
    drift from what the code reads.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(inspect.getmodule(cls)))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "scanner_cfg"
        ):
            arg = node.args[0] if node.args else None
            assert isinstance(arg, ast.Constant), (
                f"{cls.__name__} reads scanner_config with a "
                "non-constant key; config_keys cannot be checked"
            )
            keys.add(arg.value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "scanner_cfg"
        ):
            raise AssertionError(
                f"{cls.__name__} indexes scanner_cfg directly; "
                "extend this derivation"
            )
    return keys


class TestScannerConfigOverrideKeys:
    """Override keys inside scanner_config must be ones the scanner reads."""

    @pytest.mark.parametrize(
        "cls", BUILTIN_SCANNERS, ids=lambda c: c.name,
    )
    def test_config_keys_match_scanner_source(self, cls) -> None:
        assert cls.config_keys is not None
        assert set(cls.config_keys) == _keys_read_from_scanner_cfg(cls)

    def test_unknown_override_key_refused(self) -> None:
        cfg = ScanConfig(scanner_config={"calibration": {"n_binz": 5}})
        with pytest.raises(ValueError, match="n_binz") as exc:
            ScanEngine(cfg)
        assert "max_ece" in str(exc.value)
        assert "n_bins" in str(exc.value)

    def test_override_for_scanner_without_overrides_refused(self) -> None:
        # The old docs example: slice and bias read no overrides.
        cfg = ScanConfig(scanner_config={"slice": {"metric": "f1"}})
        with pytest.raises(ValueError, match="slice"):
            ScanEngine(cfg)

    @pytest.mark.parametrize(
        ("name", "key"),
        [
            (cls.name, key)
            for cls in BUILTIN_SCANNERS
            for key in sorted(cls.config_keys or ())
        ],
    )
    def test_every_accepted_key_passes(self, name: str, key: str) -> None:
        # Mirror: each key a scanner reads is accepted (drift's method is
        # a choice, so it gets a valid method; the others are numbers).
        value = "psi" if (name, key) == ("drift", "method") else 1
        ScanEngine(ScanConfig(scanner_config={name: {key: value}}))

    def test_non_mapping_override_refused(self) -> None:
        cfg = ScanConfig(scanner_config={"drift": ["psi"]})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="mapping"):
            ScanEngine(cfg)

    def test_custom_scanner_without_config_keys_unchecked(self) -> None:
        # Mirror: a custom scanner that does not declare config_keys
        # keeps receiving whatever overrides it reads itself.
        cfg = ScanConfig(scanner_config={"custom_probe": {"anything": 1}})
        ScanEngine(cfg, extra_scanners=[_CustomScanner])

    def test_custom_scanner_with_config_keys_checked(self) -> None:
        class _Declared(_CustomScanner):
            name = "declared_probe"
            config_keys = frozenset({"level"})

        ScanEngine(
            ScanConfig(scanner_config={"declared_probe": {"level": 2}}),
            extra_scanners=[_Declared],
        )
        with pytest.raises(ValueError, match="levle"):
            ScanEngine(
                ScanConfig(scanner_config={"declared_probe": {"levle": 2}}),
                extra_scanners=[_Declared],
            )


class TestFindingsCarryScannerName:
    """Each finding names its scanner, so a report can be filtered by it."""

    def test_engine_fills_missing_scanner_name(self) -> None:
        from mltk.core.result import Severity, TestResult
        from mltk.scan.finding import ScanFinding

        class _Finder(_CustomScanner):
            name = "finder_probe"

            def scan(self, ctx):  # noqa: ARG002
                result = TestResult(
                    name="probe", passed=False,
                    severity=Severity.CRITICAL, message="slow",
                )
                return [ScanFinding(result=result, assertion_fn=lambda: result)]

        report = ScanEngine(
            ScanConfig(enabled_scanners=["finder_probe"]),
            extra_scanners=[_Finder],
        ).scan(None, _data())
        assert [f.scanner_name for f in report.findings] == ["finder_probe"]

    def test_engine_keeps_scanner_name_set_by_scanner(self) -> None:
        # Mirror: a name the scanner chose is not overwritten.
        from mltk.core.result import Severity, TestResult
        from mltk.scan.finding import ScanFinding

        class _Named(_CustomScanner):
            name = "named_probe"

            def scan(self, ctx):  # noqa: ARG002
                result = TestResult(
                    name="probe", passed=False,
                    severity=Severity.WARNING, message="x",
                )
                return [ScanFinding(
                    result=result, assertion_fn=lambda: result,
                    scanner_name="named_probe.sub",
                )]

        report = ScanEngine(
            ScanConfig(enabled_scanners=["named_probe"]),
            extra_scanners=[_Named],
        ).scan(None, _data())
        assert [f.scanner_name for f in report.findings] == ["named_probe.sub"]


class TestDuplicateScannerNames:
    """Scanner names must be unique, so a name selects one scanner."""

    def test_extra_scanner_reusing_builtin_name_refused(self) -> None:
        class _Clash(_CustomScanner):
            name = "data"

        with pytest.raises(ValueError, match="'data'"):
            ScanEngine(extra_scanners=[_Clash])

    def test_two_extra_scanners_with_one_name_refused(self) -> None:
        class _A(_CustomScanner):
            name = "dup_probe"

        class _B(_CustomScanner):
            name = "dup_probe"

        with pytest.raises(ValueError, match="dup_probe"):
            ScanEngine(extra_scanners=[_A, _B])

    def test_same_class_twice_runs_once(self) -> None:
        # Mirror: passing one class twice is not a clash.
        report = ScanEngine(
            ScanConfig(enabled_scanners=["custom_probe"]),
            extra_scanners=[_CustomScanner, _CustomScanner],
        ).scan(None, _data())
        assert report.scanners_run == ["custom_probe"]


class TestOverrideValues:
    """A choice-valued override refuses an unknown value."""

    def test_unknown_drift_method_refused(self) -> None:
        # An unknown method used to fail assert_no_drift, which the
        # scanner read as drift: a false finding for every column.
        cfg = ScanConfig(scanner_config={"drift": {"method": "bogus"}})
        with pytest.raises(ValueError, match="bogus") as exc:
            ScanEngine(cfg)
        assert "psi" in str(exc.value)

    @pytest.mark.parametrize("bad", [[], {}, 1, None])
    def test_non_string_drift_method_refused(self, bad: object) -> None:
        cfg = ScanConfig(scanner_config={"drift": {"method": bad}})
        with pytest.raises(ValueError, match="drift method"):
            ScanEngine(cfg)

    @pytest.mark.parametrize("method", ["ks", "psi", "js", "wasserstein", "auto"])
    def test_known_drift_method_accepted(self, method: str) -> None:
        # Mirror: every method assert_no_drift supports still works.
        ScanEngine(ScanConfig(scanner_config={"drift": {"method": method}}))

    def test_drift_method_list_matches_assertion(self) -> None:
        from mltk.data.drift import _DEFAULT_THRESHOLDS
        from mltk.scan.scanners.drift import DriftScanner

        for method in _DEFAULT_THRESHOLDS:
            DriftScanner.validate_config({"method": method})
