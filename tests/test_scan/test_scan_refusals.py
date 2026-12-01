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
