"""Tests for scripts/bump.py."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

# Make scripts/ importable without an __init__.py
_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import bump  # noqa: E402
from bump import (  # noqa: E402
    LiveCounts,
    _bump_formula,
    _replace_counts_in_text,
    _roll_changelog,
    cmd_refresh,
    cmd_verify,
)

REAL_FORMULA = (Path(__file__).parent / "fixtures" / "homebrew_mltk_0_16_0.rb").read_text(
    encoding="utf-8"
)


def _make_counts(
    *,
    assertions: int = 230,
    cli: int = 24,
    cli_summary: str = "19 top-level + 5 groups",
    mcp: int = 11,
    scanners: int = 8,
    tests: int = 4247,
    version: str = "0.9.0",
) -> LiveCounts:
    return LiveCounts(
        assertions=assertions,
        cli=cli,
        cli_summary=cli_summary,
        mcp=mcp,
        scanners=scanners,
        tests=tests,
        version=version,
    )


class TestRefreshIdempotent:
    def test_refresh_twice_no_second_changes(self, tmp_path: Path, monkeypatch: object) -> None:
        counts = _make_counts()
        doc = tmp_path / "doc.md"
        doc.write_text("We have 224 assertions and 3388+ tests and 8 scanners.", encoding="utf-8")

        monkeypatch.setattr(bump, "COUNT_TARGETS", ["doc.md"])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: counts)

        first_modified = cmd_refresh(counts=counts)
        assert len(first_modified) == 1

        second_modified = cmd_refresh(counts=counts)
        assert second_modified == [], "Second refresh should find nothing stale"


class TestVerifyDrift:
    def test_exits_nonzero_on_drift(self, tmp_path: Path, monkeypatch: object) -> None:
        counts = _make_counts(assertions=230, tests=4247)
        doc = tmp_path / "stale.md"
        doc.write_text("Only 224 assertions here.", encoding="utf-8")

        monkeypatch.setattr(bump, "COUNT_TARGETS", ["stale.md"])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: counts)

        exit_code = cmd_verify()
        assert exit_code == 1

    def test_exits_zero_when_current(self, tmp_path: Path, monkeypatch: object) -> None:
        counts = _make_counts(assertions=230, tests=4247)
        doc = tmp_path / "fresh.md"
        doc.write_text("We have 230 assertions and 4247+ tests.", encoding="utf-8")

        monkeypatch.setattr(bump, "COUNT_TARGETS", ["fresh.md"])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: counts)

        exit_code = cmd_verify()
        assert exit_code == 0


class TestDryRunNoWrites:
    def test_dry_run_leaves_files_unchanged(self, tmp_path: Path, monkeypatch: object) -> None:
        counts = _make_counts(assertions=230, tests=4247, version="1.0.0")
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('version = "0.9.0"\n', encoding="utf-8")
        changelog = tmp_path / "CHANGELOG.md"
        changelog.write_text("# Changelog\n\n## [Unreleased]\n\n### Added\n", encoding="utf-8")
        doc = tmp_path / "README.md"
        doc.write_text("224 assertions, 3388+ tests\n", encoding="utf-8")

        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bump, "PYPROJECT", pyproject)
        monkeypatch.setattr(bump, "CHANGELOG", changelog)
        monkeypatch.setattr(bump, "VERSION_TARGETS", ["pyproject.toml"])
        monkeypatch.setattr(bump, "COUNT_TARGETS", ["README.md"])
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: counts)
        monkeypatch.setattr(bump, "get_current_version", lambda: "0.9.0")
        monkeypatch.setattr(bump, "_git_add", lambda _: None)

        original_pyproject = pyproject.read_text(encoding="utf-8")
        original_changelog = changelog.read_text(encoding="utf-8")
        original_doc = doc.read_text(encoding="utf-8")

        exit_code = bump.cmd_release("1.0.0", dry_run=True)

        assert exit_code == 0
        assert pyproject.read_text(encoding="utf-8") == original_pyproject
        assert changelog.read_text(encoding="utf-8") == original_changelog
        assert doc.read_text(encoding="utf-8") == original_doc


class TestSinceExclusion:
    def test_since_version_not_rewritten(self) -> None:
        counts = _make_counts(assertions=230)
        text = "Has 224 assertions total. See Since: v0.9.0 for history."
        result = _replace_counts_in_text(text, counts)
        # The standalone count should update
        assert "230 assertions" in result
        # The version after Since: must remain untouched
        assert "Since: v0.9.0" in result

    def test_count_after_since_not_rewritten(self) -> None:
        counts = _make_counts(assertions=230)
        # Simulate a table row where the count is right after a Since cell
        # The count is within 30 chars of "Since"
        text = "| Since | 224 assertions |\n| also | 224 assertions |\n"
        result = _replace_counts_in_text(text, counts)
        # The second occurrence (not near Since) must be updated
        assert "230 assertions" in result

    def test_assertion_count_in_normal_text_updated(self) -> None:
        counts = _make_counts(assertions=230)
        text = "We have 224 assertions and they are great."
        result = _replace_counts_in_text(text, counts)
        assert "230 assertions" in result
        assert "224 assertions" not in result


class TestTestsBadge:
    """The README badge shows the collected test count, not a pass count."""

    def test_legacy_passed_badge_rewritten_without_passed(self) -> None:
        counts = _make_counts(tests=4247)
        text = "[![Tests](https://img.shields.io/badge/tests-3388%2B%20passed-green.svg)]()"
        result = _replace_counts_in_text(text, counts)
        assert "badge/tests-4247%2B-green.svg" in result
        assert "passed" not in result

    def test_current_badge_updated_and_idempotent(self) -> None:
        counts = _make_counts(tests=4247)
        text = "[![Tests](https://img.shields.io/badge/tests-3388%2B-green.svg)]()"
        result = _replace_counts_in_text(text, counts)
        assert "badge/tests-4247%2B-green.svg" in result
        assert _replace_counts_in_text(result, counts) == result

    def test_badge_left_alone_when_skipping_tests(self) -> None:
        counts = _make_counts(tests=4247)
        text = "[![Tests](https://img.shields.io/badge/tests-3388%2B%20passed-green.svg)]()"
        assert _replace_counts_in_text(text, counts, skip_tests=True) == text


class TestChangelogRoll:
    def test_unreleased_becomes_versioned(self) -> None:
        today = __import__("datetime").date.today().isoformat()
        text = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- something\n"
        result = _roll_changelog(text, "1.0.0")
        assert f"## [1.0.0] — {today}" in result
        assert "## [Unreleased]" in result

    def test_fresh_stub_inserted_above_versioned(self) -> None:
        text = "# Changelog\n\n## [Unreleased]\n\n### Added\n"
        result = _roll_changelog(text, "1.0.0")
        idx_unreleased = result.index("## [Unreleased]")
        idx_versioned = result.index("## [1.0.0]")
        assert idx_unreleased < idx_versioned

    def test_stub_sections_present(self) -> None:
        text = "# Changelog\n\n## [Unreleased]\n\n### Added\n"
        result = _roll_changelog(text, "1.0.0")
        assert "### Added" in result
        assert "### Changed" in result
        assert "### Fixed" in result

    def test_raises_if_no_unreleased(self) -> None:
        import pytest
        text = "# Changelog\n\n## [0.9.0] — 2025-01-01\n"
        with pytest.raises(ValueError, match="Unreleased"):
            _roll_changelog(text, "1.0.0")


class TestVersionBumpPyproject:
    def test_pyproject_version_updated(self, tmp_path: Path, monkeypatch: object) -> None:
        counts = _make_counts(version="1.0.0")
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[project]\nversion = "0.9.0"\n', encoding="utf-8")
        changelog = tmp_path / "CHANGELOG.md"
        changelog.write_text("# Changelog\n\n## [Unreleased]\n\n### Added\n", encoding="utf-8")

        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bump, "PYPROJECT", pyproject)
        monkeypatch.setattr(bump, "CHANGELOG", changelog)
        monkeypatch.setattr(bump, "VERSION_TARGETS", ["pyproject.toml"])
        monkeypatch.setattr(bump, "COUNT_TARGETS", [])
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: counts)
        monkeypatch.setattr(bump, "get_current_version", lambda: "0.9.0")
        monkeypatch.setattr(bump, "_git_add", lambda _: None)

        exit_code = bump.cmd_release("1.0.0", dry_run=False)

        assert exit_code == 0
        content = pyproject.read_text(encoding="utf-8")
        assert 'version = "1.0.0"' in content
        assert 'version = "0.9.0"' not in content

    def test_invalid_version_exits_nonzero(self, monkeypatch: object) -> None:
        exit_code = bump.cmd_release("not-a-version", dry_run=False)
        assert exit_code == 1


class TestHomebrewFormula:
    def test_bumps_only_top_level_lines(self) -> None:
        updated = _bump_formula(REAL_FORMULA, "https://example/mlspec-0.17.0.tar.gz", "newhash")
        old_url = (
            'url "https://files.pythonhosted.org/packages/80/86/'
            '248f1dd2b796920649d226c0843c9192923a8ef74086b119f2a0f1e4139f/'
            'mlspec-0.16.0.tar.gz"'
        )
        old_sha = 'sha256 "2a927686cbd60583f62abb83265b13c067b59e2e7b45b7474e804b15a4c132d3"'
        assert updated.replace('url "https://example/mlspec-0.17.0.tar.gz"', old_url).replace(
            'sha256 "newhash"', old_sha
        ) == REAL_FORMULA
        assert 'version ' not in updated

    @pytest.mark.parametrize("text", [
        'class Mltk < Formula\n  sha256 "old"\nend\n',
        'class Mltk < Formula\n  url "one"\n  url "two"\n  sha256 "old"\nend\n',
    ])
    def test_requires_exactly_one_top_level_url(self, text: str) -> None:
        with pytest.raises(ValueError, match="top-level url"):
            _bump_formula(text, "new-url", "new-hash")

    @pytest.mark.parametrize("text", [
        'class Mltk < Formula\n  url "old"\nend\n',
        'class Mltk < Formula\n  url "one"\n  sha256 "one"\n  sha256 "two"\nend\n',
    ])
    def test_requires_exactly_one_top_level_sha256(self, text: str) -> None:
        with pytest.raises(ValueError, match="top-level sha256"):
            _bump_formula(text, "new-url", "new-hash")

    @pytest.mark.parametrize("stale_line", [
        '  version "0.16.0"',
        '  revision 1',
        '  mirror "https://example.com/mlspec.tar.gz"',
        '  bottle do',
    ])
    def test_rejects_stale_top_level_lines(self, stale_line: str) -> None:
        text = REAL_FORMULA.replace(
            '  sha256 "2a927686cbd60583f62abb83265b13c067b59e2e7b45b7474e804b15a4c132d3"\n',
            '  sha256 "2a927686cbd60583f62abb83265b13c067b59e2e7b45b7474e804b15a4c132d3"\n'
            f"{stale_line}\n",
            1,
        )
        with pytest.raises(ValueError, match="manual update"):
            _bump_formula(text, "https://example/mlspec-0.17.0.tar.gz", "new-hash")

    def test_replacement_values_are_literal(self) -> None:
        text = 'class Mltk < Formula\n  url "old"\n  sha256 "old-hash"\nend\n'
        result = _bump_formula(text, r"new\url", r"new\sha\1")
        assert r'  url "new\url"' in result
        assert r'  sha256 "new\sha\1"' in result

    def test_does_not_change_resource_block(self) -> None:
        text = (
            'class Mltk < Formula\n  url "old"\n  sha256 "old-hash"\n'
            '    resource "x" do\n      url "nested"\n      sha256 "nested-hash"\n'
            '    end\nend\n'
        )
        result = _bump_formula(text, "new", "new-hash")
        assert '  url "new"' in result
        assert '  sha256 "new-hash"' in result
        assert '      url "nested"' in result
        assert '      sha256 "nested-hash"' in result

    def test_preserves_crlf(self) -> None:
        text = 'class Mltk < Formula\r\n  url "old"\r\n  sha256 "old-hash"\r\nend\r\n'
        result = _bump_formula(text, "new", "new-hash")
        assert result == 'class Mltk < Formula\r\n  url "new"\r\n  sha256 "new-hash"\r\nend\r\n'


class TestHomebrewCommand:
    def _setup_tap(self, tmp_path: Path) -> tuple[Path, Path]:
        formula = tmp_path / "Formula" / "mltk.rb"
        formula.parent.mkdir()
        formula.write_bytes(REAL_FORMULA.encode())
        return tmp_path, formula

    def test_end_to_end_and_idempotence(
        self, tmp_path: Path, monkeypatch: object, capsys: object
    ) -> None:
        tap, formula = self._setup_tap(tmp_path)
        data = b"real sdist bytes"
        url = "https://files.pythonhosted.org/packages/mlspec-0.17.0.tar.gz"
        digest = hashlib.sha256(data).hexdigest()
        payload = json.dumps({"urls": [{
            "packagetype": "sdist", "url": url, "digests": {"sha256": digest}
        }]}).encode()
        monkeypatch.setattr(
            bump, "_fetch", lambda requested: payload if requested.endswith("/json") else data
        )

        assert bump.cmd_homebrew("v0.17.0", tap=tap) == 0
        assert 'mlspec-0.17.0.tar.gz' in formula.read_text()
        assert digest in formula.read_text()
        assert b"\r" not in formula.read_bytes()
        assert bump.cmd_homebrew("0.17.0", tap=tap) == 0
        assert "already at 0.17.0" in capsys.readouterr().out

    @pytest.mark.parametrize("sdist_count", [0, 2])
    def test_rejects_wrong_sdist_count(
        self,
        tmp_path: Path,
        monkeypatch: object,
        capsys: object,
        sdist_count: int,
    ) -> None:
        tap, formula = self._setup_tap(tmp_path)
        original = formula.read_bytes()
        data = b"real sdist bytes"
        digest = hashlib.sha256(data).hexdigest()
        urls = [{
            "packagetype": "sdist",
            "url": "https://example/mlspec-0.17.0.tar.gz",
            "digests": {"sha256": digest},
        }] * sdist_count
        payload = json.dumps({"urls": urls}).encode()
        monkeypatch.setattr(
            bump, "_fetch", lambda requested: payload if requested.endswith("/json") else data
        )
        assert bump.cmd_homebrew("0.17.0", tap=tap) == 1
        assert formula.read_bytes() == original
        assert f"found {sdist_count}" in capsys.readouterr().err

    def test_rejects_digest_mismatch_without_writing(
        self, tmp_path: Path, monkeypatch: object
    ) -> None:
        tap, formula = self._setup_tap(tmp_path)
        original = formula.read_bytes()
        url = "https://example/mlspec-0.17.0.tar.gz"
        metadata = {"urls": [{"packagetype": "sdist", "url": url, "digests": {"sha256": "wrong"}}]}
        monkeypatch.setattr(
            bump,
            "_fetch",
            lambda requested: json.dumps(metadata).encode()
            if requested.endswith("/json") else b"bytes",
        )
        assert bump.cmd_homebrew("0.17.0", tap=tap) == 1
        assert formula.read_bytes() == original

    def test_rejects_filename_version_mismatch(
        self, tmp_path: Path, monkeypatch: object, capsys: object
    ) -> None:
        tap, formula = self._setup_tap(tmp_path)
        original = formula.read_bytes()
        data = b"real sdist bytes"
        digest = hashlib.sha256(data).hexdigest()
        url = "https://example/mlspec-0.16.0.tar.gz"
        metadata = {
            "urls": [{
                "packagetype": "sdist",
                "url": url,
                "digests": {"sha256": digest},
            }]
        }
        monkeypatch.setattr(
            bump,
            "_fetch",
            lambda requested: json.dumps(metadata).encode()
            if requested.endswith("/json") else data,
        )
        assert bump.cmd_homebrew("0.17.0", tap=tap) == 1
        assert formula.read_bytes() == original
        assert "mlspec-0.16.0.tar.gz" in capsys.readouterr().err

    def test_rejects_yanked_sdist_without_writing(
        self, tmp_path: Path, monkeypatch: object, capsys: object
    ) -> None:
        tap, formula = self._setup_tap(tmp_path)
        original = formula.read_bytes()
        data = b"real sdist bytes"
        url = "https://example/mlspec-0.17.0.tar.gz"
        digest = hashlib.sha256(data).hexdigest()
        metadata = {"urls": [{
            "packagetype": "sdist",
            "url": url,
            "digests": {"sha256": digest},
            "yanked": True,
            "yanked_reason": "security issue",
        }]}
        monkeypatch.setattr(
            bump,
            "_fetch",
            lambda requested: json.dumps(metadata).encode()
            if requested.endswith("/json") else data,
        )

        assert bump.cmd_homebrew("0.17.0", tap=tap) == 1
        assert formula.read_bytes() == original
        assert "yanked" in capsys.readouterr().err

    def test_dry_run_and_missing_formula(
        self, tmp_path: Path, monkeypatch: object, capsys: object
    ) -> None:
        tap, formula = self._setup_tap(tmp_path)
        data = b"bytes"
        url = "https://example/mlspec-0.17.0.tar.gz"
        digest = hashlib.sha256(data).hexdigest()
        metadata = {"urls": [{"packagetype": "sdist", "url": url, "digests": {"sha256": digest}}]}
        monkeypatch.setattr(
            bump,
            "_fetch",
            lambda requested: json.dumps(metadata).encode()
            if requested.endswith("/json") else data,
        )
        original = formula.read_bytes()
        assert bump.cmd_homebrew("0.17.0", tap=tap, dry_run=True) == 0
        assert formula.read_bytes() == original
        assert "---" in capsys.readouterr().out
        formula.unlink()
        assert bump.cmd_homebrew("0.17.0", tap=tap) == 1
        assert "pass --tap <dir>" in capsys.readouterr().err

    def test_end_to_end_preserves_crlf(self, tmp_path: Path, monkeypatch: object) -> None:
        tap, formula = self._setup_tap(tmp_path)
        original = formula.read_bytes().replace(b"\n", b"\r\n")
        formula.write_bytes(original)
        data = b"real sdist bytes"
        url = "https://example/mlspec-0.17.0.tar.gz"
        digest = hashlib.sha256(data).hexdigest()
        metadata = {"urls": [{"packagetype": "sdist", "url": url, "digests": {"sha256": digest}}]}
        monkeypatch.setattr(
            bump,
            "_fetch",
            lambda requested: json.dumps(metadata).encode()
            if requested.endswith("/json") else data,
        )
        expected = _bump_formula(original.decode(), url, digest).encode()

        assert bump.cmd_homebrew("0.17.0", tap=tap) == 0
        result = formula.read_bytes()
        assert result == expected


class TestTestCountFailsClosed:
    """get_test_count raises instead of guessing a number refresh would write."""

    @staticmethod
    def _collect(monkeypatch: object, stdout: str = "", stderr: str = "",
                 returncode: int = 1) -> None:
        def fake_run(args, **kwargs):
            return bump.subprocess.CompletedProcess(args, returncode, stdout=stdout,
                                                    stderr=stderr)
        monkeypatch.setattr(bump.subprocess, "run", fake_run)

    def test_clean_collection_returns_the_count(self, monkeypatch: object) -> None:
        # syrupy makes --collect-only exit 1 although collection succeeded.
        self._collect(monkeypatch, "a.py::test_a\n\n7037 tests collected in 43.48s\n")
        assert bump.get_test_count() == 7037

    def test_collection_error_raises(self, monkeypatch: object) -> None:
        output = ("ERROR tests/test_x.py\n!!! Interrupted: 1 error during collection !!!\n"
                  "1 test collected, 1 error in 0.44s\n")
        self._collect(monkeypatch, output)
        with pytest.raises(bump.CollectionCountError, match="collection errors"):
            bump.get_test_count()

    @pytest.mark.parametrize("output", [
        "ERROR tests/test_x.py\n100 tests collected in 1s\n",
        "!!! Interrupted: 1 error during collection !!!\n100 tests collected in 1s\n",
        "!!! Interrupted: 2 errors during collection !!!\n100 tests collected in 1s\n",
    ])
    def test_collection_error_on_another_line_raises(self, output: str,
                                                     monkeypatch: object) -> None:
        self._collect(monkeypatch, output)
        with pytest.raises(bump.CollectionCountError, match="collection errors"):
            bump.get_test_count()

    def test_test_ids_that_mention_errors_are_not_collection_errors(
        self, monkeypatch: object
    ) -> None:
        """Mirror: node ids such as ``test_collection_error_raises`` are just names."""
        self._collect(monkeypatch, "tests/test_a.py::test_collection_error_raises\n"
                                   "tests/test_a.py::test_error_during_parse\n"
                                   "2 tests collected in 0.1s\n")
        assert bump.get_test_count() == 2

    def test_no_count_line_raises(self, monkeypatch: object) -> None:
        self._collect(monkeypatch, stderr="No module named pytest\n")
        with pytest.raises(bump.CollectionCountError, match="no collected-test count"):
            bump.get_test_count()

    def test_timeout_raises(self, monkeypatch: object) -> None:
        def slow(args, **kwargs):
            raise bump.subprocess.TimeoutExpired(args, kwargs["timeout"])
        monkeypatch.setattr(bump.subprocess, "run", slow)
        with pytest.raises(bump.CollectionCountError, match="did not finish"):
            bump.get_test_count()

    def test_def_test_lines_are_never_counted(self, tmp_path: Path,
                                              monkeypatch: object) -> None:
        """The old fallback counted `def test_` lines; nothing may fall back to it."""
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        self._collect(monkeypatch, "")
        with pytest.raises(bump.CollectionCountError):
            bump.get_test_count()

    @pytest.mark.parametrize("command", ["refresh", "verify"])
    def test_refresh_and_verify_exit_nonzero(self, command: str, monkeypatch: object,
                                             capsys: object) -> None:
        def broken(**_kw):
            raise bump.CollectionCountError("pytest reported collection errors")
        monkeypatch.setattr(bump, "get_live_counts", broken)
        monkeypatch.setattr(sys, "argv", ["bump.py", command])
        with pytest.raises(SystemExit) as raised:
            bump.main()
        assert raised.value.code == 1
        assert "cannot count the tests" in capsys.readouterr().out


class TestBacklogHistoryKeepsItsCounts:
    BACKLOG = (
        "# Backlog\n\n"
        "## DONE (S0-S106: 224 assertions, 3388+ tests, 40 Rust tests) — v0.18.0\n\n"
        "- [x] S5: Inference (latency, throughput, contract), 5 CLI commands\n"
        "- [x] S66: mltk scan JSON export, all 7 scanners wired\n\n"
        "## DONE (S0-S92: 230 assertions, 4247+ tests, 38 Rust tests) — v0.12.4\n"
    )

    def _run(self, tmp_path: Path, monkeypatch: object) -> str:
        (tmp_path / "BACKLOG.md").write_text(self.BACKLOG, encoding="utf-8")
        monkeypatch.setattr(bump, "COUNT_TARGETS", ["BACKLOG.md"])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        cmd_refresh(counts=_make_counts(assertions=245, tests=7037, scanners=8))
        return (tmp_path / "BACKLOG.md").read_text(encoding="utf-8")

    def test_current_header_updates(self, tmp_path: Path, monkeypatch: object) -> None:
        text = self._run(tmp_path, monkeypatch)
        assert "## DONE (S0-S106: 245 assertions, 7037+ tests, 40 Rust tests) — v0.18.0" in text

    def test_historical_lines_stay(self, tmp_path: Path, monkeypatch: object) -> None:
        text = self._run(tmp_path, monkeypatch)
        assert "5 CLI commands\n" in text
        assert "all 7 scanners wired" in text
        assert "## DONE (S0-S92: 230 assertions, 4247+ tests, 38 Rust tests) — v0.12.4" in text

    def test_other_targets_still_update_everywhere(self, tmp_path: Path,
                                                   monkeypatch: object) -> None:
        """Mirror: the BACKLOG restriction does not narrow the other count targets."""
        (tmp_path / "doc.md").write_text(self.BACKLOG, encoding="utf-8")
        monkeypatch.setattr(bump, "COUNT_TARGETS", ["doc.md"])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        cmd_refresh(counts=_make_counts(assertions=245, tests=7037, scanners=8))
        text = (tmp_path / "doc.md").read_text(encoding="utf-8")
        assert "230 assertions" not in text
        assert "all 8 scanners wired" in text

    def test_verify_ignores_historical_counts(self, tmp_path: Path,
                                              monkeypatch: object) -> None:
        current = self.BACKLOG.replace("224 assertions, 3388+ tests",
                                       "245 assertions, 7037+ tests")
        (tmp_path / "BACKLOG.md").write_text(current, encoding="utf-8")
        monkeypatch.setattr(bump, "COUNT_TARGETS", ["BACKLOG.md"])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        counts = _make_counts(assertions=245, tests=7037, scanners=8)
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: counts)
        assert cmd_verify() == 0


class TestClaimMarkersInRefreshAndVerify:
    REGISTRY = (
        '[results]\nrun = "benchmarks/results/run.json"\n\n'
        '[claim.v]\nkind = "results"\nresults = "run"\npath = "mltk.version"\n'
    )

    def _repo(self, tmp_path: Path, monkeypatch: object, body: str) -> Path:
        results = tmp_path / "benchmarks" / "results"
        results.mkdir(parents=True)
        (results / "run.json").write_text('{"mltk": {"version": "0.18.0"}}', encoding="utf-8")
        (tmp_path / "claims.toml").write_text(self.REGISTRY, encoding="utf-8")
        (tmp_path / "docs").mkdir()
        doc = tmp_path / "docs" / "a.md"
        doc.write_text(f"Run of <!-- claim:v -->{body}<!-- /claim -->.\n", encoding="utf-8")
        monkeypatch.setattr(bump, "COUNT_TARGETS", [])
        monkeypatch.setattr(bump, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(bump, "get_live_counts", lambda **_kw: _make_counts())
        return doc

    def test_refresh_rewrites_marker_bodies(self, tmp_path: Path, monkeypatch: object) -> None:
        doc = self._repo(tmp_path, monkeypatch, "0.17.0")
        assert cmd_refresh(counts=_make_counts()) == [doc]
        assert "<!-- claim:v -->0.18.0<!-- /claim -->" in doc.read_text(encoding="utf-8")
        assert cmd_verify() == 0

    def test_verify_fails_on_marker_drift(self, tmp_path: Path, monkeypatch: object,
                                          capsys: object) -> None:
        self._repo(tmp_path, monkeypatch, "0.17.0")
        assert cmd_verify() == 1
        assert "CLAIM: docs/a.md:1: claim 'v' reads '0.17.0'" in capsys.readouterr().out

    def test_broken_marker_stops_refresh_before_count_writes(self, tmp_path: Path,
                                                             monkeypatch: object) -> None:
        doc = self._repo(tmp_path, monkeypatch, "0.17.0")
        doc.write_text("Run of <!-- claim:missing -->x<!-- /claim -->.\n", encoding="utf-8")
        stale = tmp_path / "counts.md"
        stale.write_text("We have 224 assertions.\n", encoding="utf-8")
        monkeypatch.setattr(bump, "COUNT_TARGETS", ["counts.md"])
        with pytest.raises(bump.claims.ClaimsError):
            cmd_refresh(counts=_make_counts())
        assert stale.read_text(encoding="utf-8") == "We have 224 assertions.\n"

    def test_refresh_exits_nonzero_on_a_broken_marker(self, tmp_path: Path,
                                                      monkeypatch: object,
                                                      capsys: object) -> None:
        doc = self._repo(tmp_path, monkeypatch, "0.17.0")
        doc.write_text("Run of <!-- claim:missing -->x<!-- /claim -->.\n", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["bump.py", "refresh"])
        with pytest.raises(SystemExit) as raised:
            bump.main()
        assert raised.value.code == 1
        assert "unknown claim id 'missing'" in capsys.readouterr().out
