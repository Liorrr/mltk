"""Tests for the delegated-worker output check."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_worker  # noqa: E402

REPORT = """Some log lines first.

## Report: scan fixes
**Status:** done
**Changed:** src/mltk/scan/leakage.py - fix
**Verification:** pytest tests/test_scan -q -> 40 passed
**Cross-deps:** none
**Notes:** none
"""


# The unfilled block from AGENTS.md, as a worker might echo it.
TEMPLATE = """## Report: <task name>
**Status:** done | blocked | partial
**Changed:** <file list with one-line what/why each>
**Verification:** <exact command(s) you ran + trimmed output showing pass>
**Cross-deps:** <changes needed in files you don't own, or "none">
**Notes:** <surprises, decisions, anything the orchestrator should review>
"""


def test_agents_md_still_holds_the_template():
    assert TEMPLATE.strip() in (Path(check_worker.ROOT) / "AGENTS.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("report", [
    REPORT,
    TEMPLATE + "\n" + REPORT,
    REPORT.replace("**Status:** done", "**Status:** Done.", 1),
])
def test_filled_report_passes_even_after_an_echoed_template(report):
    assert check_worker.check(["docs/index.md"], ["docs/**"], [], report) == []


def test_passes_owned_changes_with_tests_and_report():
    paths = ["src/mltk/scan/leakage.py", "tests/test_scan/test_leakage.py"]
    owned = ["src/mltk/scan/**", "tests/test_scan/**"]
    assert check_worker.check(paths, owned, ["tests/test_scan"], REPORT) == []


def test_empty_diff_never_passes():
    assert check_worker.check([], ["**"], ["tests"], REPORT) == [
        "no changes against the base commit"]


@pytest.mark.parametrize("path", [
    "src/mltk/core/empty.py", "BACKLOG.md", "src/mltk/scan_extra/x.py",
    "tests/test_scan.py",
])
def test_path_outside_owned_globs_fails(path):
    problems = check_worker.check([path, "src/mltk/scan/a.py"],
                                  ["src/mltk/scan/**", "tests/test_scan/**"], ["tests"], REPORT)
    assert problems == [f"outside owned paths: {path}"]


@pytest.mark.parametrize(("pattern", "path", "expected"), [
    ("src/mltk/scan/**", "src/mltk/scan/deep/x.py", True),
    ("src/mltk/scan/*", "src/mltk/scan/deep/x.py", False),
    ("src/mltk/scan/*.py", "src/mltk/scan/x.py", True),
    ("**/README.md", "README.md", True),
    ("**/README.md", "docs/a/README.md", True),
    ("docs/?.md", "docs/a.md", True),
    ("docs/?.md", "docs/ab.md", False),
    ("src/mltk/scan.py", "src/mltk/scanXpy", False),
])
def test_glob_semantics(pattern, path, expected):
    assert bool(check_worker.glob_regex(pattern).match(path)) is expected


@pytest.mark.parametrize(("path", "needed"), [
    ("src/mltk/scan/leakage.py", "tests/test_scan/"),
    ("src/mltk/scan/sub/deep.py", "tests/test_scan/"),
    ("src/mltk/doctor.py", "tests/test_doctor"),
    ("src/mltk/_rust.py", "tests/test_rust"),
    ("src/mltk/__init__.py", "tests/regression"),
    ("src/mltk/__main__.py", "tests/regression"),
    ("src/mltk/py.typed", None),
    ("tests/test_scan/test_x.py", None),
    ("docs/index.md", None),
])
def test_required_tests_mapping(path, needed):
    assert check_worker.required_tests(path) == needed


def test_every_source_package_has_a_test_mirror():
    """The mapping is only enforceable if each package has its tests/test_<pkg>/."""
    root = Path(check_worker.ROOT)
    packages = [p.name for p in (root / "src/mltk").iterdir()
                if p.is_dir() and not p.name.startswith("__")]
    assert packages
    assert [name for name in packages if not (root / f"tests/test_{name}").is_dir()] == []


def test_every_top_level_module_maps_to_an_existing_test_path():
    """A top-level module whose required path does not exist could only pass with `tests`."""
    root = Path(check_worker.ROOT)
    needed = {check_worker.required_tests(f"src/mltk/{p.name}")
              for p in (root / "src/mltk").glob("*.py")}
    assert needed
    missing = [need for need in needed
               if not (root / need).is_dir() and not list(root.glob(f"{need}*"))]
    assert missing == []


@pytest.mark.parametrize(("tests_ran", "ok"), [
    (["tests/test_scan"], True),
    (["tests/test_scan/"], True),
    (["tests/test_scan/test_leakage.py"], True),
    (["./tests/test_scan"], True),
    (["tests\\test_scan"], True),
    (["tests"], True),
    (["tests/test_scanner"], False),
    (["tests/regression"], False),
    ([], False),
])
def test_touched_package_needs_its_test_run(tests_ran, ok):
    problems = check_worker.check(["src/mltk/scan/leakage.py"], ["**"], tests_ran, REPORT)
    assert (problems == []) is ok
    if not ok:
        assert problems == ["no recorded test run for tests/test_scan/ (changed source needs it)"]


def test_top_level_module_prefix_covers_its_test_files():
    assert check_worker.check(["src/mltk/_rust.py"], ["**"], ["tests/test_rust_bridge.py"],
                              REPORT) == []


@pytest.mark.parametrize(("source", "tests_ran", "ok"), [
    ("src/mltk/doctor.py", "tests/test_doctor.py", True),
    ("src/mltk/doctor.py", "tests/test_doctor.py::TestDoctor::test_x", True),
    ("src/mltk/doctor.py", "tests/test_doctor", True),
    ("src/mltk/doctor.py", "tests/test_doctorsomething", False),
    ("src/mltk/doctor.py", "tests/test_doctorsomething.py", False),
    ("src/mltk/_rust.py", "tests/test_rust/test_x.py", True),
    ("src/mltk/_rust.py", "tests/test_rustacean.py", False),
    ("src/mltk/scan/a.py", "tests/test_scan/test_a.py::test_b", True),
    ("src/mltk/scan/a.py", "tests/test_scan.py", False),
])
def test_top_level_prefix_needs_a_boundary(source, tests_ran, ok):
    problems = check_worker.check([source], ["**"], [tests_ran], REPORT)
    assert (problems == []) is ok, problems


def test_docs_only_change_needs_no_tests():
    assert check_worker.check(["docs/index.md"], ["docs/**"], [], REPORT) == []


@pytest.mark.parametrize(("report", "problem"), [
    (None, "no worker report given"),
    ("all done, trust me", "no '## Report: <task>' block"),
    (REPORT.replace("**Verification:**", "Verification:"), "missing **Verification:**"),
    (REPORT.replace("**Cross-deps:** none\n", ""), "missing **Cross-deps:**"),
    (REPORT.replace("done", "partial", 1), "worker reported status 'partial'"),
    (REPORT.replace("done", "finished", 1), "status 'finished' is not one of"),
    (TEMPLATE, "status 'done | blocked | partial' is not one of"),
    (REPORT + "\n" + TEMPLATE,"status 'done | blocked | partial' is not one of"),
    (REPORT.replace("**Status:** done", "**Status:** done, mostly", 1), "is not one of"),
])
def test_report_block_is_required(report, problem):
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], report)
    assert problems
    assert any(problem in item for item in problems), problems


@pytest.mark.parametrize(("report", "field"), [
    (REPORT.replace("**Changed:** src/mltk/scan/leakage.py - fix", "**Changed:**"), "Changed"),
    (REPORT.replace("**Verification:** pytest tests/test_scan -q -> 40 passed",
                    "**Verification:**   "), "Verification"),
    (REPORT.replace("**Notes:** none", "**Notes:** <surprises>"), "Notes"),
    (REPORT.replace("**Cross-deps:** none", "**Cross-deps:** <changes, or \"none\">"),
     "Cross-deps"),
    (REPORT.replace("**Notes:** none", "**Notes:**\n\n## Next heading\ntext"), "Notes"),
])
def test_blank_or_placeholder_report_field_fails(report, field):
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], report)
    assert problems == [f"report field **{field}:** is blank or a <placeholder>"]


def test_unfilled_template_fails_on_every_field():
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], TEMPLATE)
    assert len(problems) == 6, problems  # title + four fields + status


@pytest.mark.parametrize("report", [
    REPORT.replace("**Changed:** src/mltk/scan/leakage.py - fix",
                   "**Changed:**\n- src/mltk/scan/leakage.py - fix\n- tests/test_scan/x.py - test"),
    REPORT.replace("**Notes:** none", "**Notes:** kept <Foo> as is"),
    REPORT.replace("**Cross-deps:** none", "**Cross-deps:** none\n"),
])
def test_filled_report_fields_pass(report):
    assert check_worker.check(["docs/index.md"], ["docs/**"], [], report) == []


def test_undecodable_report_is_an_error_not_a_crash(tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.md"
    report.write_bytes(b"## Report: x\n\xff\xfe\n")
    monkeypatch.setattr(check_worker, "changed_paths", lambda base: ["docs/index.md"])
    assert check_worker.main(["HEAD", "--owned", "docs/**", "--report", str(report)]) == 2
    assert "check_worker FAILED" in capsys.readouterr().err


# --- git layer ---------------------------------------------------------------

def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "core.autocrlf", "false")
    (tmp_path / "keep.py").write_text("a = 1\n" * 20, encoding="utf-8")
    (tmp_path / "gone.py").write_text("b = 2\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path, git(tmp_path, "rev-parse", "HEAD")


def test_clean_tree_has_no_changes(repo):
    path, base = repo
    assert check_worker.changed_paths(base, path) == []


def test_uncommitted_untracked_deleted_and_renamed_paths_count(repo):
    path, base = repo
    (path / "src").mkdir()
    git(path, "mv", "keep.py", "src/moved.py")
    (path / "gone.py").unlink()
    (path / "new.txt").write_text("x", encoding="utf-8")
    (path / "ignored").mkdir()
    (path / "ignored" / "skip.txt").write_text("x", encoding="utf-8")
    assert sorted(check_worker.changed_paths(base, path)) == [
        "gone.py", "keep.py", "new.txt", "src/moved.py"]


def test_committed_changes_count(repo):
    path, base = repo
    (path / "added.py").write_text("c = 3\n", encoding="utf-8")
    git(path, "add", "added.py")
    git(path, "commit", "-q", "-m", "worker commit")
    assert check_worker.changed_paths(base, path) == ["added.py"]


def test_rename_out_of_owned_area_fails_on_the_source_side(repo):
    path, base = repo
    git(path, "mv", "keep.py", "allowed.py")
    problems = check_worker.check(check_worker.changed_paths(base, path),
                                  ["allowed.py"], [], REPORT)
    assert problems == ["outside owned paths: keep.py"]


def test_unknown_base_is_an_error(repo):
    path, _ = repo
    with pytest.raises(subprocess.CalledProcessError):
        check_worker.changed_paths("0" * 40, path)


@pytest.mark.parametrize(("tests_ran", "ok"), [
    ("tests/test_scan/../test_other", False),
    ("tests/test_scan/../test_scanner", False),
    ("tests/test_other/../test_scan", True),
    ("tests/test_scan/./test_a.py", True),
    ("./tests//test_scan/", True),
])
def test_dot_segments_are_resolved_before_matching(tests_ran, ok):
    problems = check_worker.check(["src/mltk/scan/a.py"], ["**"], [tests_ran], REPORT)
    assert (problems == []) is ok, problems


def test_owned_globs_are_normalized_like_paths():
    """`a/../../../**` is `**`; `a/**/../x` is `a/x`."""
    problems = check_worker.check(["BACKLOG.md"], ["src/mltk/scan/../../../**"], ["tests"],
                                  REPORT)
    assert problems == []
    problems = check_worker.check(["BACKLOG.md"], ["src/mltk/scan/**/../x"], ["tests"], REPORT)
    assert problems == ["outside owned paths: BACKLOG.md"]


@pytest.mark.parametrize(("report", "field"), [
    (REPORT + "**Status:** partial\n", "Status"),
    (REPORT.replace("**Status:** done", "**Status:** partial\n**Status:** done", 1), "Status"),
    (REPORT + "**Notes:** more\n", "Notes"),
])
def test_repeated_report_field_fails(report, field):
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], report)
    assert f"report block repeats **{field}:**" in problems, problems


def test_repeated_fields_in_an_earlier_block_do_not_count():
    """Only the last block is the worker's own, so an echoed template is ignored."""
    assert check_worker.check(["docs/index.md"], ["docs/**"], [],
                              TEMPLATE + TEMPLATE + "\n" + REPORT) == []


@pytest.mark.parametrize("extra", [
    "  **Status:** blocked\n",
    "\t**Status:** blocked\n",
    "- **Status:** blocked\n",
    "See also **Status:** blocked\n",
])
def test_any_second_status_label_fails(extra):
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], REPORT + extra)
    assert "report block repeats **Status:**" in problems, problems


@pytest.mark.parametrize("report", [
    REPORT.replace("**Status:** done", "  **Status:** done", 1),
    REPORT.replace("**Notes:** none", "- **Notes:** none", 1),
])
def test_indented_or_listed_labels_are_read(report):
    assert check_worker.check(["docs/index.md"], ["docs/**"], [], report) == []


def test_indented_status_value_is_still_checked():
    report = REPORT.replace("**Status:** done", "  **Status:** partial", 1)
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], report)
    assert problems == ["worker reported status 'partial'"]


@pytest.mark.parametrize(("title", "ok"), [
    ("<task name>", False),
    ("<anything>", False),
    ("scan fixes", True),
    ("fix <Foo> parsing", True),
])
def test_report_title_must_not_be_a_placeholder(title, ok):
    report = REPORT.replace("## Report: scan fixes", f"## Report: {title}")
    problems = check_worker.check(["docs/index.md"], ["docs/**"], [], report)
    assert problems == ([] if ok else ["report title is a <placeholder>"])


@pytest.mark.parametrize(("path", "owned", "ok"), [
    ("docs/a.md ", "docs/a.md", False),   # a different file, named with a trailing space
    (" docs/a.md", "docs/a.md", False),
    ("docs/a.md", " docs/a.md ", True),   # orchestrator input is still trimmed
    ("docs/a.md", "./docs/./a.md", True),
])
def test_git_paths_are_used_exactly_as_reported(path, owned, ok):
    problems = check_worker.check([path], [owned], [], REPORT)
    assert (problems == []) is ok, problems
    if not ok:
        assert problems == [f"outside owned paths: {path}"]
