"""Tests for per-test ``params`` key validation in the YAML runner.

A YAML test entry whose ``params`` block carries a key the handler never
reads (``treshold`` instead of ``threshold``) used to be dropped silently,
so the test could pass on defaults. The runner now refuses such a test with
an error result that names the bad key and lists the accepted ones.

The accepted-key tables in :mod:`mltk.testdefs.runner` must equal what the
handler code reads. ``TestTablesMatchHandlers`` re-derives the key sets from
the runner's AST so the tables cannot drift from the handlers.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from mltk.core.result import Severity, TestResult
from mltk.testdefs import load_test_suite, run_test_suite
from mltk.testdefs import runner as runner_mod
from mltk.testdefs.runner import (
    _DATA_PARAM_KEYS,
    _RED_TEAM_PARAM_KEYS,
    run_red_team_suite,
)
from mltk.testdefs.schema import (
    RedTeamDefaults,
    RedTeamSuiteYaml,
    TestDef,
    TestSuiteYaml,
)

_UNKNOWN_MSG = "Unknown param key"

# ---------------------------------------------------------------------------
# AST derivation of the keys each handler branch reads
# ---------------------------------------------------------------------------


class DynamicParamsAccess(AssertionError):
    """A handler branch uses ``params`` in a way the derivation cannot read."""


def _branch_names(test: ast.expr) -> list[str]:
    """Return the assertion names an ``if assertion == ...`` test matches."""
    if not (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "assertion"
        and len(test.ops) == 1
    ):
        raise DynamicParamsAccess(
            f"Unrecognised branch test at line {test.lineno}"
        )
    comp = test.comparators[0]
    if isinstance(test.ops[0], ast.Eq) and isinstance(comp, ast.Constant):
        return [comp.value]
    if isinstance(test.ops[0], ast.In) and isinstance(
        comp, (ast.Tuple, ast.List, ast.Set)
    ):
        names = []
        for elt in comp.elts:
            if not isinstance(elt, ast.Constant):
                raise DynamicParamsAccess(
                    f"Non-constant branch name at line {elt.lineno}"
                )
            names.append(elt.value)
        return names
    raise DynamicParamsAccess(
        f"Unrecognised branch test at line {test.lineno}"
    )


def _keys_read(nodes: list[ast.stmt]) -> frozenset[str]:
    """Return the constant ``params`` keys read in *nodes*.

    Recognised read forms: ``params.get("k")``, ``params.pop("k")``,
    ``params["k"]`` and ``"k" in params`` / ``"k" not in params``.
    Any other use of the name ``params`` (``**params``, ``params[k]``,
    ``params.items()``, ``helper(params)``) raises
    :class:`DynamicParamsAccess`, because the keys it reads cannot be
    derived statically.
    """
    module = ast.Module(body=list(nodes), type_ignores=[])
    keys: set[str] = set()
    consumed: set[int] = set()

    for node in ast.walk(module):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "params"
            and node.func.attr in ("get", "pop")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            keys.add(node.args[0].value)
            consumed.add(id(node.func.value))
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "params"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            keys.add(node.slice.value)
            consumed.add(id(node.value))
        elif (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
            and isinstance(node.comparators[0], ast.Name)
            and node.comparators[0].id == "params"
        ):
            keys.add(node.left.value)
            consumed.add(id(node.comparators[0]))

    for node in ast.walk(module):
        if (
            isinstance(node, ast.Name)
            and node.id == "params"
            and id(node) not in consumed
        ):
            raise DynamicParamsAccess(
                f"'params' used at line {node.lineno} in a form the key "
                "derivation cannot read (e.g. **params, params[var], "
                "params.items(), or passing params to a helper)"
            )
    return frozenset(keys)


def derive_branch_keys(source: str, func_name: str) -> dict[str, frozenset[str]]:
    """Derive ``{assertion: keys read}`` for the built-in branches of *func_name*.

    The function body must be a docstring plus one ``if/elif`` chain on
    ``assertion``. The final ``else`` (plugin registry fallback, which
    forwards ``**params`` to the plugin) is excluded. ``params`` must not be
    used anywhere outside the chain.
    """
    tree = ast.parse(textwrap.dedent(source))
    func = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == func_name
    )
    chains = [s for s in func.body if isinstance(s, ast.If)]
    if len(chains) != 1:
        raise DynamicParamsAccess(
            f"{func_name} must hold exactly one if/elif chain, "
            f"found {len(chains)}"
        )
    others = [s for s in func.body if not isinstance(s, ast.If)]
    if _keys_read(others):
        raise DynamicParamsAccess(
            f"{func_name} reads params outside its if/elif chain"
        )

    out: dict[str, frozenset[str]] = {}
    node: ast.If = chains[0]
    while True:
        keys = _keys_read(node.body)
        for name in _branch_names(node.test):
            out[name] = keys
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            node = node.orelse[0]
            continue
        break  # remaining orelse = plugin fallback, excluded
    return out


_RUNNER_SOURCE = Path(inspect.getsourcefile(runner_mod)).read_text(
    encoding="utf-8"
)


class TestTablesMatchHandlers:
    """The accepted-key tables equal what the handler branches read."""

    def test_data_table_equals_handler_reads(self) -> None:
        derived = derive_branch_keys(_RUNNER_SOURCE, "_dispatch")
        assert derived == dict(_DATA_PARAM_KEYS)

    def test_red_team_table_equals_handler_reads(self) -> None:
        derived = derive_branch_keys(_RUNNER_SOURCE, "_dispatch_red_team")
        assert derived == dict(_RED_TEAM_PARAM_KEYS)

    def test_red_team_resilient_accepts_mutations(self) -> None:
        assert "mutations" in _RED_TEAM_PARAM_KEYS["red_team_resilient"]

    def test_range_does_not_accept_threshold(self) -> None:
        assert "threshold" not in _DATA_PARAM_KEYS["range"]


_SYNTH_TEMPLATE = '''
def handler(assertion, params):
    """Doc."""
    if assertion == "a":
        x = params.get("k")
{body}
    else:
        return plugin(**params)
'''


class TestDerivationFailsLoudly:
    """The derivation refuses forms whose keys it cannot read."""

    @pytest.mark.parametrize(
        "body",
        [
            "        return call(**params)",
            "        k = 'x'\n        return params[k]",
            "        return params.get(k)",
            "        return helper(params)",
            "        return list(params.items())",
            "        return {**params}",
        ],
        ids=["double-star", "subscript-var", "get-var", "helper",
             "items", "dict-unpack"],
    )
    def test_dynamic_forms_raise(self, body: str) -> None:
        src = _SYNTH_TEMPLATE.format(body=body)
        with pytest.raises(DynamicParamsAccess):
            derive_branch_keys(src, "handler")

    def test_read_outside_chain_raises(self) -> None:
        src = '''
def handler(assertion, params):
    t = params.get("threshold")
    if assertion == "a":
        return params.get("k")
'''
        with pytest.raises(DynamicParamsAccess, match="outside"):
            derive_branch_keys(src, "handler")

    def test_constant_forms_are_read(self) -> None:
        body = (
            "        y = params['s']\n"
            "        if 'c' in params:\n"
            "            pass\n"
            "        z = params.pop('p', None)"
        )
        src = _SYNTH_TEMPLATE.format(body=body)
        assert derive_branch_keys(src, "handler") == {
            "a": frozenset({"k", "s", "c", "p"}),
        }

    def test_plugin_fallback_is_excluded(self) -> None:
        src = _SYNTH_TEMPLATE.format(body="        pass")
        assert derive_branch_keys(src, "handler") == {"a": frozenset({"k"})}


# ---------------------------------------------------------------------------
# Refusal family and mirrors
# ---------------------------------------------------------------------------

def _ok(name: str = "stub") -> TestResult:
    return TestResult(
        name=name, passed=True, severity=Severity.CRITICAL, message="ok",
    )


@pytest.fixture
def data_csv(tmp_path: Path) -> Path:
    p = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": [0.1, 0.2, 0.3]}).to_csv(p, index=False)
    return p


def _data_suite(csv: Path, assertion: str, params: dict) -> TestSuiteYaml:
    return TestSuiteYaml(
        data_source=str(csv),
        tests=[TestDef(name="t", assertion=assertion, params=params)],
    )


def _red_suite(
    tests: list[TestDef], defaults: RedTeamDefaults | None = None,
) -> RedTeamSuiteYaml:
    return RedTeamSuiteYaml(
        model="json:dumps",
        purpose="test",
        defaults=defaults or RedTeamDefaults(),
        tests=tests,
    )


class TestDataParamRefusal:
    """Every built-in data assertion refuses an unknown params key."""

    @pytest.mark.parametrize("assertion", sorted(_DATA_PARAM_KEYS))
    def test_unknown_key_refused(self, assertion: str, data_csv: Path) -> None:
        suite = _data_suite(data_csv, assertion, {"bogus_key": 1})
        with patch.object(runner_mod, "_dispatch") as disp:
            results = run_test_suite(suite)
        disp.assert_not_called()
        assert len(results) == 1
        res = results[0]
        assert res.passed is False
        assert _UNKNOWN_MSG in res.message
        assert "'bogus_key'" in res.message
        assert f"'{assertion}'" in res.message
        for key in _DATA_PARAM_KEYS[assertion]:
            assert key in res.message

    @pytest.mark.parametrize("assertion", sorted(_DATA_PARAM_KEYS))
    def test_all_accepted_keys_dispatch(
        self, assertion: str, data_csv: Path,
    ) -> None:
        """Mirror: a params dict with every accepted key reaches dispatch."""
        params = dict.fromkeys(_DATA_PARAM_KEYS[assertion])
        suite = _data_suite(data_csv, assertion, params)
        with patch.object(runner_mod, "_dispatch", return_value=_ok()) as disp:
            results = run_test_suite(suite)
        disp.assert_called_once()
        assert disp.call_args.kwargs["params"] == params
        assert results[0].passed is True

    @pytest.mark.parametrize("assertion", sorted(_DATA_PARAM_KEYS))
    def test_all_accepted_keys_real_dispatch_not_refused(
        self, assertion: str, data_csv: Path,
    ) -> None:
        """Mirror, unpatched: the real handler never reports unknown keys."""
        params = dict.fromkeys(_DATA_PARAM_KEYS[assertion])
        results = run_test_suite(_data_suite(data_csv, assertion, params))
        assert _UNKNOWN_MSG not in results[0].message

    def test_empty_params_not_refused(self, data_csv: Path) -> None:
        results = run_test_suite(_data_suite(data_csv, "no_nulls", {}))
        assert results[0].passed is True

    def test_refusal_does_not_stop_later_tests(self, data_csv: Path) -> None:
        suite = TestSuiteYaml(
            data_source=str(data_csv),
            tests=[
                TestDef("bad", "range", {
                    "column": "a", "min_val": 0, "max_val": 1,
                    "treshold": 3,
                }),
                TestDef("good", "no_nulls", {}),
            ],
        )
        results = run_test_suite(suite)
        assert results[0].passed is False
        assert "'treshold'" in results[0].message
        assert results[1].passed is True

    def test_non_string_key_refused_without_type_error(
        self, data_csv: Path,
    ) -> None:
        """YAML ``on:`` parses as True; mixed key types must still sort."""
        results = run_test_suite(
            _data_suite(data_csv, "no_nulls", {True: 1, 2: 2, "zz": 3}),
        )
        res = results[0]
        assert res.passed is False
        assert _UNKNOWN_MSG in res.message
        assert "'True'" in res.message
        assert "'2'" in res.message
        assert "'zz'" in res.message

    def test_plugin_assertion_not_validated(self, data_csv: Path) -> None:
        """Plugin assertions are skipped: their own signature checks kwargs."""
        from mltk.core.plugin import _ASSERTION_REGISTRY, register_assertion

        key = "_param_keys_test_plugin"
        seen: dict = {}

        @register_assertion(key)
        def _plugin(df=None, anything=None):  # noqa: ANN001, ANN202
            seen["anything"] = anything
            return _ok(key)

        try:
            results = run_test_suite(
                _data_suite(data_csv, key, {"anything": 5}),
            )
        finally:
            _ASSERTION_REGISTRY.pop(key, None)
        assert results[0].passed is True
        assert seen["anything"] == 5

    def test_unknown_assertion_keeps_existing_error(
        self, data_csv: Path,
    ) -> None:
        results = run_test_suite(
            _data_suite(data_csv, "no_such_assertion", {"x": 1}),
        )
        assert "Unknown assertion 'no_such_assertion'" in results[0].message
        assert _UNKNOWN_MSG not in results[0].message


_VALID_RED_TEAM_VALUES: dict = {
    "threshold": 0.9,
    "categories": ["jailbreak"],
    "on_error": "strict",
    "mutations": True,
    "techniques": ["base64"],
    "messages": ["hi"],
    "min_categories": 1,
    "custom_attacks": [{"category": "jailbreak", "text": "x"}],
}


class TestRedTeamParamRefusal:
    """Every built-in red team assertion refuses an unknown params key."""

    @pytest.mark.parametrize("assertion", sorted(_RED_TEAM_PARAM_KEYS))
    def test_unknown_key_refused(self, assertion: str) -> None:
        suite = _red_suite([TestDef("t", assertion, {"bogus_key": 1})])
        with patch.object(runner_mod, "_dispatch_red_team") as disp:
            results = run_red_team_suite(suite)
        disp.assert_not_called()
        res = results[0]
        assert res.passed is False
        assert _UNKNOWN_MSG in res.message
        assert "'bogus_key'" in res.message
        for key in _RED_TEAM_PARAM_KEYS[assertion]:
            assert key in res.message

    @pytest.mark.parametrize("assertion", sorted(_RED_TEAM_PARAM_KEYS))
    def test_all_accepted_keys_dispatch(self, assertion: str) -> None:
        params = {
            k: _VALID_RED_TEAM_VALUES[k]
            for k in _RED_TEAM_PARAM_KEYS[assertion]
        }
        suite = _red_suite([TestDef("t", assertion, params)])
        with patch.object(
            runner_mod, "_dispatch_red_team", return_value=_ok(),
        ) as disp:
            results = run_red_team_suite(suite)
        disp.assert_called_once()
        assert results[0].passed is True

    @pytest.mark.parametrize("assertion", sorted(_RED_TEAM_PARAM_KEYS))
    def test_all_accepted_keys_real_dispatch_not_refused(
        self, assertion: str,
    ) -> None:
        params = dict.fromkeys(_RED_TEAM_PARAM_KEYS[assertion])
        results = run_red_team_suite(
            _red_suite([TestDef("t", assertion, params)]),
        )
        assert _UNKNOWN_MSG not in results[0].message

    def test_defaults_merged_into_every_test_are_not_refused(self) -> None:
        """Mirror: defaults threshold/categories/mutations are injected into
        session_jailbreak and owasp_coverage, which do not read mutations;
        validation runs on the raw per-test params, so they still run."""
        defaults = RedTeamDefaults(
            threshold=0.9, categories=["jailbreak"], mutations=True,
        )
        suite = _red_suite(
            [
                TestDef("s", "session_jailbreak", {"messages": ["hi"]}),
                TestDef("o", "owasp_coverage", {}),
            ],
            defaults=defaults,
        )
        with patch.object(
            runner_mod, "_dispatch_red_team", return_value=_ok(),
        ) as disp:
            results = run_red_team_suite(suite)
        assert disp.call_count == 2
        merged = disp.call_args_list[0].kwargs["params"]
        assert merged["mutations"] is True
        assert merged["categories"] == ["jailbreak"]
        assert all(r.passed for r in results)

    def test_defaults_merged_real_run_not_refused(self) -> None:
        defaults = RedTeamDefaults(
            threshold=0.9, categories=["jailbreak"], mutations=True,
        )
        suite = _red_suite(
            [
                TestDef("s", "session_jailbreak", {"messages": ["hi"]}),
                TestDef("o", "owasp_coverage", {"min_categories": 1}),
            ],
            defaults=defaults,
        )
        results = run_red_team_suite(suite)
        for res in results:
            assert _UNKNOWN_MSG not in res.message

    def test_bad_per_test_threshold_is_an_error_result(self) -> None:
        """A non-numeric per-test threshold records an error result for that
        test instead of aborting the whole suite."""
        suite = _red_suite([
            TestDef("bad", "session_jailbreak", {
                "messages": ["hi"], "threshold": "high",
            }),
            TestDef("good", "owasp_coverage", {
                "categories": ["jailbreak"], "min_categories": 1,
            }),
        ])
        results = run_red_team_suite(suite)
        assert len(results) == 2
        assert results[0].passed is False
        assert "high" in results[0].message
        assert results[1].passed is True

    def test_mutations_refused_on_session_jailbreak(self) -> None:
        """Only red_team_resilient reads mutations; elsewhere it is unknown."""
        suite = _red_suite([
            TestDef("s", "session_jailbreak", {
                "messages": ["hi"], "mutations": True,
            }),
        ])
        res = run_red_team_suite(suite)[0]
        assert res.passed is False
        assert "'mutations'" in res.message

    def test_plugin_red_team_assertion_not_validated(self) -> None:
        from mltk.core.plugin import _ASSERTION_REGISTRY, register_assertion

        key = "_param_keys_red_plugin"

        @register_assertion(key)
        def _plugin(model_fn=None, custom=None):  # noqa: ANN001, ANN202
            return _ok(key)

        try:
            results = run_red_team_suite(
                _red_suite([TestDef("p", key, {"custom": 1})]),
            )
        finally:
            _ASSERTION_REGISTRY.pop(key, None)
        assert results[0].passed is True


# ---------------------------------------------------------------------------
# End to end through load_test_suite + run_test_suite
# ---------------------------------------------------------------------------

class TestEndToEnd:
    """YAML file -> load_test_suite -> run_test_suite."""

    def test_data_suite_typo_refused(self, tmp_path: Path, data_csv: Path) -> None:
        yaml_path = tmp_path / "suite.yaml"
        yaml_path.write_text(
            f"""\
data_source: {data_csv.as_posix()}
tests:
  - name: Range with typo
    assertion: range
    params:
      column: a
      min_val: 0
      max_val: 10
      treshold: 3
""",
            encoding="utf-8",
        )
        results = run_test_suite(load_test_suite(yaml_path))
        assert len(results) == 1
        res = results[0]
        assert res.passed is False
        assert "'treshold'" in res.message
        assert "column, max_val, min_val" in res.message

    def test_data_suite_valid_keys_pass(
        self, tmp_path: Path, data_csv: Path,
    ) -> None:
        yaml_path = tmp_path / "suite.yaml"
        yaml_path.write_text(
            f"""\
data_source: {data_csv.as_posix()}
tests:
  - name: Range
    assertion: range
    params:
      column: a
      min_val: 0
      max_val: 10
""",
            encoding="utf-8",
        )
        results = run_test_suite(load_test_suite(yaml_path))
        assert results[0].passed is True

    def test_red_team_suite_typo_refused(self, tmp_path: Path) -> None:
        yaml_path = tmp_path / "rt.yaml"
        yaml_path.write_text(
            """\
type: red_team
model: json:dumps
purpose: test
defaults:
  threshold: 0.9
  categories: [jailbreak]
  mutations: true
tests:
  - name: Session typo
    assertion: session_jailbreak
    params:
      mesages: ["hello"]
  - name: Coverage
    assertion: owasp_coverage
    params:
      min_categories: 1
""",
            encoding="utf-8",
        )
        results = run_test_suite(load_test_suite(yaml_path))
        assert results[0].passed is False
        assert "'mesages'" in results[0].message
        assert "messages, on_error, threshold" in results[0].message
        assert _UNKNOWN_MSG not in results[1].message
