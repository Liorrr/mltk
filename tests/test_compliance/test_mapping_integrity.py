"""Every compliance-mapping entry must name a result some assertion emits.

The framework mappers credit a result when its ``name`` matches a listed
prefix. A prefix that no assertion emits can never be credited, so the
report shows a permanent gap and the documented mapping claims coverage
that real results never earn. The emitted names are read from the source
(``name="..."`` keywords, ``name = "..."`` assignments and the constant
prefix of ``name=f"..."``), so a renamed assertion fails this test instead
of silently dropping out of every report.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import mltk
from mltk.compliance import eu_ai_act, hipaa, iso_42001, nist_ai_rmf, owasp_llm, sr_11_7
from mltk.report import model_card

_PKG = Path(mltk.__file__).parent
_SKIP = {_PKG / "compliance", _PKG / "report" / "model_card.py"}


def _emitted_names() -> tuple[set[str], set[str]]:
    """Return (literal names, constant prefixes of f-string names)."""
    literal: set[str] = set()
    dynamic: set[str] = set()
    for path in _PKG.rglob("*.py"):
        if any(path == s or s in path.parents for s in _SKIP):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            value: ast.expr | None = None
            if isinstance(node, ast.keyword) and node.arg == "name":
                value = node.value
            elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "name" for t in node.targets
            ):
                value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                literal.add(value.value)
            elif (
                isinstance(value, ast.JoinedStr)
                and value.values
                and isinstance(value.values[0], ast.Constant)
                and "." in str(value.values[0].value)
            ):
                dynamic.add(str(value.values[0].value))
    return literal, dynamic


LITERAL, DYNAMIC = _emitted_names()


def _credited(prefix: str, *, dot_boundary: bool) -> bool:
    for name in LITERAL:
        if dot_boundary:
            if name == prefix or name.startswith(prefix + "."):
                return True
        elif name.startswith(prefix):
            return True
    # A name built at runtime is d + <something>. Accept when every such name
    # matches (d already starts with the matched form), or when some suffix
    # could (prefix extends d; the runtime part is unknown).
    matched_form = prefix + "." if dot_boundary else prefix
    return any(d.startswith(matched_form) or prefix.startswith(d) for d in DYNAMIC)


def _entries() -> list[tuple[str, str, bool]]:
    rows: list[tuple[str, str, bool]] = []
    for fid, meta in owasp_llm.OWASP_LLM_TOP_10.items():
        rows += [(f"owasp_llm {fid}", p, True) for p in meta["assertions"]]
    for fid, meta in nist_ai_rmf.NIST_RMF_FUNCTIONS.items():
        rows += [(f"nist_ai_rmf {fid}", p, False) for p in meta["assertions"]]
    for cid, meta in iso_42001.ANNEX_A_CONTROLS.items():
        rows += [(f"iso_42001 {cid}", p, False) for p in meta["assertions"]]
    rows += [("eu_ai_act ARTICLE_MAPPING", p, False) for p in eu_ai_act.ARTICLE_MAPPING]
    for sid, meta in sr_11_7.SR_11_7_SECTIONS.items():
        rows += [(f"sr_11_7 {sid}", p, False) for p in meta["assertions"]]
    for rid, meta in hipaa.HIPAA_RULES.items():
        rows += [(f"hipaa {rid}", p, False) for p in meta["assertions"]]
    return rows


def test_collector_sees_known_emitters() -> None:
    # Guards the collector itself: one keyword form, one assignment form.
    assert "model.no_regression" in LITERAL
    assert "llm.agentic.cost_budget" in LITERAL


@pytest.mark.parametrize(("where", "prefix", "dot"), _entries())
def test_mapping_entry_is_emitted(where: str, prefix: str, dot: bool) -> None:
    assert _credited(prefix, dot_boundary=dot), (
        f"{where}: {prefix!r} matches no result name any assertion emits"
    )


def test_dead_prefix_is_detected() -> None:
    # Mirror: the check must reject a prefix of the shape it exists to catch.
    assert not _credited("model.regression", dot_boundary=False)
    assert not _credited("llm.agentic.no_forbidden", dot_boundary=True)
    assert _credited("llm.agentic.no_forbidden", dot_boundary=False)
    # Runtime names: "model.bias." + method. A dot-boundary prefix that cuts
    # a segment ("model.bi") matches none of them; plain startswith does.
    assert "model.bias." in DYNAMIC
    assert not _credited("model.bi", dot_boundary=True)
    assert _credited("model.bi", dot_boundary=False)
    assert _credited("model.bias", dot_boundary=True)


def test_model_card_use_map_keys_are_emitted_groups() -> None:
    groups = {".".join(n.split(".")[:2]) for n in LITERAL}
    dead = [p for keys in model_card.INTENDED_USE_MAP for p in keys if p not in groups]
    assert not dead, f"model card intended-use keys with no emitting assertion: {dead}"
