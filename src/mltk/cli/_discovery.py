"""Assertion discovery — scan mltk subpackages for assert_* functions."""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from typing import Any

logger = logging.getLogger(__name__)

# Human-readable category labels keyed by top-level subpackage.
_CATEGORY_LABELS: dict[str, str] = {
    "data": "Data Quality",
    "model": "Model Quality",
    "container": "Container Security",
    "cost": "Cost Tracking",
    "eval": "Evaluation",
    "domains.llm": "LLM Evaluation",
    "domains.nlp": "NLP",
    "domains.cv": "Computer Vision",
    "domains.speech": "Speech",
    "domains.tabular": "Tabular",
    "domains.rl": "Reinforcement Learning",
    "domains.multimodal": "Multimodal",
    "domains.recommendation": "Recommendation Systems",
    "domains.codegen": "Code Generation",
    "domains.healthcare": "Healthcare",
    "compliance": "Compliance",
    "monitor": "Monitoring",
    "inference": "Inference",
    "pipeline": "Pipeline",
    "training": "Training",
    "testing": "Testing",
    "parity": "Parity",
}

# Ordered list of subpackage dotted paths to scan, relative to ``mltk.``.
# We use an explicit target list instead of walking all of ``mltk`` so
# heavy optional dependencies (e.g., ``mltk.server``, ``mltk.integrations``)
# are never imported.
_SCAN_TARGETS: list[str] = [
    "mltk.data",
    "mltk.model",
    "mltk.container",
    "mltk.cost",
    "mltk.eval",
    "mltk.domains.llm",
    "mltk.domains.nlp",
    "mltk.domains.cv",
    "mltk.domains.speech",
    "mltk.domains.tabular",
    "mltk.domains.rl",
    "mltk.domains.multimodal",
    "mltk.domains.recommendation",
    "mltk.domains.codegen",
    "mltk.domains.healthcare",
    "mltk.monitor",
    "mltk.inference",
    "mltk.pipeline",
    "mltk.training",
    "mltk.testing",
    "mltk.parity",
    "mltk.compliance",
]


def _short_key(full_module: str) -> str:
    """Turn ``mltk.domains.llm`` into ``domains.llm``."""
    return full_module.removeprefix("mltk.")


def _domain_key(full_module: str) -> str:
    """Turn ``mltk.domains.llm`` into the domain key ``llm``."""
    return full_module.rsplit(".", 1)[-1]


# Domain key (last dotted segment of each scan target) -> full target.
# Derived from ``_SCAN_TARGETS`` so the two lists cannot drift apart.
DOMAIN_TARGETS: dict[str, str] = {
    _domain_key(target): target for target in _SCAN_TARGETS
}
if len(DOMAIN_TARGETS) != len(_SCAN_TARGETS):  # pragma: no cover
    raise RuntimeError(
        "Domain keys derived from _SCAN_TARGETS are not unique."
    )

# Valid domain keys, in scan order.
DOMAIN_KEYS: tuple[str, ...] = tuple(DOMAIN_TARGETS)

# Lower-cased display label -> domain key, so the label an agent reads
# in ``mltk list`` output can be passed back as a domain. A label may
# equal its own key once lower-cased ("NLP" -> "nlp"); that maps to the
# same target, so it is not a collision.
_LABEL_TO_DOMAIN: dict[str, str] = {
    _CATEGORY_LABELS.get(_short_key(target), _short_key(target)).lower(): key
    for key, target in DOMAIN_TARGETS.items()
}


def resolve_domain(value: str) -> str | None:
    """Resolve a domain key or display label to its domain key.

    Matching is case-insensitive and ignores surrounding whitespace.
    Accepts a short key (``"llm"``) or a display label
    (``"LLM Evaluation"``). Returns ``None`` for anything else,
    including an empty string.
    """
    norm = (value or "").strip().lower()
    if not norm:
        return None
    if norm in DOMAIN_TARGETS:
        return norm
    return _LABEL_TO_DOMAIN.get(norm)


def _first_doc_line(func: Any) -> str:
    """Return the first non-empty line of a callable's docstring.

    ASCII-safe: replaces non-ASCII chars to prevent cp1252 encoding
    errors on Windows terminals.
    """
    doc = inspect.getdoc(func) or ""
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.encode("ascii", errors="replace").decode()
    return ""


def _collect_from_package(
    pkg_name: str,
) -> list[dict[str, str]]:
    """Import *pkg_name* and collect ``assert_*`` entries.

    If the package exposes ``__all__``, only names listed there are
    considered.  Otherwise every public ``assert_*`` callable is
    included.  We then recursively walk child modules and packages so
    that functions defined directly in submodules, or re-exported by
    nested subpackages, are also discovered.
    """
    entries: list[dict[str, str]] = []
    seen_names: set[str] = set()
    seen_modules: set[str] = {pkg_name}

    try:
        pkg = importlib.import_module(pkg_name)
    except Exception:  # noqa: BLE001
        logger.debug("Could not import %s", pkg_name)
        return entries

    def collect_package_exports(package: Any, package_name: str) -> None:
        export_names: list[str] | None = getattr(package, "__all__", None)
        candidates = export_names if export_names is not None else dir(package)
        for name in candidates:
            if not name.startswith("assert_"):
                continue
            if name in seen_names:
                continue
            obj = getattr(package, name, None)
            if obj is None or not callable(obj):
                continue
            # Resolve the defining module for a nicer display path.
            src_mod = getattr(
                inspect.unwrap(obj), "__module__", package_name
            )
            entries.append({
                "name": name,
                "module": src_mod,
                "doc": _first_doc_line(obj),
            })
            seen_names.add(name)

    def collect_module_assertions(module: Any, module_name: str) -> None:
        for attr in dir(module):
            if not attr.startswith("assert_"):
                continue
            if attr in seen_names:
                continue
            obj = getattr(module, attr, None)
            if obj is None or not callable(obj):
                continue
            # Skip imported names (e.g. assert_true) — only include
            # functions defined in this module.
            obj_mod = getattr(obj, "__module__", None)
            if obj_mod and obj_mod != module_name:
                continue
            entries.append({
                "name": attr,
                "module": module_name,
                "doc": _first_doc_line(obj),
            })
            seen_names.add(attr)

    def walk_children(package: Any, package_name: str) -> None:
        pkg_path = getattr(package, "__path__", None)
        if pkg_path is None:
            return

        for _importer, mod_name, is_pkg in pkgutil.iter_modules(pkg_path):
            full = f"{package_name}.{mod_name}"
            if full in seen_modules:
                continue
            seen_modules.add(full)
            try:
                child = importlib.import_module(full)
            except Exception:  # noqa: BLE001
                continue
            if is_pkg:
                collect_package_exports(child, full)
                walk_children(child, full)
            else:
                collect_module_assertions(child, full)

    collect_package_exports(pkg, pkg_name)
    walk_children(pkg, pkg_name)

    # Stable sort by function name.
    entries.sort(key=lambda e: e["name"])
    return entries


def discover_assertions(
    filter_keyword: str = "",
    domain: str | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Scan known mltk subpackages and return assertion metadata.

    Returns a dict mapping human-readable category labels to lists of
    ``{"name": ..., "module": ..., "doc": ...}`` dicts.

    Parameters
    ----------
    filter_keyword:
        If non-empty, only entries whose name, module path, or first
        docstring line contain this substring (case-insensitive) are
        included.
    domain:
        If given (non-blank), scan only that one domain. Accepts a
        domain key from ``DOMAIN_KEYS`` or its display label, in any
        case. A known domain whose optional dependencies are not
        installed yields an empty result.

    Raises
    ------
    ValueError
        If *domain* is not a known domain key or label.
    """
    targets = _SCAN_TARGETS
    if domain is not None and domain.strip():
        domain_key = resolve_domain(domain)
        if domain_key is None:
            raise ValueError(
                f"Unknown domain {domain!r}. Valid domains: "
                f"{', '.join(DOMAIN_KEYS)}."
            )
        targets = [DOMAIN_TARGETS[domain_key]]

    result: dict[str, list[dict[str, str]]] = {}
    kw = filter_keyword.strip().lower()

    for target in targets:
        key = _short_key(target)
        label = _CATEGORY_LABELS.get(key, key)
        items = _collect_from_package(target)

        if kw:
            items = [
                e for e in items
                if kw in e["name"].lower()
                or kw in e["module"].lower()
                or kw in e["doc"].lower()
            ]

        if items:
            result[label] = items

    return result
