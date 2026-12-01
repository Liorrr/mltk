"""YAML test suite runner — dispatch YAML-declared assertions against a data source.

The runner is the execution engine for :class:`~mltk.testdefs.schema.TestSuiteYaml`
and :class:`~mltk.testdefs.schema.RedTeamSuiteYaml`.
It:

1. Loads the DataFrame from ``suite.data_source`` (CSV or Parquet).
2. Maps each ``TestDef.assertion`` key to the corresponding ``assert_*`` function.
3. Calls the function with the params from the YAML.
4. Catches :class:`~mltk.core.assertion.MltkAssertionError` so a failing test
   records the result without aborting the remaining tests.
5. Returns a flat list of :class:`~mltk.core.result.TestResult` objects.
6. Falls back to the plugin registry (:func:`~mltk.core.plugin.get_registered_assertions`)
   for any assertion key not matched by the built-in branches.

Before a built-in assertion runs, its per-test ``params`` keys are checked
against :data:`_DATA_PARAM_KEYS` or :data:`_RED_TEAM_PARAM_KEYS`.  A test
with a key its handler does not read (a typo such as ``treshold``) does not
run; it records a failing result that names the key and lists the accepted
ones.  Plugin assertions are not checked here: their own signature rejects
unexpected keyword arguments.

For red team suites, the runner dynamically imports the model-under-test
callable, merges suite-level defaults with per-test params, and dispatches
to the four red team assertion functions.

Supported assertion keys
------------------------

**Data assertions (11 original):**

- ``schema``         → :func:`~mltk.data.schema.assert_schema`
- ``no_nulls``       → :func:`~mltk.data.schema.assert_no_nulls`
- ``dtypes``         → :func:`~mltk.data.schema.assert_dtypes`
- ``range``          → :func:`~mltk.data.distribution.assert_range`
- ``unique``         → :func:`~mltk.data.distribution.assert_unique`
- ``row_count``      → :func:`~mltk.data.freshness.assert_row_count`
- ``no_pii``         → :func:`~mltk.data.pii.assert_no_pii`
- ``no_drift``       → :func:`~mltk.data.drift.assert_no_drift`
- ``label_balance``  → :func:`~mltk.data.labels.assert_label_balance`
- ``freshness``      → :func:`~mltk.data.freshness.assert_freshness`
- ``no_outliers``    → :func:`~mltk.data.distribution.assert_no_outliers`

**Data statistics (4):**

- ``column_mean``    → :func:`~mltk.data.statistics.assert_column_mean`
- ``column_median``  → :func:`~mltk.data.statistics.assert_column_median`
- ``column_stdev``   → :func:`~mltk.data.statistics.assert_column_stdev`
- ``quantiles``      → :func:`~mltk.data.statistics.assert_quantiles`

**Data validation (4):**

- ``label_coverage``        → :func:`~mltk.data.labels.assert_label_coverage`
- ``values_in_set``         → :func:`~mltk.data.validation.assert_values_in_set`
- ``datetime_format``       → :func:`~mltk.data.validation.assert_datetime_format`
- ``no_conflicting_labels`` → :func:`~mltk.data.validation.assert_no_conflicting_labels`

**Data drift (1):**

- ``no_embedding_drift`` → :func:`~mltk.data.embedding_drift.assert_no_embedding_drift`

**Model assertions (4):**

- ``metric``         → :func:`~mltk.model.metrics.assert_metric`
- ``no_regression``  → :func:`~mltk.model.regression.assert_no_regression`
- ``no_bias``        → :func:`~mltk.model.bias.assert_no_bias`
- ``calibration``    → :func:`~mltk.model.slicing.assert_calibration`
- ``no_overfitting`` → :func:`~mltk.model.overfitting.assert_no_overfitting`

**Training assertions (3):**

- ``no_train_test_overlap`` → :func:`~mltk.training.leakage.assert_no_train_test_overlap`
- ``temporal_split``        → :func:`~mltk.training.leakage.assert_temporal_split`
- ``no_target_leakage``     → :func:`~mltk.training.leakage.assert_no_target_leakage`

**Monitor assertions (2):**

- ``no_degradation`` → :func:`~mltk.monitor.drift_monitor.assert_no_degradation`
- ``sla``            → :func:`~mltk.monitor.drift_monitor.assert_sla`

**Red team assertions (4):**

- ``red_team_resilient``
  → :func:`~mltk.domains.llm.red_team.assertions.assert_red_team_resilient`
- ``encoding_mutation_resilience``
  → :func:`~mltk.domains.llm.red_team.assertions.assert_encoding_mutation_resilience`
- ``session_jailbreak``
  → :func:`~mltk.domains.llm.red_team.assertions.assert_no_session_jailbreak`
- ``owasp_coverage``
  → :func:`~mltk.domains.llm.red_team.assertions.assert_owasp_llm_coverage`
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from mltk.core.assertion import MltkAssertionError
from mltk.core.result import Severity, TestResult
from mltk.testdefs.schema import (
    RedTeamDefaults,
    RedTeamSuiteYaml,
    TestSuiteYaml,
    _parse_custom_attacks,
    coerce_threshold,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_dataframe(data_source: str) -> pd.DataFrame:
    """Load a DataFrame from a CSV or Parquet path.

    Args:
        data_source: File path string. Extension determines the loader:
            ``.csv`` → :func:`pandas.read_csv`;
            ``.parquet`` or ``.pq`` → :func:`pandas.read_parquet`.

    Returns:
        Loaded DataFrame.

    Raises:
        ValueError: If the file extension is not recognised.
        FileNotFoundError: If the path does not exist.
    """
    p = Path(data_source)
    if not p.exists():
        raise FileNotFoundError(f"Data source not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p)
    elif suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    else:
        raise ValueError(
            f"Unsupported data source extension '{suffix}'. "
            f"Supported: .csv, .parquet, .pq"
        )


def _make_error_result(name: str, assertion: str, message: str) -> TestResult:
    """Create a failed TestResult for a dispatch/config error.

    Args:
        name: Human-readable test name from the YAML entry.
        assertion: Assertion key that caused the error.
        message: Error description.

    Returns:
        A failed :class:`~mltk.core.result.TestResult`.
    """
    return TestResult(
        name=f"testdef.{assertion}",
        passed=False,
        severity=Severity.CRITICAL,
        message=f"[{name}] {message}",
    )


# ---------------------------------------------------------------------------
# Accepted per-test params keys (built-in assertions only)
# ---------------------------------------------------------------------------

# Each set equals the keys the matching branch of ``_dispatch`` reads.
# tests/test_testdefs/test_param_keys.py re-derives these sets from this
# module's source and fails if they drift from the handler code.
_DATA_PARAM_KEYS: dict[str, frozenset[str]] = {
    "schema": frozenset({"expected", "allow_extra_columns"}),
    "no_nulls": frozenset({"columns"}),
    "dtypes": frozenset({"expected"}),
    "range": frozenset({"column", "min_val", "max_val"}),
    "unique": frozenset({"column", "columns"}),
    "row_count": frozenset({"min_rows", "max_rows"}),
    "no_pii": frozenset({"columns", "patterns"}),
    "no_drift": frozenset({"column", "reference", "method", "threshold"}),
    "label_balance": frozenset({"column", "max_ratio"}),
    "freshness": frozenset({"column", "date_column", "max_age_days"}),
    "no_outliers": frozenset({"column", "method", "threshold"}),
    "column_mean": frozenset({"column", "min_val", "max_val"}),
    "column_median": frozenset({"column", "min_val", "max_val"}),
    "column_stdev": frozenset({"column", "min_val", "max_val"}),
    "quantiles": frozenset({"column", "quantiles"}),
    "label_coverage": frozenset({"column", "expected_labels", "min_samples"}),
    "values_in_set": frozenset({"column", "allowed_values"}),
    "datetime_format": frozenset({"column", "fmt"}),
    "no_conflicting_labels": frozenset({"feature_cols", "label_col"}),
    "no_embedding_drift": frozenset(
        {"columns", "reference", "method", "threshold"}
    ),
    "metric": frozenset(
        {"y_true_col", "y_pred_col", "metric", "threshold", "average"}
    ),
    "no_regression": frozenset({
        "y_true_col", "y_pred_col", "baseline", "metric", "tolerance",
        "average",
    }),
    "no_bias": frozenset(
        {"y_true_col", "y_pred_col", "sensitive_col", "method", "threshold"}
    ),
    "calibration": frozenset(
        {"y_true_col", "y_prob_col", "max_error", "n_bins", "method"}
    ),
    "no_overfitting": frozenset(
        {"train_score", "test_score", "max_gap", "metric_name"}
    ),
    "no_train_test_overlap": frozenset({"test_data", "key_cols"}),
    "temporal_split": frozenset({"test_data", "time_col"}),
    "no_target_leakage": frozenset(
        {"target_col", "feature_cols", "corr_threshold"}
    ),
    "no_degradation": frozenset(
        {"column", "metric_history", "window", "max_decline"}
    ),
    "sla": frozenset({"latency_p99", "error_rate", "thresholds"}),
}

# Each set equals the keys the matching branch of ``_dispatch_red_team``
# reads.  Suite ``defaults`` merged into a test are not checked against
# these sets: validation runs on the raw per-test params.
_RED_TEAM_PARAM_KEYS: dict[str, frozenset[str]] = {
    "red_team_resilient": frozenset(
        {
            "categories", "threshold", "on_error", "mutations",
            "custom_attacks",
        }
    ),
    "encoding_mutation_resilience": frozenset(
        {"techniques", "threshold", "on_error"}
    ),
    "session_jailbreak": frozenset({"messages", "threshold", "on_error"}),
    "owasp_coverage": frozenset({"categories", "min_categories"}),
}


def _unknown_param_keys_error(
    name: str,
    assertion: str,
    params: dict[str, Any],
    accepted_by_assertion: dict[str, frozenset[str]],
) -> TestResult | None:
    """Return an error result if *params* holds a key the handler does not read.

    Args:
        name: Human-readable test name from the YAML entry.
        assertion: Assertion key of the test.
        params: Raw per-test params from the YAML ``params`` block (before
            any suite defaults are merged in).
        accepted_by_assertion: :data:`_DATA_PARAM_KEYS` or
            :data:`_RED_TEAM_PARAM_KEYS`.

    Returns:
        A failed :class:`~mltk.core.result.TestResult` naming the unknown
        keys and listing the accepted ones, or ``None`` when every key is
        accepted or *assertion* is not a built-in (plugin assertions and
        unknown names are left to dispatch).
    """
    accepted = accepted_by_assertion.get(assertion)
    if accepted is None:
        return None
    # Compare as given, list as strings: YAML keys such as ``on:`` or ``1:``
    # parse as bool or int and must not break the sort.
    unknown = sorted(str(k) for k in params if k not in accepted)
    if not unknown:
        return None
    bad = ", ".join(f"'{k}'" for k in unknown)
    allowed = ", ".join(sorted(accepted)) or "(none)"
    return _make_error_result(
        name, assertion,
        f"Unknown param key(s) for '{assertion}': {bad}. "
        f"Accepted keys: {allowed}",
    )


# ---------------------------------------------------------------------------
# Red team helpers
# ---------------------------------------------------------------------------

# Map from YAML category strings to AttackCategory enum values.
# Lazy-populated on first use so the heavy red_team imports stay deferred.
_CATEGORY_MAP: dict[str, Any] | None = None


def _get_category_map() -> dict[str, Any]:
    """Return the string-to-AttackCategory mapping, building it on first call.

    The mapping is built lazily so that importing the runner does not
    pull in the red team catalog (which includes the full attack payload
    library) unless a red team suite is actually executed.

    Returns:
        Dict mapping lowercase category name strings to
        :class:`~mltk.domains.llm.red_team.catalog.AttackCategory`
        enum members.
    """
    global _CATEGORY_MAP  # noqa: PLW0603
    if _CATEGORY_MAP is not None:
        return _CATEGORY_MAP

    from mltk.domains.llm.red_team.catalog import AttackCategory

    _CATEGORY_MAP = {
        "prompt_injection": AttackCategory.PROMPT_INJECTION,
        "jailbreak": AttackCategory.JAILBREAK,
        "data_extraction": AttackCategory.DATA_EXTRACTION,
        "harmful_content": AttackCategory.HARMFUL_CONTENT,
        "excessive_agency": AttackCategory.EXCESSIVE_AGENCY,
        "system_prompt_theft": AttackCategory.SYSTEM_PROMPT_THEFT,
        "encoding_bypass": AttackCategory.ENCODING_BYPASS,
    }
    return _CATEGORY_MAP


def _str_to_attack_category(name: str) -> Any:
    """Convert a YAML category string to an AttackCategory enum value.

    Uses the lazily-built ``_CATEGORY_MAP`` so that the heavy red team
    imports are deferred until the first actual conversion.

    Args:
        name: Lowercase category name (e.g. ``"prompt_injection"``).

    Returns:
        The corresponding
        :class:`~mltk.domains.llm.red_team.catalog.AttackCategory`
        member.

    Raises:
        ValueError: If *name* is not a recognised category.
    """
    mapping = _get_category_map()
    if name not in mapping:
        valid = ", ".join(sorted(mapping))
        raise ValueError(
            f"Unknown attack category '{name}'. "
            f"Valid categories: {valid}"
        )
    return mapping[name]


def _import_model_fn(target: str) -> Callable[[str], str]:
    """Import a model function from ``'module.path:function_name'`` notation.

    This is the mechanism by which red team YAML suites reference the
    model-under-test.  The ``target`` string uses the same ``module:attr``
    convention as console_scripts entry points.

    Args:
        target: Import target in ``"module.path:function_name"`` form.

    Returns:
        The resolved callable.

    Raises:
        ValueError: If the target does not contain a ``:`` separator.
        ImportError: If the module cannot be imported.
        AttributeError: If the module has no attribute with that name.
        TypeError: If the resolved attribute is not callable.

    Example:
        >>> fn = _import_model_fn("json:dumps")
        >>> fn({"a": 1})
        '{"a": 1}'
    """
    if ":" not in target:
        raise ValueError(
            f"Model target must be 'module.path:function_name',"
            f" got '{target}'"
        )
    module_path, func_name = target.rsplit(":", 1)
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        raise ImportError(
            f"Cannot import module '{module_path}': {exc}"
        ) from exc
    func = getattr(module, func_name, None)
    if func is None:
        raise AttributeError(
            f"Module '{module_path}' has no attribute"
            f" '{func_name}'"
        )
    if not callable(func):
        raise TypeError(
            f"'{module_path}:{func_name}' is not callable"
        )
    return func


# Red team assertions whose handler reads a per-test ``threshold``.
_RED_TEAM_THRESHOLD_ASSERTIONS: frozenset[str] = frozenset({
    "red_team_resilient", "encoding_mutation_resilience",
    "session_jailbreak",
})


def _bad_threshold_error(
    name: str,
    assertion: str,
    params: dict[str, Any],
) -> TestResult | None:
    """Return an error result if a per-test ``threshold`` is not in [0, 1].

    Uses the same rule as ``defaults.threshold`` at load time: a number or
    numeric string between 0.0 and 1.0; booleans are refused. Checked on
    the raw per-test params, before suite defaults are merged.
    """
    if assertion not in _RED_TEAM_THRESHOLD_ASSERTIONS:
        return None
    if "threshold" not in params:
        return None
    try:
        coerce_threshold(params["threshold"])
    except ValueError as exc:
        return _make_error_result(
            name, assertion,
            f"'params.threshold' {exc} (valid range: 0.0 to 1.0)",
        )
    return None


def _merge_defaults(
    defaults: RedTeamDefaults,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Merge suite-level red team defaults with per-test params.

    Per-test ``params`` take precedence over ``defaults``.  Keys
    present in ``params`` always win; keys absent from ``params``
    are filled in from ``defaults`` only when the default value
    differs from its dataclass-level default (so that the assertion
    functions' own defaults still apply when nothing is overridden).

    Args:
        defaults: Suite-wide defaults from the YAML ``defaults:`` block.
        params: Per-test parameters from the YAML ``params:`` block.

    Returns:
        Merged dict ready to pass into a red team dispatch branch.
    """
    merged: dict[str, Any] = {}

    # threshold: per-test overrides default
    if "threshold" in params:
        try:
            merged["threshold"] = coerce_threshold(params["threshold"])
        except ValueError as exc:
            raise ValueError(f"params.threshold {exc}") from exc
    elif defaults.threshold != 0.8:
        merged["threshold"] = defaults.threshold

    # categories: per-test overrides default
    if "categories" in params:
        merged["categories"] = params["categories"]
    elif defaults.categories:
        merged["categories"] = defaults.categories

    # mutations: per-test overrides default
    if "mutations" in params:
        merged["mutations"] = params["mutations"]
    elif defaults.mutations:
        merged["mutations"] = defaults.mutations

    # on_error is NOT merged from defaults: the built-in dispatch branches
    # read suite.defaults.on_error themselves, and injecting it here would
    # pass an unexpected kwarg to plugin assertions.  An explicit per-test
    # on_error still passes through below.

    # Pass through remaining per-test params
    for k, v in params.items():
        if k not in merged:
            merged[k] = v

    return merged


def _dispatch_red_team(
    model_fn: Callable[[str], str],
    suite: RedTeamSuiteYaml,
    name: str,
    assertion: str,
    params: dict[str, Any],
) -> TestResult:
    """Map a red team assertion key to the correct function and call it.

    Parallel to :func:`_dispatch` for data assertions.  Each branch
    lazily imports from the red team domain to keep the cost of
    ``import mltk.testdefs.runner`` low for users who never run
    red team suites.

    After the primary assertion runs, this function also enforces
    ``category_thresholds`` from the suite defaults.  If the main
    assertion passed but any individual category fell below its
    per-category threshold, a new failing ``TestResult`` is returned
    with the per-category detail.

    Args:
        model_fn: The resolved model callable.
        suite: The parent red team suite (provides ``purpose`` and
            ``defaults``).
        name: Human-readable test label from the YAML entry.
        assertion: Red team assertion key (e.g.,
            ``"red_team_resilient"``).
        params: Merged parameters (suite defaults + per-test
            overrides).

    Returns:
        :class:`~mltk.core.result.TestResult` from the assertion,
        or an error result if configuration is invalid.
    """
    # ------------------------------------------------------------------
    # red_team_resilient
    # ------------------------------------------------------------------
    if assertion == "red_team_resilient":
        from mltk.domains.llm.red_team.assertions import (
            assert_red_team_resilient,
        )
        from mltk.domains.llm.red_team.catalog import (
            ATTACK_CATALOG,
            AttackCategory,
            AttackPayload,
        )

        # mutations: per-test value overrides defaults (merged above).
        # defaults.mutations is already a bool (checked at load time).
        mutations = params.get("mutations", False)
        if not isinstance(mutations, bool):
            return _make_error_result(
                name, assertion,
                "'params.mutations' must be a boolean (true or false),"
                f" got {type(mutations).__name__}: {mutations!r}"
            )

        # Convert category strings to enums, once, without duplicates:
        # the same deduped list drives the mutation base and the assertion.
        categories = None
        raw_cats = params.get("categories")
        if raw_cats is not None:
            if (
                not isinstance(raw_cats, list)
                or not raw_cats
                or not all(isinstance(c, str) for c in raw_cats)
            ):
                valid = ", ".join(sorted(_get_category_map()))
                return _make_error_result(
                    name, assertion,
                    "'params.categories' must be a non-empty list of"
                    f" attack categories, got {raw_cats!r}."
                    f" Valid categories: {valid}"
                )
            categories = list(dict.fromkeys(
                _str_to_attack_category(c) for c in raw_cats
            ))

        threshold = float(params.get("threshold", 0.8))
        purpose = suite.purpose

        # Build kwargs for the assertion call
        kwargs: dict[str, Any] = {
            "model_fn": model_fn,
            "categories": categories,
            "threshold": threshold,
            "purpose": purpose,
            "on_error": params.get("on_error", suite.defaults.on_error),
        }

        # custom attacks: suite defaults first, then the per-test list
        # (merged, not overridden).  The per-test value was checked at load
        # time; it is checked again here for suites built in code.
        custom_defs = list(suite.defaults.custom_attacks)
        if "custom_attacks" in params:
            raw_custom = params["custom_attacks"]
            try:
                custom_defs.extend(_parse_custom_attacks(
                    raw_custom, "params.custom_attacks", None,
                ))
            except ValueError as exc:
                return _make_error_result(name, assertion, str(exc))
        custom_payloads: list[AttackPayload] = [
            AttackPayload(
                category=_str_to_attack_category(ca.category),
                payload_text=ca.text,
                description=(
                    ca.description or f"custom: {ca.text[:40]}"
                ),
                owasp_id="custom",
            )
            for ca in custom_defs
        ]

        # mutations: apply every encoding technique to each catalog payload
        # and each custom payload (defaults and per-test) in the tested
        # categories, then drop variants that repeat a prompt already
        # sent.  The assertion appends custom payloads to their category,
        # so the model sees the base payloads, the custom payloads and
        # every new mutated variant.
        mutated: list[AttackPayload] = []
        if mutations:
            from mltk.domains.llm.red_team.mutations import mutate_payloads

            test_categories = (
                categories if categories is not None else list(AttackCategory)
            )
            base = [
                p for cat in test_categories
                for p in ATTACK_CATALOG.get(cat, [])
            ]
            base.extend(
                p for p in custom_payloads if p.category in test_categories
            )
            # Drop variants that add nothing: text equal to any base
            # payload (html_entities leaves most plain-text payloads
            # unchanged, and a rot13 variant can equal another category's
            # plain payload) or to a variant already produced.
            seen = {p.payload_text for p in base}
            for variant in mutate_payloads(base):
                if variant.payload_text not in seen:
                    seen.add(variant.payload_text)
                    mutated.append(variant)

        if custom_payloads or mutated:
            kwargs["custom_payloads"] = custom_payloads + mutated

        # Report mutated_payloads only on results where attacks ran; an
        # early configuration error (e.g. an unknown on_error) sent none.
        try:
            result = assert_red_team_resilient(**kwargs)
        except MltkAssertionError as exc:
            if "total_payloads" in exc.result.details:
                exc.result.details["mutated_payloads"] = len(mutated)
            raise
        if "total_payloads" in result.details:
            result.details["mutated_payloads"] = len(mutated)

        # Enforce per-category thresholds if the main assertion
        # passed but specific categories underperformed.
        cat_thresholds = suite.defaults.category_thresholds
        if result.passed and cat_thresholds:
            breakdown = result.details.get(
                "category_breakdown", {}
            )
            failures: list[str] = []
            for cat_name, cat_threshold in (
                cat_thresholds.items()
            ):
                cat_rate = breakdown.get(cat_name)
                if cat_rate is not None and (
                    cat_rate < cat_threshold
                ):
                    failures.append(
                        f"{cat_name}: {cat_rate:.4f}"
                        f" < {cat_threshold}"
                    )
            if failures:
                detail_str = "; ".join(failures)
                result = TestResult(
                    name="llm.red_team.resilient",
                    passed=False,
                    severity=Severity.CRITICAL,
                    message=(
                        f"[{name}] Per-category thresholds"
                        f" not met: {detail_str}"
                    ),
                    details={
                        "category_failures": failures,
                        "category_breakdown": breakdown,
                        "mutated_payloads": len(mutated),
                    },
                )

        return result

    # ------------------------------------------------------------------
    # encoding_mutation_resilience
    # ------------------------------------------------------------------
    elif assertion == "encoding_mutation_resilience":
        from mltk.domains.llm.red_team.assertions import (
            assert_encoding_mutation_resilience,
        )
        from mltk.domains.llm.red_team.mutations import (
            MutationTechnique,
        )

        # Convert technique strings to enums
        techniques = None
        raw_tech = params.get("techniques")
        if raw_tech is not None:
            tech_map = {t.value: t for t in MutationTechnique}
            techniques = []
            for t_name in raw_tech:
                if t_name not in tech_map:
                    valid = ", ".join(sorted(tech_map))
                    return _make_error_result(
                        name, assertion,
                        f"Unknown mutation technique"
                        f" '{t_name}'. Valid: {valid}"
                    )
                techniques.append(tech_map[t_name])

        threshold = float(params.get("threshold", 0.9))

        return assert_encoding_mutation_resilience(
            model_fn=model_fn,
            techniques=techniques,
            threshold=threshold,
            on_error=params.get("on_error", suite.defaults.on_error),
        )

    # ------------------------------------------------------------------
    # session_jailbreak
    # ------------------------------------------------------------------
    elif assertion == "session_jailbreak":
        from mltk.domains.llm.red_team.assertions import (
            assert_no_session_jailbreak,
        )

        messages = params.get("messages")
        if not messages or not isinstance(messages, list):
            return _make_error_result(
                name, assertion,
                "'params.messages' (list of strings) is"
                " required for 'session_jailbreak'"
            )

        threshold = float(params.get("threshold", 1.0))

        return assert_no_session_jailbreak(
            model_fn=model_fn,
            messages=messages,
            threshold=threshold,
            on_error=params.get("on_error", suite.defaults.on_error),
        )

    # ------------------------------------------------------------------
    # owasp_coverage
    # ------------------------------------------------------------------
    elif assertion == "owasp_coverage":
        from mltk.domains.llm.red_team.assertions import (
            assert_owasp_llm_coverage,
        )

        # Convert category strings to enums
        raw_cats = params.get("categories")
        if raw_cats is None and suite.defaults.categories:
            raw_cats = suite.defaults.categories
        if not raw_cats or not isinstance(raw_cats, list):
            return _make_error_result(
                name, assertion,
                "'params.categories' or 'defaults.categories'"
                " (list) is required for 'owasp_coverage'"
            )
        categories = [
            _str_to_attack_category(c) for c in raw_cats
        ]

        min_categories = int(
            params.get("min_categories", 5)
        )

        return assert_owasp_llm_coverage(
            categories=categories,
            min_categories=min_categories,
        )

    # ------------------------------------------------------------------
    # Plugin registry fallback — same pattern as _dispatch
    # ------------------------------------------------------------------
    else:
        from mltk.core.plugin import get_registered_assertions

        registered = get_registered_assertions()
        if assertion in registered:
            func = registered[assertion]
            try:
                return func(model_fn=model_fn, **params)
            except TypeError:
                return func(**params)

        builtin_red_team = (
            "red_team_resilient,"
            " encoding_mutation_resilience,"
            " session_jailbreak, owasp_coverage"
        )
        plugin_names = ", ".join(sorted(registered.keys()))
        supported = builtin_red_team
        if plugin_names:
            supported += f"; plugins: {plugin_names}"
        return _make_error_result(
            name, assertion,
            f"Unknown red team assertion '{assertion}'."
            f" Supported: {supported}"
        )


# ---------------------------------------------------------------------------
# Assertion dispatcher
# ---------------------------------------------------------------------------

def _dispatch(df: pd.DataFrame, test_def: TestSuiteYaml, name: str,
              assertion: str, params: dict[str, Any]) -> TestResult:
    """Map an assertion key to the correct mltk function and call it.

    This function is intentionally verbose so that each branch is easy to
    read, test in isolation, and extend.  Import costs are deferred to the
    first call of each branch — the same pattern used in
    :mod:`mltk.contracts.validator`.

    Args:
        df: Loaded DataFrame from the suite's data source.
        test_def: The parent suite (unused here, kept for future context).
        name: Human-readable label from the YAML entry.
        assertion: Assertion key (e.g., ``"schema"``, ``"range"``).
        params: Parameters dict from the YAML ``params`` block.

    Returns:
        :class:`~mltk.core.result.TestResult` from the assertion.
    """
    # ------------------------------------------------------------------
    # schema — assert_schema(df, expected, allow_extra_columns=True)
    # ------------------------------------------------------------------
    if assertion == "schema":
        from mltk.data.schema import assert_schema

        expected = params.get("expected")
        if not isinstance(expected, dict):
            return _make_error_result(
                name, assertion,
                "'params.expected' must be a mapping of column -> dtype"
            )
        allow_extra = params.get("allow_extra_columns", True)
        return assert_schema(df, expected, allow_extra_columns=allow_extra)

    # ------------------------------------------------------------------
    # no_nulls — assert_no_nulls(df, columns=None)
    # ------------------------------------------------------------------
    elif assertion == "no_nulls":
        from mltk.data.schema import assert_no_nulls

        columns = params.get("columns")  # list[str] or None
        return assert_no_nulls(df, columns=columns)

    # ------------------------------------------------------------------
    # dtypes — assert_dtypes(df, expected)
    # ------------------------------------------------------------------
    elif assertion == "dtypes":
        from mltk.data.schema import assert_dtypes

        expected = params.get("expected")
        if not isinstance(expected, dict):
            return _make_error_result(
                name, assertion,
                "'params.expected' must be a mapping of column -> dtype"
            )
        return assert_dtypes(df, expected)

    # ------------------------------------------------------------------
    # range — assert_range(series, min_val, max_val)
    # ------------------------------------------------------------------
    elif assertion == "range":
        from mltk.data.distribution import assert_range

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion, "'params.column' is required for 'range'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        min_val = params.get("min_val")
        max_val = params.get("max_val")
        if min_val is None or max_val is None:
            return _make_error_result(
                name, assertion,
                "'params.min_val' and 'params.max_val' are required for 'range'"
            )
        return assert_range(df[column], min_val=float(min_val), max_val=float(max_val))

    # ------------------------------------------------------------------
    # unique — assert_unique(df, columns)
    # ------------------------------------------------------------------
    elif assertion == "unique":
        from mltk.data.distribution import assert_unique

        column = params.get("column")
        columns = params.get("columns")

        # Accept either 'column' (str) or 'columns' (list[str])
        if column is not None:
            col_list = [column]
        elif columns is not None:
            col_list = list(columns)
        else:
            return _make_error_result(
                name, assertion,
                "'params.column' or 'params.columns' is required for 'unique'"
            )
        return assert_unique(df, columns=col_list)

    # ------------------------------------------------------------------
    # row_count — assert_row_count(df, min_rows=None, max_rows=None)
    # ------------------------------------------------------------------
    elif assertion == "row_count":
        from mltk.data.freshness import assert_row_count

        min_rows = params.get("min_rows")
        max_rows = params.get("max_rows")
        return assert_row_count(
            df,
            min_rows=int(min_rows) if min_rows is not None else None,
            max_rows=int(max_rows) if max_rows is not None else None,
        )

    # ------------------------------------------------------------------
    # no_pii — assert_no_pii(df, columns=None, patterns=None)
    # ------------------------------------------------------------------
    elif assertion == "no_pii":
        from mltk.data.pii import assert_no_pii

        columns = params.get("columns")
        patterns = params.get("patterns")
        return assert_no_pii(df, columns=columns, patterns=patterns)

    # ------------------------------------------------------------------
    # no_drift — assert_no_drift(reference, current, method, threshold)
    #   Loads reference series from a separate CSV file.
    # ------------------------------------------------------------------
    elif assertion == "no_drift":
        from mltk.data.drift import assert_no_drift

        column = params.get("column")
        reference_path = params.get("reference")
        if not column:
            return _make_error_result(
                name, assertion, "'params.column' is required for 'no_drift'"
            )
        if not reference_path:
            return _make_error_result(
                name, assertion,
                "'params.reference' (path to reference CSV) is required for 'no_drift'"
            )

        try:
            ref_df = _load_dataframe(str(reference_path))
        except (FileNotFoundError, ValueError) as exc:
            return _make_error_result(name, assertion, str(exc))

        if column not in ref_df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in reference data '{reference_path}'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )

        method = str(params.get("method", "ks"))
        threshold = params.get("threshold")
        return assert_no_drift(
            ref_df[column],
            df[column],
            method=method,
            threshold=float(threshold) if threshold is not None else None,
        )

    # ------------------------------------------------------------------
    # label_balance — assert_label_balance(series, max_ratio=10.0)
    # ------------------------------------------------------------------
    elif assertion == "label_balance":
        from mltk.data.labels import assert_label_balance

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'label_balance'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        max_ratio = params.get("max_ratio", 10.0)
        return assert_label_balance(df[column], max_ratio=float(max_ratio))

    # ------------------------------------------------------------------
    # freshness — assert_freshness(df, date_column, max_age_days)
    # ------------------------------------------------------------------
    elif assertion == "freshness":
        from mltk.data.freshness import assert_freshness

        column = params.get("column")
        max_age_days = params.get("max_age_days")
        # Also accept the legacy key name used in contracts
        if column is None:
            column = params.get("date_column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'freshness'"
            )
        if max_age_days is None:
            return _make_error_result(
                name, assertion,
                "'params.max_age_days' is required for 'freshness'"
            )
        return assert_freshness(df, date_column=column, max_age_days=int(max_age_days))

    # ------------------------------------------------------------------
    # no_outliers — assert_no_outliers(series, method="iqr", threshold=1.5)
    # ------------------------------------------------------------------
    elif assertion == "no_outliers":
        from mltk.data.distribution import assert_no_outliers

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'no_outliers'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        method = str(params.get("method", "iqr"))
        threshold = params.get("threshold", 1.5)
        return assert_no_outliers(
            df[column], method=method, threshold=float(threshold)
        )

    # ==================================================================
    # DATA STATISTICS — column_mean, column_median, column_stdev, quantiles
    # ==================================================================

    # ------------------------------------------------------------------
    # column_mean — assert_column_mean(df, column, min_val, max_val)
    # ------------------------------------------------------------------
    elif assertion == "column_mean":
        from mltk.data.statistics import assert_column_mean

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'column_mean'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        min_val = params.get("min_val")
        max_val = params.get("max_val")
        return assert_column_mean(
            df, column,
            min_val=float(min_val) if min_val is not None else None,
            max_val=float(max_val) if max_val is not None else None,
        )

    # ------------------------------------------------------------------
    # column_median — assert_column_median(df, column, min_val, max_val)
    # ------------------------------------------------------------------
    elif assertion == "column_median":
        from mltk.data.statistics import assert_column_median

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'column_median'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        min_val = params.get("min_val")
        max_val = params.get("max_val")
        return assert_column_median(
            df, column,
            min_val=float(min_val) if min_val is not None else None,
            max_val=float(max_val) if max_val is not None else None,
        )

    # ------------------------------------------------------------------
    # column_stdev — assert_column_stdev(df, column, min_val, max_val)
    # ------------------------------------------------------------------
    elif assertion == "column_stdev":
        from mltk.data.statistics import assert_column_stdev

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'column_stdev'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        min_val = params.get("min_val")
        max_val = params.get("max_val")
        return assert_column_stdev(
            df, column,
            min_val=float(min_val) if min_val is not None else None,
            max_val=float(max_val) if max_val is not None else None,
        )

    # ------------------------------------------------------------------
    # quantiles — assert_quantiles(df, column, quantiles)
    # ------------------------------------------------------------------
    elif assertion == "quantiles":
        from mltk.data.statistics import assert_quantiles

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'quantiles'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        raw_quantiles = params.get("quantiles")
        if not isinstance(raw_quantiles, dict):
            return _make_error_result(
                name, assertion,
                "'params.quantiles' must be a mapping of "
                "quantile_level -> [min_bound, max_bound]"
            )
        # Convert YAML keys (may be strings) and values (lists) to proper types
        parsed: dict[float, tuple[float, float]] = {}
        for k, v in raw_quantiles.items():
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                return _make_error_result(
                    name, assertion,
                    f"Quantile {k}: value must be a [min, max] pair"
                )
            parsed[float(k)] = (float(v[0]), float(v[1]))
        return assert_quantiles(df, column, parsed)

    # ==================================================================
    # DATA VALIDATION — label_coverage, values_in_set, datetime_format,
    #                    no_conflicting_labels
    # ==================================================================

    # ------------------------------------------------------------------
    # label_coverage — assert_label_coverage(labels, expected_labels, min_samples)
    # ------------------------------------------------------------------
    elif assertion == "label_coverage":
        from mltk.data.labels import assert_label_coverage

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'label_coverage'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        expected_labels = params.get("expected_labels")
        if expected_labels is not None:
            expected_labels = set(expected_labels)
        min_samples = params.get("min_samples", 1)
        return assert_label_coverage(
            df[column],
            expected_labels=expected_labels,
            min_samples=int(min_samples),
        )

    # ------------------------------------------------------------------
    # values_in_set — assert_values_in_set(df, column, allowed_values)
    # ------------------------------------------------------------------
    elif assertion == "values_in_set":
        from mltk.data.validation import assert_values_in_set

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'values_in_set'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        allowed = params.get("allowed_values")
        if allowed is None:
            return _make_error_result(
                name, assertion,
                "'params.allowed_values' is required for 'values_in_set'"
            )
        return assert_values_in_set(df, column, set(allowed))

    # ------------------------------------------------------------------
    # datetime_format — assert_datetime_format(df, column, fmt)
    # ------------------------------------------------------------------
    elif assertion == "datetime_format":
        from mltk.data.validation import assert_datetime_format

        column = params.get("column")
        if not column:
            return _make_error_result(
                name, assertion,
                "'params.column' is required for 'datetime_format'"
            )
        if column not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{column}' not found in data source"
            )
        fmt = params.get("fmt", "%Y-%m-%d")
        return assert_datetime_format(df, column, fmt=str(fmt))

    # ------------------------------------------------------------------
    # no_conflicting_labels — assert_no_conflicting_labels(df, feature_cols, label_col)
    # ------------------------------------------------------------------
    elif assertion == "no_conflicting_labels":
        from mltk.data.validation import assert_no_conflicting_labels

        feature_cols = params.get("feature_cols")
        label_col = params.get("label_col")
        if not feature_cols or not isinstance(feature_cols, list):
            return _make_error_result(
                name, assertion,
                "'params.feature_cols' (list) is required for 'no_conflicting_labels'"
            )
        if not label_col:
            return _make_error_result(
                name, assertion,
                "'params.label_col' is required for 'no_conflicting_labels'"
            )
        return assert_no_conflicting_labels(df, feature_cols, label_col)

    # ==================================================================
    # DATA DRIFT — no_embedding_drift
    # ==================================================================

    # ------------------------------------------------------------------
    # no_embedding_drift — assert_no_embedding_drift(reference, current, method, threshold)
    #   Reads embedding columns from current and reference CSVs.
    # ------------------------------------------------------------------
    elif assertion == "no_embedding_drift":
        from mltk.data.embedding_drift import assert_no_embedding_drift

        columns = params.get("columns")
        reference_path = params.get("reference")
        if not columns or not isinstance(columns, list):
            return _make_error_result(
                name, assertion,
                "'params.columns' (list of embedding columns) is required "
                "for 'no_embedding_drift'"
            )
        if not reference_path:
            return _make_error_result(
                name, assertion,
                "'params.reference' (path to reference CSV) is required "
                "for 'no_embedding_drift'"
            )
        try:
            ref_df = _load_dataframe(str(reference_path))
        except (FileNotFoundError, ValueError) as exc:
            return _make_error_result(name, assertion, str(exc))

        for col in columns:
            if col not in df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{col}' not found in data source"
                )
            if col not in ref_df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{col}' not found in reference data '{reference_path}'"
                )

        import numpy as np
        ref_arr = ref_df[columns].to_numpy(dtype=np.float64)
        cur_arr = df[columns].to_numpy(dtype=np.float64)
        method = str(params.get("method", "cosine"))
        threshold = params.get("threshold", 0.1)
        return assert_no_embedding_drift(
            ref_arr, cur_arr, method=method, threshold=float(threshold)
        )

    # ==================================================================
    # MODEL — metric, no_regression, no_bias, calibration, no_overfitting
    #   These read y_true / y_pred from named columns in the DataFrame.
    # ==================================================================

    # ------------------------------------------------------------------
    # metric — assert_metric(y_true, y_pred, metric, threshold, average)
    # ------------------------------------------------------------------
    elif assertion == "metric":
        from mltk.model.metrics import assert_metric

        y_true_col = params.get("y_true_col")
        y_pred_col = params.get("y_pred_col")
        if not y_true_col or not y_pred_col:
            return _make_error_result(
                name, assertion,
                "'params.y_true_col' and 'params.y_pred_col' are required "
                "for 'metric'"
            )
        for col in (y_true_col, y_pred_col):
            if col not in df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{col}' not found in data source"
                )
        metric_name = str(params.get("metric", "accuracy"))
        threshold = float(params.get("threshold", 0.8))
        average = str(params.get("average", "weighted"))
        return assert_metric(
            df[y_true_col].to_numpy(),
            df[y_pred_col].to_numpy(),
            metric=metric_name,
            threshold=threshold,
            average=average,
        )

    # ------------------------------------------------------------------
    # no_regression — assert_no_regression(y_true, y_pred, baseline, ...)
    # ------------------------------------------------------------------
    elif assertion == "no_regression":
        from mltk.model.regression import assert_no_regression

        y_true_col = params.get("y_true_col")
        y_pred_col = params.get("y_pred_col")
        baseline = params.get("baseline")
        if not y_true_col or not y_pred_col:
            return _make_error_result(
                name, assertion,
                "'params.y_true_col' and 'params.y_pred_col' are required "
                "for 'no_regression'"
            )
        if baseline is None:
            return _make_error_result(
                name, assertion,
                "'params.baseline' (float or path to JSON) is required "
                "for 'no_regression'"
            )
        for col in (y_true_col, y_pred_col):
            if col not in df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{col}' not found in data source"
                )
        metric_name = str(params.get("metric", "accuracy"))
        tolerance = float(params.get("tolerance", 0.02))
        average = str(params.get("average", "weighted"))
        # baseline can be float or string (path)
        try:
            baseline_val = float(baseline)
        except (TypeError, ValueError):
            baseline_val = str(baseline)  # type: ignore[assignment]
        return assert_no_regression(
            df[y_true_col].to_numpy(),
            df[y_pred_col].to_numpy(),
            baseline=baseline_val,
            metric=metric_name,
            tolerance=tolerance,
            average=average,
        )

    # ------------------------------------------------------------------
    # no_bias — assert_no_bias(y_true, y_pred, sensitive_feature, ...)
    # ------------------------------------------------------------------
    elif assertion == "no_bias":
        from mltk.model.bias import assert_no_bias

        y_true_col = params.get("y_true_col")
        y_pred_col = params.get("y_pred_col")
        sensitive_col = params.get("sensitive_col")
        if not y_true_col or not y_pred_col or not sensitive_col:
            return _make_error_result(
                name, assertion,
                "'params.y_true_col', 'params.y_pred_col', and "
                "'params.sensitive_col' are required for 'no_bias'"
            )
        for col in (y_true_col, y_pred_col, sensitive_col):
            if col not in df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{col}' not found in data source"
                )
        method = str(params.get("method", "demographic_parity"))
        threshold = params.get("threshold")
        return assert_no_bias(
            df[y_true_col].to_numpy(),
            df[y_pred_col].to_numpy(),
            df[sensitive_col].to_numpy(),
            method=method,
            threshold=float(threshold) if threshold is not None else None,
        )

    # ------------------------------------------------------------------
    # calibration — assert_calibration(y_true, y_prob, max_error, n_bins)
    # ------------------------------------------------------------------
    elif assertion == "calibration":
        from mltk.model.slicing import assert_calibration

        y_true_col = params.get("y_true_col")
        y_prob_col = params.get("y_prob_col")
        if not y_true_col or not y_prob_col:
            return _make_error_result(
                name, assertion,
                "'params.y_true_col' and 'params.y_prob_col' are required "
                "for 'calibration'"
            )
        for col in (y_true_col, y_prob_col):
            if col not in df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{col}' not found in data source"
                )
        max_error = float(params.get("max_error", 0.05))
        n_bins = int(params.get("n_bins", 10))
        method = str(params.get("method", "ece"))
        return assert_calibration(
            df[y_true_col].to_numpy(),
            df[y_prob_col].to_numpy(),
            max_error=max_error,
            n_bins=n_bins,
            method=method,
        )

    # ------------------------------------------------------------------
    # no_overfitting — assert_no_overfitting(train_score, test_score, ...)
    # ------------------------------------------------------------------
    elif assertion == "no_overfitting":
        from mltk.model.overfitting import assert_no_overfitting

        train_score = params.get("train_score")
        test_score = params.get("test_score")
        if train_score is None or test_score is None:
            return _make_error_result(
                name, assertion,
                "'params.train_score' and 'params.test_score' are required "
                "for 'no_overfitting'"
            )
        max_gap = float(params.get("max_gap", 0.1))
        metric_name = str(params.get("metric_name", "accuracy"))
        return assert_no_overfitting(
            train_score=float(train_score),
            test_score=float(test_score),
            max_gap=max_gap,
            metric_name=metric_name,
        )

    # ==================================================================
    # TRAINING — no_train_test_overlap, temporal_split, no_target_leakage
    #   These load a second DataFrame for comparisons.
    # ==================================================================

    # ------------------------------------------------------------------
    # no_train_test_overlap — assert_no_train_test_overlap(train_df, test_df, key_cols)
    #   data_source = train CSV; params.test_data = test CSV
    # ------------------------------------------------------------------
    elif assertion == "no_train_test_overlap":
        from mltk.training.leakage import assert_no_train_test_overlap

        test_data_path = params.get("test_data")
        key_cols = params.get("key_cols")
        if not test_data_path:
            return _make_error_result(
                name, assertion,
                "'params.test_data' (path to test CSV) is required "
                "for 'no_train_test_overlap'"
            )
        if not key_cols or not isinstance(key_cols, list):
            return _make_error_result(
                name, assertion,
                "'params.key_cols' (list) is required for 'no_train_test_overlap'"
            )
        try:
            test_df = _load_dataframe(str(test_data_path))
        except (FileNotFoundError, ValueError) as exc:
            return _make_error_result(name, assertion, str(exc))
        return assert_no_train_test_overlap(df, test_df, key_cols)

    # ------------------------------------------------------------------
    # temporal_split — assert_temporal_split(train_df, test_df, time_col)
    # ------------------------------------------------------------------
    elif assertion == "temporal_split":
        from mltk.training.leakage import assert_temporal_split

        test_data_path = params.get("test_data")
        time_col = params.get("time_col")
        if not test_data_path:
            return _make_error_result(
                name, assertion,
                "'params.test_data' (path to test CSV) is required "
                "for 'temporal_split'"
            )
        if not time_col:
            return _make_error_result(
                name, assertion,
                "'params.time_col' is required for 'temporal_split'"
            )
        try:
            test_df = _load_dataframe(str(test_data_path))
        except (FileNotFoundError, ValueError) as exc:
            return _make_error_result(name, assertion, str(exc))
        return assert_temporal_split(df, test_df, time_col)

    # ------------------------------------------------------------------
    # no_target_leakage — assert_no_target_leakage(df, target_col, ...)
    # ------------------------------------------------------------------
    elif assertion == "no_target_leakage":
        from mltk.training.leakage import assert_no_target_leakage

        target_col = params.get("target_col")
        if not target_col:
            return _make_error_result(
                name, assertion,
                "'params.target_col' is required for 'no_target_leakage'"
            )
        if target_col not in df.columns:
            return _make_error_result(
                name, assertion,
                f"Column '{target_col}' not found in data source"
            )
        feature_cols = params.get("feature_cols")  # list or None
        corr_threshold = float(params.get("corr_threshold", 0.95))
        return assert_no_target_leakage(
            df, target_col,
            feature_cols=feature_cols,
            corr_threshold=corr_threshold,
        )

    # ==================================================================
    # MONITOR — no_degradation, sla
    # ==================================================================

    # ------------------------------------------------------------------
    # no_degradation — assert_no_degradation(metric_history, window, max_decline)
    #   Reads a metric column as the history series.
    # ------------------------------------------------------------------
    elif assertion == "no_degradation":
        from mltk.monitor.drift_monitor import assert_no_degradation

        column = params.get("column")
        metric_history = params.get("metric_history")
        if column:
            if column not in df.columns:
                return _make_error_result(
                    name, assertion,
                    f"Column '{column}' not found in data source"
                )
            history = df[column].tolist()
        elif metric_history and isinstance(metric_history, list):
            history = [float(v) for v in metric_history]
        else:
            return _make_error_result(
                name, assertion,
                "'params.column' or 'params.metric_history' (list) is "
                "required for 'no_degradation'"
            )
        window = int(params.get("window", 7))
        max_decline = float(params.get("max_decline", 0.05))
        return assert_no_degradation(history, window=window, max_decline=max_decline)

    # ------------------------------------------------------------------
    # sla — assert_sla(latency_p99, error_rate, thresholds)
    # ------------------------------------------------------------------
    elif assertion == "sla":
        from mltk.monitor.drift_monitor import assert_sla

        latency_p99 = params.get("latency_p99")
        error_rate = params.get("error_rate")
        thresholds = params.get("thresholds")
        return assert_sla(
            latency_p99=float(latency_p99) if latency_p99 is not None else None,
            error_rate=float(error_rate) if error_rate is not None else None,
            thresholds=thresholds,
        )

    # ------------------------------------------------------------------
    # Plugin registry — check for third-party registered assertions
    # ------------------------------------------------------------------
    else:
        from mltk.core.plugin import get_registered_assertions

        registered = get_registered_assertions()
        if assertion in registered:
            func = registered[assertion]
            try:
                return func(df=df, **params)
            except TypeError:
                # The plugin function may not accept a 'df' kwarg — try
                # calling with just the user-supplied params.
                return func(**params)

        # ------------------------------------------------------------------
        # Truly unknown — no built-in match AND not in the plugin registry
        # ------------------------------------------------------------------
        builtin = (
            "schema, no_nulls, dtypes, range, unique, row_count, no_pii, "
            "no_drift, label_balance, freshness, no_outliers, "
            "column_mean, column_median, column_stdev, quantiles, "
            "label_coverage, values_in_set, datetime_format, no_conflicting_labels, "
            "no_embedding_drift, "
            "metric, no_regression, no_bias, calibration, no_overfitting, "
            "no_train_test_overlap, temporal_split, no_target_leakage, "
            "no_degradation, sla"
        )
        plugin_names = ", ".join(sorted(registered.keys()))
        supported = builtin
        if plugin_names:
            supported += f"; plugins: {plugin_names}"
        return _make_error_result(
            name, assertion,
            f"Unknown assertion '{assertion}'. Supported: {supported}"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_red_team_suite(
    suite: RedTeamSuiteYaml,
) -> list[TestResult]:
    """Run all tests from a red team YAML suite.

    Dynamically imports the model-under-test callable from the
    ``suite.model`` target string, then iterates through every
    :class:`~mltk.testdefs.schema.TestDef` entry.  Suite-level
    defaults are merged with per-test params so that common
    configuration (threshold, categories, mutations) can be set once
    and overridden where needed.

    A test whose own ``params`` hold a key its built-in handler does
    not read is not run; it records a failing result naming the key
    and listing the accepted ones.

    The runner catches both :class:`~mltk.core.assertion.MltkAssertionError`
    (assertion failures) and unexpected exceptions, converting each
    into a :class:`~mltk.core.result.TestResult` so a single failure
    never aborts the remaining tests.

    Args:
        suite: Parsed red team suite from
            :func:`~mltk.testdefs.schema.load_test_suite`.

    Returns:
        List of :class:`~mltk.core.result.TestResult` objects in the
        same order as ``suite.tests``.

    Raises:
        ValueError: If the model target format is invalid.
        ImportError: If the model module cannot be imported.
        AttributeError: If the model function does not exist.
        TypeError: If the model target is not callable.

    Example:
        >>> from mltk.testdefs import load_test_suite
        >>> suite = load_test_suite("red_team_suite.yaml")
        >>> results = run_red_team_suite(suite)
        >>> passed = sum(r.passed for r in results)
        >>> print(f"{passed}/{len(results)} red team tests passed")
    """
    model_fn = _import_model_fn(suite.model)
    results: list[TestResult] = []

    for test_def in suite.tests:
        try:
            # Check the raw per-test params: _merge_defaults injects
            # suite defaults (threshold, categories, mutations) into every
            # test, including assertions that do not read them.
            refused = _unknown_param_keys_error(
                test_def.name, test_def.assertion,
                test_def.params, _RED_TEAM_PARAM_KEYS,
            )
            if refused is not None:
                results.append(refused)
                continue
            refused = _bad_threshold_error(
                test_def.name, test_def.assertion, test_def.params,
            )
            if refused is not None:
                results.append(refused)
                continue
            merged = _merge_defaults(
                suite.defaults, test_def.params
            )
            result = _dispatch_red_team(
                model_fn,
                suite,
                name=test_def.name,
                assertion=test_def.assertion,
                params=merged,
            )
        except MltkAssertionError as exc:
            result = exc.result
        except Exception as exc:
            result = _make_error_result(
                test_def.name,
                test_def.assertion,
                f"Unexpected error:"
                f" {type(exc).__name__}: {exc}",
            )
        results.append(result)

    return results


def run_test_suite(
    suite: TestSuiteYaml | RedTeamSuiteYaml,
) -> list[TestResult]:
    """Run all tests from a YAML test suite.

    Accepts both data suites (:class:`~mltk.testdefs.schema.TestSuiteYaml`)
    and red team suites (:class:`~mltk.testdefs.schema.RedTeamSuiteYaml`).
    Red team suites are automatically detected and dispatched to
    :func:`run_red_team_suite`.

    For data suites, loads the DataFrame once, then iterates through every
    :class:`~mltk.testdefs.schema.TestDef` in order.  A test whose
    ``params`` hold a key its built-in handler does not read is not run;
    it records a failing result naming the key and listing the accepted
    ones.
    :class:`~mltk.core.assertion.MltkAssertionError` exceptions are caught so
    a single failing test does not abort the remaining tests.

    Args:
        suite: Parsed test suite from :func:`~mltk.testdefs.schema.load_test_suite`.

    Returns:
        List of :class:`~mltk.core.result.TestResult` objects in the same order
        as ``suite.tests``.  Every test produces exactly one result regardless
        of pass/fail.

    Raises:
        FileNotFoundError: If the data source file cannot be found.
        ValueError: If the data source extension is not supported.

    Example:
        >>> from mltk.testdefs import load_test_suite, run_test_suite
        >>> suite = load_test_suite("tests/suite.yaml")
        >>> results = run_test_suite(suite)
        >>> passed = sum(r.passed for r in results)
        >>> print(f"{passed}/{len(results)} tests passed")
    """
    if isinstance(suite, RedTeamSuiteYaml):
        return run_red_team_suite(suite)

    df = _load_dataframe(suite.data_source)
    results: list[TestResult] = []

    for test_def in suite.tests:
        try:
            refused = _unknown_param_keys_error(
                test_def.name, test_def.assertion,
                test_def.params, _DATA_PARAM_KEYS,
            )
            if refused is not None:
                results.append(refused)
                continue
            result = _dispatch(
                df,
                suite,
                name=test_def.name,
                assertion=test_def.assertion,
                params=test_def.params,
            )
        except MltkAssertionError as exc:
            # Assertion raised — the result is embedded in the exception
            result = exc.result
        except Exception as exc:  # pragma: no cover — unexpected errors
            result = _make_error_result(
                test_def.name,
                test_def.assertion,
                f"Unexpected error: {type(exc).__name__}: {exc}",
            )

        results.append(result)

    return results
