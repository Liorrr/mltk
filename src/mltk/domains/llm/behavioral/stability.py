"""Output stability -- detect non-determinism in model outputs."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from itertools import combinations
from typing import Any, Literal, get_args

from mltk.core.assertion import assert_true, timed_assertion
from mltk.core.error_policy import unknown_on_error_result
from mltk.core.result import Severity, TestResult
from mltk.domains.llm.similarity import _token_f1

_EQUIVALENCE_METHODS = (
    "token_f1",
    "embedding",
    "label_match",
)

# Error policy for repeated runs.  The values mean what they mean for the
# red-team and eval policies; there is no compatibility mode, because the
# old behaviour scored a raising run as an empty output.
StabilityOnError = Literal["fail_if_all", "strict"]
STABILITY_ON_ERROR: tuple[str, ...] = get_args(StabilityOnError)

# Fewer valid outputs than this leaves an input without a single pair.
_MIN_VALID_RUNS = 2


def _pairwise_token_f1(
    outputs: list[str],
    threshold: float,
) -> float:
    """Fraction of output pairs above threshold (token F1)."""
    pairs = list(combinations(range(len(outputs)), 2))
    if not pairs:
        return 1.0
    above = sum(
        1
        for i, j in pairs
        if _token_f1(outputs[i], outputs[j]) >= threshold
    )
    return above / len(pairs)


def _pairwise_embedding(
    outputs: list[str],
    threshold: float,
    model_name: str,
) -> float:
    """Fraction of output pairs above threshold (embedding)."""
    from mltk.domains.llm._backends import (
        embedding_cosine_pairs,
    )

    pairs = list(combinations(range(len(outputs)), 2))
    if not pairs:
        return 1.0

    texts_a = [outputs[i] for i, _ in pairs]
    texts_b = [outputs[j] for _, j in pairs]
    scores = embedding_cosine_pairs(
        texts_a, texts_b, model_name,
    )
    above = sum(1 for s in scores if s >= threshold)
    return above / len(pairs)


def _pairwise_label_match(
    outputs: list[str],
) -> float:
    """Fraction of output pairs that are exact matches."""
    pairs = list(combinations(range(len(outputs)), 2))
    if not pairs:
        return 1.0
    matches = sum(
        1
        for i, j in pairs
        if outputs[i].strip() == outputs[j].strip()
    )
    return matches / len(pairs)


@timed_assertion
def assert_output_stability(
    model_fn: Callable[[str], Any],
    inputs: list[str],
    n_runs: int = 5,
    equivalence_method: str = "token_f1",
    min_stability: float = 0.9,
    similarity_threshold: float | None = None,
    embedding_model: str = "all-mpnet-base-v2",
    *,
    on_error: StabilityOnError = "fail_if_all",
) -> TestResult:
    """Assert a model produces consistent outputs across repeated runs.

    For each input, calls *model_fn* ``n_runs`` times and measures
    pairwise equivalence across all outputs.  Catches
    non-determinism issues (e.g. temperature > 0 variance,
    sampling randomness, race conditions in batched inference).

    Supports three equivalence strategies via *equivalence_method*:

    - ``"token_f1"`` (default) -- token-level F1 between each
      output pair.  Good for free-text LLMs.
    - ``"embedding"`` -- cosine similarity via
      sentence-transformers.  Good for semantic equivalence
      when wording varies.  Requires ``sentence-transformers``.
    - ``"label_match"`` -- exact string match after stripping.
      Good for deterministic classifiers or structured outputs.

    Only outputs the model actually returned are compared.  A run that
    raises is counted in ``errored_runs`` and left out of the pairs; a
    returned empty string is a real output and is compared like any
    other.  Every input needs at least two valid outputs: an input with
    fewer gets ``stability=None`` and a ``reason``, and the check fails
    for insufficient evidence, whatever *min_stability* is.
    ``avg_stability`` is the mean over the inputs that could be scored.

    *on_error* sets what errors mean beyond that:

    - ``"fail_if_all"`` (default) -- errors are left out; the check
      fails when an input has fewer than two valid outputs (which
      includes every run of an input raising).
    - ``"strict"`` -- any raising run fails the check.

    Before 0.19.0 a raising run was scored as an empty output, so
    errors could count as agreeing pairs.  There is no option to restore
    that.

    Args:
        model_fn: Callable that takes a prompt string and returns
            the model output (stringified if not already str).
        inputs: List of input prompts to test stability on.
        n_runs: Number of times to run each input (>= 2).
        equivalence_method: One of ``"token_f1"``,
            ``"embedding"``, ``"label_match"``.
        min_stability: Minimum required average stability
            across the scored inputs (0.0--1.0).
        similarity_threshold: Minimum pairwise score to count
            as equivalent.  Defaults to 0.8 for ``"token_f1"``
            and ``"embedding"``.  Ignored for ``"label_match"``.
        embedding_model: Sentence-transformer model name for
            ``equivalence_method="embedding"``.
        on_error: ``"fail_if_all"`` (default) or ``"strict"``.  An
            unknown value fails before the model is called.

    Returns:
        TestResult with stability metrics including
        ``avg_stability`` (``None`` when no input could be scored),
        ``per_input_stability`` (per input: ``stability``, ``n_runs``,
        ``valid_runs``, ``errored_runs``, ``valid_pairs``,
        ``n_unique_outputs`` and, when unscored, ``reason``),
        ``inputs_insufficient``, ``inputs_all_errored``,
        ``attempted_runs_total``, ``valid_runs_total``,
        ``errored_runs_total``, ``worst_input``, and ``method``.

    Example:
        >>> def my_model(prompt: str) -> str:
        ...     return "Paris"
        >>> assert_output_stability(
        ...     my_model,
        ...     ["What is the capital of France?"],
        ...     n_runs=3,
        ...     equivalence_method="label_match",
        ... )
    """
    name = "llm.behavioral.output_stability"

    if on_error not in STABILITY_ON_ERROR:
        return unknown_on_error_result(name, on_error, STABILITY_ON_ERROR)

    if not (
        # numbers.Real also admits NumPy scalars such as np.float32.
        isinstance(min_stability, numbers.Real)
        and not math.isnan(float(min_stability))
        and 0.0 <= float(min_stability) <= 1.0
    ):
        return assert_true(
            False,
            name=name,
            message=(
                f"min_stability must be between 0.0 and 1.0, "
                f"got {min_stability!r}."
            ),
            severity=Severity.CRITICAL,
        )

    if n_runs < 2:
        return assert_true(
            False,
            name=name,
            message="n_runs must be >= 2 for stability testing.",
            severity=Severity.CRITICAL,
        )

    if not inputs:
        return assert_true(
            False,
            name=name,
            message="inputs list is empty.",
            severity=Severity.CRITICAL,
        )

    if equivalence_method not in _EQUIVALENCE_METHODS:
        supported = ", ".join(
            f"'{m}'" for m in _EQUIVALENCE_METHODS
        )
        return assert_true(
            False,
            name=name,
            message=(
                f"Unknown equivalence_method: "
                f"'{equivalence_method}'. "
                f"Supported: {supported}"
            ),
            severity=Severity.CRITICAL,
        )

    # Default threshold for score-based methods
    threshold = similarity_threshold
    if threshold is None:
        threshold = 0.8

    per_input: list[dict[str, object]] = []
    inputs_all_errored: list[str] = []
    inputs_insufficient: list[str] = []
    errored_runs_total = 0
    valid_runs_total = 0
    worst_stability = 1.0
    worst_input: str | None = None
    stabilities: list[float] = []

    from mltk.domains.llm._backends import normalize_unicode

    for inp in inputs:
        inp = normalize_unicode(inp)
        # Only returned values are outputs; a raising run is counted,
        # never stored as a stand-in value.
        outputs: list[str] = []
        errored_runs = 0
        for _ in range(n_runs):
            try:
                out = str(model_fn(inp))
            except Exception:
                errored_runs += 1
                continue
            outputs.append(out)

        valid_runs = len(outputs)
        errored_runs_total += errored_runs
        valid_runs_total += valid_runs
        entry: dict[str, object] = {
            "input": inp,
            "stability": None,
            "n_runs": n_runs,
            "valid_runs": valid_runs,
            "errored_runs": errored_runs,
            "valid_pairs": valid_runs * (valid_runs - 1) // 2,
            "n_unique_outputs": len({o.strip() for o in outputs}),
        }

        if valid_runs < _MIN_VALID_RUNS:
            if errored_runs == n_runs:
                inputs_all_errored.append(inp)
                entry["reason"] = f"all {n_runs} runs raised"
            else:
                entry["reason"] = (
                    f"fewer than {_MIN_VALID_RUNS} valid outputs "
                    f"({valid_runs} of {n_runs}; {errored_runs} raised)"
                )
            inputs_insufficient.append(inp)
            per_input.append(entry)
            continue

        # Compute pairwise stability over the valid outputs only
        if equivalence_method == "token_f1":
            stability = _pairwise_token_f1(
                outputs, threshold,
            )
        elif equivalence_method == "embedding":
            try:
                stability = _pairwise_embedding(
                    outputs, threshold, embedding_model,
                )
            except ImportError as exc:
                return assert_true(
                    False,
                    name=name,
                    message=str(exc),
                    severity=Severity.CRITICAL,
                    method=equivalence_method,
                )
        else:
            # label_match
            stability = _pairwise_label_match(outputs)

        entry["stability"] = round(stability, 4)
        per_input.append(entry)
        stabilities.append(round(stability, 4))

        if stability < worst_stability:
            worst_stability = stability
            worst_input = inp

    # Equal weight per scored input; unscored inputs have no score to
    # average and fail the check below instead.
    avg_stability = (
        sum(stabilities) / len(stabilities)
        if stabilities
        else None
    )

    score_ok = avg_stability is not None and avg_stability >= min_stability
    strict_failed = on_error == "strict" and errored_runs_total > 0
    passed = score_ok and not inputs_insufficient and not strict_failed
    raised_note = (
        f"; {errored_runs_total} run(s) raised" if errored_runs_total else ""
    )

    if inputs_all_errored:
        message = (
            f"Output stability: all {n_runs} runs raised for "
            f"{len(inputs_all_errored)} input(s) "
            f"(first: {inputs_all_errored[0]!r}) — model unreachable?"
        )
    elif inputs_insufficient:
        message = (
            f"Output stability: insufficient evidence — "
            f"{len(inputs_insufficient)} input(s) have fewer than "
            f"{_MIN_VALID_RUNS} valid outputs "
            f"(first: {inputs_insufficient[0]!r}){raised_note}"
        )
    elif strict_failed:
        message = (
            f"Output stability: {errored_runs_total}/"
            f"{n_runs * len(inputs)} runs raised (on_error='strict')"
        )
    elif passed:
        message = (
            f"Output stability ({equivalence_method}): "
            f"{avg_stability:.4f} >= {min_stability} "
            f"across {len(inputs)} inputs{raised_note}"
        )
    else:
        message = (
            f"Output stability too low ({equivalence_method}): "
            f"{avg_stability:.4f} < {min_stability} "
            f"(worst input: {worst_input!r}){raised_note}"
        )

    return assert_true(
        passed,
        name=name,
        message=message,
        severity=Severity.CRITICAL,
        avg_stability=(
            round(avg_stability, 4) if avg_stability is not None else None
        ),
        min_stability=min_stability,
        per_input_stability=per_input,
        worst_input=worst_input,
        method=equivalence_method,
        n_runs=n_runs,
        n_inputs=len(inputs),
        n_inputs_scored=len(stabilities),
        attempted_runs_total=n_runs * len(inputs),
        valid_runs_total=valid_runs_total,
        errored_runs_total=errored_runs_total,
        inputs_all_errored=inputs_all_errored,
        inputs_insufficient=inputs_insufficient,
        on_error=on_error,
    )
