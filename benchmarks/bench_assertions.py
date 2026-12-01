"""Per-call time of common mltk assertions on 10,000-row inputs.

Every case runs once untimed first and records its outcome: ``passed``,
``failed`` (the assertion raised MltkAssertionError) or ``error`` (any other
exception). Only passing cases are timed, so an exception is never timed by
accident. The inputs are built so each case should pass; any other outcome
is reported and the script exits non-zero after writing its results.

Usage (benchmark the released wheel, from a directory outside the repository):

    python -I path/to/benchmarks/bench_assertions.py --expect-version 0.18.0 --out run.json
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any


def load_common() -> Any:
    """Load the sibling _common.py by path, so ``python -I`` works."""
    path = Path(__file__).resolve().with_name("_common.py")
    spec = importlib.util.spec_from_file_location("_mltk_bench_common", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


common = load_common()

ROWS = 10_000
QUICK_ROWS = 2_000  # smaller samples make the PSI checks fail on sampling noise
SEED = 42


def build_cases(n: int) -> list[tuple[str, Callable[[], Any]]]:
    import numpy as np
    import pandas as pd

    from mltk.data import (
        assert_feature_label_correlation_stable,
        assert_no_drift,
        assert_no_nulls,
        assert_range,
        assert_row_count,
        assert_schema,
    )
    from mltk.model import assert_metric
    from mltk.monitor import assert_no_output_drift

    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "id": np.arange(n, dtype="int64"),
        "value": rng.standard_normal(n),
        "label": rng.integers(0, 2, n),
        "text": [f"sample text {i}" for i in range(n)],
    })
    # "Current" data is a shuffled copy of the reference: the same distribution,
    # so the no-drift checks pass deterministically (two independent draws fail
    # a 0.05-level test 5% of the time) while doing the full amount of work.
    ref = pd.Series(rng.standard_normal(n))
    cur = pd.Series(rng.permutation(ref.to_numpy()))
    train_df = pd.DataFrame({
        "feat_a": rng.standard_normal(n),
        "feat_b": rng.standard_normal(n),
        "label": rng.integers(0, 2, n),
    })
    test_df = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    y_true = rng.integers(0, 2, n)
    flip = rng.random(n) < 0.1
    y_pred = np.where(flip, 1 - y_true, y_true)  # about 90% accurate
    ref_scores = rng.random(n).tolist()
    cur_scores = rng.permutation(ref_scores).tolist()

    return [
        ("assert_schema", lambda: assert_schema(df, {"id": "int64", "value": "float64"})),
        ("assert_no_nulls", lambda: assert_no_nulls(df)),
        ("assert_row_count", lambda: assert_row_count(df, min_rows=100)),
        ("assert_range", lambda: assert_range(df["value"], min_val=-10, max_val=10)),
        ("assert_no_drift (ks)", lambda: assert_no_drift(ref, cur, method="ks")),
        ("assert_no_drift (psi)", lambda: assert_no_drift(ref, cur, method="psi")),
        ("assert_feature_label_correlation_stable",
         lambda: assert_feature_label_correlation_stable(
             train_df, test_df, feature_cols=["feat_a", "feat_b"], label_col="label")),
        ("assert_metric (accuracy)",
         lambda: assert_metric(y_true, y_pred, metric="accuracy", threshold=0.8)),
        ("assert_no_output_drift (ks)",
         lambda: assert_no_output_drift(ref_scores, cur_scores, method="ks")),
        ("assert_no_output_drift (psi)",
         lambda: assert_no_output_drift(ref_scores, cur_scores, method="psi")),
    ]


def outcome(fn: Callable[[], Any]) -> tuple[str, str | None]:
    from mltk.core.assertion import MltkAssertionError

    try:
        fn()
    except MltkAssertionError as exc:
        return "failed", str(exc).splitlines()[0][:200]
    except Exception as exc:  # recorded, never timed
        first_line = str(exc).splitlines()[0][:200] if str(exc) else ""
        return "error", f"{type(exc).__name__}: {first_line}"
    return "passed", None


def run(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    n = QUICK_ROWS if args.quick else ROWS
    repeat = 2 if args.quick else args.repeat
    number = 2 if args.quick else None
    rows: list[dict[str, Any]] = []
    print(f"\n{'assertion':<42} {'outcome':<8} {'median ms':>10} {'min ms':>9}")
    for name, fn in build_cases(n):
        status, detail = outcome(fn)
        row: dict[str, Any] = {"assertion": name, "rows": n, "outcome": status}
        if detail:
            row["detail"] = detail
        if status == "passed":
            row.update(common.time_call(fn, repeat, number))
            print(f"{name:<42} {status:<8} {row['median_s'] * 1e3:>10.3f} "
                  f"{row['min_s'] * 1e3:>9.3f}")
        else:
            print(f"{name:<42} {status:<8} {'not timed':>10}  {detail}")
        rows.append(row)
    all_passed = all(r["outcome"] == "passed" for r in rows)
    return {
        "description": (
            "Per-call seconds (median and min) of mltk assertions with the default engine. "
            "Each case runs once untimed to record its outcome; only passing cases are timed."
        ),
        "rows": n,
        "seed": SEED,
        "repeat": repeat,
        "results": rows,
        "all_passed": all_passed,
    }, all_passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_common_args(parser)
    args = parser.parse_args()
    target = common.check_target(args)
    common.header("mltk assertions: per-call time", target)
    payload, all_passed = run(args)
    common.write_section(args.out, "assertions", payload, target)
    if not all_passed:
        sys.exit("At least one assertion case did not pass; see the outcomes above.")


if __name__ == "__main__":
    main()
