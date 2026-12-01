"""A/B benchmark of the Rust and Python engines behind mltk's drift statistics.

Each public function in ``mltk._rust`` checks ``RUST_AVAILABLE`` at call time, so
both engines run in one process, on the same inputs, from the same install:

- ``rust``: the shipped Rust path.
- ``fallback``: the shipped scipy/numpy path (``RUST_AVAILABLE = False``).
- ``reference`` (numpy inputs only): the fallback with the bridge's
  ``.tolist()`` conversion bypassed. It is not a shipped configuration. It shows
  what the array-to-list copy costs, which both shipped paths pay on numpy input.

Usage (benchmark the released wheel, from a directory outside the repository):

    python -I path/to/benchmarks/bench_drift.py --expect-version 0.18.0 --out run.json
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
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

SIZES = [10_000, 100_000, 1_000_000]
QUICK_SIZES = [1_000]
INPUTS = ["numpy", "list"]
SEED = 42
SHIFT = 0.25  # mean shift of the "current" sample

# name -> (call, primary statistic extractor)
FUNCTIONS: dict[str, tuple[Callable[[Any, Any, Any], Any], Callable[[Any], float]]] = {
    "ks_test": (lambda r, a, b: r.ks_test(a, b), lambda out: float(out[0])),
    "psi": (lambda r, a, b: r.psi(a, b, 10), float),
    "kl_divergence": (lambda r, a, b: r.kl_divergence(a, b, 10), float),
    "js_divergence": (lambda r, a, b: r.js_divergence(a, b, 10), float),
    "wasserstein": (lambda r, a, b: r.wasserstein(a, b), float),
    "cosine_similarity": (lambda r, a, b: r.cosine_similarity(a, b), float),
}


@contextmanager
def engine(rust_module: Any, name: str) -> Iterator[None]:
    saved = (rust_module.RUST_AVAILABLE, rust_module._to_list)
    try:
        if name == "rust":
            rust_module.RUST_AVAILABLE = True
        elif name == "fallback":
            rust_module.RUST_AVAILABLE = False
        elif name == "reference":
            rust_module.RUST_AVAILABLE = False
            rust_module._to_list = lambda data: data
        else:
            raise ValueError(name)
        yield
    finally:
        rust_module.RUST_AVAILABLE, rust_module._to_list = saved


def make_inputs(n: int, kind: str) -> tuple[Any, Any]:
    import numpy as np

    rng = np.random.default_rng(SEED)
    reference = rng.standard_normal(n)
    current = rng.standard_normal(n) + SHIFT
    if kind == "list":
        return reference.tolist(), current.tolist()
    return reference, current


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("inf")


def run(args: argparse.Namespace) -> dict[str, Any]:
    import scipy  # noqa: F401  # the fallback needs scipy; fail here, not mid-run

    from mltk import _rust

    sizes = QUICK_SIZES if args.quick else SIZES
    repeat = 2 if args.quick else args.repeat
    number = 2 if args.quick else None
    rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    print(
        f"\n{'function':<18} {'n':>9} {'input':<6} {'rust ms':>10} {'fallback ms':>12} "
        f"{'fb/rust':>8} {'reference ms':>13} {'ref/rust':>9}"
    )
    for n in sizes:
        for kind in INPUTS:
            a, b = make_inputs(n, kind)
            for name, (call, primary) in FUNCTIONS.items():
                engines = ["rust", "fallback"] + (["reference"] if kind == "numpy" else [])
                if len(comparisons) % 2:  # alternate the order, so neither engine always goes first
                    engines.reverse()
                timings: dict[str, dict[str, Any]] = {}
                values: dict[str, float] = {}
                for eng in engines:
                    with engine(_rust, eng):
                        values[eng] = primary(call(_rust, a, b))  # warm-up + output check
                        timings[eng] = common.time_call(
                            partial(call, _rust, a, b), repeat, number)
                    rows.append({
                        "function": name, "n": n, "input": kind, "engine": eng,
                        "statistic": values[eng], **timings[eng],
                    })
                rust_med = timings["rust"]["median_s"]
                comparison = {
                    "function": name, "n": n, "input": kind, "order": engines,
                    "fallback_over_rust_median": ratio(timings["fallback"]["median_s"], rust_med),
                    "fallback_over_rust_min": ratio(
                        timings["fallback"]["min_s"], timings["rust"]["min_s"]),
                    "max_abs_statistic_diff": max(
                        abs(values[eng] - values["rust"]) for eng in engines),
                }
                ref_text = ""
                if "reference" in timings:
                    comparison["reference_over_rust_median"] = ratio(
                        timings["reference"]["median_s"], rust_med)
                    ref_text = (
                        f"{timings['reference']['median_s'] * 1e3:>13.3f} "
                        f"{comparison['reference_over_rust_median']:>9.2f}"
                    )
                comparisons.append(comparison)
                print(
                    f"{name:<18} {n:>9,} {kind:<6} {rust_med * 1e3:>10.3f} "
                    f"{timings['fallback']['median_s'] * 1e3:>12.3f} "
                    f"{comparison['fallback_over_rust_median']:>8.2f} {ref_text}"
                )

    summary: dict[str, Any] = {}
    for kind in INPUTS:
        picked = [c for c in comparisons if c["input"] == kind]
        fb = [c["fallback_over_rust_median"] for c in picked]
        entry = {"fallback_over_rust_median": {"min": min(fb), "max": max(fb)}}
        refs = [c["reference_over_rust_median"] for c in picked
                if "reference_over_rust_median" in c]
        if refs:
            entry["reference_over_rust_median"] = {"min": min(refs), "max": max(refs)}
            entry["reference_faster_than_rust"] = sorted(
                {f"{c['function']}@{c['n']}" for c in picked
                 if c.get("reference_over_rust_median", 1.0) < 1.0})
        summary[kind] = entry

    return {
        "description": (
            "Median and min per-call seconds for the Rust and fallback engines of "
            "mltk._rust, toggled in-process. Ratios above 1 mean the Rust path was faster. "
            "'reference' bypasses the .tolist() conversion and is not a shipped path."
        ),
        "sizes": sizes,
        "seed": SEED,
        "shift": SHIFT,
        "bins": 10,
        "repeat": repeat,
        "results": rows,
        "comparisons": comparisons,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_common_args(parser)
    args = parser.parse_args()
    target = common.check_target(args)
    common.header("Drift statistics: Rust vs fallback (in-process A/B)", target)
    payload = run(args)
    common.write_section(args.out, "drift", payload, target)


if __name__ == "__main__":
    main()
