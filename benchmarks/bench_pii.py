"""A/B benchmark of mltk's regex PII scan: Rust ``regex`` vs Python ``re``.

``mltk._rust.scan_pii_fast`` checks ``RUST_AVAILABLE`` at call time, so both
engines run in one process on the same text and patterns. The two regex engines
can disagree on edge cases, so every row also records each engine's match count
and whether the two match lists are identical.

Usage (benchmark the released wheel, from a directory outside the repository):

    python -I path/to/benchmarks/bench_pii.py --expect-version 0.18.0 --out run.json
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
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

PATTERNS: list[tuple[str, str]] = [
    ("email", r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"),
    ("phone_us", r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    ("ssn", r"\b\d{3}-\d{2}-\d{4}\b"),
    ("credit_card", r"\b(?:\d[ -]?){13,16}\b"),
    ("ipv4", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("date_iso", r"\b\d{4}-\d{2}-\d{2}\b"),
]

PARAGRAPH = (
    "User alice@example.com called from 555-867-5309 on 2024-01-15. "
    "SSN on file: 123-45-6789. IP address: 192.168.1.100. "
    "Card ending in 4111 1111 1111 1111 was charged. "
    "Contact bob.jones@corp.io for details. "
    "Secondary phone: 800.555.0199 (toll-free).\n"
)

TEXT_SIZES = [("10k", 10_000), ("100k", 100_000), ("1M", 1_000_000)]  # label, characters
PATTERN_SETS = [("2 patterns", PATTERNS[:2]), ("6 patterns", PATTERNS)]


def run(args: argparse.Namespace) -> dict[str, Any]:
    from mltk import _rust

    sizes = TEXT_SIZES[:1] if args.quick else TEXT_SIZES
    repeat = 2 if args.quick else args.repeat
    number = 2 if args.quick else None
    rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    saved = _rust.RUST_AVAILABLE

    print(
        f"\n{'patterns':<11} {'text':<6} {'chars':>9} {'rust ms':>9} {'fallback ms':>12} "
        f"{'fb/rust':>8} {'rust hits':>10} {'re hits':>8} same"
    )
    try:
        for set_label, patterns in PATTERN_SETS:
            for size_label, chars in sizes:
                text = (PARAGRAPH * (chars // len(PARAGRAPH) + 1))[:chars]
                timings: dict[str, dict[str, Any]] = {}
                hits: dict[str, list[Any]] = {}
                order = [("rust", True), ("fallback", False)]
                if len(comparisons) % 2:  # alternate the order, so neither engine always goes first
                    order.reverse()
                for eng, flag in order:
                    _rust.RUST_AVAILABLE = flag
                    hits[eng] = [tuple(h) for h in _rust.scan_pii_fast(text, patterns)]
                    timings[eng] = common.time_call(
                        partial(_rust.scan_pii_fast, text, patterns), repeat, number)
                    rows.append({
                        "patterns": len(patterns), "text": size_label, "chars": len(text),
                        "engine": eng, "matches": len(hits[eng]), **timings[eng],
                    })
                comparison = {
                    "patterns": len(patterns), "text": size_label, "chars": len(text),
                    "order": [eng for eng, _ in order],
                    "fallback_over_rust_median": (
                        timings["fallback"]["median_s"] / timings["rust"]["median_s"]),
                    "fallback_over_rust_min": (
                        timings["fallback"]["min_s"] / timings["rust"]["min_s"]),
                    "rust_matches": len(hits["rust"]),
                    "fallback_matches": len(hits["fallback"]),
                    "identical_matches": hits["rust"] == hits["fallback"],
                }
                comparisons.append(comparison)
                print(
                    f"{set_label:<11} {size_label:<6} {len(text):>9,} "
                    f"{timings['rust']['median_s'] * 1e3:>9.3f} "
                    f"{timings['fallback']['median_s'] * 1e3:>12.3f} "
                    f"{comparison['fallback_over_rust_median']:>8.2f} "
                    f"{len(hits['rust']):>10,} {len(hits['fallback']):>8,} "
                    f"{'yes' if comparison['identical_matches'] else 'NO'}"
                )
    finally:
        _rust.RUST_AVAILABLE = saved

    ratios = [c["fallback_over_rust_median"] for c in comparisons]
    return {
        "description": (
            "Median and min per-call seconds for scan_pii_fast with the Rust regex engine "
            "and the Python re fallback, toggled in-process. Ratios above 1 mean the Rust "
            "path was faster."
        ),
        "patterns": [name for name, _ in PATTERNS],
        "repeat": repeat,
        "results": rows,
        "comparisons": comparisons,
        "summary": {
            "fallback_over_rust_median": {"min": min(ratios), "max": max(ratios)},
            "all_matches_identical": all(c["identical_matches"] for c in comparisons),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common.add_common_args(parser)
    args = parser.parse_args()
    target = common.check_target(args)
    common.header("PII regex scan: Rust vs Python re (in-process A/B)", target)
    payload = run(args)
    common.write_section(args.out, "pii", payload, target)


if __name__ == "__main__":
    main()
