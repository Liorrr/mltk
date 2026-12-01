# mltk benchmarks

These scripts time mltk as it is released: the published `mlspec` wheel from
PyPI, not the source tree. Recorded runs live in [`results/`](results/), one
JSON file per run, named `<date>-<version>-<platform>.json`.

| Script | What it measures |
|---|---|
| `bench_drift.py` | The Rust and Python engines behind `mltk._rust` (`ks_test`, `psi`, `kl_divergence`, `js_divergence`, `wasserstein`, `cosine_similarity`) at n = 10,000, 100,000 and 1,000,000, with numpy-array and list inputs. |
| `bench_pii.py` | `scan_pii_fast` with the Rust `regex` engine and the Python `re` fallback, on 10,000, 100,000 and 1,000,000 characters of text with 2 and 6 patterns. |
| `bench_assertions.py` | Per-call time of ten common assertions (schema, nulls, row count, range, drift, correlation stability, accuracy, output drift) on 10,000-row inputs. |

## Methodology

- **Released wheel only.** Each script refuses to run unless mltk is imported
  from an installed wheel with the Rust extension loaded and, with
  `--expect-version`, at the expected version. `--allow-source` lifts the
  wheel check for harness development; such runs are not published.
- **In-process A/B.** The functions in `mltk._rust` read `RUST_AVAILABLE` at
  call time, so `bench_drift.py` and `bench_pii.py` toggle it and run both
  engines in the same process, on the same inputs.
- **Engines in `bench_drift.py`:**
  - `rust`: the shipped Rust path.
  - `fallback`: the shipped scipy/numpy path.
  - `reference` (numpy inputs only): the fallback with the bridge's
    `.tolist()` conversion bypassed. This is **not** a shipped path. Both
    shipped paths convert numpy arrays to Python lists before computing, and
    the reference shows what that conversion costs.
- **Timing.** `timeit` picks a loop count that runs for at least 0.2 s, then
  repeats it 7 times (`--repeat`). Results record every per-call time plus the
  median and the minimum. Each engine gets one untimed warm-up call first, so
  lazy imports are not timed. The engine order alternates from one row to the
  next, so no engine always runs first; each comparison records its `order`. Garbage collection is off during timing (the
  `timeit` default).
- **Ratios.** `fallback_over_rust_median` is the fallback's median time divided
  by Rust's: above 1 means the Rust path was faster. `reference_over_rust_median`
  works the same way for the reference.
- **Correctness alongside speed.** Every drift row records the statistic each
  engine returned. Every PII row records each engine's match count and whether
  the two match lists are identical. Every assertion records its outcome
  (`passed`, `failed` or `error`). Only passing assertions are timed, and the
  script exits non-zero if any case does not pass.
- **Inputs.** Seeded numpy random data (seed 42). Drift inputs are a standard
  normal sample and a second sample shifted by 0.25. Histogram statistics use
  10 bins.

## What a results file records

- `mltk`: version, install kind (`wheel`), the installed wheel's tags (the
  `cp311-abi3-<platform>` build) and the commit of the release tag.
- `environment`: Python version and implementation; numpy, scipy and pandas
  versions; OS, OS release, machine, CPU model and CPU count. It records no
  host name, user name or file path.
- `ci`: for runs in GitHub Actions, the workflow run id and URL, and
  `harness_sha`, the commit whose benchmark scripts ran.
- `sections`: one per script, with the raw per-call times, the comparisons and
  a summary.

## How a run is recorded

The `Benchmarks` workflow (`.github/workflows/bench.yml`) runs on pull
requests that change `benchmarks/`, on `v*` release tags and on demand. It
installs `mlspec==<version>` from PyPI into a clean virtual environment, runs
all three scripts with `python -I` from outside the checkout, and uploads the
JSON as a workflow artifact. It is informational and never a required check.
The workflow does not commit anything: a maintainer downloads the artifact of a
workflow run and commits that JSON under `results/`. Results from a local
machine are never committed.

## Running locally

Install the released wheel into a clean virtual environment and run the
scripts from a directory outside the repository, so only the installed wheel
is importable:

    python -m venv bench-venv
    bench-venv/bin/python -m pip install "mlspec[scipy,sklearn]==0.18.0"
    cd /tmp
    <venv>/bin/python -I <repo>/benchmarks/bench_drift.py --expect-version 0.18.0 --out run.json
    <venv>/bin/python -I <repo>/benchmarks/bench_pii.py --expect-version 0.18.0 --out run.json
    <venv>/bin/python -I <repo>/benchmarks/bench_assertions.py --expect-version 0.18.0 --out run.json

Timings depend on the machine and on what else it is running; compare ratios
from the same run rather than absolute times across machines.
