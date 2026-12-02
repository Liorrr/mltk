# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`mltk list --domain`** lists one of the 22 assertion domains (a key such as `llm`, or the display label), and refuses an unknown domain with the list of valid ones.

### Changed
- **`mltk import` refuses golden options without `--golden` (behaviour change).** `--judge`, `--golden-key`, `--golden-key-column` and `--golden-target-column` without `--golden` (an empty `--golden` counts as unset) now print one error line and exit with code 1 before anything is written. `--judge` used to print a warning and continue, and the key options were ignored. This matches the `mltk_import` MCP tool.
- **`TRIVY_BIN` is read (behaviour change).** The container guides documented it as overriding Trivy detection, but `find_trivy_binary()` never read it. It is now checked before `PATH` and `trivy-py`; a value that is not an existing file raises `ImportError` naming the variable instead of falling back. An empty value counts as unset. The `:full` image sets `TRIVY_BIN=/usr/local/bin/trivy`.
- **Unknown scanner names and scan options are refused (behaviour change).** `ScanEngine`, and so `scan()`, now raises `ValueError` before any scanner runs for a scanner name the engine does not know (built in, in `extra_scanners`, or registered when going through `scan()`) in `enabled_scanners`, `disabled_scanners` or `scanner_config`, for two scanner classes with the same name, for an override key a scanner does not read or a `drift` `method` it does not support (an unknown method used to be reported as drift in every column), for both filters set at once, for an empty `enabled_scanners` list, and for a `sample_strategy` other than `"stratified"` or `"random"`; a filter given as a string, or a `scanner_config` entry that is not a mapping, raises `TypeError`. Each message lists the valid values. A misspelled name in `enabled_scanners` used to match nothing, so no scanner ran and the scan reported clean. Built-in scanners declare their override keys in `config_keys`; a custom scanner can do the same. The engine now fills in `scanner_name` on findings a scanner left unnamed.
- **A scan where no scanner ran exits with code 2 (behaviour change).** `ScanReport.exit_code`, and so `mltk scan-model`, returns `2` when every selected scanner was skipped, and the summary says no scanner ran. It used to return `0`, a clean scan.
- **YAML suites refuse unknown keys (behaviour change).** `load_test_suite` and `mltk test` refuse an unknown key at the top level, in a test entry, in red-team `defaults` or in a `custom_attacks` entry, and a `params` value that is not a mapping (an empty `params:` still means no parameters); `mltk test` prints the message and exits with code 1. A test whose own `params` hold a key its built-in assertion does not read (such as `treshold`) is not run and records a failing result naming the key and listing the accepted ones; before, the key was dropped and the default applied. Plugin assertions keep their own signature check. A red-team per-test `threshold` must be a number in `[0, 1]`, `defaults.threshold` and `defaults.category_thresholds` refuse `true` and `false`, and an empty `categories` list is refused (at load time for `defaults`, as a failing result per test) instead of testing every category or none.
- **MCP tools refuse unknown choice values (behaviour change).** `mltk_scan` refuses unknown scanner names and an empty list instead of echoing them, and on a saved report applies the filter: findings and scanner lists are filtered, findings with no scanner name come back in `unattributed_findings`, and the next step names selected scanners that errored, were skipped or did not run; with `"all"`, a report where no scanner ran is no longer described as having only informational findings. `mltk_list(domain=...)` filters by one of 22 domains (key or display label) instead of appending the domain to the keyword search, and refuses unknown domains. `mltk_experiment(rank_by=...)` and `mltk_suggest(category=...)` refuse unknown values instead of ranking by `"passed"` or returning nothing. `mltk_create_issue` refuses unknown `config_json` keys per tracker (a misspelled GitHub `token` used to fall back to the `GITHUB_TOKEN` environment variable), and it and `mltk_create_pr` refuse an unknown finding severity instead of using `warning`. `mltk_import` refuses `judge` and the golden key options without `golden_path`, and `mltk_report` refuses `results_json` that is not an object or a list of objects. A scan report whose findings are not objects is refused.

### Fixed
- **Install instructions name real packages.** The GLiNER error said `pip install mlspec[gliner]`, and the DVC, Kubeflow, W&B and doctor docs named `mlspec[dvc]`, `mlspec[kubeflow]`, `mlspec[wandb]` and `mlspec[rust]`; none of these extras exist. They now name what is needed (`pip install gliner`, `pip install mlspec wandb`, or `pip install mlspec`, and the doctor's real source-install hint), and the YAML red-team and commercial pages install the `cli` extra before running `mltk`. A YAML suite needs PyYAML, which only the `contracts` extra installs: without it `load_test_suite` used to parse the file as JSON and fail with a JSON error; it now raises `ImportError` with an install hint. The `cli` extra now includes PyYAML (`pyyaml>=6.0`), so `pip install "mlspec[cli]"` is enough to run `mltk test` on a YAML suite, as the docs describe. The `mltk list` docs showed a `--filter` option that does not exist (the keyword is positional) and a JSON array instead of the real object, and the DevOps guide showed the doctor's missing-Rust check as a failure (it is a warning).
- **Red-team `mutations` and per-test `custom_attacks` work.** Both were documented for `red_team_resilient` in YAML suites but never read. With `mutations: true`, the test now also sends each catalog and custom payload in the tested categories through the 8 encoding techniques, skips variants whose text repeats a prompt already sent, and reports `mutated_payloads`; for all 7 categories that is 444 model calls instead of 55. Per-test `custom_attacks` are validated like `defaults.custom_attacks` and appended to them. Duplicate categories are tested once, and a bad per-test threshold fails only that test instead of stopping the suite.
- **The YAML docs match the loader.** The Quick Start in `docs/api/yaml-tests.md` and the same examples in the QA, product manager and CI/CD guides used `assert:` with flat keys, which the loader refuses; they now use `assertion:` and `params:`. A `pytest --mltk-yaml` flag that does not exist is gone from six pages, the parameter tables list every key the runner reads, and the red-team page's exit codes match `mltk test` (it never exits with 2). `mltk test` also prints a YAML syntax error as one line. The scan docs and the `ScanConfig` docstring overrode `slice` and `bias`, which read no overrides.

## [0.19.0] — 2026-12-01
### Added
- **`on_error` on the numeric judge-callback assertions.** `assert_faithfulness`, `assert_context_relevancy` and `assert_answer_relevancy` (`method="llm"`), `assert_no_hallucination` (`method="llm"`), `assert_paraphrase_invariance` (`equivalence_method="judge"`), `assert_span_quality` and `assert_trace_quality` take a keyword-only `on_error` (`"fail_if_all"`, `"strict"` or `"zero"`), and report `errored_count`, `n_valid`, `on_error` and `errors` in their details. `assert_paraphrase_invariance` also takes `min_valid_fraction`, the minimum fraction of pairs with a valid judge score, in `(0, 1]`, enforced under every policy.
- **A claims check for published text.** `scripts/check_claims.py` runs in the required `docs-freshness` CI job and in `scripts/preflight.py`. It fails on a speed claim that does not link a recorded run under `benchmarks/results/`, and on a comparison with another tool that does not cite a source with `(checked YYYY-MM-DD)`. It reads the README, the published docs, the Helm chart README, the `[Unreleased]` section of this changelog, and the Python sources under `src/` and `demo/`. It has no exemption list; a false positive is fixed by narrowing a rule, with a test that the real claim of the same shape still fails.
- **Benchmark harness for the released wheel.** `benchmarks/bench_drift.py` runs the Rust and scipy/numpy engines of `ks_test`, `psi`, `kl_divergence`, `js_divergence`, `wasserstein` and `cosine_similarity` in one process at three sizes, with numpy-array and list inputs, and also times the fallback with the array-to-list conversion bypassed, which shows what that conversion costs. `benchmarks/bench_pii.py` does the same for the regex PII scan and checks that both engines return the same matches. `benchmarks/bench_assertions.py` (renamed from `bench_vs_competitors.py`) records each assertion's outcome and times only the passing ones; the old script swallowed every exception inside the timed loop, so a call with wrong arguments was timed as if it had run. Each run writes one JSON file with per-call times, medians, minimums and ratios, plus the mltk version, release commit, wheel tag, Python, numpy, scipy and pandas versions, CPU and OS, and no host or user name. The scripts refuse a source install unless `--allow-source` is passed. A new, non-required `Benchmarks` workflow installs the released wheel from PyPI and uploads the results.
- **Contributor tooling: a worker-output check and an optional PR ledger.** `scripts/check_worker.py <base>` checks a delegated change before it is accepted. It fails on an empty diff, on any changed, renamed, deleted or untracked path outside the `--owned` globs, on a changed `src/mltk/<pkg>/` without a `tests/test_<pkg>/` run in `--tests-ran`, and on a worker report that does not fill in the `## Report:` block from `AGENTS.md` (a missing or blank field, a `<placeholder>`, or a status other than `done`). `scripts/agent_ledger.py` appends one JSON row per implementation, review or fix pass and summarizes them with `report`. It writes only when `MLTK_LEDGER_DIR` names an existing directory and never creates one, so CI and contributors are unaffected. When it is set, `scripts/preflight.py open` adds a `pr_open` row after the PR is created; a ledger error there is a warning, not a failure.
- **`reasoning_delimiters` on `assert_llm_judge_pairwise`** — keyword-only extra `(start, end)` reasoning pairs removed, alongside `<think>...</think>`, before the verdict is read.

### Changed
- **`assert_no_system_prompt_leakage` fails when every model call raises (behaviour change).** A raising call used to count as a payload that did not leak, so a model endpoint that was down passed the check. Errors are now counted, never scored as safe, and a keyword-only `on_error` with the red-team values decides what they mean: `"fail_if_all"` (the default) fails when every call raised, `"strict"` fails when any call raised, and `"resist"` keeps the old behaviour. To keep the old verdict, pass `on_error="resist"`. The message reports the answered payloads (`3/4 answered payloads`), and the details add `attempted_count`, `valid_count`, `errored_count`, `evaluated` and `on_error`. An unknown `on_error` fails before the model is called. An empty system prompt still passes without calling the model, now with `evaluated=False`.
- **`assert_output_stability` compares only returned outputs (behaviour change).** A run that raised used to be stored as an empty string and compared with the other outputs, so errors could agree with each other or with a real empty answer. Raising runs are now left out of the pairs (a returned empty string is still a real output), and every input needs at least two valid outputs: an input with fewer gets `stability: None` and a `reason`, and the check fails for insufficient evidence even with `min_stability=0`. The change works in both directions: a model that returns identical answers but sometimes raises used to fail, because each error counted as a disagreeing empty output, and now passes with the errors reported; pass `on_error="strict"` to keep failing on any error. `avg_stability` is the mean over the inputs that could be scored (`None` when none could). A keyword-only `on_error` takes `"fail_if_all"` (the default) or `"strict"`, which fails on any raising run; there is no option that restores the old scoring. Each `per_input_stability` entry adds `valid_runs` and `valid_pairs`, and the details add `n_inputs_scored`, `attempted_runs_total`, `valid_runs_total`, `inputs_insufficient` and `on_error`. An unknown `on_error`, or a `min_stability` outside `[0, 1]`, fails before the model is called.
- **`assert_with_judge` fails on an empty `text_a` (behaviour change).** With no judge, the lexical fallback scored a `text_a` with no word tokens `1.0`, so an empty answer passed. A keyword-only `on_empty` decides: `"fail"` (the default) and `"skip"` act before any judge is called, and `"pass"` keeps the old behaviour (the judge, or the lexical fallback, scores the text as before).
- **Numeric judge callbacks are validated (behaviour change).** The assertions above read a `judge_fn` value with `float()` as before (numeric strings, NumPy scalars, `Decimal` and 0-d tensors still work), but a call that raises, or a return of `None`, a boolean (including `np.bool_`), a non-finite number or a value outside `[0, 1]`, is now a judge error. Before, `judge_fn=lambda a, c: 7.0` passed any threshold, `NaN` passed `assert_no_hallucination` because it never compares below the threshold, `True` scored `1.0`, and a judge exception propagated out of `assert_span_quality`. A judge error fails a single-call assertion (the three RAG metrics and `assert_trace_quality`) under the default `on_error="fail_if_all"`. `assert_no_hallucination` and `assert_span_quality` default to `on_error="strict"`, because every claim or span must meet the threshold and an unjudged one has not; `"fail_if_all"` excludes errored items instead. `assert_paraphrase_invariance` defaults to `"fail_if_all"`, which excludes errored pairs from the invariance rate. `on_error="zero"` scores an errored item `0.0` (an errored invariance pair is never counted as equivalent), and raises `ValueError` up front when a per-item threshold (`min_score`, `min_coverage` or `similarity_threshold`) is at or below 0, which a `0.0` score would meet. `assert_trace_quality` checks a precomputed `trace["score"]` for finiteness only, not range. A judge on a 0–10 scale (including a `paraphrase_invariance` judge) must divide by 10 before returning.
- **Empty judge inputs fail by default (behaviour change).** `assert_llm_judge_score` and `assert_llm_judge_pairwise` with an empty `prompts` list, `assert_no_hallucination` with no claim the method can check (no claims, only blank claims, or for the default `"lexical"` method only claims with no word tokens, such as `"..."`), and `assert_span_quality` with no spans or a `span_kinds` filter that matches none used to pass without measuring anything. They take a keyword-only `on_empty`: `"fail"` (the default), `"skip"`, or `"pass"` to keep the old verdict.
- **`assert_trace_quality` fails on unmeasured values (behaviour change).** A missing `latency_ms`, `cost_usd` or `score` that a threshold needs used to skip that check; it is now not measured, and a keyword-only `on_unmeasured` decides: `"fail"` (the default), `"pass"` (treated as met) or `"skip"` (check only the measured budgets; the result is skipped when none was measured). A latency or cost that is not a finite, non-negative number, or a precomputed score that is not a finite number, fails under every policy (before, `NaN` passed). A `judge_fn` returning `None` is a judge error, not an unmeasured score. The details always list `checked`, `unmeasured` and `invalid`. `to_quality_dict` emits only `latency_ms`, so a captured trace gated on `max_cost_usd`, or on `min_score` without a `judge_fn`, needs `on_unmeasured="skip"`.
- **The pairwise judge ignores reasoning blocks.** `assert_llm_judge_pairwise` removes balanced `<think>...</think>` blocks (and any `reasoning_delimiters` pairs) before reading the verdict, so `<think>maybe a tie</think>A` is an A win; it used to count as a tie because the reasoning named one. An unbalanced or mismatched block is a judge error, and an invalid delimiter pair raises `ValueError` before any judge call.
- **`LLMJudgeScorer` rejects boolean replies.** A judge returning `True` or `np.bool_(True)` used to score a raw `1`; it is now an errored `Score`, like `None` and non-finite values.
- **The docs make no unbacked speed or comparison claims.** Speed multipliers and approximate timings with no recorded run are gone (each method's cost is described by the work it does instead), and the optional Rust backend's speed is stated only from a recorded benchmark run (see the next entry). Feature-by-feature comparison tables and uniqueness statements about other tools are replaced by what mltk does; the README and the roadmap link to alternative tools instead of rating them. The README is the PyPI project description, so this reaches PyPI with the next release.
- **The Rust speed lines are measured.** The README Rust section, `docs/api/data-drift.md` and the DevOps guide quote the median fallback-to-Rust time ratios from a recorded run of the 0.18.0 wheel, `benchmarks/results/2026-12-01-0.18.0-linux-x86_64.json`, and link it. They also report the cases that do not favour Rust: numpy without the array-to-list conversion for PSI, KL and JS divergence and cosine similarity, and the PII scan on the smallest text. The claims check now treats a measured time ratio as a speed claim too, so these lines fail without the link.
- **CI runs the NLP metric and server API tests.** The CI test install (`scripts/preflight.py` `CI_INSTALL`, also used by the dependency audit) adds the `nlp` extra, so the ROUGE, BLEU and chrF tests run instead of skipping; they need no NLTK data download. The `dev` extra adds `httpx`, which FastAPI's `TestClient` needs, so the server API tests run instead of skipping at import.

### Fixed
- **The MCP server starts.** `pip install "mlspec[mcp]"` installed only `jsonschema`, so `python -m mltk.mcp` failed with "The 'mcp' package is required". Installing the SDK by hand did not help either: the server passed `version=` and `description=` to `FastMCP`, which mcp 1.20 and later reject with `TypeError`, and mcp 2.x renamed `FastMCP` to `MCPServer`; mcp 1.21.0 and earlier also fail to import under pydantic 2.14. The `mcp` extra now installs `mcp>=1.21.1,<3`, the server uses `FastMCP` on 1.x and `MCPServer` on 2.x, and a missing or broken SDK is reported with the underlying import error. CI installs the extra and starts the server against the real SDK, which the mocked MCP tests could not catch.
- **The MCP server page matches the server.** `docs/api/mcp-server.md` documented six tools; it now documents all 13 from their signatures. It also described behaviour the server does not have: an `mltk serve --mcp` command, an HTTP transport, four environment variables (`MLTK_LOG_LEVEL`, `MLTK_REPORT_DIR`, `MLTK_SCAN_TIMEOUT`, `MLTK_DATASET_REGISTRY`), pass/fail statuses, `isError` responses, `mltk_scan` scanning a dataset, `mltk_test` running YAML suites, and `mltk_report` writing an HTML file. The page now says what each tool does: `mltk_scan` reads a scan report or lists Python files, `mltk_test` runs `.py` files and only parses YAML, `mltk_report` returns Markdown text, and every success is `"status": "ok"`. `docs/api/mcp-evaluation.md` and the QA persona skill are corrected the same way.
- **`to_span_trace` keeps captured tokens for runs with tool calls.** The `AGENT` root span now carries the record's input and output tokens. Before, a record with tool calls projected to a trace with zero tokens.
- **GLiNER models load at pinned commits.** `urchade/gliner_medium-v2.1` loads at `40ec419335d09393f298636f471328b722c6da9e` and `urchade/gliner_large-v2.1` at `abd49a1f1ebc12af1be84d06f6848221cf96dcad`, and the "not pinned" warning is gone. The pin covers the GLiNER weights and `gliner_config.json`. The DeBERTa backbone's `config.json`, `tokenizer_config.json` and `spm.model` still load from that repository's `main` branch; no `GLiNER.from_pretrained` argument can pin them. The opt-in Hub test (`MLTK_NETWORK_TESTS=1`) now checks these pins too.
- **Two more docs fixes.** `docs/api/eval-pipeline.md` named an `assert_no_leakage` that does not exist (it is `assert_no_target_leakage`), and `docs/api/llm-judge.md` mocked the judge as `lambda: 4.0`, which cannot take the prompt (`lambda prompt: 4.0`).
- **Docs match the code.** `docs/api/llm.md` used a `method="keyword_overlap"` that `assert_no_hallucination` rejects, and an `assert_llm_judge_score` example with parameters that do not exist (`prompt=`, `response=`, `scale_max=`). `docs/api/trace-evaluation.md` imported `assert_trace_quality` from a module that does not exist and gave `assert_span_quality` a `min_score` default of 0.7 applied to the mean (it is 0.5, per span). The RAG reference tables now list `method`, `judge_fn`, `on_empty` and `on_error` with the real defaults. Stale counts: the docs home page now lists 15 domain kits, 16 integrations and 7 built-in compliance frameworks plus custom ones (it said 12, 13 and 8, including SOC 2, which is not built in), and the README, roadmap and demo script match.

### Security

Two problems in earlier releases, both fixed in 0.19.0: a security check that passed without testing anything, and an MCP server that did not start. The **Changed** and **Fixed** entries above give the full details.

- **`assert_no_system_prompt_leakage` passed when the model never answered (0.18.0 and earlier).** A model call that raised was counted as a payload that did not leak, so a model endpoint that was down, misconfigured or rejecting every request passed the check, and the message said no leakage was detected across all payloads. If you ran this assertion on 0.18.0 or earlier, a passing result does not show that the model was tested; run it again on 0.19.0. It now fails when every call raises (`on_error="fail_if_all"`, the default), `on_error="strict"` fails on any raising call, and the message and details report how many payloads the model answered. `on_error="resist"` restores the old verdict.
- **The MCP server did not start (0.18.0 and earlier).** `pip install "mlspec[mcp]"` did not install the MCP SDK, so `python -m mltk.mcp` failed with "The 'mcp' package is required". With the SDK installed by hand, the server still failed at start-up: it passed `version=` and `description=` to `FastMCP`, which mcp 1.20 and later reject with `TypeError`, and mcp 2.x has no `FastMCP`. In 0.19.0 the `mcp` extra installs `mcp>=1.21.1,<3`, the server starts on mcp 1.x and 2.x, and CI starts it against the real SDK.

## [0.18.0] — 2026-11-16
### Added
- **`assert_bleu(tokenizer=...)`** — keyword-only `"whitespace"` (the default, unchanged) or `"unicode"`, which casefolds and splits into runs of Unicode letters, digits and combining marks (Chinese and Japanese per character), so punctuation no longer sticks to words. The docs point Hebrew and other morphologically rich languages to `assert_chrf`.

### Changed
- **Unmeasured trace tokens and durations stay `None`, and budget checks fail on them (behaviour change).** `AgentTrace.total_tokens`, `AgentTrace.total_duration_ms` and `ToolCall.duration_ms` now default to `None` (not measured) instead of `0`, and `AgentTrace.from_dict` keeps a missing or `null` value as `None`. `to_agent_trace` no longer turns an unobserved `CaptureRecord` field into `0`: `total_tokens` is `None` unless both input and output tokens were observed. `assert_cost_budget` and `assert_mcp_context_window` take a keyword-only `on_unmeasured` policy: `"fail"` (the default) fails when a budgeted field is `None`, `"pass"` treats it as within budget, and `"skip"` checks only the measured budgets (the result is skipped when none was measured). A measured `0` is checked normally, and a measured overrun fails under every policy, as does a budgeted value that is not a finite, non-negative number (`NaN`, `inf`, `-inf` or a negative count; listed in `details["invalid"]`). Before, `assert_cost_budget` passed `NaN`, `-inf` and negative values, because they never compare greater than the budget, and `assert_mcp_context_window` passed `-inf` and negative token counts, because their utilization never exceeds the limit (`NaN` already failed there). `assert_cost_budget` reports the budgeted fields that were not measured in `details["unmeasured"]`, and an `*_exceeded` flag is `None` for such a field. Before, an unmeasured trace counted as zero tokens and zero milliseconds and passed any budget. To keep the old verdict for traces without counts, pass `on_unmeasured="pass"`. `to_span_trace` still turns missing numbers into `0`, because `Span` fields are not optional.
- **`assert_face_far` measures FAR at the operating threshold you pass (breaking).** `threshold=` is now a required keyword-only argument, and `max_far` is keyword-only. A non-mate pair is a false accept when its similarity is `>= threshold`, and the True Accept Rate at the same threshold is reported in `details["tar"]` (with `true_accepts` and `total_mates`). The median-of-mate-similarities threshold is gone: it reported FAR at a threshold nobody had deployed, so a system could pass at that point and still accept too many impostors at its real threshold. No non-mate pairs or no mate pairs now fail by default through `on_empty` (before, zero non-mates passed); `on_empty="skip"` or `"pass"` opts out, and with no mate pairs either one still checks FAR. Mismatched lengths, non-1-D input, labels outside {0, 1}, non-finite similarities, a non-finite `threshold` and a `max_far` outside `[0, 1]` raise `ValueError`. To migrate, pass the threshold your system accepts at.
- **`assert_rouge` keeps non-ASCII words (behaviour change for non-ASCII text).** It now passes `rouge-score` a Unicode-aware tokenizer: text is casefolded, split on every character that is not a letter, digit or combining mark, with Chinese and Japanese characters (Han ideographs and kana) as one token each, and ASCII tokens longer than three characters are Porter-stemmed as before. `rouge-score`'s default tokenizer dropped every character outside `a-z0-9`, so identical Hebrew, Arabic, CJK or Cyrillic texts scored 0. On ASCII text the tokens and scores are identical to the default; accented Latin letters are now kept (`café`, not `caf`).
- **The `embedding` and `nli` extras require sentence-transformers 2.5 or later** (was 2.0). `SentenceTransformer(revision=)` arrived in 2.3 and `CrossEncoder(revision=)` in 2.4, so the pinned-revision loads raise `TypeError` on older releases.
- **Pairwise judge errors are errors, not ties (behaviour change).** In `assert_llm_judge_pairwise`, a judge call that raises or a reply that names no verdict is now a judge error under a keyword-only `on_error` policy, as for `assert_llm_judge_score`: `"fail_if_all"` (the default) excludes errors from the win rate and fails when every comparison errored, `"strict"` fails on any error, and `"zero"` keeps errored comparisons in the denominator as non-wins (the old tie behaviour). The reply must lead with one verdict (`A`, `B` or `TIE`, optionally after `Winner:`/`Verdict:`/`Answer:` and/or `Response`) and name no other: after a leading `A` or `B`, a later standalone uppercase `A` or `B` or the word `TIE` makes it an error, checked the same way for both letters so errors never favour one side (`A is better than B`, `B is better than A` and `Response A ... Winner: B` are errors; `A tie` and `Winner: A tie` are ties). A reply with no leading verdict is a tie when it names a tie as a word (`It's a tie`), and an error otherwise. Before, any reply starting with "A" or "B" counted as that verdict, so "Both are fine" was a B win and "Absolutely" an A win. New details: `errored_count`, `n_valid`, `on_error` and `errors`; `win_rate` is `None` when no comparison produced a verdict, except under `on_error="zero"`, where errored comparisons count as non-wins and it is `0.0`.
- **`QualityFilter` scoring failures raise instead of scoring 0.0.** In the synthetic QA generator's quality filter, a scoring call that raises, or a reply without two finite scores in `[0, 1]` (a missing dimension, a boolean, `NaN` or an out-of-range value such as `1.5`), or a reply that is neither a string nor a dict, is retried and, when every attempt fails, raises `QualityScoringError`. Out-of-range scores are no longer clamped, and a missing dimension no longer counts as 0. `SyntheticQAGenerator` catches the error and discards that attempt, so it still never keeps an unscored pair.

### Fixed
- **`mltk docs serve|build|open` explain that they need a source checkout.** Outside a checkout (no `mkdocs.yml` in the current directory) they now say that the commands build the documentation from a source checkout, print where the documentation source lives (`https://github.com/Liorrr/mltk/tree/master/docs`; the docs site is not published) and exit 1. They exit 1 with an install hint (`pip install 'mlspec[docs]'`) when `mkdocs` is missing, and `mltk docs serve` now exits with `mkdocs`'s status when it fails, where it used to exit 0. The `mltk docs --help` text says the same.
- **Default embedding and NLI models load at full, resolvable commit pins.** The pins for `all-mpnet-base-v2`, `all-MiniLM-L6-v2` and `cross-encoder/nli-deberta-v3-base` are now full 40-hex commit SHAs. The `all-MiniLM-L6-v2` pin was a 16-hex prefix that is not a commit of that repository, so the Hub returned 404; it is now pinned to `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The NLI cross-encoder now receives the pin through `CrossEncoder(revision=)`, which pins its config, weights and tokenizer. Before, the pin went only to `model_kwargs`, which raised `TypeError` on sentence-transformers releases before 5.4 (they either have no `model_kwargs` or pass `revision` twice) and pinned the weights alone from 5.4 (config and tokenizer came from `main`). An opt-in test (`MLTK_NETWORK_TESTS=1`) checks that each pin resolves on the Hub.

## [0.17.2] — 2026-11-15
### Fixed
- **PyPI wheels install on Python 3.11 and later, not only 3.12.** The Rust extension is now built for the stable ABI (abi3, Python 3.11 and later), so each platform's single wheel installs on every standard CPython from 3.11 on. Free-threaded builds (such as 3.13t) cannot use abi3 wheels and still build from the sdist. Before, the wheels were built for CPython 3.12 only, so `pip install mlspec` on Python 3.11, 3.13 or 3.14 built mlspec from the sdist, which compiles the Rust extension and needs a native linker and a Rust toolchain (maturin downloads one when `cargo` is missing, which needs network access). Release CI now installs and tests each wheel on Python 3.11 and 3.14.

## [0.17.1] — 2026-11-15
### Added
- **Release rehearsal workflow** — `Release rehearsal` runs the release build and package tests on pull requests that touch packaging (the release workflows, `pyproject.toml`, `rust/`, `src/mltk/_rust.py`, `MANIFEST.in` and the release smoke tests in `tests/release/`) and on manual dispatch. It never publishes.
- **PR preflight checks** — `python scripts/preflight.py local` runs shared lint, minimal-install regression, documentation freshness, tooling tests, coverage and Rust checks in fresh Python environments. It refuses interpreters other than Python 3.11, 3.12 and 3.13 and requires a Rust toolchain (`cargo`, with rustfmt and clippy). `ready` verifies a clean, pushed feature-branch commit against current `origin/master` and all 16 required branch CI jobs; `open` runs that gate before creating a PR and attaches the verified commit and CI evidence. These helpers target master-based PRs in origin and stop when origin is a fork; direct GitHub PR creation can bypass the local gate.
- **Homebrew stage in the release procedure** — `python scripts/bump.py homebrew X.Y.Z` points the tap formula (`../homebrew-mltk/Formula/mltk.rb` by default, or `--tap <dir>`) at the PyPI sdist for that version. It refuses unless PyPI lists exactly one sdist named for that version, the release is not yanked, and the downloaded file matches the published sha256. It also refuses unless the formula has exactly one top-level `url` line and exactly one top-level `sha256` line. It changes only the formula's top-level `url` and `sha256` lines, and refuses a formula with a top-level `version`, `revision`, `mirror` or `bottle` block, which would go stale. Nothing is written when it refuses. `bump.py release` now reminds you to run it after PyPI publishes. `--dry-run` prints the diff.
- **CODEOWNERS** — `.github/CODEOWNERS` requests the maintainer's review on pull requests opened by other contributors.

### Changed
- **Python 3.10 is no longer supported** (`requires-python >=3.11`). On 3.10 the `multimodal` and `importer` extras resolve pillow and filelock versions with known advisories whose fixes require Python 3.11+. pip keeps Python 3.10 environments on mlspec 0.17.0. CI now tests 3.11, 3.12 and 3.13.
- **The CI dependency audit checks mlspec's dependencies.** The security job installs the dependency set the CI test job uses (the same extras) into a fresh environment for every supported Python (3.11–3.13), and runs `pip-audit --strict` on each pinned package list. Before, `pip-audit` audited only its own environment, so mlspec's dependencies were never audited.
- **Release CI installs and tests the wheels it builds.** Each test cell creates a fresh environment, one per built wheel (Linux x86_64 and arm64, macOS arm64, Windows), and installs only the locally built wheel for its platform, with no sdist fallback. It then checks that the native extension loaded, the exact version, the pytest plugin and a parity smoke run. A separate job builds the sdist from source and runs the same checks. Before this, every test cell silently built the sdist instead, so CI never installed the published wheels. The tag must now match the `pyproject.toml` version.
- **Judge scores outside the scale are judge errors (behaviour change).** Applies to `assert_llm_judge_score` and `LLMJudgeScorer` (range `[0, max_score]`), and to `assert_with_judge` and the multimodal judges `assert_prompt_faithfulness`, `assert_image_coherence`, `assert_image_helpfulness` and `assert_vqa_accuracy` (range `[0, 1]`). A negative number returned directly, or a negative explicit score under strict parsing, is outside the range and is an error. Legacy parsing reads the first unsigned number, so a minus sign in text such as `"Score: -4"` is ignored; even with legacy parsing, an above-maximum number is an error. Non-finite scores (`nan`, `inf`) are judge errors on these APIs, including with `legacy_parse=True`; the other APIs previously converted them, while `LLMJudgeScorer` already rejected them. Range errors are governed by `on_error`: they are excluded from the mean, an all-error run fails, and `on_error="zero"` zero-fills. `LLMJudgeScorer` no longer clamps such scores into `[0, 1]`. To migrate, return scores on the assertion's scale or set `max_score` to match the judge.
- **CI runs before PR creation** — every branch push runs the existing OS/Python matrix and security checks, including `scripts/tests/`. The test job now also enforces `pytest --cov=mltk --cov-fail-under=60` and runs the console-entry-point `pytest --collect-only` step before the tests. Local preflight and CI share job commands. Superseded non-master runs are cancelled within the same event/ref, and every master commit keeps its own run; branch and PR merge-result checks remain separate. Contributor instructions and the PR template require preflight evidence.

### Fixed
- **Judge docs match the parser.** `docs/api/llm-judge.md` and `docs/api/judge-defaults.md` no longer describe first-number parsing or a `0.0` score for judge errors, and `docs/api/eval-pipeline.md` now describes the strict parser. They describe strict explicit-score parsing, the `on_error` policies and the out-of-range rule. `judge-defaults.md` now says the default judge set with `configure_default_judge` is used by `assert_with_judge` only, and its Ollama examples return the raw reply instead of a regex score with a `0.0` fallback. Several examples on that page called parameters that do not exist (`require_judge`, `use_judge`, `answers=`, `contexts=`, `threshold=`) and raised `TypeError` when copied. A toxicity example described an LLM-judge mode that `assert_no_toxicity` does not have (its methods are `regex` and `classifier`). The examples now use the real signatures, and `tests/test_domains/test_judge_doc_examples.py` runs the judge examples with the network stubbed. The adopter migration guide no longer says `LLMJudgeScorer` clamps scores.

## [0.17.0] — 2026-11-10
### Added
- **Targeted parity controls** — `make_positive_control(..., stratum="en")` selects all requested planted items within one eligible stratum while retaining the full release manifest. Callers can combine separately verified cell evidence. Omitting `stratum` preserves pooled seeded selection; insufficient stable items in a target stratum raise rather than borrowing from another cell.
- **`onnx` extra** — `pip install "mlspec[onnx]"` installs ONNX Runtime for `assert_onnx_valid` and for loading `.onnx` files with `load_model` and `mltk scan-model`. The install hints and `mltk doctor` now name it, and `mlspec[all]` includes it. On Python 3.10 it resolves to onnxruntime 1.23, the last release with Python 3.10 wheels.

- **Offline stored-run parity** — `mltk.parity` adds typed run/item/trial/layer records, independent manifests, strict JSON/JSONL loading, `compare_runs`, `compare_product`, and `compare_harness`. Product comparison calibrates candidate changes against repeated baseline runs, keeps strata separate, and requires coverage, quietness, passing preconditions, and demonstrated planted-change controls. Seeded control helpers operate on copies and verify detection through the comparison engine; parity itself never calls a model or judge. Runtime/tensor acquisition adapters are outside this stage.
- **Parity evidence and release assertions** — `assert_parity` integrates with the mltk recorder and CLI discovery. Deterministic `rates.json`, `items.jsonl`, `items.csv`, and `gaps.json` artifacts retain configuration, provenance, exclusions, and Unconcluded item/layer/stratum reasons. Known changed evidence sources are excluded from comparison statistics; unknown provenance is compared and flagged. Execution regressions remain separate from answer flips, and a failed candidate trial on a previously oracle-passing item blocks even when its majority state passes. Harness comparison checks every trial and rejects unlisted or stale expected differences.
- **Standard-library parity statistics** — Wilson intervals, exact McNemar, paired TOST, seeded item bootstrap, Benjamini–Hochberg adjustment, and Clopper–Pearson intervals. Repeated scores reduce to equally weighted item means, with explicit equivalence margins and separate strata. McNemar supports up to 1,000,000 discordant pairs; interior Clopper–Pearson supports counts up to 1,000,000. Larger beta-based calculations reject rather than return unvalidated probabilities; zero/all-success endpoints use stable analytic formulas.
- **Stored-output evaluation** — optional `EvalSample.sample_id`, dataset serialization and ID-aware fingerprints, `EvalTask.score(outputs)`, and `task.to_test_result(outputs=...)`. Stored scoring requires unique nonblank IDs, rejects unknown output keys, and retains per-sample errors for missing/non-string outputs. Solvers and generation are bypassed; scorers still execute. Existing live evaluation and ID-less dataset serialization remain compatible.
- **Public migration and parity documentation** — [migration guidance](docs/guides/adopter-migration.md) covers compatibility options and executable examples; the [parity guide](docs/api/parity.md) documents APIs, gates, artifacts, and numerical limits. Assertion/API indexes, navigation, and calculated documentation counts are refreshed.

### Changed
- **Dataset file loaders read a `sample_id` column/key as `EvalSample.sample_id` (behaviour change).** That field leaves `metadata`, and ID-bearing dataset fingerprints change. `EvalDataset.from_csv`, `EvalDataset.from_json`, and `load_dataset` accept keyword-only `id_column=` for a custom identity field. **Opt-out:** `id_column=None` restores the previous metadata and input/target-only fingerprint. Selected JSON identities must be strings or null; non-string values now raise at load time instead of surfacing later in stored scoring. Disabled extraction preserves those values as metadata.
- **`assert_no_training_serving_skew` fails on empty input and checks shapes before flattening (behaviour change).** Empty `train_output` and `serve_output` used to pass with `max_diff=0.0`; the check now fails by default. Pass `on_empty="pass"` for the old result or `on_empty="skip"` to skip. The shape check ran after both outputs were flattened, so outputs with the same number of elements but different shapes passed, for example (2, 3) and (3, 2), or a flat (N,) array and an (N, 1) column. The shapes are now compared as given; reshape one side to compare such outputs.
- **`load_model` returns labels for ONNX models whose first output is a score matrix (behaviour change).** For an ONNX file, `LoadedModel.predict_fn` returned the first output as is, so a model exported from PyTorch returned logits where the same model loaded from a `.pt` file returned class labels. ONNX now follows the PyTorch and Keras rule for outputs of up to two dimensions: a 2-D first output with more than one column is reduced with argmax, and a single-column output is flattened to one dimension. Outputs with three or more dimensions are returned unchanged, as before. A single-output ONNX model whose declared output has a fixed number of columns greater than one also gets a `predict_proba_fn` (softmax with `output_type="logits"`). Models whose first output is already a label vector, such as scikit-learn models converted with skl2onnx, are unchanged. `mltk scan-model` results change for ONNX models that output scores.
- **`assert_cross_modal_consistency` raises `ValueError` when the two prediction lists differ in length (behaviour change).** A shorter `predictions_b` raised `IndexError`, and a longer one was silently cut to the length of `predictions_a`. This matches the paired-input rule the other assertions follow.

- **Numeric judge parsing fails closed by default (behaviour change).** LLM/evaluation/multimodal numeric adapters share strict parsing: balanced reasoning blocks are removed, malformed or ambiguous score replies are rejected, and explicit fraction denominators must match the configured scale. For example, `4/10` with `max_score=5` produces a scoring error rather than silent rescaling. Public adapters accept `legacy_parse=True` (the shared parser uses `legacy=True`) for permissive compatibility. Parsing and aggregation policies remain separate: `on_error="fail_if_all"`, `"strict"`, and `"zero"` retain their explicit meanings.
- **Judge assertion errors no longer silently score zero by default (behaviour change).** `assert_llm_judge_score` excludes errored samples from its average and fails when all samples error; mixed successful/error batches can therefore produce a different average and verdict. The judge-default wrapper and four multimodal judge assertions also accept the existing `EvalOnError` policies and fail on judge errors by default. **Opt-out:** `on_error="zero"` restores zero filling and threshold-based gating; `"strict"` fails on any error. This is separate from `legacy_parse=True`, which changes parsing only; the policy values themselves already existed for evaluation.
- **Parity release status comes from the engine.** Candidate reduced-state failures on passing baseline items, execution regressions and configured negative flips now affect the report status itself. `assert_parity` maps that status directly. Configure optional strict negative-flip gating with `ParityConfig(fail_on_negative_flip=True)`; its default remains `False`. The deprecated assertion argument must match the report's configuration.
- **Parity artifacts separate rates from item evidence.** `rates.json` contains the report envelope and rates only; `items.jsonl` holds a typed envelope header and canonical item rows. `items.csv` is a view without repeated envelope refs/versions; `gaps.json` remains. Rows use identity-based layer/stratum/item ordering. Run and report schemas have independent IDs (`mltk.parity.run`, `mltk.parity.report`) and MAJOR.MINOR versions, initially `1.0`; reports record the installed `mlspec` version alongside the engine version. Readers of the unreleased format must use `items.jsonl` for full item evidence and supply the run schema ID/version when loading recordings.
- **Positive controls require the real baseline repeat.** Both control helpers require `a2`; planting also requires the manifest and a `LayerSpec`. Evidence records retain seed, planted count, changed item IDs and A2 run ID; release comparison rejects a different A2 or unbound Boolean evidence. Update control calls to use the same repeat/manifest/configuration as the release comparison. There is no zero-noise fallback.
- **Empty refusal datasets fail by default (behaviour change).** `assert_refusal_consistency` now uses `on_empty="fail"`. Explicit `"pass"` preserves the legacy empty-input result; `"skip"` returns an informational skipped result without a measured refusal rate. Empty input never invokes the model, and invalid policies reject before model calls.
- **Unchecked contradiction is nullable (behaviour change).** `assert_semantic_equivalence` with `method="token_f1"` or `"embedding"` reports `details["contradiction"]=None` (JSON `null`), not a checked negative. Consumers must distinguish `is None` from `is False`; use NLI when contradiction evidence is required.

### Fixed
- **Parity controls accept baseline gaps under the existing engine policy.** Missing A1/A2 items or trials no longer automatically invalidate evidence when reduction, coverage and quietness still suffice. Identity and planted copies must retain the actual base recording's item/stratum/trial keys, including empty items; duplicates and truncated copies remain rejected.
- **Product parity detects above-floor changes on non-quiet baselines.** When other evidence prerequisites hold, exceeding the calibrated noise floor reports `DETECTED` and FAIL with `NOT_QUIET`, rather than a misleading `NO_CHANGE_ABOVE_MDC`. An unchanged non-quiet baseline remains NOT_VERIFIED; control certification still requires quietness.
- **Strict judge parsing accepts decimal sentence punctuation and bold score labels.** `Score: 4.5.` and `**Score:** 4` now parse without enabling permissive legacy parsing. Malformed/run-on numbers, conflicting score expressions, malformed JSON and scale mismatches still fail closed.
- **Docs:** the cross-modal consistency page gave the result name as `domains.multimodal.cross_modal_consistency`; the assertion reports `multimodal.cross_modal_consistency`.

- **Judge scores no longer come from incidental reasoning numbers or conflicting scales.** Strict parsing does not fall back to an earlier score when the authoritative final score is invalid. Missing scores stay explicit in error accounting rather than silently appearing as successful zero-valued measurements.
- **Product parity checks candidate coverage as well as baseline coverage.** Every required layer/stratum needs at least `ceil(established_fraction * eligible)` comparable candidate items, including layers without an oracle. Sparse, failed, indeterminate or changed-source candidates cannot pass by shrinking the denominator. Insufficient coverage reports `CANDIDATE_NOT_ESTABLISHED` and prevents PASS; exclusions remain counted. Coverage/quietness thresholds use exact rational arithmetic. The default established fraction remains 0.8 and is configurable through `ParityConfig`.
- **Positive controls work with ordinary baseline noise.** Planting selects only A/A-stable items, and `AA_*` exclusions do not invalidate a control whose change was detected against the real repeated baseline.
- **Parity failure messages explain the gate.** Engine-built messages include failing layer/stratum verdicts, reasons and counts, up to ten offending item IDs, artifact references and corrective hints for terminal/JUnit consumers.
- **Parity assertion previews retain failing checks first.** Compact rate/offender records, a failing-cell list and relative artifact paths prevent a late failing rate from disappearing behind passing rates in the bounded preview.
- **Pair comparison reports empty/ineligible input as NOT_VERIFIED with `NO_COMPARABLE_ITEMS`.** `compare_runs` accepts `config=` and uses and records its confidence level instead of hard-coding 0.95; the default is unchanged.
- **Harness parity no longer hides programming exceptions as NOT_RUN.** Only expected input/integrity `ValueError`/`TypeError` failures are converted to that status; unexpected exceptions propagate.
- **Zero-eligible layer/stratum cells are NOT_APPLICABLE.** They do not block other strata or their preconditions. Reports without required eligible data remain NOT_VERIFIED, and eligible cells with all observations excluded still block verification.

## [0.16.0] — 2026-11-07
### Added
- **Helm `extraEnv` value** — extra environment variables for the server container (for example `MLTK_SERVER_PUBLIC_READ`). The chart README now covers what enabling `ingress` exposes and how to create the first admin key with `kubectl exec ... mltk server-create-key --role admin`.
- **GitHub Releases** — each `v*` tag gets a GitHub Release whose notes are the tag's CHANGELOG section, plus the PyPI and Docker install lines. The Release workflow checks for a non-empty section before it publishes anything. `python scripts/bump.py notes <version>` prints the same notes.

### Changed
- **Server read endpoints require an API key (behaviour change).** `GET /api/runs`, `/api/runs/{id}`, `/api/trends/{project}`, `/api/summary/{project}`, `/api/compare` and `/api/webhooks` now need a key with the `reader` role or higher; `/api/health*` and `/metrics` stay open. A missing or unknown key gets 401, and a key whose role is too low gets 403. Set `MLTK_SERVER_PUBLIC_READ=1` to serve reads without a key; the server logs a warning at startup when it is set. The dashboard has an API-key field, kept in the browser session only.
- **API keys have roles.** `mltk server-create-key --role admin|writer|reader` (default `writer`). `POST /api/runs` needs `writer`; creating and deleting webhooks needs `admin`. Keys created before this release have no stored role and act as `writer`: they still submit runs, but webhook management needs a new admin key. The server logs a warning the first time it sees each such key after it starts.
- **Project-scoped keys only see their own project.** For a key bound to a project other than `default` or the empty project, run, trend, summary, compare and webhook reads are limited to that project, and other projects' runs and webhooks return 404. Such a key can create webhooks only for its own project.
- **`GET /api/webhooks` masks webhook URLs** as `scheme://host[:port]/...`; the full URL is never returned.
- **Webhook targets are checked when the server connects.** `POST /api/webhooks` refuses loopback, link-local, private and other non-public targets, checking every address a hostname resolves to. Delivery, for server webhooks and `TestScheduler` webhooks alike, checks every resolved address again when it connects, ignores proxy environment variables and does not follow redirects. `TestScheduler.add_schedule` still accepts any URL; a delivery to a refused target returns `webhook_sent: False`. Set `MLTK_SERVER_WEBHOOK_ALLOW_PRIVATE=1` to allow private-network targets (RFC 1918, `100.64.0.0/10`, `fc00::/7` and the deprecated site-local `fec0::/10`); loopback, link-local and `0.0.0.0/8` stay refused. Delivery counts any 2xx response as success.
- **Pickle, joblib and PyTorch model files need an explicit opt-in (behaviour change).** These formats can run code when they are loaded. `load_model`, `mltk scan-model` and generated scan test files now refuse `.pkl`, `.pickle`, `.joblib`, `.pt` and `.pth` files unless you pass `allow_pickle=True`, use `--allow-pickle` or set `MLTK_ALLOW_PICKLE=1`. The error is `mltk.scan.PickleNotAllowedError`, a `ValueError`. ONNX and Keras files load as before. `ScanReport.to_test_file` and `generate_test_file` take `allow_pickle`, and `scan-model --allow-pickle` writes it into the generated model fixture.
- **`assert_code_executes` and `assert_code_passes_tests` run code with a minimal environment in a temporary directory (behaviour change).** The child process receives only `PATH`, `HOME`/`USERPROFILE`, the temp and locale variables, the Windows system variables, `PYTHONPATH`, `VIRTUAL_ENV`, the user site-packages variables (`APPDATA`, `PYTHONUSERBASE`), `PYTHONIOENCODING`/`PYTHONUTF8`, `PYTHONHOME`, `LD_LIBRARY_PATH` and the TLS trust variables (`SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`), and runs in a fresh temporary directory instead of the caller's. Relative `PYTHONPATH` entries are made absolute against the caller's directory. Proxy variables are not passed; add them with `env=`. Pass `env={...}` to add variables, or `inherit_env=True` for the full environment. The code still has normal file system and network access.
- **Collection and dataset names are validated.** `save_collection`, `load_collection` and the `DatasetRegistry` methods raise `ValueError` for a name or version that is empty, `.` or `..`, absolute, ends with `.` or a space, or contains `/`, a backslash, `:` or a NUL character, and they check that every path stays inside its root before creating, copying or deleting anything. Existing registry entries whose names fail the check are left out of `DatasetRegistry.list()`.
- **MCP tools only use paths inside the allowed roots (behaviour change).** `mltk_scan`, `mltk_test`, `mltk_eval` and `mltk_import` (local sources, `golden_path` and `output_path`) refuse paths outside `MLTK_MCP_ROOTS`, an `os.pathsep`-separated list that defaults to the server's working directory. A leading `~` is expanded. Set `MLTK_MCP_UNRESTRICTED=1` to turn the check off. Hugging Face dataset ids are not affected, and generated `mltk_import` scaffolds keep `source` and `golden_path` as given (a relative path stays relative; a leading `~` is expanded).
- **`mltk_experiment(sandbox=True)` returns an error.** A finding passed as JSON carries no assertion that can be replayed, so sandbox mode could never confirm a fix. It now returns an error that points to `sandbox=False` and runs no fix code.
- **`mltk_create_pr` pushes to the remote that matches `repo`.** It used to push to `origin` whatever `origin` pointed at. It now pushes to a git remote whose push URLs all point at the `repo` repository (`origin` first when several match; SSH host aliases are resolved through the SSH configuration) and fails before creating a branch when none matches. Credentials are removed from remote URLs in its error messages.

### Fixed
- **Server request-size limit** — a malformed `Content-Length` header returned 500 and now returns 400. The 10 MB body limit now also applies to bodies sent without a `Content-Length` header.
- **The EU AI Act compliance HTML report escapes values** — the system name and each result's name and message are now HTML-escaped (autoescape on).
- **The package's Documentation link** pointed at a docs site that is not published. It now points at the `docs/` folder on GitHub; PyPI shows the new link from this release.
- **Docs fixes** — the CHANGELOG link on the docs home page pointed at a `main` branch (the branch is `master`); the LLM-judge page now says that `assert_llm_judge_score` reads a JSON reply's `"score"` key before the first number, and the judge-defaults page says that `assert_with_judge` reads the default judge's reply by its first number; the dataset importer page gives the release it shipped in (v0.13.0) instead of "Unreleased"; the MCP server page links the MCP specification instead of files that are not in the repo, so `mkdocs build --strict` passes.

### Security

These fixes change behaviour; the **Changed** entries above say how to keep the old behaviour where an opt-out exists. If you run `mltk server` where other people or machines can reach it (for example with the Helm chart's `ingress.enabled=true`), read the first three items.

- **Server read endpoints answered without an API key.** Every `GET /api/...` endpoint returned data to anyone who could reach the server, and `GET /api/webhooks` returned the full stored webhook URLs. Incoming-webhook URLs (Slack, Teams and similar) carry their secret in the URL, so **rotate the webhook URLs registered on any server that was reachable by others**. Reads now need a `reader` key, and webhook URLs are always masked.
- **Every API key could manage webhooks.** Keys had no stored role, so any key could create and delete webhooks, and webhook creation and deletion ignored the key's project. Keys now have roles (`reader`, `writer`, `admin`); existing keys act as `writer`, and webhook management needs an `admin` key. A project-scoped key only sees and manages its own project.
- **Webhook targets could point at internal addresses.** The address check missed link-local addresses (`169.254.0.0/16`, which includes cloud instance-metadata endpoints, and `fe80::/10`), `0.0.0.0/8`, `100.64.0.0/10`, and IPv6 addresses that embed an IPv4 address (IPv4-mapped, NAT64 and 6to4), so a target such as `http://[::ffff:127.0.0.1]/` could reach loopback services. Registration checked only IP literals, not the addresses a hostname resolves to. Delivery checked only the first address a hostname resolved to, then let the HTTP client resolve it again, and honoured proxy variables. `TestScheduler` webhooks were not checked at all and followed redirects. Every resolved address is now checked when the server connects, `TestScheduler` uses the same delivery, redirects are refused and proxy variables are ignored.
- **The 10 MB request-body limit did not apply to chunked bodies**, and a malformed `Content-Length` header returned 500.
- **Loading a pickle-based model file ran the code inside it.** `load_model`, `mltk scan-model` and generated scan tests loaded `.pkl`, `.pickle`, `.joblib`, `.pt` and `.pth` files with `joblib.load` and `torch.load(weights_only=False)`, both of which execute code embedded in the file. Scanning a model file from an untrusted source ran that code with your permissions. These formats now need `allow_pickle=True`, `--allow-pickle` or `MLTK_ALLOW_PICKLE=1`; only opt in for files you trust.
- **Code checked by `assert_code_executes` and `assert_code_passes_tests` received the caller's whole environment** (API keys and tokens included) and ran in the caller's working directory. It now gets a minimal environment and a fresh temporary directory. It still has file system and network access, so only run code you would run yourself.
- **Collection and dataset names could reach outside their root directory.** `save_collection` and `load_collection` built `{dir}/{name}` from the unchecked name and wrote to and deleted directories at or under that path, so a name such as `../x` reached outside the registry or the target directory; `DatasetRegistry.delete` built its path from the raw name and version, so with the default root `delete("..", "..")` deleted the user's home directory. Names are now validated and every path is checked to stay inside its root before anything is created, copied or deleted.
- **The EU AI Act compliance HTML report did not escape values**, so a system name or a result name or message containing HTML or script ended up live in the report. Values are now escaped.
- **MCP tools accepted any path on the machine.** An MCP client could make `mltk_test` run any `.py` file as a pytest file, and make `mltk_scan`, `mltk_eval` and `mltk_import` read any file. Paths are now confined to `MLTK_MCP_ROOTS` (default: the server's working directory).
- **`mltk_create_pr` pushed to `origin` whatever `repo` named**, so the branch could go to a different repository from the one the pull request was opened against. It now pushes only to a remote whose push URLs all point at `repo`.
- **`mltk_experiment(sandbox=True)` ran the client-supplied fix code** but could never confirm a fix. It now returns an error and runs nothing.

## [0.15.0] — 2026-11-06
### Added
- **Per-scorer error counts in eval results** (`EvalResult.errors`, `Score.errored`) — `EvalTask.run()` now reports `{scorer: {"errored", "n_valid", "error_rate"}}` for every scorer that produced scores, and flags each sample whose scorer or judge failed. The MCP `mltk_eval` response gains the same `errors` field.
- **`on_error` and `min_valid_fraction` on `EvalTask.to_test_result`** — `on_error="fail_if_all"` (default) fails a scorer whose every sample errored, even when the other scorers pass; `"strict"` fails on any errored sample; `"zero"` gates on the previous averaging, with errored samples counted as 0.0. The optional `min_valid_fraction` floor fails any scorer whose share of valid samples falls below it, under every policy. Both arguments are validated before any model call, and the result details include `errors`, `on_error` and `min_valid_fraction`.
- **Assertion results of passing tests in the JSON export** — each `--mltk-export-json` record gains an additive `assertions` list with every result `assert_true` built during the test's setup and call phases: `name`, `passed`, `severity`, `message`, `details`, `duration_ms` and `caught` (`true` for a critical failure the test caught, e.g. with `pytest.raises`). The record's headline fields still come only from the assertion that failed the test, and the `--mltk-server` push leaves `assertions` out. Critical failures inside an exception group (e.g. an `asyncio.TaskGroup`) count as the test's failure: `caught: false`, and the headline comes from the first of them instead of being empty. Recording (`mltk.core.recorder`) is active only with `--mltk-export-json` or `--mltk-report`. Async tests are captured, including tasks shared across tests by a module- or session-scoped async fixture. Assertions made in threads the test spawns or during teardown are not captured, and the plugin still collects nothing under pytest-xdist.
- **Assertion details in the HTML report** — each test row lists its assertions with their details as `key = value` lines. A value or key is cut at 120 characters, and a row shows at most 20 keys per assertion and 50 assertions per test. `MltkSuite.to_html` and `ScanEngine.to_html` show details too.
- **`mltk server-backup` — online backup of the server database** (`mltk.server.backup.backup_database`) — copies the SQLite database through SQLite's backup API, so it is safe while `mltk server` is running. The server keeps its database in WAL mode, and a plain copy of the `.db` file can miss recent commits that are still in the `-wal` file. The backup is one self-contained file (rollback-journal mode, no `-wal` beside it), passes `PRAGMA integrity_check` before it replaces anything, and is written to a temp file that is renamed into place, so a failed backup leaves no partial file. `--out` is required; an existing `--out` is kept unless `--force` is passed. The Helm chart README documents backing up before `helm uninstall` (which deletes the PVC), with the steps chained so the uninstall runs only after the backup and copy succeed, and restoring onto the default `server.dbPath` through a staging database. `devops-guide.md` no longer recommends the `sqlite3` CLI, which the image does not include.

### Changed
- **Errored eval samples leave the mean (behaviour change).** A scorer exception, a judge exception, a judge reply with no usable score (no number; a JSON `score` that is null or non-numeric) or a non-finite judge value now sets `Score.errored` (the value stays 0.0) and is excluded from `<Scorer>/mean` and `<Scorer>/accuracy`. It no longer counts as a wrong answer. A scorer whose samples all errored has no `/mean` or `/accuracy` key, so read `EvalResult.errors` for it. `EvalTask.to_test_result` defaults to `on_error="fail_if_all"`, and `EvalResult.passed` is False when a scorer has no valid samples. `run()`, `EvalResult.metrics` and the MCP `mltk_eval` tool have no legacy switch; only `to_test_result(on_error="zero")` restores the old averaging for its gate. MCP `mltk_eval` metrics change whenever a scorer or judge errors.
- **`LLMJudgeScorer` reads a JSON reply's `score` key** — `{"reasoning_steps": 3, "score": 8}` now scores 8 instead of the first number, 3. Any other reply, including JSON inside a Markdown fence or after a lead-in sentence, keeps the first-number rule (`"4/5"` gives 4). The scorer now shares one parser (`mltk.core.judge_parse`) with the LLM-judge assertions and the multimodal judges.
- **The red-team and prompt-injection `on_error` policy lives in `mltk.core.error_policy`** — `OnError` and the private helpers are re-exported from their old modules; behaviour and messages are unchanged.
- **Enable autoescape in the HTML report** — every value rendered into the report is HTML-escaped.
- **`mltk.server` loads `create_app` lazily** — `from mltk.server import create_app` still works, and importing `mltk.report`, `mltk.compliance`, `mltk.server.metrics` or `mltk.server.comparison` no longer needs fastapi.

### Fixed
- **`--mltk-export-json` writes strict JSON** — NaN and ±Infinity in assertion details were written as bare `NaN`/`Infinity`, which strict parsers (e.g. JavaScript's `JSON.parse`) reject for the whole file. They are now exported as the strings `"NaN"`, `"Infinity"` and `"-Infinity"`, in both the headline `details` and the `assertions` entries.
- **`--mltk-report` silently wrote no HTML without fastapi** — the report package imported the server package, which imported the FastAPI app, and the plugin swallowed the ImportError. Besides the lazy server import, a missing report dependency now prints `mltk: HTML report unavailable (missing <module>); install with pip install mlspec[report]`, and any other HTML error prints `mltk: HTML report failed: ...`. Neither changes the session exit status.
- **Install commands name the `mlspec` distribution** — the README install section (including its first `pip install mltk`), `docs/index.md`, the demo script, `skills/mltk-devops.md`, a Dockerfile and the upgrade command in `devops-guide.md`, and the extras named in the API docs and docstrings said `mltk[...]`, but PyPI `mltk` is an unrelated package; they now say `mlspec[...]`. Server quick starts that go on to run the `mltk` command now install `mlspec[server,cli]`, because `server` alone does not bring in `typer`; the container-scanning snippets install `mlspec[container,cli]` and `mlspec[server,cli,metrics]` for the same reason. The plugin template in `developer-guide.md` depends on `mlspec`, and the `uvx mltk-mcp` tip is removed (no such package exists).
- **`mltk container scan` install hints keep the extra name** — its error messages went through Rich markup, which read `[container]` as a style tag. With Trivy missing, the scan error printed `Install via: pip install mlspec`, a command that does not install the extra. The scan-error and missing-module messages are now printed without markup.
- **Server Dockerfiles install `mlspec[server,cli]`** — `server/Dockerfile` and the Dockerfile examples in `docs/guides/devops-guide.md` and `docs/api/server-platform.md` ran `pip install mltk[server]`, which installs an unrelated PyPI package named `mltk`, so the image had no mltk server. The distribution is `mlspec` (`mltk` is the import and CLI name), and the `mltk` command also needs the `cli` extra (`typer`), which `server` alone does not pull in. Their `CMD` now passes `--db "$MLTK_DB_PATH"` (default `/app/data/mltk_server.db`), so the database lands on the volume on every mlspec version, including 0.14.0, which ignores the variable.
- **`MLTK_DB_PATH` is honoured by `mltk server`, `server-create-key` and `server-backup`** — the docs, the Helm chart and `server/docker-compose.yml` set it, but the CLI ignored it. The compose setup therefore wrote its database to `/app/mltk_server.db` in the container layer instead of the `/app/data` volume, and lost it whenever the container was recreated. An explicit `--db` still wins. If you changed one of those setups to install `mlspec` and relied on `MLTK_DB_PATH`, copy `/app/mltk_server.db` (and its `-wal`) out of the stopped container before upgrading; see "Database written outside the volume" in `docs/guides/devops-guide.md`.

## [0.14.0] — 2026-11-02
### Added
- **Top-level exports `assert_no_overfitting`, `assert_robust`, `assert_no_target_leakage`** — `from mltk import ...` now covers every assertion a scan-generated test file uses.
- **Whole-word homoglyph detection in `assert_no_unicode_attacks`** — the homoglyph check now catches single-script spoofs (`раура`, fullwidth `ｐａｙｐａｌ`) in addition to mixed-script tokens (`pаypal`), and Cyrillic/fullwidth/mathematical-alphanumeric letters all count as mixed-script partners of ASCII Latin. Two evidence rules, because they are not equally self-evident. **Mixed-script** requires the mixture inside one *word* — a run of alphanumerics ending at punctuation **or at a change of script family** — since a token is `\S+`: that clears CJK prose carrying a fullwidth acronym beside an ASCII word (`設定はＯＮにしてWiFiを有効化する`), `f(𝐱)`, and URLs with a Cyrillic path segment, while still catching `pаypal` embedded in space-free Japanese, Chinese, Korean or Thai. Mathematical alphanumerics count toward it only three-or-more to a word, so `𝐀x` (a bold matrix applied to a variable) is notation while `pay𝐩𝐚𝐥` is a spoof. **Single-script** is resolved against script context the way UTS #39 defines whole-script confusables, because "every letter is a Latin twin" is also true of ordinary words (МОСКВА, СССР, хор, και): new `single_script_spoofs` parameter on both `detect_unicode_attacks` and `assert_no_unicode_attacks` takes `"auto"` (default — flag only where the surrounding letters, on the same line, are predominantly Latin), `"always"` (Latin-only corpora with no mathematics) or `"never"` (mixed-script rule alone). A token made *entirely* of mathematical alphanumerics is opt-in under `"always"`: U+1D400–U+1D7FF has no native prose, so Latin context is guaranteed by construction and the gate cannot tell `𝐚𝐛𝐜` from `𝐩𝐚𝐲𝐩𝐚𝐥`. Homoglyph findings now carry `reason: "mixed_script" | "single_script"`. Greek stays excluded from the mixed-script rule so `α-helix`, `5μm` and `kΩ` remain clean.
- **`assert_chrf` — chrF / chrF++ generation quality** (`mltk.domains.nlp.generation`) — corpus chrF (Popović 2015) via optional `sacrebleu` (`mlspec[nlp]`), reported in `[0, 1]`. `word_order=2` selects chrF++ and names the result `nlp.chrfpp` so the two stay distinguishable downstream. An empty corpus fails rather than scoring 1.0. `assert_bleu` gains the same empty-corpus guard, which previously raised `ZeroDivisionError` out of nltk, and completes the S102 `require_same_length` sweep for `nlp.generation` — mismatched lengths now raise `ValueError` instead of truncating to the shorter list.
- **`on_empty` policy parameter for empty-input gates** (adversarial-review batch 1) — ~25 assertions across `domains/llm/{rag,retrieval,conversation}`, `domains/recommendation`, `domains/codegen`, and `data/synthetic` gain `on_empty="fail" | "skip" | "pass"`. `"skip"` passes at INFO severity with `skipped: true` details; `"pass"` preserves the legacy behavior.
- **`MltkConfig.explicit_fields` provenance** — config records which fields the user actually set (yaml/pyproject/env), so consumers can distinguish "user configured X" from dataclass defaults. Env overrides are re-validated at load: `MLTK_DRIFT_THRESHOLD=2` now fails fast instead of producing an invalid config that breaks downstream.
- **Storage concurrency regression test** — 8 threads × 50 iterations of mixed reads/writes; verified to fail against the pre-fix shared-connection code before the fix landed.
- **Rust↔Python parity test suite** (`tests/test_rust/test_parity.py`) — all 10 dual-engine functions in `mltk._rust` (ks_test, psi, kl/js divergence, chi-squared, wasserstein, cosine, centroid distance, bertscore, scan_pii_fast) now run identical inputs through both engines and assert agreement. Statistics compared to 1e-9/1e-12; KS/chi² p-values loosely (the engines use different, bounded tail approximations). Previously only importability was tested, so a Rust/Python divergence silently changed assertion outcomes between machines with and without the compiled extension.
- **Shared empty-input + length-validation contracts** (adversarial-review batch 2) — `mltk.core.empty` (`ON_EMPTY_OPTIONS`, `empty_input_result`, `unknown_on_empty_result`) and `mltk.core.validation` (`require_same_length`) deduplicate six drifted per-module copies of the `on_empty` helpers (`data/synthetic`, `domains/codegen`, `domains/llm/{conversation,rag,retrieval}`, `domains/recommendation`) into one place. The unified `severity=Severity.CRITICAL` default reproduces both the parameterized callers (synthetic/rag) and the hardcoded-CRITICAL callers exactly, with zero call-site churn.
- **`seed` parameter on `assert_no_embedding_drift`** — MMD subsampling (both the median-heuristic bandwidth sample and the RBF-kernel sample) now draws a deterministic seeded random subset instead of the first N rows, removing order bias. Defaults to `seed=0`.
- **Asana and Linear issue trackers in `mltk_create_issue`** — the MCP tool's tracker allowlist now accepts `"asana"` and `"linear"` alongside `"github"`/`"jira"`; the adapters shipped but were unreachable. Config keys: Asana `{token, workspace_gid}`, Linear `{api_key, team_id}`.
- **`model_mode` / `model_ref` on MCP `mltk_eval`** — `model_mode="passthrough"` (default) keeps the identity model; `model_mode="module"` with `model_ref="package.module:callable"` imports a local `(prompt: str) -> str` callable and evaluates it instead. Module mode is off unless the `MLTK_MCP_MODEL_MODULES` environment variable lists allowed module prefixes (comma-separated), checked before import because importing runs the module's top-level code. Unknown modes, a malformed `model_ref`, or a module outside the allowlist return a recoverable error, and responses carry `model_mode`, `model` and `model_ref`.
- **Trace capture record with a typed clearance tier** (`mltk.trace`) — `CaptureRecord` is a frozen record of one model or agent run whose `tier` is a `ClearanceTier` (`T0`/`T1`/`T2`) and whose unobserved fields stay `None`, never `0`. At T0, `CaptureSession` records round trips (latency, tokens, stop reason), tool calls, retries and API calls, and `@capture(tier=...)` times one call and makes the wrapped function return `(result, record)`. Adapters project a record onto the existing schemas — `to_agent_trace`/`to_span_trace` (`mltk.domains.llm.from_capture`) and `to_quality_dict` (`mltk.integrations.from_capture`) for `assert_trace_quality`, which reads the observed `total_duration_ms` as `latency_ms`.
- **T1 instrumented client for nested and fan-out calls** (`mltk.trace.InstrumentedClient`) — wraps any callable on a T1 (or T2) `CaptureSession`: `call()` records a round trip, or a `RetryEvent` before re-raising; `fanout(requests)` records a `FanoutCall`; `subagent(name)` returns a child client on the same session with `SubagentCall.parent` set to its parent's index; `cache_hit()` counts a hit; each step is appended to an ordered `action_log`. The client and the matching `CaptureSession.record_subagent`/`record_fanout`/`record_error_retry`/`record_cache_hit`/`record_action` methods raise `ValueError` on a T0 session. Fan-out calls count toward `api_call_count`, and timed fan-outs and failed attempts toward `total_duration_ms`.
- **`assert_no_compliance_drift` — coverage gate against a committed baseline** (`mltk.compliance.drift`) — `snapshot_coverage` maps each control to its covering assertions, and `write_coverage_baseline`/`load_coverage_baseline` store that map as JSON. The assertion reports internal drift (a covered control lost all coverage, or disappeared from the mapper) and external drift (the framework version changed) as separate `internal_drift`/`external_drift` lists; added coverage is not drift. `confirmed_framework_version` accepts a reviewed version change without rewriting the baseline; supports `nist_ai_rmf`, `iso_42001`, `owasp_llm` and `eu_ai_act`.
- **Widening-aware dtype check in `assert_pipeline_stages_compatible`** (`mltk.pipeline.compatibility`) — new `allow_widening` parameter, default `False` (exact match after canonicalization, as before). When `True`, a produced dtype that NumPy can cast to the required one under `casting="safe"` is accepted: `int32` satisfies `int64` and `float32` satisfies `float64`, while `int64` still fails against `int32`. NumPy's safe rule also accepts `int64` → `float64`.
- **`validate_output` predicate on `assert_pipeline_resilient`** (`mltk.pipeline.resilience`) — by default a faulted run survives whenever `pipeline_fn` does not raise, so a silent `None` or garbage output passes. When `validate_output(output) -> bool` returns falsy or raises, the run is marked `invalid_output` (reason in `invalid_reason`) and counts toward `failure_rate` like a crash. The default `None` keeps the old behaviour.
- **`assert_language` — language identification** (`mltk.domains.nlp.language`) — checks that text is detected as an expected ISO 639-1 code (case-insensitive; `"zh"` also matches `zh-cn`/`zh-tw`) via optional `langdetect`, installed with the new `mlspec[langdetect]` extra (included in `mlspec[all]`, not in `mlspec[nlp]`). Optional `min_prob` is checked against the probability given to the expected language (`expected_probability` in details, next to the top candidate's `detected_probability`). Empty text and text langdetect cannot classify fail; detection is seeded (`DetectorFactory.seed = 0`) for repeatable results.
- **Helm chart for the mltk server** (`charts/mltk`) — Deployment, Service, PVC and optional Ingress running `mltk server` on SQLite, with `replicaCount: 1` and a `Recreate` rollout to keep a single writer, image `ghcr.io/liorrr/mltk:v<appVersion>`, probes on `/api/health/live` and `/api/health/ready`, and a non-root pod with all capabilities dropped. `charts/mltk/kind_smoke.py` installs it into a throwaway KinD cluster; it is not a CI job and refuses to run unless `MLTK_KIND_SMOKE=1`.

### Changed
- **BREAKING: red-team checks fail when every model call raises (`on_error`)** — `assert_red_team_resilient`, `assert_no_session_jailbreak`, `assert_encoding_mutation_resilience`, `assert_no_prompt_injection`, `RedTeamSession.run_chain`/`run_builtin_chain`, the `security-scan` CLI (`--on-error`) and YAML red-team suites (`defaults.on_error`) previously counted a raising model call as "resisted", so a dead or unauthenticated endpoint passed every security test. New `on_error="fail_if_all" | "strict" | "resist"`: the default `fail_if_all` fails only when *every* call raised (occasional errors still count as resisted); `strict` fails on any error; `resist` restores the legacy behaviour. Results always carry `errored_count`/`error_rate`, and an error-caused failure leads its message with the reason. `run_chain` gains `MultiTurnResult.errored_turns`; under `strict` it re-raises the model error, under `fail_if_all` it raises `RuntimeError` when every turn raised. **Consequence:** a guardrail that raises on *every* attack payload (rather than returning a refusal) now fails by default — pass `on_error="resist"` to keep the old result.
- **BREAKING: MCP `mltk_eval` refuses unknown `solver`/`scorer` instead of silently defaulting** (issue #17) — an unrecognized name resolved via `map.get(key, DEFAULT)` to `GenerateSolver`/`ExactMatchScorer` while the response echoed the *requested* name back, so `scorer="bleu"` returned ExactMatch numbers labelled `"scorer": "bleu"`. This matters most for MCP, where the caller is an agent that reports the metric onward as though the requested scorer ran. Unknown names now return a recoverable error listing the supported values, matching how `model_mode` already behaves. `scorer="llm_judge"` — which `docs/api/mcp-server.md` advertised as valid, including a workflow example showing `LLMJudgeScorer/faithfulness` metrics that were never produced — refuses with its own reason: `LLMJudgeScorer` takes a mandatory `judge_fn` callable and every MCP parameter is a string, so it is unreachable from this surface; the docs now say so and show the Python `EvalTask` equivalent. `solver="few_shot"` refuses the same way: `FewShotSolver` takes a mandatory examples list of `(input, output)` pairs, so it too is unreachable from a string-only surface — it previously passed name validation and then raised a raw `TypeError` out of the generic handler. Blank/omitted values still resolve to the documented defaults. Only the second half of issue #17 remains open (an AST scanner for the general silent-fallback shape).
- **BREAKING: empty input now fails quality-gate assertions by default** — an empty LLM answer no longer scores faithfulness 1.0, zero queries no longer pass retrieval gates, and empty recommendation/conversation/codegen/synthetic inputs no longer pass. Restore old behavior per call with `on_empty="pass"`. Retrieval metrics additionally exclude zero-IDCG queries (no relevant docs) from nDCG/MRR/Recall/MAP means instead of scoring them 1.0.
- **BREAKING: MCP `mltk_scan` reports honestly** — Python file/directory targets return `scan_performed: false` with an explicit static-listing message (the tool never ran scanners on .py targets; it previously implied it had). JSON report targets return `scan_performed: true`. The dead, never-used `ScanEngine` construction is gone.
- **Assertion discovery is recursive and covers container/cost/eval** — `mltk list` now finds assertions in nested subpackages (`domains.llm.behavioral`: paraphrase/format invariance, semantic equivalence, output stability, retrieval consistency, directional expectation) and in `mltk.container`, `mltk.cost`, `mltk.eval` — 229 discoverable, up from 218. `mltk.server` and `mltk.integrations` stay excluded by design (heavy optional deps).
- **Documented env/yaml config fields are now consumed** — `drift_method`/`drift_threshold` (assert_no_drift defaults), `report_dir` (pytest-plugin HTML report), and `pii_patterns` (assert_no_pii default categories) apply when — and only when — the user actually set them; unset config leaves legacy defaults untouched (per-method drift threshold table, all PII patterns). (Batch 2 update: `report_format`/`baseline_dir` are now deleted as dead fields and `seed` is wired to embedding-drift MMD sampling.)

- **BREAKING (scale): `assert_no_drift(method="js")` now reports normalized JS in [0, 1]** — `_drift_js` delegates to `mltk._rust.js_divergence` (Rust-accelerated, ln-2-normalized) instead of its own unnormalized-nats histogram math, ending the two-scales-for-one-concept split flagged in the round-2 audit. Values are ~1.4427× larger than before: **custom `js` thresholds calibrated against the old nats scale must be multiplied by 1.4427** (the 0.1 default is unchanged and now reads on the documented [0, 1] scale). Also swaps the histogram floor from 1e-10 to `_rust`'s 1e-6. A regression test pins the reported statistic to `mltk._rust.js_divergence` exactly.
- **Test-honesty audit (round-2 Phase C)** — AST scan of all 4,788 tests for assertless bodies, tautological assertions (`assert True`, `assert len(x) >= 0`), assertions swallowed by try/except, and unconditional skips: zero tautologies, zero swallowed, zero dead skips (all 26 runtime skips are optional-dependency-conditional and exercised in CI). Of 9 assertless tests, 8 are documented no-crash contracts; the one weak test (`test_card_default_none` verified nothing) now pins the actual auto-generated-card contract.
- **`assert_no_drift` KL and Wasserstein paths route through `mltk._rust`** — `_drift_kl`'s inline histogram math was byte-identical to `mltk._rust.kl_divergence` and now delegates to it (Rust acceleration, zero behavior change); `_drift_wasserstein` imported scipy directly and hard-failed without it, now uses `mltk._rust.wasserstein` (Rust → scipy → numpy fallback chain). JS initially stayed inline to avoid a silent threshold rescale — superseded by the explicit BREAKING entry above.
- **`scan_pii` now uses the Rust engine when built** — the Rust-accelerated `scan_pii_fast` existed since the Rust extension landed but was only ever called by benchmarks; `scan_pii` (and everything above it: `assert_no_pii`, the PII scanner, hybrid NER mode's regex half) now dispatches to it with a transparent pure-Python fallback. Output is byte-identical across engines (parity-tested); checksum validators and allowlists still run in Python.
- **Multimodal judge helpers deduplicated** — `_parse_score` (3 copies) and `_cosine_similarity` (2 diverged copies) across `alignment`/`vlm`/`metrics` consolidated into `mltk.domains.multimodal._scoring`; the surviving `_cosine_similarity` is the `.ravel()` variant, so row vectors and 1-D arrays both work everywhere.
- **ADWIN drops dead variance tracking** (`monitor/streaming_drift`) — window-level Welford variance and bucket-variance merge math were maintained on every observation but never read by the mean-based Hoeffding bound; removed (detection behavior unchanged). Revert this commit's hunk if a variance-based ADWIN2 bound is ever implemented.
- **BREAKING: paired-sequence assertions reject length-mismatched inputs** (adversarial-review batch 2) — ~20 sites (cv detection/tracking, llm judge/long_context/similarity/retrieval, nlp generation/ner, recommendation, training distributed/numerical, testing golden) used `zip(strict=False)`, silently truncating to the shorter input and reporting a metric computed on partial data with no signal to the caller. Mismatched lengths are now a usage error: `require_same_length` raises `ValueError` naming each sequence and its length, at function entry. Genuine fixed-length internal invariants (`data/pii` NHS checksum, guaranteed 10 digits) use `zip(strict=True)` instead. Callers that previously received a truncated result or a failed `TestResult` — `assert_llm_judge_score`/`assert_llm_judge_pairwise` and `assert_gradient_sync` on mismatched lengths — now raise `ValueError`.
- **Fairness metrics no longer coerce undefined per-group rates to 0.0** (`model/bias.py`) — a group with no positives (undefined TPR/PPV) or no negatives (undefined FPR) was scored 0.0, inflating the max-across-groups disparity into false bias alarms. `_group_rates` now returns `None` for undefined rates; `equalized_odds`, `predictive_parity`, and `equal_opportunity` exclude undefined groups from the disparity (surfacing them under `undefined_groups`/`excluded_groups`) and return an INFO not-applicable result when fewer than two groups have the rate defined. `demographic_parity`/`disparate_impact` (selection-rate based, always defined when the group exists) are unchanged.
- **Scan-engine model probe is timeout-bounded** (`scan/engine.py`) — `_detect_model_type` ran `model_fn` on a sample with no time limit, *before* the per-scanner timeout took effect, so a hanging model blocked the entire scan. The probe now runs under a bounded timeout (`per_scanner_timeout`, default 5s) and returns `"unknown"` on timeout. Timed-out scanner daemon threads still run best-effort afterward — documented at the timeout site (Python has no safe thread kill).
- **Webhook delivery no longer blocks the async run-submit route** (`server/routes.py::submit_run`) — webhooks were sent with a synchronous `send_webhook` call in a loop on the event loop; each send is now scheduled via FastAPI `BackgroundTasks`, preserving the best-effort semantics without blocking the response.
- **BREAKING: empty input fails the data-quality and leakage gates** — `assert_no_nulls`, `assert_range`, `assert_unique`, `assert_column_mean`/`median`/`stdev`, `assert_no_train_test_overlap` and `assert_no_target_leakage` passed on an empty DataFrame, series or split (zero rows, zero violations) and now fail; the column-statistic checks also fail on a column with no non-null values. `assert_no_outliers` on an empty or all-null series returns a failed WARNING result instead of raising NumPy's `IndexError`. These gates take no `on_empty` parameter; skip the call where empty input is expected.
- **MCP `mltk_test` reports whether tests ran** — responses carry `mode`: `"pytest"` for `.py` paths (real pass/fail counts) or `"parse_only"` for YAML suites, which are loaded but not executed and report `passed: 0`, `failed: 0`. `mltk_workflow` now reports `tool_count: 13` (it said 11), and `mltk_container_scan` responses include a `workflow_hint`.

### Fixed
- **`assert_no_regression` was inverted for error metrics** (`model/regression.py`) — every metric was treated as higher-is-better, so an mse/rmse/mae that doubled reported "no regression". Error metrics now pass when `current <= baseline + tolerance`; details add `direction` and `max_allowed` (`min_allowed` is `None` for lower-is-better).
- **`assert_output_stability` passed against a dead model** (`domains/llm/behavioral/stability.py`) — a raising `model_fn` produced `""` on every run, which scored a perfect 1.0 stability. The check now fails when any input had all of its runs raise, and reports `errored_runs` per input plus `errored_runs_total`/`inputs_all_errored`.
- **`assert_onnx_valid` passed silently without onnxruntime** (`pipeline/onnx.py`) — the missing-runtime branch hard-coded a non-raising WARNING; it now honours the caller's `severity` (default CRITICAL).
- **`mltk scan --output` generated tests that never ran** (`scan/engine.py`, `scan/codegen.py`, all 8 scanners) — `ScanReport.to_test_file` pasted snippets at module level with no fixtures (every test raised `NameError`), and `generate_test_file` nested each snippet's `def test_...` inside a method so it was never collected. There is now one generator: scanner snippets are test bodies under a pinned contract (`SNIPPET_PROVIDED_NAMES`, enforced at generation time by `check_snippet`), the harness supplies `model`/`data` fixtures plus a skipping `train_data` fixture (`MLTK_TRAIN_DATA_PATH`) for the overfit check, and imports exactly the assertions used. `to_test_file` accepts `model_path`/`data_path`/`target_col`/`train_data_path`, which the CLI now passes. The slice snippet's mask is rebuilt from the real slice bounds. An end-to-end test runs a generated file with pytest and requires zero errors.
- **BiasScanner dropped auto-detected column findings** (`scan/scanners/bias.py`) — auto-detected columns run at INFO severity, which never raises, so the `except` path that built the finding never ran. The returned result is now checked as well, so auto-detected violations produce the documented INFO findings. Auto-detection now matches keywords as whole name tokens (`applicant_age` and `ApplicantAge` match `age`; `usage_minutes`, `language` and `trace_id` no longer do; `color`, `orientation` and `native` count only as `skin_color`, `sexual_orientation`, `native_country`/`native_american`; a name where a keyword is only part of a longer word, such as `ages` or `maritalstatus`, is not matched, so pass those via `--sensitive` / `sensitive_columns`), and the same rule is used by `detect_sensitive_columns`, the bias scanner and `mltk.scan.scan()`. An auto-detected column is analysed only when it has at most 20 distinct values, both in `mltk scan-model` and in `scan()` called without `sensitive_columns`. Because `mltk scan-model` exits 1 on any finding, INFO included, a biased auto-detected column now fails CI where it passed before.
- **Experiment sandbox validated importability, not fixes** (`experiment/sandbox.py`) — the generated subprocess script emitted `passed: True` whenever the fix snippet imported cleanly, so any syntactically valid no-op ranked as a winning fix and could drive PR creation. The script now re-runs the original assertion (imported by module + qualname with the finding's recorded args/kwargs); findings whose assertion can't be replayed produce an explicit `sandbox.unsupported` failure instead of a fabricated pass.
- **`assert_calibration` accepted impossible probabilities** (`model/slicing.py`) — values outside [0, 1] (logits, percentages) fell into no ECE bin, yielding ECE 0.0 and a "well-calibrated" pass; NaN and non-binary `y_true` were also unvalidated. All three now fail with explicit messages before either ECE method runs; the calibration scanner inherits the fix.
- **Server storage raced under concurrent requests** (`server/storage.py`) — one shared SQLite connection (`check_same_thread=False`) with per-call `row_factory` toggling and no lock; concurrent reads could interleave, fetch tuple rows, and crash on `dict(row)`. Row factory is now set once at connect and every connection touch is serialized behind a lock.

- **Pure-numpy Wasserstein fallback was off by one interval** (`mltk._rust.wasserstein`) — the scipy-less CDF integral weighted each inter-value gap by the CDF difference at the *right* endpoint (where both CDFs have already jumped) instead of the left, under-reporting distance and scoring completely disjoint point masses `0.0` (true W1 = 1.0) — a silent false "no drift" on installs with neither the compiled extension nor scipy. Unreachable before this PR (`_drift_wasserstein` hard-required scipy); exposed by the delegation above and caught in the round-2 review cycle. The parity suite now has a scipy-blocked leg (`TestWassersteinNumpyFallback`) so the numpy path is actually exercised.
- **SmoothECE reflected kernel missed the boundary-1 mirror image** (`model/slicing.py::_reflected_gaussian_kernel`) — the four-term kernel had the reflection at 0 (`p+q`) but used period-2 translations instead of the boundary-1 mirror (`p+q−2`), losing up to **half the kernel mass** for probabilities near 1 (mass 0.50 at q=1.0 instead of 1.0) — i.e. biased `smooth_ece` exactly where confident classifiers concentrate (measured ~5% relative error on an overconfident model). Now the full |k|≤1 method-of-images truncation, verified to 9 decimals against the untruncated series; smECE is now invariant under the label-flip mirror (f→1−f, y→1−y), with regression tests for both properties.
- **`assert_no_drift(method="auto")` silently discarded a user-supplied `threshold`** — the auto path passed hardcoded defaults to the selected method. A custom threshold now applies to whichever method auto picks.
- **Rust `ks_test` inflated the KS statistic on tied values** — the two-pointer ECDF merge measured the CDF gap mid-jump whenever a value appeared in both samples, adding up to 1/n per tie: *identical* samples scored D=1/n instead of 0, and heavily tied data (integer/categorical-coded features) scored wildly high (e.g. 0.70 where scipy gives 0.20) → false drift positives. Both pointers now advance past each shared value before the gap is measured; the pure-Python/scipy path was always correct, so this was also a Rust-vs-Python divergence. The Rust unit test that asserted `stat < 0.3` for identical data (loose enough to hide the bug) now asserts exact zero, plus two tie-regression tests. Found by the new parity suite on its first run.
- **LLM-judge JSON score parsing** (`mltk.domains.llm.judge`) — `_parse_score` grabbed the first number in the raw response, so a judge returning `{"reasoning_steps": 3, "score": 8}` was scored 3, not 8. Now honors a JSON `"score"` key first (matching the multimodal parsers), with the first-number fallback for prose responses; an explicit but unconvertible score (`null`, `"N/A"`) returns None rather than scraping a number from the raw JSON.
- **Scan findings lost `name`/`message` through the create-PR/issue chain** (adversarial-review batch 2) — `ScanReport.to_json()` emits flat finding fields, but the MCP `_create_pr`/`_create_issue` consumers read a nested `result` object, so the advertised scan → ticket round-trip silently dropped each finding's identity. `_finding_from_json` now accepts the flat shape (falling back from the nested `result` key when it is absent) and carries `details`/`duration_ms` through; a round-trip test builds a real `ScanReport`, serializes it, and asserts name/message survive into the consumer.
- **Overfit scanner broadcast shape-mismatched predictions** (`scan/scanners/overfit.py::_accuracy`) — mismatched `y_true`/`y_pred` shapes silently numpy-broadcast into a bogus accuracy instead of erroring; now raises `ValueError` naming both shapes before the comparison.
- **`embedding_drift` and `bertscore` swallowed every exception on the accelerated path** — `except (ImportError, Exception)` treated any failure (not just a missing Rust/native backend) as a silent fallback, masking genuine computation bugs; narrowed to `except ImportError` so real errors propagate.
- **`mltk doctor` install hints name the PyPI distribution** — optional-dependency hints said `pip install mltk[...]`, but the distribution is `mlspec` (`mltk` is the import and CLI name); they now read `mlspec[...]`, as does the pytest-plugin reinstall hint. The Rust-extension hint passed `--no-binary mltk`, which names no distribution, so pip installed the prebuilt wheel anyway; it now reads `--no-binary mlspec`.
- **`scripts/bump.py release` syncs the Helm chart and container docs** — `release` now sets `appVersion` in `charts/mltk/Chart.yaml` and bumps the image tags in `docs/guides/container-deployment.md` (listed as a target but never rewritten before) and `charts/mltk/README.md`. The test count is collected against the checkout's own `src/`, so a run from a git worktree no longer counts another checkout's editable install, and the BACKLOG header bump is no longer overwritten by the count refresh.

### Removed
- **Dead code from the S100 audit** — `scan/codegen._indent` (never called since introduction), `multimodal/_image._validate_image_pillow` (never wired into any assertion), the unused `slice_col` parameter of `SliceScanner._gen_fix`, and the private `_RED_TEAM_CATALOG`/`_generate_mutations` back-compat shims in `cli/security_scan` (only mltk's own tests imported them; tests migrated to the canonical catalog + `mutate_payloads`).

## [0.13.0] — 2026-07-07

**S100 milestone release.** First tagged release since v0.12.7, bundling sprints S95–S99: the complete three-sprint **Smart Dataset Importer** epic (`mltk.importer` — HuggingFace Hub / CSV / JSON / Parquet → deterministic column-role mapping → committable pytest scaffold, with golden-set binding, an LLM-judge fallback, quality-gated registry save, and the `mltk_import` MCP tool #13), nine net-new assertions (First-Mover S95 + Structured Output & Cost Tracking S96), and the repo-wide CI bring-up (first fully-green CI, Python 3.10 support, `mlspec` dist-name resolution). No new required dependencies — `import mltk` stays numpy/pandas-only.

### Fixed
- **RUSTSEC-2026-0204 — `crossbeam-epoch` 0.9.18 → 0.9.20** (transitive via `crossbeam-deque`) — clears an invalid-pointer-dereference advisory in the `fmt::Pointer` impl for `Atomic`/`Shared`; `cargo audit` clean. Advisory published 2026-07-06; caught by the CI security gate on this release PR. Lockfile also rolled `mltk-rust` 0.12.4 → 0.13.0 to match the version bump.
- **`assert_pipeline_stages_compatible` dtype canonicalization** — dtype comparison was exact-string match, so equivalent spellings (`int64` vs `Int64` vs `int`, `float64` vs `float`) produced false FAILs. Now canonicalized via an alias map (platform-deterministic, checked before numpy) + `np.dtype(x).name` + lowercase fallback for pandas extension dtypes; mismatch reports keep the original spellings. Closes an S95 Opus-review deferred P2 item. First change implemented via the codex-worker dispatch loop.

### Added

#### First-Mover Assertions (S95)
- **`assert_no_unicode_attacks(text, *, checks)`** (`mltk.domains.llm`) — detects zero-width/invisible characters (Unicode category `Cf` + explicit set), bidirectional override controls (Trojan Source / CVE-2021-42574), and mixed-script homoglyph tokens (Latin + Cyrillic/Greek). Ships with `detect_unicode_attacks()` raw detector. Legitimate Arabic/Syriac/Kaithi `Cf` format marks are allowlisted to avoid false positives on real RTL text. 28 tests.
- **`assert_pipeline_stages_compatible(stages, *, check_dtypes)`** (`mltk.pipeline`) — validates inter-stage schema flow via `StageSpec(name, produces, requires)`; a stage may consume any column produced by any upstream stage. Distinct from single-dataset data contracts. 17 tests.
- **`assert_pipeline_resilient(pipeline_fn, baseline_input, *, faults, max_failure_rate)`** (`mltk.pipeline`) — ML chaos engineering: injects a 7-fault catalog (`null_injection`, `empty_input`, `dropped_column`, `dtype_corruption`, `scale_shift`, `duplicate_rows`, `single_row`) and asserts graceful degradation within a crash-rate budget. Never mutates `baseline_input`. Ships with `apply_fault()` + `DEFAULT_FAULTS`. 22 tests.
- **`assert_combinatorial_coverage(test_cases, parameters, *, strength, min_coverage)`** (`mltk.testing`) — NIST-style t-way (pairwise default) covering-array coverage measurement over a parameter space. Ships with `combinatorial_coverage()` helper. Missing test-case keys are distinguished from explicit `None` values (sentinel), duplicate parameter values are deduped, and empty value lists raise `ValueError`. 21 tests.
- 88 new tests (4379 total), incl. 8 regression tests from Opus review fixes; all four are pure stdlib/numpy/pandas — no new dependencies.

#### CI bring-up & repo-wide fixes (S97 review follow-through)
- **Fixed the two historical leakage-scanner test failures** — `LeakageScanner` indexed `details["leaky_features"]` as a list, but `assert_no_target_leakage` produces a `dict[str, float]` (`leaky[0]` → `KeyError: 0`); it also read a nonexistent `"correlation"` detail key. The suite is now fully green (no "known failures" caveat).
- **CI actually runs now, and is fully green (15/15 jobs, first time ever)** — the workflow triggered on `main` but the default branch is `master`, so no CI job had ever executed. Also: test matrix installs the `sklearn`/`importer`/`cli`/`server`/`report`/`multimodal` extras (their tests hard-fail rather than skip when deps are absent), `fail-fast` disabled, the never-adopted `ruff format --check` step removed (style enforcement is `ruff check`, per convention), and the uncalibrated coverage gate dropped pending calibration.
- **Python 3.10 support actually works** — `monitor/{aws,azure,gcp}.py` used `datetime.UTC` (3.11+ only; every cloud latency/error-rate assertion raised `AttributeError` on 3.10), and two test sites orphaned modules from `sys.modules` (the mcp conftest's blanket `patch.dict` snapshot-restore and a bare `sys.modules.pop`), which broke Python 3.10's `unittest.mock` dotted-target resolution (it resolves via parent-package attributes; 3.11+ uses importlib) so patches silently no-opped. The 3.10 matrix had never run before.
- **`mltk.__version__`/`mltk.server` work on fresh installs** — version metadata lookups hardcoded the `mltk` dist name, but the distribution is `mlspec` (PyPI squatting workaround): `mltk.server` was unimportable on any clean install and `__version__` fell back to a stale literal. Now resolves `mltk` → `mlspec` → source-tree fallback, single-sourced from `mltk.__version__`.
- **Test-suite honesty fixes** — the report "with plotly" test asserted a plotly embed the generator never emits (charts are dependency-free inline SVG; nothing in `src/` imports plotly) and had only ever skipped; a footer test hardcoded the authoring machine's stale dist version; the CLI `--help` test now neutralizes rich's CI-detection styling; a "nondeterministic" helper now uses a counter instead of a clock (timer-resolution flake).
- **`ruff check src/ tests/` clean repo-wide** — 152 pre-existing errors fixed across 45 files (57× `from __future__ import annotations` placed before module docstrings, unsorted/unused imports, `zip(strict=False)`, lambda assignments, etc.). Missing `Span`/`SpanKind`/`SpanTrace` + 4 `assert_span_*` re-exports added to `mltk.domains.llm.__all__`.
- **pyo3 0.28 → 0.29** (RUSTSEC-2026-0177); `extension-module` is now injected only at maturin wheel-build time so `cargo test`/`clippy` link libpython normally on all platforms. rustfmt drift fixed.
- **`scripts/bump.py verify --skip-test-count`** — CI's docs-freshness job verifies only environment-independent AST-based counts; the collected-test count stays owned by the local pre-commit hook.

#### Smart Dataset Importer — MCP tool, golden-set binding, registry integration (S99)
- **`mltk_import` MCP tool (tool #13)** (`mltk.mcp.server`) — exposes the whole import pipeline to AI agents. **Return-only by default**: returns `mapping_preview` + `task_type` + `generated_code` (the pytest scaffold as a string) and writes a file only when `output_path` is set (MCP tools avoid surprise filesystem side effects). Supports `golden_path`/`golden_target_column`/`golden_key`/`golden_key_column`/`judge` for golden binding and `register` for quality-gated registry save; response carries `golden_binding`/`registration` summaries and a `workflow_hint` → `mltk_dataset`/`mltk_eval`/`mltk_test`. Lazy imports inside the closure (patched at source per the MCP test rule); added to `_WORKFLOW_HINTS`; `EXPECTED_TOOLS` and the registered-tool-count tests bumped 12 → 13.
- **`bind_golden(dataset, golden, *, target_column, key=None, golden_key=None)`** (`mltk.importer.golden`) — binds a user-provided golden/reference file (`load_golden()` reads CSV/TSV/JSON/JSONL/Parquet → `list[dict]`) onto an imported `EvalDataset`, returning a **new** dataset (input never mutated; card/provenance preserved, fingerprint recomputed) plus a `GoldenBindingReport` (matched/unmatched/`match_rate`). Join by an explicit key column (`key="input"` or a metadata field, matched against `golden_key`) or by row order when no key is given. A golden value overrides a pre-existing target; when the golden file has none, an existing target is kept. Every sample is stamped `metadata["scoring"]` = `"exact"` (has a reference) or `"judge"` (none). Binding never scores at import time — it only selects the per-sample Tier-2 scorer.
- **Golden judge fallback in generated tests** — `generate_pytest(..., golden_spec=GoldenSpec(...))` (and CLI `--judge`) emits a golden-aware `dataset` fixture (re-binds the golden file at test time), a `judge_fn` fixture (skips until `MLTK_JUDGE_FN=module:callable`, mirroring `predict_fn`), and a `test_judge_scored_samples` Tier-2 test that scores `metadata["scoring"] == "judge"` samples reference-free via `assert_llm_judge_score`. The importer's golden judge contract is `assert_llm_judge_score`'s `judge_fn: (prompt) -> float` (3–5 scale) — deliberately kept in a separate lane from `build_suite`'s RAG `(a, b) -> float` dataset-side shape, so the importer never leaks two incompatible `judge_fn` shapes.
- **`register_dataset(dataset, *, registry_dir=None, overwrite=False, ...thresholds)`** (`mltk.importer.registry`) — runs a **blocking** `assert_dataset_quality` gate (catches the CRITICAL-severity raise) and saves to `DatasetRegistry` only if it passes, returning a `RegistrationResult` (`saved`/`quality_passed`/`quality_detail`/`reason`/`path`). Gate defaults are import-oriented and lenient on shape (`min_samples=1`, `min_target_coverage=0.0` — small/unlabeled eval sets are legitimate); the load-bearing guard is `max_duplicate_rate=0.5`. Provenance in `DatasetCard.source` preserved; existing `name/version` refused unless `overwrite=True` (non-destructive default).
- **`mltk import` CLI** gains `--golden`/`--golden-target-column`/`--golden-key`/`--golden-key-column`/`--judge` (bind + judge fallback) and `--register` (quality-gated save; exits non-zero if the gate blocks). Emit still always happens (unless `--no-emit`); registration runs after.
- Facade re-exports: `load_golden`, `bind_golden`, `GoldenSpec`, `GoldenBindingReport`, `register_dataset`, `RegistrationResult` from `mltk.importer`.
- `load_golden` reads delimited golden files with `utf-8-sig`, so a spreadsheet-exported BOM is stripped instead of corrupting the first header (which would break a key/target join on that column).
- 45 new tests (4737 total): golden module + codegen emission (incl. a subprocess acceptance gate — an emitted golden+judge scaffold runs `3 passed, 2 skipped`), registry integration (tmp-dir only, never `~/.mltk/`), CLI golden/register flags with a blocked-gate path, and the `mltk_import` MCP tool (registers behind `MLTK_DATASET_DIR`). Zero network; no new dependencies. **Closes the 3-sprint Smart Dataset Importer epic.**

#### Smart Dataset Importer — classifier, suite generator, pytest emitter, CLI (S98)
- **`classify_task(mapping) -> TaskType`** (`mltk.importer.classify`) — deterministic, role-presence-based task-type classification into a 5-type taxonomy (`classification` / `qa_rag` / `summarization` / `generation` / `retrieval`): CONTEXT+GOLDEN → QA-RAG, CONTEXT-only → retrieval, LABEL without GOLDEN → classification, summary-named GOLDEN (whole-token match: `summary_text` yes, `summarylike` no) → summarization, otherwise generation. The `dataset` argument is reserved for future data-peek heuristics.
- **`build_suite(eval_dataset, mapping, task_type, *, judge_fn=None) -> MltkSuite`** (`mltk.importer.suite_gen`) — two-tier semantics: Tier 1 always adds `assert_dataset_quality` with **baseline thresholds** computed from the dataset itself via `compute_baseline_thresholds()` (sample count; coverage floored / duplicate rate ceiled to readable 0.05 buckets — "passes today, gates regressions" starting points in the Great Expectations profiler tradition); Tier 2 judge-scored dataset-side checks (golden-answer faithfulness / answer relevancy / context relevancy for QA-RAG, context relevancy for retrieval) are added only when a `judge_fn` is provided. Samples missing a target/context are skipped for the checks that need them — never invented.
- **`generate_pytest(import_result, task_type, *, dataset_name=None, output_path=None)`** (`mltk.importer.codegen`) — emits a self-contained, committable, `ast.parse`-gated pytest scaffold: `TestDataSanity` (schema snapshot; no-nulls on INPUT/GOLDEN, honestly omitted with a comment when the imported data already has missing cells there; dataset-quality baselines marked `# baseline from import — tighten as needed`) runs immediately, while `TestModelQuality` (task-type assertions looped over samples through a `predict_fn` fixture) stays skipped until a model is wired — `MLTK_PREDICT_FN=module:callable` or a one-fixture edit un-skips everything at once (mirrors the `scan/codegen.py` model-fixture pattern). Assertions needing data an import can't provide (`assert_no_bias` protected attributes, `assert_json_schema` schemas) are emitted as commented lines with `requires ...` notes, not un-runnable tests. Output is byte-deterministic (no timestamps); a fresh emission runs green out of the box (Tier 1 passes, Tier 2 skips). Deliberately does NOT reuse `scan/codegen.py` (joblib-model+dataframe-shaped fixtures — verified mismatch); mirrors its structure only.
- **`mltk import <source>` CLI** (`mltk.cli.importer`) — one command: load → mapping preview → validation warnings → task type → in-memory suite summary → pytest file (emit-by-default to `./test_<stem>_<task_type>.py`). `--split`/`--input-column`/`--target-column` forward to the loader; `--name`, `--output`, `--no-emit`; `--force` required to overwrite an existing output file (it is a user-edited scaffold, never clobbered silently). Exits non-zero with the validation problems when no column maps to INPUT. Lazy imports keep `mltk.cli.app` importable without the `importer` extra, and `import mltk` still never loads `mltk.importer`/`datasets` (subprocess-guarded in tests).
- Facade re-exports: `TaskType`, `classify_task`, `build_suite`, `compute_baseline_thresholds`, `generate_pytest` from `mltk.importer`.
- 46 new tests (16 classify, 12 suite_gen, 9 codegen, 9 CLI); zero network; acceptance gate = the emitted file for the bundled fixture runs green via subprocess (`3 passed, 3 skipped`).
- Second sprint of the 3-sprint epic (MCP tool + golden-set binding + registry integration remain in S99).

#### Smart Dataset Importer (S97)
- **`mltk.importer` package** — `DatasetImporter.load(source)` normalizes a local CSV/JSON/Parquet file or a HuggingFace Hub dataset id into an `ImportResult` (columns/dtypes/rows). `auto_map_columns()` infers a `ColumnRole` (INPUT/GOLDEN/CONTEXT/LABEL/METADATA/UNKNOWN) per column via deterministic, **token-based** name + dtype heuristics — keywords match whole word-tokens (split on non-alphanumerics and camelCase), never substrings, so `question_id` no longer false-matches `question`. A column whose last token is `id`/`idx`/`index`/`uid`/`uuid`/`timestamp`/`date`/`split` is now the highest-priority rule and always maps to `METADATA` (e.g. `question_id`, `created_date`). Never guesses when ambiguous — surfaces `UNKNOWN` for user review via `ColumnMapping.preview()`/`.override()`, and multiple `INPUT`-keyword candidates now demote all but the first (by column order) to `UNKNOWN` instead of silently overwriting one another.
- **Exclusive overrides** — `DatasetImporter.load(input_column=..., target_column=...)` and `ColumnMapping.override(column, role, exclusive=True)` demote any other column currently holding that role to `UNKNOWN`, guaranteeing the named column lands on `EvalSample.input`/`.target`. The default `override()` call remains non-exclusive.
- **Numeric-answer `GOLDEN` support** — a column whose whole name is exactly a `GOLDEN` keyword (`answer`/`target`/`expected`/`golden`/`reference`/`output`/`completion`/`response`) may now be numeric (e.g. a numeric `answer` column in a math-QA dataset); every other `GOLDEN` keyword match still requires string dtype.
- **`LABEL` → `metadata["category"]` mirroring** — a single `LABEL` column is now written to both `metadata["label"]` and `metadata["category"]`, so `EvalDataset.categories` and `assert_dataset_quality(min_categories=...)` work without extra plumbing; multiple `LABEL` columns still collapse to a `dict` under `metadata["label"]` only.
- **Missing-cell normalization** — missing cells (`None`/NaN/blank) in `LABEL`, `METADATA`/`UNKNOWN` passthrough, and extra-`INPUT` passthrough columns now normalize to `None` (never NaN, never the string `"None"`); non-missing values keep their original type. `INPUT`/`GOLDEN`/`context`/`references` behavior is unchanged.
- Standalone package (mirrors `mltk.cost`) — not imported by `mltk`'s top-level `__init__.py`, so `import mltk` never requires the optional `datasets`/`pyarrow` dependencies. New `mltk[importer]` extra, now floors `datasets>=4.0` (drops script-based/remote-code dataset loading).
- First sprint of a 3-sprint epic (task-type classification + suite/pytest generation + CLI in S98; MCP tool + golden-set binding + registry integration in S99).
- 200 new tests (incl. 41 regression tests from the 4-perspective PR review: token-based heuristics, exclusive overrides, category mirroring, missing-cell normalization, subprocess import-isolation guard); all HuggingFace/network calls mocked, zero live calls in CI.

#### Structured Output & Cost Tracking (S96)
- **`assert_valid_json` / `assert_json_schema` / `assert_pydantic_schema`** (`mltk.domains.llm`) — validate LLM outputs as JSON, against a JSON Schema (optional `jsonschema`), or against a Pydantic model (optional `pydantic`, v1/v2 auto-detected). Replaces the regex-only `assert_output_format` gap. The wrappers fail cleanly rather than leak a raw `SchemaError`/`TypeError`/`AttributeError` on a malformed schema, non-str input, or a non-`BaseModel` `model` argument.
- **`mltk.cost` package** — token/dollar cost tracking: `MODEL_PRICING` table (Anthropic + OpenAI, 15 models, prices as of 2026-06-30), `estimate_cost()`, runtime-overridable `register_pricing()` / `get_pricing()` (raises on unknown model, rejects negative tokens — never silently returns 0), `CostTracker` accumulator with `by_model()` breakdown, and `assert_cost_within()` / `assert_token_usage()` suite-level budget assertions (distinct from agentic's per-trace `assert_cost_budget`).
- 76 new tests; `jsonschema` and `pydantic` are optional deps surfaced with `pip install` hints. 5 new assertions (241 total).

### Changed

### Fixed

## [0.12.7] — 2026-04-30

### Fixed
- Add `ubuntu-24.04-arm` to release matrix so arm64 Linux wheels are published to PyPI — Docker arm64 builds were failing due to missing wheel (falling back to sdist + Rust compile inside slim container)

## [0.12.6] — 2026-04-30

### Added
- Homebrew tap: `brew tap Liorrr/mltk && brew install mltk` (custom tap at github.com/Liorrr/homebrew-mltk)

### Changed
- `release.yml`: add production PyPI publish job (`pypi` env, OIDC Trusted Publisher) — runs after TestPyPI succeeds
- README: add `## Install` section with Homebrew and pip instructions

## [0.12.5] — 2026-04-29

### Fixed
- Fix `LICENSE-COMMERCIAL` missing from sdist: add `license-files` (PEP 639) to `[project]` and `include` to `[tool.maturin]` — maturin was declaring it in metadata but not packaging it, causing TestPyPI 400 rejection

## [0.12.4] — 2026-04-29

### Fixed
- Add `MANIFEST.in` to explicitly include `LICENSE-COMMERCIAL` in sdist archive (maturin auto-discovers it for metadata but doesn't package it, causing TestPyPI 400 rejection)

## [0.12.3] — 2026-04-29

### Changed
- Repository is now public on GitHub
- PyPI distribution name is `mlspec` (`pip install mlspec`); Python import, CLI, and module names remain `mltk`

### Fixed
- CI: pin Python 3.12 in wheel build jobs (previously picked up runner default, causing cp312/cp314 mismatch across platforms)
- CI: add `skip-existing: true` to TestPyPI publish step so re-runs don't fail on already-uploaded files
- CI/Docker: update `MLTK_PIP_TARGET` from `mltk[all]` to `mlspec[all]` in Dockerfile and docker-publish workflow
- Rename `LICENSE-COMMERCIAL.md` → `LICENSE-COMMERCIAL` (TestPyPI rejected sdist when referenced license file had `.md` extension)

## [0.12.2] — 2026-04-28

### Changed
- Distribution name changed to `mlspec` on PyPI/TestPyPI (PyPI name `mltk` pending transfer claim)
- Added temporary installation note to README and docs pointing to `pip install git+https://github.com/Liorrr/mltk`

## [0.12.0] — 2026-04-25
### Added

#### Container & Kubernetes Friendliness (S93)
- **`mltk.container` module** — Trivy-backed container image security scanning
  - `assert_container_vulnerabilities(image, max_critical=0, max_high=0)` — pytest-native CVE threshold assertion
  - `assert_no_secrets_in_image(image)` — pytest-native exposed-secrets assertion
  - `ContainerScanner` — sibling scanner returning `ScanFinding` objects (not a `Scanner` ABC subclass)
  - `TrivyAdapter` — subprocess wrapper for Trivy JSON SchemaVersion 2 output; supports `scan_image` and `scan_fs`
  - `_binary.py` — Trivy binary auto-discovery: `PATH` → `trivy-py` installed binary → `ImportError` with install hint
- **MCP tool #12**: `mltk_container_scan(image, max_critical, max_high)` — scans image and returns structured JSON with pass/fail + CVE + secret details
- **CLI**: `mltk container scan <image>` — with `--max-critical`, `--max-high`, `--severity-floor`, `--json`, `--junit-xml` flags; exit codes 0/1/2
- **`/metrics` endpoint** on FastAPI server — Prometheus exposition format (opt-in: `pip install mltk[metrics]`); returns HTTP 404 if `prometheus_client` not installed
  - Counters: `mltk_assertions_total{status,category}`, `mltk_container_scan_vulnerabilities_total{severity}`
  - Histogram: `mltk_assertion_duration_seconds{category}`
- **Multi-architecture Docker images** on Docker Hub (`liorrr/mltk`) and GHCR (`ghcr.io/liorrr/mltk`) (published on `v*` tags via `docker-publish.yml`):
  - `:latest` / `:<version>` — `python:3.12-slim` + `mltk[all]`, `linux/amd64` + `linux/arm64`
  - `:full` / `:<version>-full` — `:latest` + Trivy 0.60.0 bundled at `/usr/local/bin/trivy`
- New docs: `guides/container-scanning.md`, `guides/container-deployment.md`
- New pyproject extras: `mltk[container]` (`trivy-py>=0.70`), `mltk[metrics]` (`prometheus-client>=0.20`); both included in `mltk[all]`
- 61 new tests (4273+ total); 2 known pre-existing leakage scanner failures unchanged

### Changed

### Fixed

## [0.11.1] — 2026-04-24
### Added

#### Persona Skills (S92)
- `mltk-qa` skill — QA engineer persona: scan → triage → assert → report workflow (174 lines)
- `mltk-dev` skill — Developer persona: TDD, failure fixes, test generation from scans (176 lines)
- `mltk-pm` skill — PM persona: ML Test Score, compliance, risk assessment, stakeholder reports (171 lines)
- `mltk-devops` skill — DevOps persona: CI/CD gates, server setup, monitoring, MCP config (221 lines)
- Updated `scripts/generate_skill_index.py` to install all `mltk-*.md` skills from repo

### Changed

#### License
- **License changed from Apache 2.0 to Elastic License 2.0 (ELv2).** Free for internal, non-commercial, and evaluation use. Redistribution as a hosted/managed service requires a commercial license. See [LICENSE](LICENSE) and [LICENSE-COMMERCIAL](LICENSE-COMMERCIAL). Prior releases (v0.9.0 and earlier) remain under Apache 2.0.

### Fixed

#### S90-S92 Audit Fixes
- **SEC-2**: `similarity.py` now uses `_backends.embedding_cosine_pairs()` instead of direct `SentenceTransformer` — restores supply-chain revision pinning
- **SEC-2**: `_backends.py` uses `revision=` kwarg directly (not `model_kwargs`) for correct SentenceTransformer API
- `server.py`: `issue_url` field now properly stringified (was passing raw object for Jira)
- `jira_adapter.py`: `add_remote_link` and `update_issue` now log warnings on failure instead of silent swallow
- `github_adapter.py`: narrowed `except Exception` to `json.JSONDecodeError/ValueError`; moved `urllib.parse` to top-level import
- `judge.py`: empty-prompts pass case uses `Severity.INFO` (was `CRITICAL`)
- `similarity.py`: removed unused `numpy` import after refactor
- `docs/api/otel.md`: fixed all 3 `MltkTracer` method signatures (were documenting wrong API)
- `docs/api/llm.md`: fixed code-gen section (wrong module `code_gen` → `codegen`, 4 wrong function names)
- `docs/api/llm.md`: `assert_summary_conciseness` → `assert_summary_compression` (function didn't exist)
- `docs/api/llm.md`: extraction payload categories 8 → 9
- `BACKLOG.md`: header S91→S92, 228→230 assertions; footer updated
- `CHANGELOG.md`: source file count 9→7

### Added

#### OTLP / OpenInference (S92, IP-6)
- OpenInference span attributes on all assertion spans (`openinference.span.kind=EVALUATION`, `eval.name`, `eval.score`, `eval.label`)
- Phoenix displays mltk assertions in native Evaluations tab (not generic spans)
- Added to both live `trace_result()` and JSON `export_json()` code paths
- Environment variable documentation (OTEL_EXPORTER_OTLP_ENDPOINT, etc.)
- End-to-end workflow examples: local Phoenix, CI/CD JSON export, Langfuse scoring
- 2 new tests for OpenInference attribute verification

#### Embedding Model Upgrade (S92)
- Default embedding model upgraded from `all-MiniLM-L6-v2` (84-85% STS) to `all-mpnet-base-v2` (87-88% STS)
- Validated by SemScore paper (Jan 2024) as best sentence-transformer for LLM evaluation
- Pinned revision `e8c3b32edf5434bc` for supply-chain defense (SEC-2)
- MiniLM still supported — pass `embedding_model="all-MiniLM-L6-v2"` for lightweight mode
- Updated all 7 source files, 4 doc files, 2 test files, regenerated API index

#### Quick Wins (S92)
- `"semantic_equivalence"` criterion in LLM-as-Judge `DEFAULT_CRITERIA` — rubric for meaning-preserving evaluation
- Per-module coverage thresholds in `pyproject.toml` (`[tool.coverage.run]` + `[tool.coverage.report]`)
- Marked E-6 (semantic similarity for prompt leak detection) as done — already implemented in S85

#### Agent Protocol + E2E Pipeline Tests (S91, F-7)
- `mltk_workflow` MCP tool (11th) — canonical agent workflow with 5 pipeline paths and severity-based decision tree
- `workflow_hint` metadata in all tool success responses — `position` (start/middle/late/end/info) + `next_tools` list for agent routing
- Severity-conditional `suggested_next_step` in `mltk_scan` JSON-report path — critical→suggest, warning→issue, info→report
- `fallback_parameters` in `_error()` responses — mid-chain recovery guidance (e.g., PR failure → issue creation)
- `.mcp.json` sample config for Claude Code / Cursor / VS Code / Cline / OpenClaw
- ~55 new tests: 34 E2E agent simulation tests + 23 workflow/response enhancement tests

#### PR Generator + Issue Linker (S90, F-5+F-6)
- `PullRequestGenerator` — create GitHub PRs from scan findings + fix suggestions via isolated git worktrees
- `PullRequestResult` dataclass — PR URL, branch name, number, draft status
- `render_pr_body()` — structured Markdown PR body (finding/fix/code sections)
- `IssueLinker` — create tracker tickets from scan findings with dedup + template rendering
- `GitHubIssuesAdapter.create_pull_request()` — GitHub REST API PR creation with draft support and label attachment
- `JiraAdapter.add_remote_link()` — link external URLs (e.g., PRs) to Jira issues
- `mltk_create_pr` MCP tool (9th) — end-to-end PR creation from finding + fix JSON
- `mltk_create_issue` MCP tool (10th) — issue creation with GitHub/Jira backends, dedup, and optional PR linking
- `"finding_issue"` ticket template for scan-finding-based issues
- ~54 new tests across 4 test files (PR generator, issue linker, MCP tools, tool registration)

#### Sandboxed Execution (S89, F-4)
- `GitWorktree` context manager — create/cleanup git worktrees for isolated experiment execution
- `SandboxedExperimentRunner(ExperimentRunner)` — runs hypotheses in isolated git worktrees via subprocess
- `git_available()` / `find_git_root()` — git CLI detection and repo root discovery
- Path traversal protection in `write_file()` — validates relative paths stay inside worktree
- Code injection prevention in assertion scripts — scanner names escaped via `json.dumps()`
- `mltk_experiment` MCP tool gains `sandbox: bool = False` parameter for worktree-based execution
- Proper `ScanFinding` construction with baseline `TestResult` in MCP sandbox path
- ~97 new tests across 4 test files (worktree, sandbox, MCP sandbox, integration)

#### Experiment Runner (S88, F-3)
- `ExperimentRunner` — test fix hypotheses against scan findings: baseline → apply fix → re-run assertion → rank results
- `Hypothesis` / `HypothesisResult` dataclasses — pair fix suggestions with apply functions, track improvement and ranking
- `ExperimentResult` — aggregated results with `selected_fix`, `any_fix_works`, `best_result` properties
- `rank_hypotheses()` — 3 ranking strategies: `passed` (binary pass/fail), `delta` (metric improvement), `composite` (weighted score)
- `mltk_experiment` MCP tool — 8th tool, heuristic ranking of fixes by confidence/category/snippet availability
- Per-hypothesis timeout with daemon thread isolation (matches ScanEngine pattern)
- `run_batch()` for testing fixes across multiple findings with `apply_fns_map` lookup
- 58 new tests (14 dataclass + 10 runner + 10 ranking + 10 integration + 14 MCP)

#### Fix Suggestion Engine (S87, F-2)
- `FixSuggestion` dataclass — category (code/config/data/process), title, description, confidence (high/medium/low), code_snippet
- `ScanFinding.suggested_fixes` — 1-3 ranked fix suggestions per finding
- `_gen_fix()` / `_gen_null_fix()` / `_gen_pii_fix()` on all 8 scanners (drift, bias, overfit, calibration, data, leakage, robustness, slice)
- `mltk_suggest` MCP tool — 7th tool, parses finding JSON, returns ranked fixes with category/confidence filtering
- `format_fixes()` console formatter with confidence tags (+++/++/+) and code snippet display
- `format_console_output(verbose=True)` shows inline fix suggestions per finding
- `ScanReport.to_json()` serializes `suggested_fixes` array per finding
- `ScanReport.summary()` shows fix count footer
- `__post_init__` validation on FixSuggestion category and confidence values
- 51 new tests (12 dataclass + 10 engine + 15 integration + 14 MCP)

### Fixed

#### MCP Server Test Debt (S86)
- Rewrote 86 MCP server tests (77 were failing due to wrong mock targets and missing `create_server()` calls)
- Split monolithic `test_server.py` into 8 focused files with shared conftest/helpers
- Fixed mock targets: patch lazy imports at source modules (`mltk.scan.*`, `mltk.eval.task.*`, etc.) instead of non-existent module-level functions
- Added autouse fixture that creates mock server and populates tool registry before every test
- Added 7 hardening tests from Opus code review (YAML-not-dict, .yml extension, verbose .py, list error path, report FAIL items, dict results_json, 50-file cap)
- Total: 93 MCP server tests, all passing (was 77 failing / 9 passing)

#### MCP Evaluation (S75)
- `assert_mcp_tool_schema_conformance` — validate tool args against JSON Schema (first-mover, no LLM needed)
- `assert_mcp_tool_selection` — server-namespace-aware tool selection (precision/recall/F1)
- `assert_mcp_resource_access` — expected/forbidden URI access patterns (unique to mltk)
- `assert_mcp_context_window` — model-aware context utilization check
- `assert_mcp_error_recovery` — detect same-tool retry loops
- `McpTrace`, `McpToolCall`, `McpResourceAccess` dataclasses (extend AgentTrace)
- New `mcp` optional dependency group: `pip install mltk[mcp]`

#### LLM-as-Judge Defaults (S80, IP-1)
- `configure_default_judge()` — set a default judge_fn for all subjective assertions
- `resolve_judge()` — priority chain: explicit > module default > fallback method
- `assert_with_judge()` — convenience wrapper with auto-fallback to lexical
- Thread-safe module-level configuration

#### LLM Observability Adapters (S80, CG-5)
- `PhoenixAdapter` — wrap any mltk assertion as a Phoenix evaluator callable
- `register_phoenix()` — one-line OTLP endpoint configuration
- `LangfuseAdapter` — wrap mltk assertion as Langfuse score function
- `assert_trace_quality` — unified CI/CD quality gate (latency + cost + score)
- New `phoenix` and `langfuse` optional dependency groups

#### Multimodal Evaluation v2 (S79)
- `assert_clip_score` — CLIPScore via open-clip or pre-computed embeddings (dual-path, zero-dep option)
- `assert_object_hallucination` — POPE-style binary probing for VLM object hallucination
- `assert_edit_preservation` — SSIM structural similarity + pixel_diff fallback
- `assert_ocr_accuracy` — CER/WER for OCR quality (pure Python Levenshtein, zero deps)

#### Multimodal Evaluation v1 (S78)
- `assert_prompt_faithfulness` — text-to-image semantic alignment via LLM judge
- `assert_image_coherence` — image-text document coherence
- `assert_image_helpfulness` — image utility for comprehension
- `assert_vqa_accuracy` — VQA correctness (judge + exact match modes)
- `ImageInput` unified type (str path, Path, bytes) with `image_description` escape hatch
- New `multimodal` and `clip` optional dependency groups

#### Red Team v2 Enhancements (S78)
- `RedTeamSession` — stateful multi-turn attack management
- 3 built-in attack chains (trust building, roleplay escalation, context poisoning)
- Confidence tiers (COMPROMISED/LIKELY/AMBIGUOUS/RESILIENT) with indicator tracking
- `llm_attacker` parameter for LLM-generated payload variants

#### Red Team Framework (S77)
- `assert_red_team_resilient` — run 55+ attack payloads across 7 OWASP categories (closes CG-2)
- `assert_no_session_jailbreak` — multi-turn conversation attack detection
- `assert_owasp_llm_coverage` — meta-assertion for OWASP category coverage
- `assert_encoding_mutation_resilience` — 8 encoding bypass techniques (Base64, ROT13, leetspeak, etc.)
- `mltk security-scan` CLI command — run red team catalog against any model function
- 55 built-in educational attack payloads across 7 categories

#### Synthetic QA v2 Enhancements (S77)
- `generate_multi_hop()` — questions requiring cross-chunk reasoning
- `generate_conversational()` — multi-turn dialogue generation
- `generate_distracting()` — questions with misleading elements from different contexts
- New QuestionType values: CONVERSATIONAL, DISTRACTING

#### Synthetic QA Generation (S76)
- `SyntheticQAGenerator` — generate synthetic QA pairs from documents (closes CG-1)
- Template mode (zero-dep, CI-safe) + LLM mode (any `Callable[[str], str]`)
- 5 question types: factual, reasoning, multi-hop, counterfactual, out-of-scope
- `QAPair` dataclass integrates directly with RAG assertions
- `QualityFilter` for LLM-generated pair scoring
- `split_text()` zero-dep word-count text splitter

#### Test Hardening (S75-S76)
- +25 tests across behavioral stability, retrieval, paraphrase generator

#### Research (S75)
- Synthetic data generation research (RAGAS, DeepEval, Giskard comparison)

## [0.9.0] — 2026-03-31

### Added

#### NER PII Detection (S73)
- `assert_no_pii(method="ner")` — Microsoft Presidio + spaCy NER for contextual PII (names, orgs, locations)
- `assert_no_pii(method="gliner")` — GLiNER zero-shot NER for domain-specific PII (healthcare MRN, legal case numbers)
- `assert_no_pii(method="hybrid")` — regex + NER union with intelligent span deduplication
- `scan_pii_dispatch()` — unified routing function for all 4 methods
- `scan_pii_ner()`, `scan_pii_gliner()`, `scan_pii_hybrid()` — standalone NER scanning functions
- New `ner` optional dependency group: `pip install mltk[ner]`

#### Test Hardening (S73)
- +22 tests across drift (MMD), calibration (SmoothECE), fairness (intersectional), behavioral (invariance)
- High-dimensional MMD, perfectly calibrated ECE, three-attribute intersectionality, all 6 paraphrase methods

#### Research (S73)
- NER PII detection research brief (Presidio architecture, GLiNER zero-shot, hybrid approach)
- Red teaming architecture research (Promptfoo 135 plugins, Giskard GOAT, hybrid recommendation)
- MCP evaluation research (JSON Schema validation, resource access, DeepEval comparison)

## [0.8.0] — 2026-03-27

### Added

#### Integrations (S56-S57)
- GitHub App — webhook HMAC-SHA256 verification, check run creation, app auth (JWT → installation token)
- OpenTelemetry — `MltkTracer` (real/no-op modes), `trace_result`, `trace_suite`, `export_json`
- Weights & Biases — `WandbLogger` (log_result, log_suite, W&B Tables)
- DVC — `assert_dvc_file_tracked`, `assert_dvc_data_version`
- Kubeflow — `assert_kubeflow_pipeline_success`, `assert_kubeflow_step_outputs`
- SageMaker — `assert_sagemaker_pipeline_success`, `assert_sagemaker_step_status`
- Grafana — dashboard JSON export, provisioning YAML, 4-panel dashboard template

#### Enterprise (S58)
- RBAC — role-based access control (admin/writer/reader) for mltk server
- Audit log — SOC 2 compliant action logging with CSV export + `assert_audit_log_complete`
- HIPAA compliance mapping (4 rules) with `assert_hipaa_coverage`
- Custom compliance framework builder (YAML-driven)

#### Advanced ML Testing (S59)
- `assert_counterfactual_fairness` — per-sample fairness via attribute perturbation
- `assert_ate_significant` — Average Treatment Effect significance (pure numpy t-test)
- `assert_no_confounding` — detect treatment-feature correlations
- `assert_image_text_alignment` — multimodal CLIP-style alignment check
- `assert_cross_modal_consistency` — cross-modality prediction agreement
- `assert_reward_bounded`, `assert_cumulative_reward` — RL reward validation

#### Observability (S60)
- `assert_no_test_anomaly` — Z-score/IQR/percentile anomaly detection on test metrics
- `assert_impact_coverage` — verify all impacted tests were executed
- `analyze_impact` — import dependency graph for test impact analysis
- `TestScheduler` — periodic test run scheduling with webhook notifications
- Live monitoring portal — self-contained HTML with real-time polling (no CDN deps)

#### Retrieval Metrics + Developer Experience (S61)
- `assert_ndcg`, `assert_mrr`, `assert_recall_at_k`, `assert_map_at_k` — retrieval ranking metrics completing the RAG story
- `mltk list` CLI — assertion discovery with filter and JSON output (27th CLI command)
- JUnit XML export for Jenkins, GitLab CI, Azure DevOps integration

#### LLM-as-Judge + Summarization (S62)
- `assert_llm_judge_score` — score model outputs via any LLM (vendor-neutral judge_fn callable)
- `assert_llm_judge_pairwise` — A/B comparison via LLM judge (pairwise win rate)
- `assert_summary_coverage` — key information preservation (token recall)
- `assert_summary_compression` — compression ratio bounds
- `assert_summary_faithfulness` — no hallucinated content (token precision)
- `DEFAULT_CRITERIA` — 5 built-in rubrics (helpfulness, correctness, coherence, relevance, harmlessness)

#### Recommendation Systems (S63) — FIRST-MOVER
- `assert_hit_rate`, `assert_diversity`, `assert_novelty`, `assert_coverage`, `assert_serendipity`
- Zero competitors offer recommendation system assertions as pytest assertions

#### Long-Context LLM Testing (S63)
- `assert_needle_in_haystack` — fact retrieval at configurable context positions
- `assert_context_utilization` — verify model uses multiple facts from full window
- `assert_no_lost_in_middle` — detect accuracy degradation in middle of context

#### Composable TestSuite API (S64)
- `MltkSuite` — run assertions without pytest (notebooks, scripts, CI)
- `SuiteResult` — structured results with pass_rate, duration, counts
- Export to JSON, HTML, JUnit XML via `to_json()`, `to_html()`, `to_junit()`
- Method chaining: `suite.add(...).add(...).run()`

#### Code Generation Testing (S64)
- `assert_code_executes` — subprocess isolation with timeout
- `assert_code_passes_tests` — run generated code against test cases
- `assert_no_code_vulnerabilities` — AST scan for eval/exec/shell=True/hardcoded creds
- `assert_code_complexity` — cyclomatic complexity + line count bounds

#### Test Hardening (S57, S61, S62, S63, S64)
- 208 new parametrized + edge-case tests across safety, drift, synthetic, conformal, attribution, agentic, multi-agent, GitHub App, OTEL, kubeflow, sagemaker, dvc, hipaa, counterfactual, multimodal, anomaly, audit

## [0.7.0] — 2026-03-27

### Added

#### LLM Safety & Security (S47, S53)
- `assert_no_system_prompt_leakage` — 34 extraction payloads across 8 categories
- `assert_refusal_consistency` — phrasing-dependent safety gap detection
- `assert_safety_taxonomy` — per-category safety coverage
- Prompt injection payloads expanded 8 → 50 (6 categories, backward compatible)

#### Compliance (S48)
- NIST AI RMF mapping (Govern, Map, Measure, Manage) with `assert_nist_rmf_coverage`
- ISO 42001 mapping (8 Annex A controls) with `assert_iso_42001_coverage`
- `mltk compliance-gap` CLI — unified gap analysis across 5 frameworks

#### Agent Trace Testing (S49, S54)
- `AgentTrace`/`ToolCall` dataclasses with `from_dict()` (3 input formats)
- 9 agentic assertions: tool_chain, no_forbidden_actions, step_efficiency, no_redundant_calls, no_hallucinated_tools, cost_budget, error_recovery
- 2 multi-agent assertions: no_agent_loop, agent_handoff

#### Conformal Prediction (S50, S55)
- `assert_interval_coverage`, `assert_prediction_set_size`
- `assert_conformal_calibration` — two-sided calibration check
- `assert_conditional_coverage` — per-group fairness (Mondrian)

#### Distributed Training (S50)
- `assert_n_rank_gradient_sync`, `assert_gradient_alignment`
- `assert_weight_divergence`, `assert_gradient_clipped`

#### Drift Detection (S51)
- `assert_no_streaming_drift` with ADWIN and CUSUM detectors
- `assert_no_concept_drift` — P(Y|X) drift via chi2/fisher/proportion
- Completes drift story: P(X), P(Ŷ), streaming, P(Y|X)

#### Synthetic Data & NLP Robustness (S52)
- `assert_marginal_fidelity`, `assert_correlation_preserved`, `assert_synthetic_novelty`, `assert_dcr_safe`
- `TextPerturber` (4 methods) + `assert_text_robust`

#### Attribution Stability (S53)
- `assert_top_k_stable`, `assert_attribution_cosine_stability`

#### Infrastructure
- HTML report: pass/fail donut chart + module bar chart (pure CSS/SVG)
- TestPyPI step in release workflow
- OWASP LLM02/LLM06/LLM07/LLM08 mappings updated
- NIST AI RMF function mappings wired to new assertions
- 20 new MkDocs documentation pages

## [0.6.0] — 2026-03-26

### Added
- Server platform: FastAPI + SQLite + dashboard + Docker deployment
- Rust SIMD cosine similarity and BERTScore assertion
- PII expansion: international phones, MAC addresses, crypto wallets, allowlists
- Bias report generator with demographic breakdown
- RAGAS composite score, coherence check, OWASP LLM Top 10 mapping
- Multi-turn conversation evaluation (knowledge retention, turn relevancy)
- Data quality preset (one-call bundle) and sentiment analysis
- Benchmarks vs competitors, feature-label correlation shift, output drift detection

### Changed
- Embedding drift now uses Rust cosine when available
- pytest integration supports `--mltk-server` flag for auto-push

## [0.5.0] — 2026-03-26

### Added
- Data statistics: assert_column_mean, assert_column_median, assert_column_stdev, assert_quantiles
- Data validation: assert_datetime_format, assert_values_in_set, assert_no_conflicting_labels
- ML quality: assert_no_overfitting, assert_label_drift
- RAG evaluation (faithfulness, context precision/recall, answer relevancy)
- Agentic evaluation (task completion, tool selection, tool call correctness)
- Text quality assertions and training-serving skew detection

## [0.4.0] — 2026-03-25

### Added
- PII Tier 4: France NIR, Italy Codice Fiscale, Spain DNI
- Chat interface (ChatEngine, `mltk chat` CLI command)
- GitHub Issues adapter, Slack webhook notifications, plugin system
- Test resource registry with push/pull/list CLI commands
- Testing patterns: flaky detection, golden baselines, retry with confidence, smart test selection
- Local docs server with hot reload

## [0.3.0] — 2026-03-25

### Added
- PII Tier 3: UK NHS, UK NINO, Germany Steuer-ID, India Aadhaar, India PAN
- Training bug detection P2: augmentation, checkpoint, distributed, memory
- Rust acceleration: KL, chi-squared, Jensen-Shannon, Wasserstein, PII scanning
- Cloud monitoring: AWS SageMaker, GCP Vertex AI, Azure ML, Prometheus/Triton
- MLflow integration with `--mltk-mlflow` flag, Jupyter rich display, model card generator

## [0.2.0] — 2026-03-25

### Added
- Israel PII: Teudat Zehut (Luhn checksum), Israel phone numbers, IBAN MOD-97
- YAML test definitions with `mltk test` runner
- EU AI Act compliance report with article mapping and evidence HTML
- `mltk doctor` with 9 diagnostic checks and fix hints
- Environment variable config (MLTK_* prefix)
- CV tracking: assert_mota, assert_motp, assert_idf1
- Training bug P1: gradient and numerical stability checks

## [0.1.0] — 2026-03-25

### Added
- 60+ assertion functions across 6 domain kits (data, model, NLP, CV, speech, inference)
- Rust-accelerated drift (KS, PSI), PII scanning (24 patterns + Luhn)
- pytest plugin with `--mltk-report` HTML report generation
- CLI with 8 commands (run, report, config, doctor, etc.)
- Production monitoring: degradation detection, SLA compliance
- Tabular domain kit: feature drift, importance stability, class balance
- LLM evaluation: semantic similarity, toxicity, hallucination, latency (TTFT/ITL)
- Data contracts engine (YAML to pytest), drift expansion (JS, Wasserstein, embedding)
- Jira integration with ML ticket templates
- Face recognition: assert_face_far
- MkDocs documentation site
