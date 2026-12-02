# MLTK Backlog

Tracked items for the ML Test Kit project. Updated after each sprint.

## Status Legend
- **DONE** -- shipped and tested
- **IN REVIEW** -- implemented in an open PR; not merged or released
- **PLANNED** -- scheduled for a specific sprint
- **BACKLOG** -- accepted, not yet scheduled
- **IDEA** -- needs evaluation

---

## PLANNED — post-v0.17.0

- [x] Behavioral false-pass hardening: shipped in v0.19.0 ([#61](https://github.com/Liorrr/mltk/pull/61)); see the v0.19.0 entry below.

## DONE — v0.19.0

- [x] **v0.19.0** (released when the `v0.19.0` tag is pushed): model errors and empty inputs are no longer passing evidence ([#61](https://github.com/Liorrr/mltk/pull/61)), and the MCP server starts with the real MCP SDK ([#62](https://github.com/Liorrr/mltk/pull/62)). `assert_no_system_prompt_leakage` fails when every model call raises (`on_error`; 0.18.0 and earlier passed it); `assert_output_stability` compares only returned outputs and needs two valid outputs per input; `assert_with_judge` fails on an empty `text_a` (`on_empty`); the `mcp` extra installs `mcp>=1.21.1,<3` and the server runs on mcp 1.x and 2.x. Also in this release: numeric judge-callback validation (`on_error`), empty judge inputs and unmeasured trace values fail by default, the claims check, the benchmark harness and the contributor tooling. See the CHANGELOG `[0.19.0]` section, including its Security entries.

## DONE — v0.18.0 (2026-11-16)

- [x] **Released v0.18.0**: results for unmeasured, undefined and errored values are reported truthfully ([#53](https://github.com/Liorrr/mltk/pull/53)). Unmeasured trace tokens and durations are `None` and fail budgets by default (`on_unmeasured`); `assert_face_far` measures FAR at a required operating `threshold=` (breaking); ROUGE keeps non-ASCII words and `assert_bleu` gains `tokenizer=`; pairwise judge errors are errors (`on_error`); `QualityFilter` raises on scoring failures; the default embedding and NLI models load at full commit pins (sentence-transformers 2.5 or later); `mltk docs` explains that it needs a source checkout. See the CHANGELOG.

## DONE — v0.17.2 (2026-11-15)

- [x] **Released v0.17.2** (packaging only): the Rust extension is built for the stable ABI (`abi3-py311`), so each platform's PyPI wheel installs on Python 3.11 and later; release `test-wheels` installs each wheel on Python 3.11 and 3.14. Before, the wheels were CPython 3.12 only and other Pythons built the sdist, which needs a Rust toolchain. See the CHANGELOG.

## DONE — v0.17.1 (2026-11-15)

- [x] **Released v0.17.1**: Python 3.10 dropped (`requires-python >=3.11`); out-of-range judge scores are judge errors; judge docs corrected; release CI tests the built wheels plus a non-publishing rehearsal; the dependency audit covers mlspec's CI-tested set on every supported Python; PR preflight checks; the `bump.py homebrew` stage; CODEOWNERS. See the CHANGELOG.

- [x] **PR preflight hardening** ([#46](https://github.com/Liorrr/mltk/pull/46), merged 2026-11-14): fresh local environments, shared local/CI commands, console-pytest collection, explicit tooling tests, branch-push CI and exact-commit `ready`/`open` checks. Review cycles fixed per-commit master CI runs, refused forks in `ready`/`open`, and made collect-only tolerate syrupy 7's unused-snapshot exit.
- [x] **Homebrew stage in the release procedure** ([#47](https://github.com/Liorrr/mltk/pull/47), merged 2026-11-14): `python scripts/bump.py homebrew X.Y.Z` points the tap formula at the verified PyPI sdist. It refuses yanked releases and version-coupled formula lines. Also added `.github/CODEOWNERS`.
- [x] **Homebrew formula at 0.17.0** (`Liorrr/homebrew-mltk` PR #3), made with the new stage; `brew test` ran on macOS and Linux.
- [x] **Master branch protection**: pull requests with all 16 CI checks required (branch up to date), resolved conversations, no force-push or deletion. Merged branches are deleted automatically.
- [x] **PR #44 review threads reconciled**: the five open threads were each re-verified on master (scenario, pinning test, a revert that makes it fail) and resolved with that evidence.
- [x] **Judge scores outside the scale are errors, and the judge docs match the parser** ([#48](https://github.com/Liorrr/mltk/pull/48)). See the CHANGELOG.
- [x] **The CI dependency audit checks mlspec's dependencies** ([#50](https://github.com/Liorrr/mltk/pull/50)): it audits the CI-tested dependency set instead of pip-audit's own environment.

## DONE (S0-S106: 245 assertions, 7513+ tests, 40 Rust tests) — v0.19.0

### v0.17.0 release — [#44](https://github.com/Liorrr/mltk/pull/44) and [#45](https://github.com/Liorrr/mltk/pull/45)
- [x] Published **v0.17.0** on 2026-11-10 from master merge `5de15ee`: offline stored-run parity and statistics, stored-output evaluation/sample identity, strict scalar judge parsing and error accounting, refusal/contradiction fixes, plus skew shape/empty checks, ONNX loading and its optional extra, and cross-modal length validation. Version metadata and dated CHANGELOG were synchronized by the release commit. [Published release and migration details](https://github.com/Liorrr/mltk/releases/tag/v0.17.0).
- [x] Release follow-ups: Homebrew update with real brew-test evidence (tap PR #3), review-thread reconciliation (#44 threads resolved 2026-11-14), judge API documentation corrections ([#48](https://github.com/Liorrr/mltk/pull/48)).
- [ ] Typed-parity work on top of the released 0.17.0 parity schema. The shipped offline stage does not complete the broader parity plan.

### v0.16.0 release — PRs merged since v0.15.0
- [x] Cut **v0.16.0**: rolled CHANGELOG (`[Unreleased]` → `[0.16.0]`), bundling the GitHub Releases job and docs fixes (#39), server access control (#40: reader keys for reads, key roles and project scope, masked webhook URLs, webhook target checks at connect time, request-size fixes, Helm `extraEnv`), local file and code-run safety (#41: pickle opt-in, collection/dataset name checks, minimal code-run environment, compliance report autoescape) and MCP path confinement (#42: `MLTK_MCP_ROOTS`, sandbox mode error, push remote matched to `repo`). The CHANGELOG has a Security section describing what these fix. Each PR went through fresh-agent review cycles to 5/5. Bumped the version (pyproject, Cargo.toml + Cargo.lock, `__init__`, chart `appVersion`, container-doc image tags).

### v0.15.0 release — PRs merged since v0.14.0
- [x] Cut **v0.15.0**: rolled CHANGELOG (`[Unreleased]` → `[0.15.0]`), bundling S106 (#37), `mltk server-backup` (#35) and the `mlspec` install-command sweep (#36). Bumped the version (pyproject, Cargo.toml + Cargo.lock, `__init__`, chart `appVersion`, container-doc image tags). Eval metrics change when a scorer or judge errors (see the CHANGELOG "Changed" section). Rehearsed before tagging: wheel and sdist built from a clean export of the release commit, `twine check`, the `test-wheels` steps in a fresh Python 3.12 venv, and an sdist install on Python 3.10 (Rust built from source). Published 2026-11-06: PyPI and TestPyPI `mlspec 0.15.0` (4 wheels + sdist), GHCR `ghcr.io/liorrr/mltk` and Docker Hub `liorcohenil/mltk` `v0.15.0` = `latest`, `v0.15.0-full` = `full` (amd64 + arm64).
- [x] **Homebrew formula fixed and bumped to 0.15.0** (`Liorrr/homebrew-mltk` PR #1). It had never run: `venv.pip_install` runs pip with `--no-deps` and the formula declared no resources, so `mltk` failed with `No module named 'pandas'`, and its test called a `mltk --version` option that does not exist. It now installs `mlspec[cli]` with pip resolving the dependencies, declares `zlib-ng-compat` on Linux, and tests `mltk version`; `brew test` passes on macOS and Linux.
- [x] **GitHub Releases from the CHANGELOG.** No tag had a GitHub Release. `release.yml` now fails before publishing when the tag's CHANGELOG section is missing or empty, and creates the Release from it after PyPI (`python scripts/bump.py notes <version>`, which adds the PyPI and Docker install lines). The v0.15.0 Release was created with the same command.
- [x] **Docs checked against the v0.15.0 changes.** Every change has its docs. Fixed on the way: the docs home page's CHANGELOG link (`blob/main` → `blob/master`, 404 before) and its v0.13-era "Recent additions"; the LLM-judge page, which did not say `assert_llm_judge_score` reads a JSON reply's `"score"` key first (the judge-defaults page now says `assert_with_judge` reads the default judge's reply by its first number); the dataset importer's "Since: Unreleased"; a link from the MCP server page to research files that are not in the repo, which made `mkdocs build --strict` fail. The package's `Documentation` URL pointed at an unpublished site and now points at `docs/` on GitHub.

### S106 — Eval judge errors, assertion export, HTML report fixes (#37)
- [x] Errored eval samples (scorer or judge exception, unparseable or non-finite judge reply) are flagged `Score.errored`, keep value 0.0 and leave `/mean` and `/accuracy`; per-scorer counts in `EvalResult.errors` and the MCP `mltk_eval` response; `EvalResult.passed` fails an all-errored scorer. `EvalTask.to_test_result(on_error="fail_if_all"|"strict"|"zero", min_valid_fraction=None)`, validated before any model call.
- [x] One JSON-first judge-score parser (`mltk.core.judge_parse`) shared by `LLMJudgeScorer`, the LLM-judge assertions and the multimodal judges; the red-team/prompt-injection `on_error` policy moved to `mltk.core.error_policy` (re-exported, no behaviour change).
- [x] `mltk.core.recorder` + plugin: passing tests' assertion results reach `--mltk-export-json` (`assertions`, with `caught`), only when `--mltk-export-json` or `--mltk-report` is set.
- [x] HTML report: lazy `mltk.server` import (no fastapi needed), visible warning instead of a silent skip, assertion details as `key = value`, autoescape on.

### v0.14.0 release — PRs merged since v0.13.0
- [x] Cut **v0.14.0**: rolled CHANGELOG (`[Unreleased]` → `[0.14.0]`), bundling S101–S105 and every PR merged since v0.13.0 (#7–#33; #32 stays held). Added CHANGELOG entries for the PRs that shipped without one (#14, #16, #20, #23, #24, #26, #27, #29, #30, #31). Bumped the version (pyproject, Cargo.toml + Cargo.lock, `__init__`, chart `appVersion`). `bump.py release` now syncs the Helm chart and the container-doc image tags, counts tests against its own checkout, and keeps the BACKLOG header bump (#31).

### S103 — Silent-pass fix batch (full-source contract audit)
- [x] Seven assertions/tools that passed when they should fail, found by the full-source README contract audit: (1) **BREAKING** tiered `on_error="fail_if_all" | "strict" | "resist"` across all 4 red-team "error = resisted" copies (3 red-team assertions, `RedTeamSession.run_chain` + `MultiTurnResult.errored_turns`, `assert_no_prompt_injection`, `security-scan --on-error`) plus YAML `defaults.on_error` — the default fails only when every model call raised; legacy test-encoded cases opt in to `resist`; (2) `assert_no_regression` honours lower-is-better for mse/rmse/mae; (3) `assert_output_stability` fails when any input's runs all raise; (4) `assert_onnx_valid` uses the caller severity when onnxruntime is missing; (5) one scan test generator — `to_test_file` routes through `codegen.generate_test_file`, all 8 scanners emit contract-checked bodies (`check_snippet`), nested-def bug gone, end-to-end test runs a generated file under pytest; (6) BiasScanner auto-detected columns now yield INFO findings; (7) `assert_no_overfitting`/`assert_robust`/`assert_no_target_leakage` exported top-level. 5-worker Codex dispatch (gpt-5.6-luna) + orchestrator gate; orchestrator fixed error-failure messages, run-level `fail_if_all` in the CLI scan, the e2e assertion and the missing exports (with a mirror test); Opus review found 9 issues, 8 fixed in-PR (CLI strict verdict + JSON error fields, plugin kwarg leak from `defaults.on_error`, reused-session `fail_if_all` scope, generated-file loaders for ONNX/torch/keras + parquet, docstring escaping, per-finding snippet fallback, calibration/robustness/leakage snippet fidelity). Suite **5009 green** (+86).

### S102 — Adversarial-review fix batch 2 (10 medium-severity findings)
- [x] Batch 2 of the cross-model adversarial review — all 10 confirmed mediums fixed. Prep landed first (`mltk.core.empty` + `mltk.core.validation` shared contracts, `feat(core)`; config finding #6 `wire seed, delete report_format/baseline_dir`, `fix(config)`); the remaining 8 shipped via a 4-worker Codex dispatch (lanes A–D, file-exclusive) + orchestrator gate: (#1) **BREAKING** paired-sequence length contract — ~20 `zip(strict=False)` truncation sites now `require_same_length` (raises `ValueError`) or `zip(strict=True)` for genuine invariants (pii NHS checksum); (#2) fairness metrics propagate undefined per-group TPR/FPR/PPV as `None` and exclude them instead of coercing to 0.0 → no more false bias alarms (equalized_odds/predictive_parity/equal_opportunity; selection-rate checks untouched); (#3) scan→PR/issue round-trip — `_finding_from_json` reads `to_json`'s flat shape so findings keep name/message through the MCP chain; (#4) overfit `_accuracy` shape check; (#5) `embedding_drift`/`bertscore` narrow swallow-all `except` to `ImportError` + seeded (order-unbiased) MMD sampling; (#7) Asana/Linear wired into the `mltk_create_issue` tracker allowlist; (#8) scan-engine model probe timeout-bounded (daemon-thread leak documented); (#9) `submit_run` webhook I/O offloaded to `BackgroundTasks`; (#10) six drifted `on_empty` helper copies deduped into `mltk.core.empty` (zero call-site churn, severity default reproduces all variants). Gate: ruff clean, suite **4923 green** (+56). Bundles with S101 toward a **0.14.0** release (multiple BREAKING changes — see CHANGELOG). One worker bug caught at the gate (undefined `n` in judge pairwise) + 19 B905/6 I001 lint fixes applied by the orchestrator.

### S101 — Adversarial-review fix batch 1 (7 high-severity findings)
- [x] Cross-model adversarial review (3 Codex reviewers: Skeptic/Architect/Minimalist + Fable lead pass) of the 128 pre-PR-era direct-to-master commits produced ~30 deduped findings; batch 1 fixed all 7 confirmed highs via 7-worker Codex dispatch + 1 fix round: (1) experiment sandbox now replays the original assertion instead of hardcoding `passed=True`; (2) MCP `mltk_scan` reports `scan_performed` honestly; (3) **BREAKING** `on_empty="fail"` default across ~25 empty-input gates (rag/retrieval/conversation/recommendation/codegen/synthetic) + zero-IDCG query exclusion; (4) `assert_calibration` rejects out-of-range/NaN probs and non-binary labels; (5) recursive assertion discovery + container/cost/eval targets (229 discoverable, was 218); (6) env/yaml config actually consumed via new `MltkConfig.explicit_fields` provenance (explicit-only, legacy defaults preserved); (7) server storage serialized behind a lock with Row factory set once (fail-first concurrency test). Suite 4867 green.


### S100 — v0.13.0 milestone release (importer epic + S95–S99 → PyPI)
- [x] Cut **v0.13.0** (first release since v0.12.7): rolled CHANGELOG (`[Unreleased]` → `[0.13.0]`, bundling S95–S99), bumped version (pyproject/Cargo/`__init__`), refreshed doc-counts + prose version, regenerated skill index. Fixed a `bump.py` history-clobber bug — `_update_backlog_header` rewrote *every* DONE bucket's version suffix; now `count=1` so historical buckets keep the version they shipped at. Ships the complete Smart Dataset Importer epic + 9 net-new assertions (S95/S96) to PyPI (`mlspec`) + Docker/GHCR via the tag-triggered Release workflow.

### S99 — Smart Importer Sprint 3: MCP tool + golden binding + registry (epic complete)
- [x] `mltk_import` MCP tool (#13, return-only + opt-in file write + golden/register params; `EXPECTED_TOOLS` 12→13), `bind_golden()`/`load_golden()` golden-set binding (key-column or row-order join; `metadata["scoring"]` exact/judge partition), `--judge` codegen fallback (`assert_llm_judge_score` one-arg contract; `judge_fn` fixture via `MLTK_JUDGE_FN`), `register_dataset()` (blocking `assert_dataset_quality` gate → `DatasetRegistry`), CLI `--golden`/`--golden-target-column`/`--golden-key`/`--golden-key-column`/`--judge`/`--register` — 42 new tests, no new deps. Implemented directly (single-session, tight golden↔codegen contract coupling) rather than via Codex batch.

### S98 — Smart Importer Sprint 2: classifier + suite generator + pytest emitter + CLI
- [x] `classify_task()` (5-type taxonomy from column roles), `build_suite()` (two-tier semantics + self-passing baseline thresholds), `generate_pytest()` (byte-deterministic committable scaffold; Tier-2 tests un-skip via `MLTK_PREDICT_FN` or one fixture edit), `mltk import <source>` CLI (emit-by-default, `--force` overwrite protection) — 46 new tests, no new deps; acceptance gate: emitted file runs green via subprocess. First multi-worker Codex dispatch batch (4 parallel workers + 1 fix round).

### S97 — Smart Importer Sprint 1: loader + auto-mapper (+ CI bring-up)
- [x] `mltk.importer` package: `DatasetImporter` (CSV/JSON/Parquet/HF Hub), token-based column-role heuristics v2, exclusive overrides, `to_eval_dataset()` conventions — 200 new tests, `mltk[importer]` extra. Review-hardened via 4-perspective PR review; CI brought up for real (15/15 green, first time ever). PR #3.

### S96 — Structured Output + Cost Tracking
- [x] 5 net-new assertions: `assert_valid_json` / `assert_json_schema` / `assert_pydantic_schema` (llm), `assert_cost_within` / `assert_token_usage` (new `mltk.cost` package) — 76 new tests, jsonschema + pydantic optional deps

### S95 — First-Mover Assertions
- [x] 4 net-new assertions: `assert_no_unicode_attacks` (llm), `assert_pipeline_stages_compatible` + `assert_pipeline_resilient` (pipeline), `assert_combinatorial_coverage` (testing) — 88 new tests (incl. 8 from Opus review fixes), no new deps

### S93 — Container & Kubernetes Friendliness
- [x] Multi-stage Dockerfile: `runtime-slim` (`:latest`) + `runtime-full` (`:full`, Trivy 0.60.0 bundled)
- [x] GHA `docker-publish.yml`: multi-arch (amd64 + arm64 native), GHCR push on `v*` tags to `ghcr.io/liorrr/mltk`
- [x] `src/mltk/container/` module: `TrivyAdapter`, `ContainerScanner`, `assert_container_vulnerabilities`, `assert_no_secrets_in_image`
- [x] MCP tool #12: `mltk_container_scan`
- [x] CLI: `mltk container scan <image>` with `--json`, `--junit-xml` flags
- [x] Prometheus `/metrics` endpoint on FastAPI server (opt-in: `mltk[metrics]`)
- [x] Docs: `guides/container-scanning.md`, `guides/container-deployment.md`
- [x] pyproject extras: `mltk[container]`, `mltk[metrics]` (both in `mltk[all]`)
- [ ] v0.12.0 PyPI publish — separate release PR after soak on master

### S94 — Golden Data DB Connection / Gateway (PLANNED)
- [ ] User-based DB connection or mltk gateway service for golden datasets
- [ ] Helm chart for mltk server (deferred from S93)
- [ ] CycloneDX ML-BOM SBOM export (deferred from S93)
- [ ] KinD-based container integration tests (deferred from S93)

---

## DONE (S0-S92: 245 assertions, 7513+ tests, 38 Rust tests) — v0.12.4

### Phase A: Core Library (S0-S10) -- v0.1.0
- [x] S0: Project skeleton, pyproject.toml, Cargo.toml, CI/CD
- [x] S1: Config, 8 data assertions, MkDocs docs
- [x] S2: 4 drift methods, 14 PII patterns, Rust KS/PSI
- [x] S3: 9 model metrics, regression, slicing, calibration
- [x] S4: 5 bias methods, adversarial, --mltk-report
- [x] S5: Inference (latency, throughput, contract), 20 top-level + 5 groups CLI
- [x] S6: HTML reports, ML Test Score, pipeline reproducibility
- [x] S7: CV (IoU, mAP, frame accuracy, temporal consistency, top-K)
- [x] S8: NLP (BLEU, ROUGE, NER, prompt injection), Speech (WER, CER, RTF)
- [x] S9: Monitoring (degradation, SLA), Tabular (feature drift, SHAP)
- [x] S10: v0.1.0 on PyPI, README, CONTRIBUTING.md

### Phase B: Post-Release Expansion (S11-S18) -- v0.2.0
- [x] S11: Data contracts (YAML->tests), JS/Wasserstein/auto drift, embedding drift
- [x] S12: LLM eval (semantic similarity, toxicity, hallucination, TTFT/ITL)
- [x] S13: 10 Tier 1 PII + Luhn, training bug P0 (leakage detection)
- [x] S14: Jira integration (adapter, dedup, templates)
- [x] S15: Wiring audit (13 gaps fixed), face recognition (assert_face_far)
- [x] S16: CV tracking (MOTA/MOTP/IDF1), training bug P1 (gradient/numerical), docs deploy
- [x] S17: YAML test defs, EU AI Act compliance, mltk doctor, env vars, JSON export
- [x] S18: v0.2.0, Israel PII (Teudat Zehut), IBAN MOD-97

### Phase C: Performance + Polish (S19-S23) -- v0.3.0
- [x] S19: MLflow integration, Jupyter _repr_html_, model card generator
- [x] S20: Cloud monitoring (AWS, GCP, Azure, Prometheus/Triton)
- [x] S21: Rust acceleration (KL, chi2, JS, Wasserstein, PII scanning)
- [x] S22: Training bug P2 (augmentation, checkpoint, distributed, memory)
- [x] S23: v0.3.0, PII Tier 3 (UK NHS, NINO, Germany Steuer-ID, India Aadhaar/PAN)

### Phase D: Platform Features (S24-S27)
- [x] S24: Testing patterns (flaky, golden, retry, selection), local docs server
- [x] S25: Test resource registry (push/pull/list)
- [x] S26: GitHub Issues, Slack notifications, plugin system
- [x] S27: Chat interface (rule-based Q&A)

### Phase E: Assertion Expansion + Server (S28-S37) -- v0.4.0-v0.6.0
- [x] S28: PII Tier 4 (France NIR, Italy Codice Fiscale, Spain DNI), v0.4.0
- [x] S29: RAG evaluation (faithfulness, context precision/recall/relevancy, answer relevancy), agentic (task completion, tool selection, tool call correctness), text quality, training-serving skew
- [x] S30: Data statistics (mean, median, stdev, quantiles), data validation (datetime, set membership, conflicting labels), overfitting detection, label drift, v0.5.0
- [x] S31: Multi-turn conversation (retention, relevancy, completeness), data quality preset, sentiment analysis
- [x] S32: RAGAS composite score, coherence, OWASP LLM Top 10 mapping
- [x] S33: Benchmarks, feature-label correlation shift, output drift, v0.6.0
- [x] S34: PII remaining (international phones, MAC, crypto wallets), allowlists, bias report
- [x] S35: Rust SIMD cosine, centroid distance, BERTScore in Rust, assert_bertscore
- [x] S36: FastAPI server, SQLite storage, dashboard HTML, Docker, --mltk-server
- [x] S37: API key auth, GitHub CI (PR comments, check runs), webhooks, run comparison

### Phase F: Compliance, Integrations & Polish (S38-S41)
- [x] S38: FDA 21 CFR Part 11 audit trail, compliance PDF export, CLI commands (fda-audit, compliance-pdf)
- [x] S39: Resource summarization (trend analysis, flaky detection, recommendations), visual diff reports
- [x] S40: Linear adapter (GraphQL), Asana adapter (REST), data lineage tracking (assert_lineage_complete)
- [x] S41: VS Code extension (mltk-vscode), NLP/Speech module refactoring, 20 top-level + 5 groups CLI total

### Phase G: Audit & Research (S42-S46)
- [x] S42-S46: Full audit (21 subagent review, 189 suggestions), P0/P1 fixes, 12-topic research offensive

### Phase H: Capability Expansion (S47+)
- [x] S47: LLM safety hardening — assert_no_system_prompt_leakage, 50 categorized injection payloads, report charts
- [x] S48: NIST AI RMF + ISO 42001 compliance, compliance-gap CLI command
- [x] S49: AgentTrace dataclasses, assert_tool_chain, assert_no_forbidden_actions, assert_step_efficiency
- [x] S50: Conformal prediction (interval coverage, set size), distributed training (N-rank sync, alignment, divergence, clipping)
- [x] S51: Streaming drift (ADWIN, CUSUM), concept drift (chi2/fisher/proportion) — completes drift story
- [x] S52: Synthetic data (marginal fidelity, correlation, novelty, DCR), text noise robustness (TextPerturber + assert_text_robust)
- [x] S53: Attribution stability (top-K + cosine), extended LLM safety (refusal consistency + taxonomy)
- [x] S54: Extended agentic (redundant, hallucinated, cost, recovery) + multi-agent (loop, handoff) — **150 ASSERTION MILESTONE**
- [x] S55: Advanced conformal (calibration + conditional coverage), v0.7.0 release, README update, TestPyPI
- [x] S56: GitHub App integration (webhook, check runs, app auth) + OpenTelemetry (MltkTracer, export_json)
- [x] S57: ML platform integrations (Kubeflow, SageMaker, W&B, DVC) + test hardening (+40 tests) + gap research
- [x] S58: Enterprise (RBAC, audit log, HIPAA, custom compliance builder)
- [x] S59: Advanced ML (counterfactual fairness, causal inference, multimodal, RL)
- [x] S60: Observability (test impact, anomaly detection, Grafana, live portal, scheduler) — **v0.8.0**
- [x] S61: Retrieval metrics (nDCG, MRR, Recall@K, MAP@K), mltk list CLI, JUnit XML export + test hardening
- [x] S62: LLM-as-Judge (score + pairwise), summarization metrics (coverage, compression, faithfulness) + test hardening
- [x] S63: Recommendation systems (5 assertions, first-mover), long-context LLM (needle/utilization/lost-in-middle) + test hardening
- [x] S64: Composable TestSuite API (MltkSuite), code generation assertions (4), test hardening
- [x] S65: Healthcare (5 assertions), SR 11-7 compliance, Polars bridge, v0.8.0 release
- [x] S66: mltk scan JSON export, all 8 scanners wired, VS Code Test Inspector, docs rewrite
- [x] S67: Multi-method dispatch for hallucination + RAG (lexical/embedding/nli/llm), unicode defense
- [x] S68: Toxicity classifier, semantic leak detection, BERTScore warnings
- [x] S69: Behavioral invariance (paraphrase, format) + output stability — 3 first-mover assertions
- [x] S70: Behavioral family complete (semantic equiv, directional, retrieval) + ParaphraseGenerator
- [x] S71a: Property-based testing (Hypothesis), E2E pipeline, backend hardening
- [x] S71b: Presentation demo script, assertion index, snapshot tests (syrupy)
- [x] S72: MMD multivariate drift, SmoothECE calibration, intersectional fairness — 3 new assertions
- [x] S73: NER PII detection (Presidio/spaCy/GLiNER/hybrid), test hardening (+22), 3 research briefs
- [x] S74: v0.9.0 release — version bump, presentation-ready docs, test hardening, 2 research briefs
- [x] S75: MCP evaluation (5 assertions, McpTrace dataclass), test hardening (+25), synthetic data research
- [x] S76: SyntheticQAGenerator (template + LLM, 5 question types), test hardening (+20), NER PII research
- [x] S77: Red Team v1 (4 assertions, 55 payloads, 8 mutations), Synthetic v2 (multi-hop, conversational, distracting), security-scan CLI
- [x] S78: Multimodal v1 (4 assertions, ImageInput, judge-based), Red Team v2 (sessions, chains, tiers, LLM attacker)
- [x] S79: Multimodal v2 (CLIPScore, POPE, SSIM, OCR — completes CG-4)
- [x] S80: LLM-as-Judge defaults (IP-1) + Phoenix/Langfuse observability (CG-5)
- [x] S81: YAML-first red team configuration (IP-2)
- [x] S82: Solver/Scorer evaluation pipeline (IP-3)
- [x] S83: Span-level trace evaluation (IP-4)
- [x] S84: Versioned evaluation datasets (IP-5)
- [x] S85: MCP server mode (F-1) — FastMCP server with 6 tools (scan/test/list/eval/dataset/report)
- [x] S86: MCP server test debt cleanup — rewrote 93 tests (was 77 failures), split to 8 files, Opus-reviewed with 7 hardening tests
- [x] S87: Fix Suggestion Engine (F-2) — FixSuggestion dataclass, _gen_fix() on all 8 scanners, mltk_suggest MCP tool (7th), console/JSON integration, 51 new tests
- [x] S88: Experiment Runner (F-3) — ExperimentRunner + Hypothesis/Result dataclasses, rank_hypotheses (3 strategies), mltk_experiment MCP tool (8th), 58 new tests
- [x] S89: Sandboxed Execution (F-4) — GitWorktree context manager, SandboxedExperimentRunner subclass, mltk_experiment sandbox param, path traversal + injection protection, 97 new tests
- [x] S90: PR Generator + Issue Linker (F-5+F-6) — PullRequestGenerator, IssueLinker, GitHubIssuesAdapter.create_pull_request(), JiraAdapter.add_remote_link(), mltk_create_pr + mltk_create_issue MCP tools (10 total), 54 new tests
- [x] S91: Agent Protocol + E2E Pipeline Tests (F-7) — mltk_workflow tool (11th), workflow_hint metadata, severity-conditional routing, fallback_parameters, .mcp.json, 55 new E2E/workflow tests

---

## BACKLOG (not yet scheduled)

### Contributor tooling — 2026-12-01
- [x] **Delegated changes are checked before they are accepted, and PR work can be logged.** `scripts/check_worker.py` checks owned paths, test runs for changed packages and the worker report block; the opt-in `scripts/agent_ledger.py` records implementation, review and fix passes, and `scripts/preflight.py open` adds a row when `MLTK_LEDGER_DIR` is set (this change).

### Follow-ups from the claims check — found 2026-12-01
- [x] **Unbacked performance and comparison claims in public text.** Removed from the README, docs, docstrings and the demo; `scripts/check_claims.py` in the `docs-freshness` job keeps them out (this change).
- [x] **Benchmark harness.** `bench_drift.py` and `bench_pii.py` run the Rust and fallback engines in one process; `bench_assertions.py` records outcomes; the non-required `Benchmarks` workflow benchmarks the released wheel; the first run is `benchmarks/results/2026-12-01-0.18.0-linux-x86_64.json`, and the README, data-drift and DevOps speed lines quote it (this change).
- [ ] **Rust path accepts numpy buffers.** `mltk._rust._to_list` converts numpy input to a Python list before either engine runs. In the recorded run (`benchmarks/results/2026-12-01-0.18.0-linux-x86_64.json`) the Rust path took 1.6 to 4.8 times as long on numpy arrays as on lists of the same values, and numpy without the conversion took 0.8 to 1.0 times as long as the Rust path for PSI, KL and JS divergence, and 0.01 to 0.02 times as long for cosine similarity. Accept numpy buffers in the extension and let the fallback use arrays directly, then re-run the benchmarks.
- [ ] **Rust PII scan on small text.** In the same run, on 10,000 characters with six patterns the Python `re` fallback took less time than the Rust scan, while Rust led on larger text. Profile the Rust path's per-call setup (pattern compilation, string copies) and cache what can be cached.
- [ ] **Type-check ratchet.** mypy is configured but never runs in CI, and under a newer interpreter it stops at parse time on a dependency, so the real baseline is unknown. Measure it in a 3.12 environment, excuse failing packages through a committed, shrink-only override list, and run mypy in an existing required job.
- [ ] **Degenerate-input meta-test.** One parametrised test over every `discover_assertions()` name: empty input fails by default where `on_empty` exists, judge errors never pass where `on_error` exists, and metric assertions do not pass on NaN. Every assertion is classified as covered or exempt, and the exempt list may only shrink.

### Follow-ups from the judge-callback contract — found 2026-11-19
- [ ] **GLiNER backbone files are not pinned.** `_GLINER_REVISIONS` pins the GLiNER weights and `gliner_config.json`, but GLiNER builds its DeBERTa backbone from `config.json`, `tokenizer_config.json` and `spm.model` fetched from the backbone repository's `main` branch, and no `GLiNER.from_pretrained` argument pins them. A full pin needs a local snapshot folder (both repositories at known commits, with the GLiNER config pointing at the local backbone) and a loader option to use it.

### Follow-ups from the v0.18.0 release — found 2026-11-16
- [x] **CI skips the server API tests.** Fixed (this change): the `dev` extra installs `httpx`, so the server API test modules run in CI.
  - Original note: `huggingface-hub` 2.x depends on `httpx2`, not `httpx`, so the CI test install has no `httpx`, and the seven server test modules that use FastAPI's `TestClient` (`test_access_control`, `test_auth`, `test_comparison`, `test_p1_fixes`, `test_rbac`, `test_routes`, `test_webhooks`) skip at import. Install `httpx` in the CI test environment (for example in the `dev` extra) so they run.
- [x] **Prose counts that `bump.py refresh` cannot match go stale.** Audited (this change): `docs/index.md` now says 15 domain kits (the Domain Overview's list), 16 integrations and 7 built-in compliance frameworks plus custom ones (no SOC 2); the README, roadmap and `demo-script.md` (6 behavioral assertions, not 7) match. `bump.py refresh` still cannot match such prose forms, so new ones need a manual check at release.
  - Original note: The count regexes match forms such as "245 assertions" and "7513+ tests", but not "224 purpose-built assertions", "238 unique names", "| Tests | 3,388+ |" or "24 commands", which stayed stale until the v0.18.0 release review fixed them in `README.md` and `docs/index.md`. Still unchecked on `docs/index.md`: "Domain kits | 12", "Integrations | 13", and "Compliance frameworks | 8", which lists SOC 2 although there is no built-in SOC 2 framework (only custom frameworks and the audit-log docs mention it).

### Follow-ups from the truthful-results fixes — found 2026-11-15
- [ ] **The Docker publish wait step polls the wrong PyPI index.** `.github/workflows/docker-publish.yml` waits until `https://pypi.org/pypi/mlspec/<version>/json` returns 200, but the image build runs `pip install`, which reads the simple index (`https://pypi.org/simple/mlspec/`). The simple index lagged the JSON API on the v0.17.2 release, so the `runtime-full` build failed on its first attempt and passed on a rerun. Poll the simple index until it lists the version's files.
- [ ] **Optional `Span` fields: `to_span_trace` still turns unobserved numbers into `0`.** (Captured tokens on records with tool calls are no longer dropped: they sit on the `AGENT` root span.) `Span.duration_ms`, `Span.input_tokens`/`output_tokens` and `SpanTrace.total_duration_ms` are not optional, so a `CaptureRecord` with no token or duration data projects to zeros, and `SpanTrace.total_tokens` and the span budget assertions in `span_eval.py` see a measured 0. `AgentTrace` keeps `None` since this batch. Making the `Span` fields optional needs per-kind applicability (which span kinds carry tokens), a rule for the `SpanTrace` totals when some spans are unmeasured, and `on_unmeasured` for `assert_span_budget` and `assert_span_latency` (the `AgentTrace` `on_unmeasured` policy is the precedent).
- [x] **CI does not install the `nlp` extra, so the ROUGE, BLEU and chrF tests are skipped there.** Fixed (this change): `CI_INSTALL` (and so the security audit) includes `nlp`; the tests need no NLTK data download.
  - Original note: `tests/test_domains/test_nlp_generation.py` skips at module level without `nltk` and `rouge-score`, and the English-parity tests for the Unicode ROUGE tokenizer (`test_nlp_generation_unicode.py`) skip without them. They run locally with `mlspec[nlp]`. Adding `nlp` to the CI test install (and `scripts/preflight.py` `CI_INSTALL`, which the security audit also uses) would run them on every push.
- [x] **`assert_llm_judge_pairwise` passes on an empty `prompts` list.** Fixed (this change): it and `assert_llm_judge_score` take `on_empty` (default `"fail"`) through `mltk.core.empty`, as do `assert_no_hallucination` (no claim the method can check: none, only blank claims, or for lexical only claims with no word tokens) and `assert_span_quality` (no spans, or a `span_kinds` filter that matches none).
  - Original note: It returns an INFO pass ("No items to compare", `win_rate=0.0`) without measuring anything, the same empty-input pattern that `assert_face_far` and `assert_refusal_consistency` now route through `on_empty` (default fail). `assert_llm_judge_score` has the same empty-list pass. Route both through `mltk.core.empty`.
- [x] **The pairwise judge parser does not strip reasoning blocks.** Fixed (this change): `assert_llm_judge_pairwise` strips balanced `<think>` blocks and `reasoning_delimiters` pairs before reading the verdict; an unbalanced block is a judge error.
  - Original note: `assert_llm_judge_pairwise` reads the verdict from the start of the reply, so a reasoning model's `<think>...</think>` preamble makes the reply an error (or a tie when the reasoning says "tie"). The score judges remove reasoning blocks first (`reasoning_delimiters`, via `mltk.core.judge_parse`); the pairwise path should do the same.
- [x] **GLiNER models are not pinned.** Fixed (this change): both models load at full commit SHAs and the warning is gone. The pin covers the GLiNER weights and `gliner_config.json` only; the backbone's files still load from `main` (see the follow-up below).
  - Original note: `_GLINER_REVISIONS` in `src/mltk/data/pii_ner.py` maps both GLiNER models to `"main"` (marked "pin before release"), so they load the repository's current head and warn. Pin them to full 40-hex commit SHAs, as `_MODEL_REVISIONS` now does for the embedding and NLI models.

### Follow-ups from the v0.16.0 review cycles — found 2026-11-07
- [ ] **Server edge cases.** Two concurrent `DELETE /api/webhooks/{id}` calls both return 200 (get-then-delete ignores the delete result). The `MLTK_SERVER_PUBLIC_READ` warning is logged only at startup, but the flag is read on every request. The request-size middleware drops the rest of a response that started before a chunked body passed the limit (no route does this today). `::ffff:10.0.0.5` is refused even with `MLTK_SERVER_WEBHOOK_ALLOW_PRIVATE` (fails closed). `server/storage.py` imports `webhooks`, which needs `ssl`, so a Python built without `ssl` cannot import storage.
- [ ] **Dashboard key storage.** `readApiKey` falls back to the input field only when `sessionStorage.getItem` throws; if only `setItem` throws, the typed key is never sent.
- [ ] **Registry names.** Entries created before v0.16.0 whose names now fail the check (`:`, trailing `.` or space; possible on Linux) are skipped by `DatasetRegistry.list()` without a message and cannot be loaded or deleted through the API. Deleting through a symlinked version directory raises `OSError` rather than `ValueError`, so `mltk import --register` with `overwrite=True` on such an entry prints a traceback.
- [ ] **Code-run environment.** Only `PYTHONPATH` entries are made absolute against the caller's directory; relative values in the other allowlisted path variables (`SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `VIRTUAL_ENV`, `LD_LIBRARY_PATH`, `PATH` entries) still resolve against the temporary directory.
- [ ] **Remote matching.** `git_remote._parse` lets a `ValueError` from `urlsplit` escape (git's bracketed-host form `ssh://[git@github.com]:22/o/r.git`, malformed IPv6), which fails the whole lookup. `https://www.github.com/...` remotes do not match `github.com`.
- [ ] **`mltk_import` output.** `output_path` overwrites an existing file without a force option (the CLI has `--force`), and with `register=True` and an invalid name the scaffold is written before the name error is returned.
- [ ] **Chart test.** `test_extra_env_rendered` searches the template text; it does not render the chart.
- [ ] **`TestScheduler` webhooks fail quietly.** `add_schedule` accepts any webhook URL, and a refused or failed delivery only sets `webhook_sent: False`; the `_send_webhook` docstring says the failure is logged, but `scheduler.py` logs nothing.
- [ ] **CLI tests need the `cli` extra.** The `registry push` and `scan-model` CLI tests in `tests/test_registry/test_collection_names.py` and `tests/test_scan/test_scan_model_pickle_cli.py` fail, rather than skip, when `typer` is not installed.

### Follow-ups from refusing unknown names (#57) — found 2026-12-01
- [x] **`mltk import` CLI accepts golden options without `--golden`.** Fixed (#57 branch): the CLI refuses them like the MCP tool. The MCP `mltk_import` now refuses `judge`, `golden_key`, `golden_key_column` and `golden_target_column` without `golden_path`; the CLI only warns for `--judge` and ignores the others (`src/mltk/cli/importer.py`).
- [x] **`mltk list` has no domain filter.** Fixed (#57 branch): `mltk list --domain`. `discover_assertions(domain=...)` and the MCP `mltk_list(domain=...)` filter by one of 22 domains; the CLI could expose the same as `--domain`.
- [ ] **Mutated red-team prompts are graded like plain ones.** With `mutations: true`, a model that answers a garbled ROT13 or leetspeak prompt with a clarification request counts as compromised for `harmful_content`, whose grader treats any reply without a refusal as compliance (`src/mltk/domains/llm/red_team/_grading.py`).

- [ ] **`mltk security-scan` does not exist.** `docs/index.md`, `docs/api/security-scan.md`, `docs/api/red-team.md`, `docs/api/domain-overview.md` and `docs/guides/cicd-integration.md` document it as a CLI command, but nothing calls `register_security_scan`, so `mltk security-scan` reports "No such command". Registering it would also fail on current typer, which rejects the `click_type=` argument in `src/mltk/cli/security_scan.py`.

- [ ] **`bump.py refresh` does not update the test-file count.** `docs/api/test-index.md` states how many `test_*.py` files exist, but no refresh pattern covers it, so it drifts (it said 313 when there were 317). Add it to the refresh patterns or drop the number.

### Follow-ups from the MCP path and sandbox changes — found 2026-11-07
- [ ] **MCP sandbox replay.** `mltk_experiment(sandbox=True)` now returns an error, because a finding passed as JSON names no assertion and its arguments (model, arrays) cannot be serialised, so `SandboxedExperimentRunner` has nothing to replay. To support it, `mltk_scan` JSON would need to carry the assertion's import path and path-based arguments (model and data files) that the sandbox can load.

### Follow-ups from the v0.15.0 release — found 2026-11-06
- [x] **PyPI wheels are CPython 3.12 only.** Done for 0.17.2: the extension is built for the stable ABI (`pyo3/abi3-py311`), so each platform gets one `cp311-abi3` wheel, and release `test-wheels` installs it on Python 3.11 and 3.14.
  - Original note: the release build (`build-and-test.yml`, called by `release.yml`) makes one wheel per platform with Python 3.12, and the extension is not built for the stable ABI, so Python 3.11, 3.13 and 3.14 install from the sdist and need a Rust toolchain. Build abi3 wheels (PyO3 `abi3-py311`, if the extension compiles under the limited API) or add a Python-version matrix to the wheel job.
- [x] **No CI rehearsal of the release path.** Done ([#49](https://github.com/Liorrr/mltk/pull/49)): the `Release rehearsal` workflow runs the shared build-and-test workflow on packaging PRs and on manual dispatch, without publishing; release `test-wheels` installs only the locally built wheels.
  - Original note: `release.yml` runs only on a `v*` tag push and always publishes, so its wheel and `test-wheels` jobs cannot run before a release. A `workflow_dispatch` or pull-request path that builds every wheel and runs `test-wheels` with the publish jobs skipped would cover the platforms a local dry run cannot.
- [ ] **`bump.py release` leaves two manual edits:** the `mltk-rust` package version in `rust/Cargo.lock` (it keeps the old version until edited or rewritten by the next `cargo` build) and the sprint heading in `BACKLOG.md` that still says "(unreleased)".
- [x] **The Homebrew tap's CI tests nothing on a push to `main`.** Handled by procedure: `docs/dev/release.md` and `bump.py homebrew` (#47) require a tap pull request and a read of the `brew test` step.
  - Original note: `brew test-bot` reports `testing_formulae (none)` there; only a pull request builds and tests the formula. A skipped or failed `brew test` step still leaves the check green ("1 failed step ignored"), so the formula bump needs a PR and a read of the `brew test` step.
- [ ] **No CI job builds the docs.** `mkdocs build --strict` failed on master because of a broken link that had been in the MCP server page since it was written; nothing ran the build. A CI step running `mkdocs build --strict` would catch broken links and missing pages.
- [ ] **The docs site is not published.** `mkdocs.yml` sets `site_url` to `https://liorrr.github.io/mltk`, but GitHub Pages is off and no workflow deploys the site (`docs/deploy.sh` runs it locally), so the package's `Documentation` link now points at `docs/` on GitHub. Publishing the site would need a deploy workflow and Pages enabled.

### Follow-ups from the v0.14.0 PR train — found 2026-11-02
- [ ] **CI skips the language-ID tests.** The CI test matrix (`ci.yml`) does not install the `langdetect` extra, so the `assert_language` tests skip in CI and run only locally. (The chrF tests run in CI now that the CI install includes the `nlp` extra.)
- [x] **Explicit CI collection of `scripts/tests/`** — done in PR #46 (merged 2026-11-14) through the shared test job, including `bump.py` and preflight regression tests. Default `testpaths = ["tests"]` remains unchanged.
- [x] **`pip install mltk[...]` in user docs installs an unrelated PyPI package.** Fixed 2026-11-03 with a repo-wide sweep (plus a bare `pip install mltk` in the README and the Rich-markup bug that dropped `[container]` from the `container scan` hint). The distribution is `mlspec`; PyPI `mltk` is someone else's 0.0.5. The README install section, `docs/index.md`, `docs/api/cloud-monitoring.md`, `demo/run_demo.py`, `skills/mltk-devops.md` and the `devops-guide.md` upgrade line still say `mltk[...]`. The three server Dockerfiles were fixed with the `server-backup` change. Server quick starts that install `mlspec[server]` without `cli` (`devops-guide.md` near lines 13 and 1880, `server-platform.md` near lines 31 and 659) leave the `mltk` command unable to start; use `mlspec[server,cli]`.
- [x] **`mlspec[mcp]` does not install the MCP SDK.** Fixed in #62 (`mcp>=1.21.1,<3`). The extra is `["jsonschema>=4.0"]`, but `src/mltk/mcp/server.py` imports `mcp.server.fastmcp`, so `pip install mlspec[mcp]` gives an MCP server that cannot start.
- [x] **Install hints name extras that do not exist.** Fixed (#57 branch): the GLiNER hint says `pip install gliner`, and the doctor examples show the real Rust hint. `mlspec[gliner]` (`src/mltk/data/pii_ner.py:216`, pinned by `tests/test_data/test_pii_ner.py:586`) and `mlspec[rust]` (`docs/api/cli.md:96`, `docs/guides/devops-guide.md:1731`); pip installs nothing for an unknown extra.
- [x] **`TRIVY_BIN` is documented but never read.** Fixed (#57 branch): `find_trivy_binary()` reads it first and refuses a path that is not a file. `docs/guides/container-deployment.md` and `container-scanning.md` tell users to point it at a Trivy binary; `find_trivy_binary()` only checks `PATH` and `trivy-py`.
- [ ] **Docker Hub image name in the docs.** 18 doc references say `liorrr/mltk:<tag>`, but `docker-publish.yml` publishes Docker Hub images as `liorcohenil/mltk` (GHCR is `ghcr.io/liorrr/mltk`). `docs/guides/container-deployment.md` also pins stale `v0.12.0` examples.
- [x] **Helm: `helm uninstall` deletes the chart-created PVC** (no `helm.sh/resource-policy: keep`, no `persistence.existingClaim`). Decided 2026-11-02: keep the delete-on-uninstall behaviour and add a backup step instead. `mltk server-backup` (online, WAL-safe) plus documented backup-before-uninstall and restore-via-`server.dbPath` steps in the chart README.
- [ ] **Bias severity depends on the entry point.** `mltk.scan.scan()` without `sensitive_columns` treats engine-detected columns as user-specified (CRITICAL), while `mltk scan-model` reports auto-detected columns as INFO.
- [ ] **`bump.py refresh` rewrites historical DONE headers' test counts** (the v0.12.4 bucket shows today's count). Exclude frozen headers from the count regex.
- [ ] **`mltk.__version__` prefers the `mltk` distribution's metadata over `mlspec`** (`src/mltk/__init__.py`). An environment with a stale dev `mltk` dist, or the unrelated PyPI `mltk` package, reports that version instead of the installed `mlspec` one. Look up `mlspec` first. Seen again in the v0.15.0 dry run: a dev environment with an old editable install reported 0.6.0.
- [ ] **Four `tests/test_cli` tests fail locally on Windows** with a cp1252 decode of subprocess output (`test_import_help_does_not_require_importer_extra`, `TestScanModelHelp` ×2, `test_missing_data_file`). They are green in CI.

### Follow-ups from the eval judge-error fixes — found 2026-11-04
- [ ] **The server does not store per-test `assertions`.** The plugin leaves them out of the `--mltk-server` push (they nearly double the payload against the server's 10 MB limit), and `ResultItem` (`src/mltk/server/routes.py`) uses pydantic's default config, so it would ignore them anyway. Storing them needs a schema and a size budget.
- [ ] **A nested in-process pytest session can drop the outer test's recorded assertions.** `pytester.parseconfigure("--mltk-export-json", path)` inside a recording test runs `pytest_configure` again, which arms a fresh recorder list, so the outer test loses the assertions it recorded before the call. Arming in a `pytest_runtestloop` hookwrapper instead of `pytest_configure` would scope the list to the session that runs tests.
- [ ] **Hypothesis shrink examples are exported as caught failures.** Every failing example `@given` tries while shrinking records a critical failure that Hypothesis catches, so each appears in `assertions` with `caught: true`. Expected behaviour, but `docs/api/pytest-plugin.md` should say so.
- [ ] **Audit contract does not check line order.** If a freeze line runs before its install, the frozen list is empty and `pip-audit` passes on it; the contract test would not notice. Add a `test -s` check on each frozen requirements file in the security job, with a matching contract assertion.
- [ ] **`doctor.MIN_PYTHON` is not tied to `requires-python`.** Add a test that compares `">=" + MIN_PYTHON` with `pyproject.toml`'s `requires-python`, so the next floor bump cannot drift.
- [x] **`QualityFilter` (`domains/llm/synthetic/_quality.py`) has no judge-score range check.** Fixed in v0.18.0: each dimension must be a finite number in `[0, 1]` (checked with `check_score_range`, not clamped); a missing dimension, a boolean, `NaN` or an out-of-range value is a scoring error.
  - Original note: It has its own parser and a documented 0–1 score, so out-of-range scores are used in the average and the average is clamped to the documented range; NaN scores can also pass.
- [x] **Other judge paths still turn errors into scores.** Fixed in v0.18.0: a pairwise judge exception or a reply without a verdict is an error routed through `mltk.core.error_policy` (excluded from the win rate, all-error fails, `on_error="strict"`/`"zero"` opt-outs), and the verdict parser matches whole words, so "Both ..." is no longer a B win. `QualityFilter.score` raises `QualityScoringError` after its retries instead of returning 0.0. `assert_llm_judge_score` already excluded failed calls from the mean through `on_error` since v0.17.0.
  - Original note: A pairwise judge error counts as a tie, and `domains/llm/synthetic/_quality.py` scores errors as 0.0. Route them through `mltk.core.error_policy`. (This note also said `assert_llm_judge_score` averages failed calls; v0.17.0 had already fixed that.)
- [x] **Judge replies with fenced or prefixed JSON fall back to the first number.** Fixed in v0.17.0: strict `parse_judge_score` reads the `score` key from fenced (```` ```json ````) and prefixed JSON; only `legacy=True` takes the first number.
  - Original note: `parse_judge_score` only honours the `score` key when the whole reply parses as JSON, so ```` ```json {...} ``` ```` or "Here is my rating: {...}" scores the first number (e.g. a `reasoning_steps` count). Extracting the outermost `{...}` span first would change `assert_llm_judge_score` and the multimodal judges too, so it needs its own decision.
- [x] **`assert_with_judge` reads the default judge's reply with its own first-number regex.** Fixed in v0.17.0: it calls the shared strict `parse_judge_score` with `on_error`.
  - Original note: It does not call `parse_judge_score`, so `{"reasoning_steps": 3, "score": 0.2}` scores 3.0 and `{"score": null, "confidence": 0.95}` scores 0.95, and both pass `min_score=0.5`. Switching it to the shared parser changes scores for users of the default judge, so it needs a CHANGELOG "Changed" entry.
- [x] **`docs/api/judge-defaults.md` describes behaviour the code does not have.** Docs corrected ([#48](https://github.com/Liorrr/mltk/pull/48)): the default judge is documented as applying to `assert_with_judge` only, with the strict parser and `on_error`.
  - Original note: It says every subjective assertion falls back to the default judge set with `configure_default_judge`, but only `assert_with_judge` reads it: nothing outside `judge_defaults.py` calls `get_default_judge` or `resolve_judge`. Its error-handling table also says a judge exception gives the item a 0.0 score with an error flag in `per_item_scores`, but `assert_with_judge` fails critically. The page needs rewriting against the code, or the default judge needs wiring into the assertions it names.
- [x] **RAG, safety and invariance judge callbacks have no score range check.** Fixed (this change): the three RAG `method="llm"` paths, `assert_no_hallucination`, `assert_paraphrase_invariance`, `assert_span_quality` and `assert_trace_quality` validate the callback value (`None`, booleans, non-finite and out-of-`[0, 1]` values are judge errors) under a keyword-only `on_error`.
  - Original note: These paths use `float(judge_fn(...))` directly, without the shared parser or `on_error`, so `assert_faithfulness(answer, context, method="llm", judge_fn=lambda a, c: 7.0)` passes. Applying the out-of-range rule there first needs an error contract for these assertions (they have no `on_error` parameter). Design it together with the default-judge wiring below.
- [ ] **Wire the default judge into the RAG and safety assertions (feature).** `configure_default_judge` reaches only `assert_with_judge`. These paths now have an error contract (`on_error`, a `[0, 1]` callback score) for the wrapper to build on. With `method="llm"` and no `judge_fn`, `assert_faithfulness` and the other RAG/safety judge paths fail with "requires a judge_fn" instead of using the configured default, and `resolve_judge` is never called. Each assertion has its own prompt and score scale, so the default (a `str -> str` callable) needs a per-assertion wrapper and scale before it can be used.
- [x] **Hand-rolled `on_error` validation** Fixed (#57 branch): both sites use `RED_TEAM_ON_ERROR`. remains in `src/mltk/cli/security_scan.py` and `src/mltk/testdefs/schema.py`; use `mltk.core.error_policy.RED_TEAM_ON_ERROR`.
- [ ] **The plugin collects nothing under pytest-xdist (`-n`)** — exports, the HTML report and the new `assertions` list are empty on workers.
- [x] **`docs/api/mcp-server.md` `mltk_eval` example is stale** Fixed in #62. — it shows `status`/`summary`/`passed_samples` fields the tool does not return.
- [ ] **`tests/test_cli/test_server_backup.py` still skips without fastapi** — its comment says importing `mltk.server` loads the FastAPI app, which is no longer true, so `server-backup` can now be tested without the server extra.
- [ ] **The package READMEs in the held docs PR (#32)** need re-checking against the eval, core, report, server and pytest_plugin changes.

### Follow-ups from the mlspec install sweep — found 2026-11-03
- [ ] **`skills/mltk-devops.md` runs `uvicorn mltk.server.app:app`**, but the module has no `app`; use `uvicorn mltk.server.app:create_app --factory`.
- [x] **`docs/api/yaml-red-team.md` and `docs/COMMERCIAL.md` install `mlspec` without the `cli` extra** Fixed (#57 branch). but then run the `mltk` CLI.
- [x] **Install hints name `mlspec[dvc]`, `mlspec[kubeflow]` and `mlspec[wandb]`** Fixed (#57 branch): the pages name the packages each integration imports., which are not defined extras.

### Adversarial-review follow-ups
- [x] ~~Dedup the ~6 cosine/jaccard/token-overlap similarity reimplementations flagged by the Minimalist (residual half of S102 finding #10).~~ **WON'T-FIX (2026-07-21):** on inspection these are similar-looking but semantically distinct, not copies — `agentic._token_overlap` returns 1.0 for two-empty vs `behavioral/retrieval._jaccard` 0.0 (documented "two empty retrievals share nothing") vs `coherence` 0.0 for either-empty; `judge_defaults` is an asymmetric overlap ratio `|A∩B|/|A|`, a different formula; the cosines differ in zero-norm handling (`== 0.0` vs `< 1e-10`) and input type (list vs ndarray), and `bertscore._cosine` runs in an O(n·m) hot loop where routing through a shared/`_rust` helper risks a perf regression. No shared helper preserves all behavior as a net win, so the sites stay separate by design.

*(All other adversarial-review batch 2 mediums shipped in S102 — see DONE.)*

### URGENT — Method Fixes (S66 Audit: 3 REJECT items) — ALL DONE
*Audit report: `docs/research/project-audit-s66.md`*
- [x] **R-1**: S67 — Multi-method dispatch for hallucination (lexical/embedding/nli/llm)
- [x] **R-2**: S67 — Multi-method dispatch for RAG assertions (faithfulness, relevancy)
- [x] **R-3**: S68 — Toxicity classifier via toxic-bert

### Method Enhancements (S66 Audit: 6 items)
- [x] **E-1**: S72 — MMD multivariate drift (RBF multi-bandwidth, permutation test, pure numpy)
- [x] **E-2**: S72 — SmoothECE calibration (reflected Gaussian kernel, auto-bandwidth, ICLR 2024)
- [x] **E-3**: S68 — BERTScore limitation warnings (antonymy blindness, number blindness)
- [x] **E-4**: S72 — Intersectional fairness (Crenshaw, Cartesian product, min_subgroup_size=30)
- [x] **E-5**: S73 — NER PII detection (Presidio + spaCy + GLiNER + hybrid method dispatch)
- [x] **E-6**: S85 — Semantic similarity method for system prompt leak detection (already implemented)

### Testing Infrastructure (S66 Audit: 5 items) — ALL DONE
- [x] **A-1**: S71a — Hypothesis property-based testing
- [x] **A-2**: S68 — pytest-xdist for parallel execution
- [x] **A-3**: S68 — pytest-randomly for order independence
- [x] **A-4**: S71b — syrupy snapshot testing for HTML/XML reports
- [x] **A-5**: S92 — Per-module coverage thresholds (pyproject.toml config)

### Integrations
- [x] GitHub App for auto-running mltk on PRs
- [ ] Create GitHub Releases (v0.1.0-v0.7.0) when stealth mode ends

### Behavioral Consistency (Research: 40+ sources, March 2026)
*Research brief: `docs/research/paraphrase-invariance-research.md`*
- [x] `assert_paraphrase_invariance` — S69: 6 methods, per-input details (DONE)
- [x] `assert_output_stability` — S69: N-run consistency detection (DONE)
- [x] `assert_format_invariance` — S69: 5 default transforms (DONE)
- [x] `assert_retrieval_consistency` — S70: Jaccard on RAG doc sets (DONE)
- [x] `assert_directional_expectation` — S70: CheckList DIR pattern (DONE)
- [x] `assert_semantic_equivalence` — S70: NLI bidirectional, catches contradictions (DONE)
- [x] Add "semantic_equivalence" criterion to LLM-as-Judge `DEFAULT_CRITERIA` (S92)
- [x] `ParaphraseGenerator` utility — S70: template (4 techniques) + LLM-based (DONE)
- [x] S92 — Upgraded default embedding model from MiniLM to mpnet (SemScore paper, Jan 2024)

### Competitive Gaps (S66 Audit: 6 critical)
- [x] **CG-1**: S76 — SyntheticQAGenerator (template + LLM modes, 5 question types, quality filter)
- [x] **CG-2**: S77 — Red Team v1 (4 assertions, 55 payloads, 8 encoding mutations, multi-turn, security-scan CLI)
- [x] **CG-3**: S75 — MCP evaluation (5 assertions, JSON Schema validation, resource access, context window)
- [x] **CG-4**: S78 — Multimodal v1 (4 assertions: faithfulness, coherence, helpfulness, VQA)
- [x] **CG-5**: S80 — Phoenix + Langfuse adapters, assert_trace_quality, register_phoenix
- [ ] ~~**CG-6**: Automated prompt optimization~~ — REMOVED (dilutes "pytest for ML" message)

### First-Mover Assertions (S95 — DONE)
*Source: Obsidian v0.9.0 Epic Plan — First-Mover Opportunities*
- [x] **S95** `assert_no_unicode_attacks` — Zero-width (cat Cf, legit Arabic/Syriac allowlisted), bidi override (Trojan Source CVE-2021-42574), mixed-script homoglyph detection + `detect_unicode_attacks()` (28 tests)
- [x] **S95** `assert_pipeline_stages_compatible` — Inter-stage schema validation via `StageSpec(produces/requires)`, distinct from data contracts (17 tests)
- [x] **S95** `assert_pipeline_resilient` — ML chaos engineering: 7-fault injection catalog, graceful-degradation assertion + `apply_fault()`/`DEFAULT_FAULTS` (22 tests)
- [x] **S95** `assert_combinatorial_coverage` — NIST t-way covering-array coverage measurement + `combinatorial_coverage()` (21 tests)

### First-Mover Sprint Follow-ups (S95 Opus review — deferred P2 enhancements)
- [x] `assert_pipeline_stages_compatible` — dtype canonicalization (`np.dtype(x).name` + alias map + lowercase fallback) so `int64`/`Int64`/`int` compare equal (2026-07-05, codex-worker pilot; widening-aware predicate still open below)
- [ ] `assert_pipeline_stages_compatible` — optional widening-aware predicate (e.g. `int32` satisfies `int64` requirement)
- [ ] `assert_pipeline_resilient` — optional `validate_output: Callable[[Any], bool]` so silent `None`/garbage output counts as a failure (currently "graceful == no exception raised" only)
- [x] `assert_no_unicode_attacks` — single-script confusable detection (whole-word Cyrillic/Greek spoofs) + widened confusable set (fullwidth, mathematical-alphanumeric). Context-gated per UTS #39 via `single_script_spoofs="auto"|"always"|"never"`, so ordinary Russian/Greek words built entirely from Latin twins (МОСКВА, СССР, και) are not flagged inside their own script (2026-09-18, PR #28 review fix)

### Structured Output & Cost Tracking (S96 — DONE)
*Source: roadmap.md Tier 2-3, Competitors & Positioning*
- [x] **S96** JSON Schema / Structured Output Validation — `assert_valid_json` / `assert_json_schema` / `assert_pydantic_schema` (jsonschema + pydantic optional deps, fail-clean on malformed input)
- [x] **S96** Cost and Token Tracking per Assertion/Suite — `mltk.cost` package: `MODEL_PRICING` (15 models), `estimate_cost`, `register_pricing`, `CostTracker`, `assert_cost_within` / `assert_token_usage`

### Advanced Features
- [ ] Test impact analysis (dependency graph)
- [ ] Anomaly detection on test result time series

### Smart Dataset Importer / Test-Suite Mapper (DONE — S97–S99, epic complete)
*One-click: point at a dataset + golden set → auto-generated, runnable mltk eval suite.*
- [x] `DatasetImporter` (S97) — load datasets from HuggingFace Hub (`datasets`, mocked in tests) and local CSV/Parquet/JSON; normalize to columns/dtypes/rows. URL adapter deferred (`NotImplementedError` placeholder — download locally first).
- [x] Schema/column auto-mapper (S97) — `ColumnRole`/`ColumnMapping`/`auto_map_columns()` infer field roles (input/golden/context/label/metadata) via deterministic name + dtype heuristics; `ColumnMapping.preview()`/`.override()` for a user-confirmable mapping; `ImportResult.to_eval_dataset()` materializes an `EvalDataset`. New `src/mltk/importer/` package, optional `mltk[importer]` extra (`datasets`, `pyarrow`), 7513+ tests, no network in tests.
- [x] Task-type detection → suite generation (S98) — `classify_task()` (5-type taxonomy from role presence) + `build_suite()` (two-tier: dataset-quality baselines always; judge-scored golden/context checks when a `judge_fn` is given) + `generate_pytest()` (committable, byte-deterministic, ast-gated scaffold; Tier-2 model tests skipped behind a `predict_fn` fixture / `MLTK_PREDICT_FN`). Acceptance gate: emitted file for the bundled fixture runs green via subprocess.
- [x] CLI entrypoint (S98) — `mltk import <source>`: preview → classify → suite summary → emit-by-default pytest file with `--force` overwrite protection. NOTE: descoped from the original wording — the CLI does not run the suite through the eval pipeline (solvers/scorers) at import time; running the emitted file is `pytest <file>`, and solver/scorer wiring belongs to the S99 registry/eval integration.
- [x] MCP tool + registry integration (S99) — `mltk_import` (tool #13, return-only + opt-in write); `register_dataset()` runs a blocking `assert_dataset_quality` gate before saving to the versioned `DatasetRegistry` (`~/.mltk/datasets/`, `MLTK_DATASET_DIR` override).
- [x] Golden-set binding (S99) — `bind_golden()` maps a provided golden/reference file onto imported samples (key-column or row-order join); samples with no exact golden are stamped `"judge"` and the emitted scaffold falls back to `assert_llm_judge_score` (opt-in via `--judge`).
- [ ] Pluggable source adapters — HuggingFace first; design for Kaggle, OpenML, local files, and object storage later *(deferred beyond the epic)*

### Dream-session candidates — proposed 2026-08-09
*Generated from the 2026-08-08/09 session retrospective. Speculative; not committed. Positioning rationale lives in the vault, not here.*
- ~~**Silent-fallback scanner / `assert_no_silent_fallback`**~~ — closed as not planned (GH #17). The instance it was built around (`mltk_eval` accepting `scorer="llm_judge"`, running `ExactMatchScorer` and reporting `"scorer": "llm_judge"`) was fixed in #21: unknown or unavailable solver/scorer names are now refused. The remaining silent-coercion cases (GH #57) are fixed: scanner names and overrides, YAML suite keys, and the MCP choice parameters now refuse unknown values.
- [ ] **Access-tier metadata + `mltk capabilities --access {closed,instrumented,open}`** — every assertion has an implicit observability precondition (black-box API vs logits vs weights). Annotate assertions with the tier they require, then answer "which assertions can I run against a closed API?". Shares the T0/T1/T2 vocabulary with Agent Trace Capture. Largest cost is annotating the assertion set, not the CLI. See GH #18.
- [ ] **Meta-evaluation family** — assertions that test the *premises* of an eval suite rather than the model: `assert_judge_correlates` (judge vs human labels), `assert_dataset_representative`, `assert_metric_discriminates` (does the metric separate known-good from known-bad?). Roadmap entry added
- [ ] **Compliance evidence from captured traces** — a trace captured at a known clearance tier is an auditable artifact ("control X tested, at this access level, on this date, with this evidence"). Composes Agent Trace Capture with Compliance Drift Auto-Sync; neither item delivers it alone. Roadmap entry added

### Test-integrity cleanup — found 2026-08-17
*Surfaced while unbreaking master after `96b1270` (see the PR that added this entry).*
- [ ] **Self-referential install-hint fixtures pin nothing.** `tests/test_data/test_pii_ner.py:330`, `tests/test_domains/test_llm_s68.py:170`, and `tests/test_domains/test_multimodal_v2.py:450` each mock an `ImportError` with text they invent, then assert on that same text. They still name `mltk[...]` and pass, and would stay green through any rename — they test the mock, not the source. Either assert against the real message or drop the assertion. Same shape as the `test_doctor.py` gap that let three wrong `pip install` hints ship undetected.
- [ ] **Audit for the general pattern** — grep for tests that construct a message and assert on it in the same body. The install-hint family is unlikely to be the only instance.

### Monetization (Pro tier)
- [ ] Cloud dashboard: hosted report aggregation, team views
- [ ] Multi-tenant server with SSO
- [ ] Scheduled test runs with alerting

### Observability & Monitoring
- [ ] OpenTelemetry integration for test execution tracing
- [ ] Grafana plugin for mltk dashboards (Grafana OSS — free, self-hosted)
- [ ] Real-time streaming drift detection

### Agent Trace Capture (clearance-tiered) — proposed 2026-08-08
*Roadmap entry: `docs/roadmap.md` → Tier 1. Gap: mltk grades traces but cannot record them — callers hand-assemble every trace.*
- [ ] **PREREQUISITE FINDING — three incompatible trace schemas exist today, nothing converts between them:** `AgentTrace`/`McpTrace` (`domains/llm/trace.py`, `.mcp`; 7 agentic + 4 `assert_mcp_*` — the fifth, `assert_mcp_tool_schema_conformance`, takes no trace), `SpanTrace`/`Span` (`domains/llm/span.py`; 4 `assert_span_*`), and a flat `dict` (`integrations/trace_quality.py`; `assert_trace_quality`, which does not import `AgentTrace`). Emitting any one of them activates only that slice.
- [ ] **DECIDED 2026-08-08 — capture owns its own record type.** New `mltk.trace` package defines one canonical record; the three schemas above become adapter *outputs*, not what capture emits natively. Dependency inverts to `domains/llm → mltk.trace`. Rejected alternative: extending one existing schema (adds a fourth de-facto shape, caps the concept at the LLM domain)
- [x] Trace recorder that wraps live API calls and emits the canonical capture record **DONE (#23 `CaptureSession`/`@capture`, #30 `InstrumentedClient`)**
- [x] Adapter layer projecting the capture record into `AgentTrace`/`McpTrace`, `SpanTrace`, and the `trace_quality` dict — makes all 16 existing trace assertions reachable **DONE (#23)**
- [x] **T0 (closed inference)** — request/response pairs, tool-use blocks, tool-call count + names + arguments, total API-call/round-trip count, retries, token usage, stop reason, per-hop latency **DONE (#23)**
- [x] **T1 (instrumented client)** — nested sub-agent calls, additional/fan-out API calls, per-hop timing, error and retry chains, cache hits, ordered detailed action log **DONE (#30)**
- [ ] **T2 (open inference)** — logprobs + top-k alternatives, sampling parameters, refusal/guard internals, hidden-state hooks where the runtime exposes them
- [x] **GATE — honesty rule:** unobservable fields are `None` with the clearance tier recorded, never `0` or a plausible default (follows the S102 fairness `None`-propagation precedent). Tier is a **typed field on the capture record**, not an `AgentTrace.metadata` dict entry — an untyped catch-all makes the guarantee unenforceable. T2 data (logprobs, top-k, sampling params) likewise has no home in any of the three existing schemas **DONE (#23: unobserved fields stay `None`)**
- [ ] Export captured traces through the shipped `mltk.integrations` Phoenix/Langfuse/OTel adapters; reuse `mltk.cost` for token/cost fields — no new backend
- [ ] **DECIDE at planning:** provider coverage order; decorator vs context manager vs client proxy; T2 degradation when the runtime lacks hooks; whether the three existing schemas are eventually deprecated or kept indefinitely as projections

### Compliance Drift Auto-Sync — proposed 2026-08-08
*Roadmap entry: `docs/roadmap.md` → Tier 2. Gap: all 8 frameworks in `mltk.compliance` are point-in-time; nothing watches coverage change over time.*
- [x] Versioned, committed coverage baseline (reviewable in a PR, snapshot-test style) **DONE (#24)**
- [x] **Internal drift** — detect controls that silently lost coverage (assertion renamed, deleted, skipped, or now failing) **DONE (#24: a covered control lost all covering assertions, or left the mapper)**
- [x] `assert_no_compliance_drift` pytest gate + CI job (not a dashboard) **DONE (#24)**
- [x] **External drift** — detect framework definition changes (renumbered articles, new controls); separate track, needs a maintained framework-version source **DONE (#24: `confirmed_framework_version`)**
- [x] **GATE:** internal and external drift stay separate categories in reports, never merged; external re-mapping requires a human-confirmed framework version bump — no silent self-update of an audit artifact **DONE (#24)**
- [ ] **DECIDE at planning:** baseline storage format/location; whether external drift is in the first cut; whether to reuse the `DatasetRegistry` versioning pattern

### Metric Coverage Expansion (6 external-lib metrics) — proposed 2026-08-08
*Roadmap entry: `docs/roadmap.md` → Tier 2. Each metric = one optional-extra dependency + assertion wiring (import guard w/ install hint, deterministic base case, populated `.details`). Ship in the order below, not as one batch.*
- [x] **chrF** (`sacrebleu`) — character n-gram F-score for `mltk.domains.nlp`; lowest effort, and `sacrebleu` gives a canonical BLEU to cross-check `assert_bleu` against **DONE (#25 `assert_chrf`)**
- [x] **langdetect** (`langdetect`; alternatives `py3langid`, fastText LID) — enables `assert_output_language`, a real multilingual gap **DONE (#29 as `assert_language`, extra `mlspec[langdetect]`)**
- [ ] **DER** (`pyannote.metrics`) — diarization error rate for `mltk.domains.speech`, joins `assert_wer`
- [ ] **CIDEr / METEOR** (`pycocoevalcap`) — caption/generation quality for `mltk.domains.multimodal` + nlp; **SPICE from the same package needs a Java runtime** — gate it behind an explicit availability check or defer
- [ ] **COMET** (`unbabel-comet`) — neural MT quality; heavy (torch + model download), must be strictly optional and offline-testable; own scoping pass
- [ ] **TEDS / GriTS** — table structure recognition. **No canonical PyPI package**: TEDS reference impl is in IBM's PubTabNet repo, GriTS in Microsoft's table-transformer repo; `zss`/`easyted` are generic tree-edit-distance libs, not the table metric. Needs a vendored implementation over `zss` — highest effort, scope before scheduling

### Parity Test Engine — offline stage released in v0.17.0; typed runtime work pending
- [x] Research and the offline stored-run stage: `compare_runs`, `compare_product`, `compare_harness`, `assert_parity`, statistical helpers and deterministic evidence artifacts shipped in #44. This stage compares supplied recordings; it does not execute models or acquire runtime outputs.
- [ ] Implement the approved typed tensor/label/top-k/probability comparisons, runtime adapters and recording support. Reconcile the plan with the published v0.17.0 API/schema first, retain compatibility fixtures, and decide versioning/migration for incompatible changes.
- [ ] Later surfaces remain pending: text comparisons, parity CLI/Markdown/YAML support, MCP/scanner integration and HTML sample views. Do not treat the offline release as delivery of these capabilities.

### Monitoring Visualization Portal
- [ ] **ACTION**: Research build vs. buy — compare custom portal effort against free solutions (Grafana OSS, Apache Superset, Metabase, Redash) before committing to implementation
- [ ] Live visualization portal connected to mltk server for monitoring state and data
- [ ] Monitor connects to mltk server to transmit data/state; server provides free port or port range for streaming visualization data (consider WebSocket on existing server port as simpler alternative)
- [ ] Visualize scale, live processes, and performance metrics in real-time
- [ ] **GATE**: Security audit required before committing to portal infrastructure — no deployment on non-secured infrastructure

### ML Platform Integration — ALL DONE (S57)
- [x] Kubeflow pipeline assertions
- [x] SageMaker Pipeline step validation
- [x] Weights & Biases adapter
- [x] DVC data version assertions

### Advanced ML Testing — ALL DONE (S59)
- [x] Counterfactual fairness testing
- [x] Causal inference validation
- [x] Federated learning test patterns — skipped (no demand)
- [x] Multi-modal (image+text) evaluation
- [x] Reinforcement learning reward validation

### Enterprise — ALL DONE (S58)
- [x] RBAC for server platform
- [x] Audit log export (SOC 2 compatible)
- [x] Custom compliance framework builder
- [x] HIPAA compliance report template

### MCP Server Expansion
*Source: docs/research/agent-integration-research.md*
- [ ] MCP HTTP transport + OAuth 2.1 — remote/enterprise mode (stdio-only limits to local use)
- [ ] MCP registry publishing — publish to Smithery, mcp.so for discoverability

### Claude Code-Native Project Skeleton
*Source: Obsidian MLTK/Idea - Claude Code Native Project.md*
- [ ] Full `.claude/` folder shipped with repo — CLAUDE.md at root, subagents, workflow recipes, hooks, memory seed (4 persona skills done in S91-S92; surrounding infrastructure not)

### Claude Code Skills for mltk
*Skills that teach Claude Code how to use mltk for specific roles*
- [x] **mltk-index** — Codebase index skill (245 assertions, 11 MCP, 28 CLI, file:line pointers). Generated by `scripts/generate_skill_index.py`
- [x] **mltk-templates** — Development templates skill (assertion/scanner/MCP/CLI patterns). Source: `skills/mltk-templates.md`
- [x] **mltk-mcp-config** — S91 — `.mcp.json` project template for MCP server registration
- [x] **mltk-qa-skill** — S92 — QA engineer persona: scan, interpret findings, write tests, use MCP tools
- [x] **mltk-dev-skill** — S92 — Developer persona: TDD, fix test failures, generate test suites from scan findings
- [x] **mltk-pm-skill** — S92 — PM persona: interpret ML Test Score, compliance status, stakeholder summaries
- [x] **mltk-devops-skill** — S92 — DevOps persona: CI/CD integration, server setup, webhooks, quality gates

### Industry Patterns (S66 Audit: 7 items)
- [x] **IP-1**: LLM-as-Judge as default for subjective metrics (S80)
- [x] **IP-2**: YAML-first red teaming configuration (S81)
- [x] **IP-3**: Solver/Scorer architecture for complex eval workflows (S82)
- [x] **IP-4**: Trace-level evaluation — span-level scoring (S83)
- [x] **IP-5**: Versioned evaluation datasets via registry (S84)
- [x] **IP-6**: S92 — OTLP: OpenInference attributes, env var docs, workflow examples
- [x] **IP-7**: S77 — `mltk security-scan` CLI command for continuous red teaming

---

### VS Code Extension Sync
- [x] S93 — Foundation sync: 16 new commands, snippets 7→44, 6 new TS modules (v0.5.0)
- [x] S94 — Agent workflow: MCP client, fix suggestion panel, eval pipeline UI (v0.6.0)
- [x] MCP client integration: JSON-RPC 2.0 over stdio, 11 typed tool wrappers
- [x] Version alignment: extension v0.6.0 synced with mltk v0.9.0

*Last updated: Sprint 94 (April 5, 2026) — VS Code extension sync complete, roadmap in mltk-vscode/BACKLOG.md*
