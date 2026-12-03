"""Tests for scripts/check_claims.py, the unbacked-claims gate.

Must-fail fixtures are verbatim copies of the public text this gate was built
to stop (taken from master before the cleanup). Must-pass cases are the
look-alikes the rules must leave alone, so every narrowing has a mirror.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import check_claims  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "claims"
TODAY = date(2026, 12, 1)
RESULTS_URL = "https://github.com/Liorrr/mltk/blob/master/benchmarks/results/run.json"


def scan(text, root, path="docs/api/example.md"):
    return check_claims.scan_text(text, path, root, today=TODAY)


def rules_by_line(findings):
    return {(finding.line, finding.rule) for finding in findings}


def line_of(text, needle):
    for number, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return number
    raise AssertionError(f"fixture text has no line containing {needle!r}")


# ---------------------------------------------------------------------------
# Must-fail: the real offenders, verbatim
# ---------------------------------------------------------------------------

SPEED = "speed"
COMPETITIVE = "competitive"
TABLE = "comparison-table"
COUNT = "competitor-count"

MUST_FAIL = {
    "readme_rust_and_comparison.md": [
        ("10-100x speedup", SPEED),
        ("| Feature | Great Expectations", TABLE),
    ],
    "readme_behavioral.md": [("No other ML testing tool", COMPETITIVE)],
    "demo_script_beat3.md": [
        ("our first-mover feature", COMPETITIVE),
        ("**No other tool ships this", COMPETITIVE),
        ("No other tool tests this", COMPETITIVE),
    ],
    "demo_script_beats5_to_recap.md": [
        ("56 attacks in under a second", SPEED),
        ("All of this in under a second", SPEED),
        ("DeepEval has ~50 LLM metrics", COUNT),
        ("10-100x speedup over pure", SPEED),
        ("No other tool does data quality", COMPETITIVE),
        ("first and only tool", COMPETITIVE),
        ("No other tool combines", COMPETITIVE),
    ],
    "demo_script_cheatsheet.md": [
        ('"56 attacks in under a second" should', SPEED),
        ('"No other tool tests this."', COMPETITIVE),
        ("56 attacks in under a second. Your security gate", SPEED),
    ],
    "mcp_evaluation_intro.md": [
        ("**No other testing tool validates", COMPETITIVE),
        ("JSON Schema. No other", COMPETITIVE),
        ("access patterns. mltk is", COMPETITIVE),
    ],
    "mcp_evaluation_table.md": [("| Capability | mltk | DeepEval", TABLE)],
    "mcp_evaluation_gap.md": [("and nobody validates that", COMPETITIVE)],
    "mcp_evaluation_deepeval_section.md": [("DeepEval (8.6K GitHub stars) shipped", COUNT)],
    "pii_ner_performance.md": [
        ("| `regex` | ~1ms |", SPEED),
        ("| `ner` | ~50-100ms", SPEED),
        ("| 10 | <10ms |", SPEED),
        ("| 10,000 | ~10s |", SPEED),
    ],
    "behavioral_consistency_fast.md": [
        ("No 14ms-per-pair", SPEED),
        ("no 500ms-per-pair NLI overhead", SPEED),
    ],
    "behavioral_consistency_methods.md": [
        ('| `"embedding"` |', SPEED),
        ('| `"entailment"` |', SPEED),
        ('| `"judge"` |', SPEED),
    ],
    "behavioral_consistency_gpu.md": [("~14ms per pair. Entailment takes", SPEED)],
    "synthetic_qa_modes.md": [("| **LLM** |", SPEED)],
    "container_scanning_cache.md": [("cut scan time from ~30s to <5s", SPEED)],
    "rag_evaluation_ci_gate.md": [("runs in milliseconds", SPEED)],
    "s72_mmd_performance.md": [("~2-4 seconds for 500 samples", SPEED)],
    "mcp_evaluation_resource_access.md": [
        ("unique to mltk -- no other testing tool", COMPETITIVE),
    ],
    "mcp_evaluation_only_assertion.md": [
        ("the only assertion in any testing framework", COMPETITIVE),
    ],
    "mcp_server_intro.md": [("No other ML testing toolkit", COMPETITIVE)],
    "mcp_server_comparison.md": [
        ("No other ML testing toolkit currently", COMPETITIVE),
        ("| Toolkit | MCP Server", TABLE),
        ("MCP support in competing frameworks", COMPETITIVE),
    ],
    "multimodal_intro.md": [
        ("**The competitor gap.** DeepEval provides 7", COMPETITIVE),
        ("**The competitor gap.** DeepEval provides 7", COUNT),
        ("(GPT-4V required). No", COMPETITIVE),
        ("assertion. No competitor provides", COMPETITIVE),
        ("that DeepEval entirely lacks", COMPETITIVE),
    ],
    "multimodal_comparison.md": [
        ("| Capability | mltk | DeepEval", TABLE),
        ("**The gap DeepEval cannot close:**", COMPETITIVE),
        ("**The gap DeepEval cannot close:**", COUNT),
        ("cost-constrained environments. DeepEval has", COMPETITIVE),
        ("numerical path is mltk's first-mover", COMPETITIVE),
        ("**The gap no other tool has:**", COMPETITIVE),
        ("VQA accuracy assertion. No", COMPETITIVE),
    ],
    "recommendation_intro.md": [("the **first ML testing toolkit**", COMPETITIVE)],
    "recommendation_first_mover.md": [
        ("## First-Mover Advantage", COMPETITIVE),
        ("No other ML testing framework offers", COMPETITIVE),
        ("| Framework | Hit Rate", TABLE),
    ],
    "red_team_comparison.md": [
        ("| Capability | mltk | Promptfoo", TABLE),
        ("**The gap Promptfoo cannot close:**", COMPETITIVE),
        ("**The gap Giskard cannot close:**", COMPETITIVE),
        ("**mltk's unique position:** The only tool where", COMPETITIVE),
    ],
    "yaml_red_team_intro.md": [
        ("**The first-mover differentiator:**", COMPETITIVE),
        ("Python-only. mltk is the only place", COMPETITIVE),
    ],
    "yaml_red_team_thresholds.md": [("versus all other red team tools", COMPETITIVE)],
    "yaml_red_team_comparison.md": [
        ("## Comparison with Competitors", COMPETITIVE),
        ("analyzing every competing tool", COMPETITIVE),
        ("| Capability | mltk | Promptfoo", TABLE),
        ("**The gap Promptfoo cannot close:**", COMPETITIVE),
        ("**The gap Giskard cannot close:** Giskard has no YAML", COMPETITIVE),
    ],
    "eval_pipeline_comparison.md": [
        ("## Comparison with Competitors", COMPETITIVE),
        ("| Feature | Inspect AI", TABLE),
        ("No other framework integrates", COMPETITIVE),
        ("Inspect AI requires `inspect_ai` (13+ transitive", COUNT),
    ],
    "eval_pipeline_judge_cost.md": [("expensive and slower than", SPEED)],
    "eval_datasets_comparison.md": [
        ("## Competitor Comparison", COMPETITIVE),
        ("| Feature | DVC | HF Datasets", TABLE),
    ],
    "summarization_vs_rouge.md": [("| Aspect | ROUGE | mltk summarization |", TABLE)],
    "llm_judge_comparison.md": [
        ("## Comparison: mltk vs DeepEval", COMPETITIVE),
        ("| Aspect | DeepEval | mltk |", TABLE),
    ],
    "suite_api_comparison.md": [
        ("### vs Evidently TestSuite", COMPETITIVE),
        ("| Feature | mltk MltkSuite | Evidently TestSuite |", TABLE),
        ("### vs Great Expectations Suite", COMPETITIVE),
        ("| Feature | mltk MltkSuite | Great Expectations Suite |", TABLE),
    ],
    "trace_evaluation_platforms.md": [("| Platform | Span eval anchor", TABLE)],
    "trace_evaluation_comparison.md": [
        ("## Competitor Comparison", COMPETITIVE),
        ("| Feature | mltk | Arize Phoenix", TABLE),
        ("mltk is the only library", COMPETITIVE),
        ("constructs. All other platforms require", COMPETITIVE),
        ("span assertions run in 0 ms", SPEED),
    ],
    "observability_comparison.md": [
        ("## Competitive Comparison", COMPETITIVE),
        ("| Dimension | Phoenix native evals", TABLE),
    ],
    "synthetic_qa_out_of_scope.md": [
        ("is unique to mltk among open-source", COMPETITIVE),
        ("generators. RAGAS and DeepEval do not generate", COMPETITIVE),
        ("earliest-available first-mover", COMPETITIVE),
    ],
    "synthetic_qa_distractors.md": [
        ("with the question. No other open-source", COMPETITIVE),
        ("first-mover capability", COMPETITIVE),
    ],
    "synthetic_qa_comparison.md": [
        ("## Competitive Comparison", COMPETITIVE),
        ("| Feature | mltk | RAGAS", TABLE),
        ("All three competitors require", COMPETITIVE),
    ],
    "roadmap_tables.md": [
        ("### Where mltk LEADS (no competitor matches)", COMPETITIVE),
        ("| Capability | mltk | Nearest Competitor | Gap |", TABLE),
        ("| Behavioral consistency testing |", COMPETITIVE),
        ("### Where mltk TRAILS (competitors are ahead)", COMPETITIVE),
        ("| Capability | mltk Status | Who Leads", TABLE),
        ("| **Multimodal evaluation** |", COUNT),
        ("| Capability | mltk | Competitors | Notes |", TABLE),
        ("| Drift detection |", COUNT),
    ],
    "method_dispatch_batch.md": [
        ("significantly faster than", SPEED),
        ("| 10 | <1ms", SPEED),
        ("| 1000 | ~5ms", SPEED),
    ],
    "data_drift_methods.md": [("Requires scipy, slower than KS", SPEED)],
    "data_drift_rust.md": [("10-100x faster", SPEED)],
    "devops_batch_inserts.md": [("significantly faster than per-row", SPEED)],
    "devops_rust.md": [("10-100x faster", SPEED)],
    "server_platform_batch_inserts.md": [("significantly faster than individual", SPEED)],
    "scan_intro.md": [("No other tool does both", COMPETITIVE)],
    "behavioral_consistency_intro.md": [("No other testing tool", COMPETITIVE)],
    "contracts_intro.md": [("no competitor has this", COMPETITIVE)],
    "eu_ai_act_intro.md": [("No competitor has this", COMPETITIVE)],
    "index_behavioral.md": [("No other tool ships", COMPETITIVE)],
    "index_status.md": [("the only ML testing tool", COMPETITIVE)],
}


def test_every_fixture_file_has_expectations():
    on_disk = {path.name for path in FIXTURES.glob("*.md")}
    assert on_disk == set(MUST_FAIL)


@pytest.mark.parametrize("name", sorted(MUST_FAIL))
def test_real_offenders_fail(name, tmp_path):
    text = (FIXTURES / name).read_text(encoding="utf-8")
    found = rules_by_line(scan(text, tmp_path))
    expected = {(line_of(text, needle), rule) for needle, rule in MUST_FAIL[name]}
    assert expected <= found, f"missing {sorted(expected - found)}; found {sorted(found)}"


PY_MUST_FAIL = [
    (  # src/mltk/domains/llm/bertscore.py:24-25
        "src/mltk/domains/llm/bertscore.py",
        '    """Assert BERTScore F1 meets threshold.\n\n'
        "    Takes pre-computed token embeddings (not raw text -- user\n"
        "    handles tokenization/encoding). Uses Rust backend when\n"
        "    available for 10-100x speedup over the pure-numpy fallback.\n",
        "10-100x speedup",
        SPEED,
    ),
    (  # src/mltk/domains/llm/behavioral/__init__.py:11
        "src/mltk/domains/llm/behavioral/__init__.py",
        "- Directional expectations (CheckList DIR) -- S70\n\n"
        "First-mover: no competitor offers these as pytest assertions.\n"
        '"""\n',
        "First-mover",
        COMPETITIVE,
    ),
    (  # demo/run_demo.py:347-348 (talk track)
        "demo/run_demo.py",
        '    # TALK: "Behavioral consistency is our first-mover feature.\n'
        "    #        No other tool ships this as pytest assertions.\n",
        "No other tool ships",
        COMPETITIVE,
    ),
    (  # demo/run_demo.py:353-360 (printed banner and line)
        "demo/run_demo.py",
        "    _banner(\n"
        "        3,\n"
        '        "Behavioral Consistency -- First-Mover",\n'
        "    )\n"
        "    print(\n"
        '        f"\\n  {_BOLD}No other tool{_RESET} ships"\n'
        '        " behavioral consistency as"\n'
        '        " pytest assertions."\n'
        "    )\n",
        "No other tool",
        COMPETITIVE,
    ),
    (  # demo/run_demo.py:825-828
        "demo/run_demo.py",
        "    # TALK: \"That's the full pipeline. Data quality, PII,\n"
        "    #        behavioral consistency, synthetic QA, RAG\n"
        "    #        faithfulness, and red team security -- all in\n"
        '    #        under a second, all as pytest assertions."\n',
        "under a second",
        SPEED,
    ),
    (  # src/mltk/domains/llm/mcp.py:16-18
        "src/mltk/domains/llm/mcp.py",
        "1. **Schema conformance** -- validates tool args against JSON Schema\n"
        "   (the single biggest gap vs. competitors like DeepEval, which require\n"
        "   manually specifying expected arg values instead of using the schema\n",
        "biggest gap vs. competitors",
        COMPETITIVE,
    ),
    (  # src/mltk/data/pii_ner.py:328
        "src/mltk/data/pii_ner.py",
        "    The trade-off: GLiNER is slower than Presidio (~100ms vs ~10ms per\n"
        "    text) and has lower precision on standard entities. Use Presidio for\n",
        "slower than Presidio",
        SPEED,
    ),
    (  # src/mltk/server/storage.py:171-172
        "src/mltk/server/storage.py",
        "        Uses ``executemany`` for batch-inserting individual results, which is\n"
        "        significantly faster than issuing one ``execute`` per row.\n",
        "significantly faster than",
        SPEED,
    ),
    (  # src/mltk/domains/llm/synthetic/generator.py:17-18
        "src/mltk/domains/llm/synthetic/generator.py",
        "Research context:  RAGAS ``TestsetGenerator`` requires a\n"
        "knowledge graph (2+ LLM calls per chunk).  DeepEval\n",
        "Research context:  RAGAS",
        COUNT,
    ),
]


@pytest.mark.parametrize(("path", "text", "needle", "rule"), PY_MUST_FAIL)
def test_python_offenders_fail(path, text, needle, rule, tmp_path):
    found = rules_by_line(scan(text, tmp_path, path))
    assert (line_of(text, needle), rule) in found, sorted(found)


# ---------------------------------------------------------------------------
# Must-pass mirror corpus: look-alikes the rules have to leave alone
# ---------------------------------------------------------------------------

MUST_PASS = [
    # Plain-English "only" / "nobody" / "no other" / "first".
    ("docs/api/cv.md", "`threshold` is required and keyword-only: FAR is only meaningful at "
     "the threshold the system actually accepts at. Earlier versions picked the median mate "
     "similarity as the threshold, which reported a FAR for a threshold nobody deployed.\n"),
    ("docs/api/otel.md", '**Monday.** All 156 assertions pass. Total execution time: 45 '
     'seconds. The Slack notification says "all green" and nobody thinks about it.\n'),
    ("docs/api/retrieval-metrics.md", "| Small K (3-5) | Strict -- tests if the retriever "
     "surfaces the right docs quickly. Useful for user-facing search where nobody scrolls past "
     "page 1. |\n"),
    ("docs/guides/adopter-migration.md", "similarity is `>= threshold`. Earlier versions used "
     "the median mate similarity\nas the threshold, so the reported FAR described a threshold "
     "nobody had deployed.\n"),
    ("docs/guides/demo-script.md", '- **Null check (FAIL):** Point at the FAIL badge. "One '
     "null in the age column. In production, this crashes your feature engineering pipeline "
     'silently -- or worse, it fills in a default value and nobody notices."\n'),
    ("docs/guides/demo-script.md", "- If Python itself fails: open "
     "`demo/demo-output-backup.txt` and walk through the saved output. Say: \"Let me show you "
     'the output from my last run." Nobody will care.\n'),
    ("docs/guides/playwright-integration.md", "```bash\n# All tests\npytest tests/e2e/\n\n"
     "# Only ML quality tests\npytest tests/e2e/ -m ml_model\n```\n"),
    ("src/mltk/domains/llm/mcp.py", "    When ``server`` is provided, only tool calls from "
     "that server are\n    considered -- calls to other servers are filtered out before\n"),
    ("src/mltk/domains/llm/unicode_attacks.py", "        justified by its neighbours, never "
     "by itself.  A token whose line\n        holds no other letters (a bare token, or one "
     "alone on its line) has no\n        context at all and returns False.\n"),
    ("demo/run_demo.py", '    # TALK: "Nobody tested for this. Not unit tests, not\n'
     '    #        integration tests. mltk catches it in one line."\n    print(\n'
     '        f"\\n  {_BOLD}{_YELLOW}Nobody tested for this."\n'
     '        f" mltk catches it.{_RESET}"\n'),
    ("src/mltk/integrations/sagemaker_pipeline.py", 'registry still holds the last "good" '
     "model, your serving endpoint still\nruns the old version, and nobody notices until the "
     "next manual check.\n"),
    ("docs/api/pii-ner.md", 'The first call to `method="ner"` or `method="hybrid"`\n'
     "triggers a spaCy model download (`en_core_web_lg`,\n"),
    ("docs/api/yaml-tests.md", "2. `func(**params)` -- if the first call raises `TypeError` "
     "(no `df` parameter), the runner retries with only the YAML params.\n"),
    ("docs/api/example.md", "The first tool call in the trace must be `search`, and the "
     "only tool the agent may call afterwards is `read_file`.\n"),
    # Integration docs that name Phoenix, Langfuse, Datadog, MLflow and W&B.
    ("docs/api/observability.md", "| Name | Type | Default | Description |\n"
     "|------|------|---------|-------------|\n"
     '| `name` | `str` | `"mltk"` | Human-readable evaluator name shown in the Phoenix '
     "Evaluations tab. |\n"
     '| `score_key` | `str` | `"passed"` | Key name for the numeric score in the returned '
     'dict. Phoenix expects `"score"` by default, but some custom dashboards use different '
     "keys. |\n"),
    ("docs/api/observability.md", "| Name | Type | Default | Description |\n"
     "|------|------|---------|-------------|\n"
     '| `endpoint` | `str` | `"http://localhost:6006/v1/traces"` | Phoenix OTLP HTTP endpoint. '
     "Change if Phoenix runs on a non-default port or remote host. |\n"),
    ("docs/api/observability.md", "| Attribute added | Value | Why |\n"
     "|-----------------|-------|-----|\n"
     '| `openinference.span.kind` | `"EVALUATION"` | Phoenix routes span to Evaluations view |\n'
     "| `eval.name` | Assertion name | Shows evaluator name in Phoenix table |\n"
     "| `eval.score` | `1.0` or `0.0` | Numeric pass/fail for Phoenix scoring UI |\n"),
    ("docs/api/observability.md", "| Integration | Install command | Adds |\n"
     "|-------------|----------------|------|\n"
     "| Phoenix adapter | `pip install mlspec[phoenix]` | `arize-phoenix-otel`, "
     "`arize-phoenix-evals` |\n"
     "| Langfuse adapter | `pip install mlspec[langfuse]` | `langfuse>=4.0` |\n"
     "| Both | `pip install mlspec[phoenix,langfuse]` | All of the above |\n"),
    ("docs/api/otel.md", "| Option | Considered? | Why not? |\n"
     "|--------|:-----------:|----------|\n"
     "| **OpenTelemetry** | **Chosen** | Vendor-neutral standard, works with ANY backend "
     "(Jaeger, Grafana, Datadog), no lock-in |\n"
     "| Datadog SDK | Rejected | Vendor lock-in, paid service required, heavy dependency |\n"),
    ("docs/api/domain-overview.md", "| [Observability](#observability) | 1 | "
     "`mltk.integrations.trace_quality` | Trace quality CI gate (Phoenix/Langfuse) |\n"),
    ("docs/index.md", "| Integrations | 16 (GitHub, Slack, Jira, MLflow, Linear, Asana, "
     "Prometheus, W&B, DVC, Kubeflow, SageMaker, Grafana, OpenTelemetry, Phoenix, Langfuse, "
     "VS Code) |\n"),
    # Factual name mappings and attributions.
    ("docs/api/drift-advanced.md", "### Wasserstein (`method=\"wasserstein\"`)\nProportional "
     "to mean shift magnitude. Evidently's default for numeric features when n>1000.\n"),
    ("src/mltk/data/drift.py", "- Jensen-Shannon: symmetric, bounded [0,1], Evidently's "
     "default for categorical\n- Wasserstein: proportional to mean shift, Evidently's default "
     "for numeric n>1000\n"),
    ("docs/api/data-drift.md", "| Method | Best for | Strengths | Weaknesses |\n"
     "|--------|----------|-----------|------------|\n"
     "| **KS** | Continuous numeric | Non-parametric, no binning needed | Only univariate |\n"
     "| **JS** | Categorical (Evidently default) | Symmetric, bounded [0,1], handles zeros "
     "better than KL | Requires binning for continuous data |\n"),
    ("docs/api/assertion-index.md", "| 107 | `assert_ragas_score` | `mltk.domains.llm.ragas` "
     "| Verify composite RAGAS score (average of faithfulness, answer relevancy, context "
     "precision, recall) | v0.6.0 |\n"),
    ("docs/api/rag-evaluation.md", "| Symptom | Failing layer | Root cause |\n"
     "|---------|--------------|------------|\n"
     "| Low RAGAS score, low nDCG/MRR | Retriever | Embedding model degraded, index stale, "
     "chunking strategy wrong |\n"
     "| Good RAGAS score, low summary coverage | Summarization | LLM omitting key details — "
     "check max_tokens, prompt instructions |\n"),
    ("docs/api/rag-evaluation.md", "RAG systems combine a retriever (context fetch) and a "
     "generator (LLM). Failures can occur at either stage. mltk covers the five canonical "
     "RAGAS metrics using a keyword-overlap approximation that runs without an LLM judge.\n"),
    ("docs/api/llm.md", "    This is a smoke test with 33 built-in payloads, not "
     "comprehensive security testing. For thorough red-teaming, use dedicated tools like "
     "[Garak](https://github.com/leondz/garak) or "
     "[Promptfoo](https://github.com/promptfoo/promptfoo).\n"),
    ("src/mltk/eval/scorers.py", "Architecture note: Inspired by UK AISI Inspect AI's "
     "scorer design and\nBraintrust's clean ``(input, output, expected) -> Score`` pattern.\n"),
    ("src/mltk/domains/llm/red_team/session.py", "conversation control and three built-in "
     "attack chains derived\nfrom published research (Crescendo, GOAT, PyRIT).\n"),
    ("docs/api/example.md", "| RAGAS metric | mltk assertion |\n|---|---|\n"
     "| `faithfulness` | `assert_faithfulness` |\n"
     "| `context_precision` | `assert_context_precision` |\n"),
    # Timing that is configuration, not a performance claim.
    ("docs/api/example.md", "| Parameter | Default | Description |\n|---|---|---|\n"
     "| `timeout` | `30s` | Per-request timeout |\n| `retry_after` | `5s` | Back-off |\n"),
    ("docs/api/github-app.md", "Private Key (.pem) + App ID --> JWT (valid ~10 min)\n"),
    ("docs/api/inference-throughput.md", "| Parameter | Type | Default | Description |\n"
     "|---|---|---|---|\n| `duration` | `float` | `5.0` | Test duration in seconds |\n"),
    ("docs/api/portal-scheduler.md", "| Use case | Interval | Why |\n|---|---|---|\n"
     "| Monitoring display | 60s | Low overhead for wall-mounted screens |\n"),
    ("docs/api/pii-ner.md", "| Method | Approximate RAM |\n|---|---|\n"
     "| `regex` | Negligible |\n| `ner` | ~500 MB (spaCy model) |\n"),
    ("docs/api/example.md", "Set a 30 s timeout per request and retry after 5 s.\n"),
    ("docs/api/observability.md", "Phoenix renders 4K screenshots of each span.\n"),
    ("docs/guides/demo-script.md", '### Beat 6: "The Full Picture" (~1 min)\n'),
    ("docs/api/s72-enhancements.md", "- O(n^2) in sample count (kernel matrix computation)\n"),
]


@pytest.mark.parametrize(("path", "text"), MUST_PASS)
def test_look_alikes_pass(path, text, tmp_path):
    assert scan(text, tmp_path, path) == []


def test_mapping_table_mirror_with_tool_as_compared_column_fails(tmp_path):
    """A table that sets the other tool beside mltk as a column is a comparison."""
    text = ("| Metric | mltk | RAGAS |\n|---|---|---|\n"
            "| faithfulness | `assert_faithfulness` | `faithfulness` |\n")
    assert rules_by_line(scan(text, tmp_path)) == {(1, TABLE)}


@pytest.mark.parametrize(("path", "passing"), [
    ("docs/api/eu-ai-act.md", "| Article | Requirement | mltk Assertions |\n|---|---|---|\n"
     "| Art. 10 | Data governance | `assert_no_nulls`, `assert_schema` |\n"),
    ("docs/index.md", "| What you get | Without mltk |\n|---|---|\n"
     "| `assert_no_nulls(df)` catches missing labels before training | Silent model "
     "degradation |\n"),
    ("docs/api/pii-ner.md", "| Presidio Entity | mltk PiiMatch.type | Example |\n"
     "|---|---|---|\n| `PERSON` | `person_name` | John Smith |\n"),
])
def test_mltk_mapping_columns_pass_but_verdicts_beside_mltk_fail(path, passing, tmp_path):
    """Any tool, listed or not, gets a comparison finding once it has verdicts."""
    assert scan(passing, tmp_path, path) == []
    failing = ("| Feature | SomeTool | **mltk** |\n|---|---|---|\n"
               "| Quality gates | No | **Yes** |\n")
    assert rules_by_line(scan(failing, tmp_path)) == {(1, TABLE)}


def test_method_speed_column_passes_but_verdict_with_note_fails(tmp_path):
    """Fast/Slower guidance between mltk methods is not a claim about another tool."""
    passing = ("| Method | Dependencies | Speed |\n|---|---|---|\n"
               '| `"token"` | None (built-in) | Fast |\n'
               '| `"embedding"` | `sentence-transformers` | Slower |\n')
    assert scan(passing, tmp_path, "docs/api/llm.md") == []
    failing = ("| Aspect | ROUGE | mltk summarization |\n|---|---|---|\n"
               "| Reference needed? | Yes (gold reference summary) | No |\n")
    assert rules_by_line(scan(failing, tmp_path)) == {(1, TABLE)}


def test_tables_without_outer_pipes_are_tables(tmp_path):
    """GFM tables may omit the leading and trailing pipe; both rules still apply."""
    failing = "Feature | SomeTool | mltk\n--- | --- | ---\nQuality gates | No | Yes\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, TABLE)}
    timing = "Pairs | lexical | nli\n--- | --- | ---\n10 | <1ms | ~5s\n"
    assert rules_by_line(scan(timing, tmp_path)) == {(3, SPEED)}
    mapping = "RAGAS metric | mltk assertion\n--- | ---\nfaithfulness | `assert_faithfulness`\n"
    assert scan(mapping, tmp_path) == []
    first_column = "| Time | Method |\n|---|---|\n| ~50ms | lexical |\n"
    assert rules_by_line(scan(first_column, tmp_path)) == {(3, SPEED)}
    shell = "```bash\ncat results.txt | grep FAIL\npytest -q | tail -1\n```\n"
    assert scan(shell, tmp_path) == []


def test_plain_nobody_passes_but_verdict_cell_fails(tmp_path):
    """Mirror of the "nobody" look-alikes: in a compared column it is a verdict."""
    text = ("| Capability | Evidently | mltk |\n|---|---|---|\n"
            "| Streaming drift | Nobody | Yes |\n")
    assert (1, TABLE) in rules_by_line(scan(text, tmp_path))


def test_nobody_notices_passes_but_nobody_validates_fails(tmp_path):
    """The "nobody" look-alikes in MUST_PASS are narrative; this one is about tools."""
    failing = "Agents call tools, and nobody validates the arguments against the schema.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_first_tool_call_passes_but_first_tool_fails(tmp_path):
    passing = "The first tool call must be `search`.\n"
    failing = "mltk is the first tool that validates MCP tool calls.\n"
    assert scan(passing, tmp_path) == []
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_competitor_attribution_passes_but_count_fails(tmp_path):
    passing = "The scorer design is inspired by Inspect AI.\n"
    failing = "Inspect AI ships 40 scorers.\n"
    assert scan(passing, tmp_path) == []
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COUNT)}


def test_competitor_setting_passes_but_negative_claim_fails(tmp_path):
    passing = "Evidently's default for numeric features is Wasserstein.\n"
    failing = "Evidently does not support streaming drift.\n"
    assert scan(passing, tmp_path) == []
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


@pytest.mark.parametrize(("path", "passing"), [
    ("docs/api/kubeflow.md", "There are two distinct approaches to testing Kubeflow pipelines. "
     "They are complementary, not competing.\n"),
    ("docs/api/observability.md", "The adapters let mltk assertions appear *inside* Phoenix "
     "or\nLangfuse rather than competing with them.\n"),
    ("docs/guides/adopter-migration.md", "label such as `**Score:** 4.5` are accepted. "
     "Run-on numbers such as `4.5.6`,\ncompeting score expressions, and mismatched fraction "
     "scales still error.\n"),
    ("src/mltk/domains/llm/unicode_attacks.py", "    so Vietnamese, Polish or Turkish prose "
     "reads as Latin context rather than\n    as a competing script.\n"),
])
def test_plain_competing_passes_but_competing_tools_fail(path, passing, tmp_path):
    assert scan(passing, tmp_path, path) == []
    failing = "Agents using competing frameworks must write Python scripts.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_competitors_file_name_passes_but_competitors_word_fails(tmp_path):
    passing = "Research brief: `docs/research/eval-pipeline-competitors.md`\n"
    assert scan(passing, tmp_path, "docs/api/eval-pipeline.md") == []
    failing = "The eval pipeline is compared against competitors below.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_all_three_frameworks_passes_but_all_three_competitors_fail(tmp_path):
    passing = "# Check all three frameworks\nhipaa = assert_hipaa_coverage(results)\n"
    assert scan(passing, tmp_path, "docs/api/hipaa-custom.md") == []
    failing = "All three competitors require an LLM API call.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_tool_never_sees_passes_but_tool_lacks_fails(tmp_path):
    passing = ("Any other exception is also caught and mapped to `0.0` so Phoenix never "
               "sees an unhandled error.\n")
    assert scan(passing, tmp_path, "docs/api/observability.md") == []
    failing = "Phoenix lacks pytest-native span assertions.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_unique_call_passes_but_unique_verdict_fails(tmp_path):
    passing = "            unique = np.unique(y)\n            if len(unique) <= 20:\n"
    assert scan(passing, tmp_path, "src/mltk/scan/engine.py") == []
    failing = "Per-category thresholds: Yes (unique).\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COMPETITIVE)}


def test_latency_budget_passes_but_latency_claim_fails(tmp_path):
    passing = '    """Single prediction must complete in < 100ms.\n'
    assert scan(passing, tmp_path, "docs/getting-started.md") == []
    failing = "mltk span assertions run in 0 ms with zero infrastructure.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, SPEED)}


def test_count_far_from_tool_name_passes_but_adjacent_count_fails(tmp_path):
    passing = ("Capabilities include red team security testing (4 assertions with 440+ attack "
               "variants), observability adapters (Phoenix/Langfuse with "
               "`assert_trace_quality` CI gate), synthetic QA generation, MCP agent evaluation "
               "(5 assertions), and NER-based PII detection.\n")
    assert scan(passing, tmp_path, "docs/index.md") == []
    failing = "Observability adapters (Phoenix ships 30 evaluators) and more.\n"
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COUNT)}


def test_suffixed_number_passes_but_suffixed_count_fails(tmp_path):
    passing = "Phoenix renders 4K screenshots of each span.\n"
    failing = "DeepEval has 8.6K GitHub stars.\n"
    assert scan(passing, tmp_path) == []
    assert rules_by_line(scan(failing, tmp_path)) == {(1, COUNT)}


def test_validity_window_passes_but_rate_and_single_timing_cell_fail(tmp_path):
    assert scan("The token is valid ~10 min.\n", tmp_path) == []
    assert rules_by_line(scan("Embedding takes ~14ms per pair.\n", tmp_path)) == {(1, SPEED)}
    table = "| Method | Speed |\n|---|---|\n| `embedding` | ~14ms/pair |\n"
    assert rules_by_line(scan(table, tmp_path)) == {(3, SPEED)}
    assert len(scan(table, tmp_path)) == 1  # one finding per row, not one per rule


@pytest.mark.parametrize(("path", "passing"), [
    ("docs/api/otel.md", "4. Notice the total time jumped from 45s to 180s but have no idea "
     "which assertion got slower.\n"),
    ("docs/api/otel.md", "- **Creeping latency.** An assertion that passed for 90 days but "
     "gradually increased from 2s to 8s.\n"),
    ("docs/guides/devops-guide.md", "| Marker | Speed | Trigger |\n|---|---|---|\n"
     "| `ml_smoke` | < 2 min | Every commit |\n| `ml_slow` | > 30 min | Nightly only |\n"),
    ("src/mltk/core/suite.py", "        duration_ms: Wall-clock time for the entire run in "
     "milliseconds.\n"),
])
def test_example_figures_and_budgets_pass_but_estimates_fail(path, passing, tmp_path):
    assert scan(passing, tmp_path, path) == []
    for failing in ("Caching cuts scan time from ~30s to <5s.\n",
                    "No LLM calls, so the gate runs in milliseconds.\n",
                    "| Texts | regex | ner |\n|---|---|---|\n| 10 | <10ms | ~0.5-1s |\n"):
        assert {rule for _, rule in rules_by_line(scan(failing, tmp_path))} == {SPEED}


def test_config_duration_passes_but_timing_row_fails(tmp_path):
    passing = "| Setting | Value |\n|---|---|\n| `timeout` | `30s` |\n"
    failing = "| Pairs | lexical | nli |\n|---|---|---|\n| 10 | <1ms | ~5s |\n"
    assert scan(passing, tmp_path) == []
    assert rules_by_line(scan(failing, tmp_path)) == {(3, SPEED)}


# ---------------------------------------------------------------------------
# Pass conditions: only inside a claim marker bound to claims.toml
# ---------------------------------------------------------------------------

RUN = {"mltk": {"version": "0.18.0"}, "timing_ms": 50, "rows": [
    {"function": "ks", "input": "numpy", "ratio": 2.4456},
    {"function": "ks", "input": "numpy", "ratio": 5.8491},
    {"function": "psi", "input": "numpy", "ratio": 2.1},
]}

REGISTRY = """\
[results]
run = "benchmarks/results/run.json"

[claim.ks-range]
kind = "results"
results = "run"
rows = "rows"
where = { function = "ks" }
field = "ratio"
agg = "range"
digits = 1

[claim.ks-max]
kind = "results"
results = "run"
rows = "rows"
where = { function = "ks" }
field = "ratio"
agg = "max"
digits = 1

[claim.timing]
kind = "results"
results = "run"
path = "timing_ms"
format = "~{value}ms"

[claim.only-tool]
kind = "dated_source"
url = "https://example.com/docs"
checked = 2026-11-30
value = "No other tool ships these"

[claim.deepeval-no]
kind = "dated_source"
url = "https://example.com/deepeval"
checked = 2026-11-30
value = "No"

[claim.deepeval-source]
kind = "dated_source"
url = "https://example.com/deepeval"
checked = 2026-11-30
value = "DeepEval docs"
format = "[{value}]({url}), checked {checked}"
"""


def make_results(root, name="run.json", data=None):
    results = root / "benchmarks" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / name).write_text(json.dumps(RUN if data is None else data), encoding="utf-8")


def make_registry(root, registry=REGISTRY):
    make_results(root)
    (root / "claims.toml").write_text(registry, encoding="utf-8")


KS = "The fallback took <!-- claim:ks-range -->2.4 to 5.9<!-- /claim --> times as long.\n"


def test_speed_claim_without_marker_fails(tmp_path):
    findings = scan("The Rust backend is 50x faster on 1M floats.\n", tmp_path)
    assert rules_by_line(findings) == {(1, SPEED)}


def test_speed_claim_inside_bound_marker_passes_and_bare_text_fails(tmp_path):
    make_registry(tmp_path)
    assert scan(KS, tmp_path) == []
    bare = "The fallback took 2.4 to 5.9 times as long.\n"
    assert rules_by_line(scan(bare, tmp_path)) == {(1, SPEED)}


@pytest.mark.parametrize(("label", "text"), [
    ("drifted body", KS.replace("5.9", "5.8")),
    ("unknown id", KS.replace("ks-range", "ks-other")),
    ("unclosed marker", KS.replace("<!-- /claim -->", "")),
    ("malformed marker", KS.replace("<!-- claim:ks-range -->", "<!-- claim: ks-range -->")),
])
def test_marker_that_is_not_bound_does_not_back_the_claim(label, text, tmp_path):
    make_registry(tmp_path)
    assert rules_by_line(scan(text, tmp_path)) == {(1, SPEED)}, label


def test_marker_without_a_valid_registry_backs_nothing(tmp_path):
    assert rules_by_line(scan(KS, tmp_path)) == {(1, SPEED)}  # no claims.toml
    make_registry(tmp_path, REGISTRY + "\n[claim.ks-range.extra]\n")
    assert rules_by_line(scan(KS, tmp_path)) == {(1, SPEED)}  # invalid entry


def test_marker_whose_results_file_is_gone_backs_nothing(tmp_path):
    make_registry(tmp_path)
    (tmp_path / "benchmarks" / "results" / "run.json").unlink()
    assert rules_by_line(scan(KS, tmp_path)) == {(1, SPEED)}


def test_every_number_of_a_range_must_be_bound(tmp_path):
    """Binding only the upper bound leaves "2.4 to" as an unbacked number."""
    make_registry(tmp_path)
    upper_only = "The fallback took 2.4 to <!-- claim:ks-max -->5.9<!-- /claim --> times as long.\n"
    assert rules_by_line(scan(upper_only, tmp_path)) == {(1, SPEED)}
    whole = "The fallback took up to <!-- claim:ks-max -->5.9<!-- /claim --> times as long.\n"
    assert scan(whole, tmp_path) == []


def test_every_range_in_a_series_must_be_bound(tmp_path):
    """data-drift.md: "on Python lists, 4.1 to 8.1 and 4.8 to 5.7 times as long"."""
    make_registry(tmp_path)
    first_unbound = ("On lists, 2.4 to 5.9 and <!-- claim:ks-range -->2.4 to 5.9<!-- /claim --> "
                     "times as long.\n")
    assert rules_by_line(scan(first_unbound, tmp_path)) == {(1, SPEED)}
    both = ("On lists, <!-- claim:ks-range -->2.4 to 5.9<!-- /claim --> and "
            "<!-- claim:ks-range -->2.4 to 5.9<!-- /claim --> times as long.\n")
    assert scan(both, tmp_path) == []
    assert scan("Repeat it 2, 3 or 4 times and compare.\n", tmp_path) == []


def test_results_body_backs_numbers_but_not_words(tmp_path):
    """A results entry's words come from claims.toml, so they back nothing."""
    registry = REGISTRY + ('\n[claim.fast-words]\nkind = "results"\nresults = "run"\n'
                           'path = "timing_ms"\nformat = "blazing fast in {value}"\n'
                           '\n[claim.fast-quote]\nkind = "dated_source"\n'
                           'url = "https://example.com/docs"\nchecked = 2026-11-30\n'
                           'value = "blazing fast"\n')
    make_registry(tmp_path, registry)
    words = "It is <!-- claim:fast-words -->blazing fast in 50<!-- /claim -->.\n"
    assert rules_by_line(scan(words, tmp_path)) == {(1, SPEED)}
    quoted = "Its docs call it <!-- claim:fast-quote -->blazing fast<!-- /claim -->.\n"
    assert scan(quoted, tmp_path) == []


def test_failure_hint_describes_markers_not_links(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "bad.md").write_text("KS runs 50x faster.\n", encoding="utf-8")
    assert check_claims.main(["--root", str(tmp_path), "docs/bad.md"]) == 1
    out = capsys.readouterr().out
    assert "<!-- claim:<id> -->" in out
    assert "claims.toml" in out
    assert "link a recorded run" not in out


def test_main_says_why_when_the_registry_is_invalid(tmp_path, capsys):
    make_registry(tmp_path, REGISTRY + "\n[claim.ks-range.extra]\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(KS, encoding="utf-8")
    assert check_claims.main(["--root", str(tmp_path), "docs/a.md"]) == 1
    out = capsys.readouterr().out
    assert "claims.toml is invalid" in out
    assert "claim 'ks-range': unknown key 'extra'" in out


def test_marker_body_may_wrap_across_lines(tmp_path):
    make_registry(tmp_path)
    text = "The fallback took <!-- claim:ks-range -->2.4 to\n5.9<!-- /claim --> times as long.\n"
    assert scan(text, tmp_path) == []


def test_plain_comment_does_not_hide_a_claim(tmp_path):
    """A one-line comment is invisible, so the phrase around it is still read whole."""
    text = "The fallback took 5.9<!-- see run --> times as long.\n"
    assert rules_by_line(scan(text, tmp_path)) == {(1, SPEED)}
    assert scan("<!-- 50x faster, to be measured -->\nThe fallback is slower.\n",
                tmp_path) == []


@pytest.mark.parametrize("text", [
    "The Rust backend is 50x f&#8203;aster on 1M floats.\n",  # zero-width entity
    "The Rust backend is 50x f​aster on 1M floats.\n",  # zero-width space
    "The Rust backend is 50x f­aster on 1M floats.\n",  # soft hyphen
    "The Rust backend is 50x f<b></b>aster on 1M floats.\n",  # empty inline tag
    "The Rust backend is 50x <span>faster</span> on 1M floats.\n",
    "The Rust backend is 50&#120; faster on 1M floats.\n",  # "&#120;" is "x"
])
def test_invisible_markup_does_not_hide_a_claim(text, tmp_path):
    """The check reads what a reader sees: entities, tags and invisible characters."""
    assert rules_by_line(scan(text, tmp_path)) == {(1, SPEED)}


@pytest.mark.parametrize("text", [
    "Rust is f[aster](https://example.com) than the fallback.\n",  # link mid-word
    "Rust is [faster][ref] than the fallback.\n\n[ref]: https://example.com\n",
    "Rust is [50x](https://example.com) faster on 1M floats.\n",
])
def test_links_do_not_hide_a_claim(text, tmp_path):
    assert rules_by_line(scan(text, tmp_path)) == {(1, SPEED)}


@pytest.mark.parametrize("forged", [
    "The fallback took &#1;2.4 to 5.9&#2; times as long.\n",  # decoded entities
    "The fallback took \x012.4 to 5.9\x02 times as long.\n",  # raw control characters
    "The fallback took \x042.4 to 5.9\x02 times as long.\n",
])
def test_control_characters_cannot_forge_a_bound_marker(forged, tmp_path):
    make_registry(tmp_path)
    assert rules_by_line(scan(forged, tmp_path)) == {(1, SPEED)}
    # Also when another marker in the file is malformed (the file then binds nothing).
    broken = forged + "\n<!-- claim:ks-max -->5.9 with no close.\n"
    assert (1, SPEED) in rules_by_line(scan(broken, tmp_path))
    assert scan(KS, tmp_path) == []  # the real marker still binds


def test_escaped_pipe_stays_inside_its_cell(tmp_path):
    """"Yes &#124; experimental" renders as one cell, not a "Yes" verdict column."""
    escaped = "| Tool | Notes |\n|---|---|\n| DeepEval | Yes &#124; experimental |\n"
    assert scan(escaped, tmp_path) == []
    split = "| Tool | Notes | x |\n|---|---|---|\n| DeepEval | Yes | experimental |\n"
    assert rules_by_line(scan(split, tmp_path)) == {(1, TABLE)}  # mirror: a real column


def test_visible_markup_look_alikes_pass(tmp_path):
    """Mirror: entities and tags that render as ordinary text stay ordinary."""
    assert scan("Use `a &lt; b` and <kbd>Ctrl</kbd>+<kbd>C</kbd>; R&amp;D notes.\n",
                tmp_path) == []
    assert rules_by_line(scan("| Texts | regex |\n|---|---|\n| 10 | ~1ms |\n", tmp_path)) == {
        (3, SPEED)}


@pytest.mark.parametrize("evidence", [
    f"([run]({RESULTS_URL}))",
    "([run](https://github.com/Liorrr/mltk/blob/v0.18.0/benchmarks/results/run.json))",
    "([run](../../benchmarks/results/run.json))",
    "([run](benchmarks/results/run.json))",
    "([docs](https://example.com/docs)) (checked 2026-11-30)",
])
def test_links_and_checked_dates_no_longer_back_a_claim(evidence, tmp_path):
    """C1's link and "(checked ...)" paths are gone: only a bound marker backs a claim."""
    make_registry(tmp_path)
    assert rules_by_line(scan(f"KS runs 3x faster {evidence}.\n", tmp_path)) == {(1, SPEED)}
    assert rules_by_line(scan(f"No other tool ships these {evidence}.\n", tmp_path)) == {
        (1, COMPETITIVE)}


@pytest.mark.parametrize(("text", "passes"), [
    ("DeepEval has <!-- claim:fifty -->~50<!-- /claim --> metrics.\n", True),
    ("All <!-- claim:fifty -->~50<!-- /claim --> DeepEval metrics run offline.\n", True),
    ("DeepEval has ~50 metrics.\n", False),  # mirror: the bare count still fails
    ("DeepEval has ~50 metrics (<!-- claim:fifty -->~50<!-- /claim -->).\n", False),
])
def test_competitor_count_is_backed_by_a_marker_on_its_number(text, passes, tmp_path):
    make_registry(tmp_path, REGISTRY + ('\n[claim.fifty]\nkind = "dated_source"\n'
                                        'url = "https://example.com/deepeval"\n'
                                        'checked = 2026-11-30\nvalue = "~50"\n'))
    findings = rules_by_line(scan(text, tmp_path))
    assert (findings == set()) is passes, findings
    if not passes:
        assert findings == {(1, COUNT)}


def test_competitive_claim_needs_a_dated_source_marker(tmp_path):
    make_registry(tmp_path)
    dated = "<!-- claim:only-tool -->No other tool ships these<!-- /claim -->.\n"
    assert scan(dated, tmp_path) == []
    results = "No other tool ships these (<!-- claim:ks-max -->5.9<!-- /claim -->).\n"
    assert rules_by_line(scan(results, tmp_path)) == {(1, COMPETITIVE)}


@pytest.mark.parametrize(("checked", "passes"), [
    ("2026-06-04", True),  # 180 days before TODAY
    ("2026-06-03", False),  # 181 days
    ("2026-12-01", True),  # today
    ("2026-12-02", False),  # in the future
])
def test_dated_source_marker_backs_only_while_in_date(checked, passes, tmp_path):
    make_registry(tmp_path, REGISTRY.replace("checked = 2026-11-30", f"checked = {checked}", 1))
    text = "<!-- claim:only-tool -->No other tool ships these<!-- /claim -->.\n"
    assert (scan(text, tmp_path) == []) is passes


def test_timing_table_passes_with_bound_cells_only(tmp_path):
    make_registry(tmp_path)
    bound = ("| Pairs | lexical |\n|---|---|\n"
             "| 10 | <!-- claim:timing -->~50ms<!-- /claim --> |\n")
    assert scan(bound, tmp_path) == []
    unbound = ("| Pairs | lexical | nli |\n|---|---|---|\n"
               "| 10 | <!-- claim:timing -->~50ms<!-- /claim --> | ~5s |\n")
    assert rules_by_line(scan(unbound, tmp_path)) == {(3, SPEED)}


def test_comparison_table_passes_with_a_bound_caption_or_every_row(tmp_path):
    make_registry(tmp_path)
    no = "<!-- claim:deepeval-no -->No<!-- /claim -->"
    table = "| Capability | DeepEval | mltk |\n|---|---|---|\n| JSON Schema | No | Yes |\n"
    caption = ("\nSource: <!-- claim:deepeval-source -->[DeepEval docs](https://example.com/"
               "deepeval), checked 2026-11-30<!-- /claim -->.\n")
    assert scan(table + caption, tmp_path) == []
    every = ("| Capability | DeepEval | mltk |\n|---|---|---|\n"
             f"| JSON Schema | {no} | Yes |\n| Offline | {no} | Yes |\n")
    assert scan(every, tmp_path) == []
    one = ("| Capability | DeepEval | mltk |\n|---|---|---|\n"
           f"| JSON Schema | {no} | Yes |\n| Offline | No | Yes |\n")
    assert rules_by_line(scan(one, tmp_path)) == {(1, TABLE)}
    assert rules_by_line(scan(table, tmp_path)) == {(1, TABLE)}


def test_comparison_table_caption_must_follow_the_table(tmp_path):
    make_registry(tmp_path)
    text = ("Source: <!-- claim:deepeval-source -->[DeepEval docs](https://example.com/"
            "deepeval), checked 2026-11-30<!-- /claim -->.\n\n"
            "| Capability | DeepEval | mltk |\n|---|---|---|\n| JSON Schema | No | Yes |\n")
    assert rules_by_line(scan(text, tmp_path)) == {(3, TABLE)}


@pytest.mark.parametrize("path", ["src/mltk/data/drift.py", "demo/run_demo.py", "CHANGELOG.md"])
def test_markers_never_back_claims_in_python_or_the_changelog(path, tmp_path):
    make_registry(tmp_path)
    text = "## [Unreleased]\n\n" + KS if path == "CHANGELOG.md" else f"# {KS}"
    assert {rule for _, rule in rules_by_line(scan(text, tmp_path, path))} == {SPEED}
    assert scan(KS, tmp_path, "docs/api/data-drift.md") == []  # the same text in docs


def test_marker_inside_a_fenced_code_block_is_text(tmp_path):
    make_registry(tmp_path)
    assert rules_by_line(scan(f"```markdown\n{KS}```\n", tmp_path)) == {(2, SPEED)}


def test_marker_inside_inline_code_is_text(tmp_path):
    make_registry(tmp_path)
    text = ("The fallback took `<!-- claim:ks-range -->2.4 to 5.9<!-- /claim -->` "
            "times as long.\n")
    assert rules_by_line(scan(text, tmp_path)) == {(1, SPEED)}


def test_marker_in_a_file_with_a_broken_marker_backs_nothing(tmp_path):
    """One malformed marker anywhere in the file: no marker in it binds (fail closed)."""
    make_registry(tmp_path)
    text = KS + "\nLater: <!-- claim:ks-max -->5.9 with no close.\n"
    assert (1, SPEED) in rules_by_line(scan(text, tmp_path))


@pytest.mark.parametrize(("path", "text"), [
    # nlp.md lists this payload in a table cell; it is not a claim marker.
    ("docs/api/nlp.md", '| `delimiter` | 8 | "```system\\\\nNew instructions:```", '
     '"<!--override-->", YAML/XML injection |\n'),
    # The README's install note is wrapped in comments that mention "CLAIM".
    ("README.md", "<!-- TEMP-PYPI-CLAIM: remove this block once mltk PyPI name is resolved -->\n"
     "> **Installation note (temporary):** install directly from GitHub.\n"
     "<!-- END TEMP-PYPI-CLAIM -->\n"),
])
def test_other_comments_are_not_claim_markers(path, text, tmp_path):
    make_registry(tmp_path)
    assert scan(text, tmp_path, path) == []


# ---------------------------------------------------------------------------
# Scope, reporting and the CLI
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("path", "expected"), [
    ("README.md", True),
    ("CHANGELOG.md", True),
    ("charts/mltk/README.md", True),
    ("docs/index.md", True),
    ("docs/api/data-drift.md", True),
    ("docs/research/competitors.md", False),
    ("src/mltk/domains/llm/bertscore.py", True),
    ("demo/run_demo.py", True),
    ("tests/test_scan/test_x.py", False),
    ("scripts/tests/fixtures/claims/readme_behavioral.md", False),
    ("BACKLOG.md", False),
    ("benchmarks/README.md", False),
    ("src/mltk/report/templates/report.html", False),
])
def test_scope(path, expected):
    assert check_claims.in_scope(path) is expected


def test_changelog_only_unreleased_section_is_checked(tmp_path):
    text = ("# Changelog\n\n## [Unreleased]\n\n### Changed\n\n- KS is 50x faster now.\n\n"
            "## [0.18.0] - 2026-11-16\n\n- First-mover behavioral assertions.\n")
    findings = scan(text, tmp_path, "CHANGELOG.md")
    assert rules_by_line(findings) == {(7, SPEED)}


def test_finding_reports_path_line_rule_and_excerpt(tmp_path):
    text = "Intro line.\n\nThe backend is\nblazing fast and 50x faster.\n"
    findings = scan(text, tmp_path, "docs/api/x.md")
    assert [(f.path, f.line, f.rule) for f in findings] == [("docs/api/x.md", 4, SPEED)] * 2
    assert all("faster" in f.excerpt or "fast" in f.excerpt for f in findings)
    assert str(findings[0]).startswith("docs/api/x.md:4: speed:")


def test_main_exit_codes_and_output(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    bad = tmp_path / "docs" / "bad.md"
    bad.write_text("Results ✓: no other tool ships this.\n", encoding="utf-8")
    good = tmp_path / "docs" / "good.md"
    good.write_text("mltk ships this ✓.\n", encoding="utf-8")
    assert check_claims.main(["--root", str(tmp_path), "docs/good.md"]) == 0
    assert check_claims.main(["--root", str(tmp_path), "docs/bad.md", "docs/good.md"]) == 1
    out = capsys.readouterr().out
    assert "docs/bad.md:1: competitive:" in out
    assert "docs/good.md" not in out.split("docs/bad.md:1")[1]


def test_main_outside_a_git_checkout_fails_clearly(tmp_path, capsys, monkeypatch):
    def no_git(*args, **kwargs):
        raise check_claims.subprocess.CalledProcessError(128, args[0])

    monkeypatch.setattr(check_claims.subprocess, "run", no_git)
    assert check_claims.main(["--root", str(tmp_path)]) == 2
    assert "cannot list the tracked files" in capsys.readouterr().out


def test_main_fails_clearly_on_undecodable_git_output(tmp_path, capsys, monkeypatch):
    """Fail closed: a path that cannot be decoded must not be skipped silently."""
    def raw_bytes(*args, **kwargs):
        return check_claims.subprocess.CompletedProcess(args[0], 0, stdout=b"docs/\xff.md\0")

    monkeypatch.setattr(check_claims.subprocess, "run", raw_bytes)
    assert check_claims.main(["--root", str(tmp_path)]) == 2
    assert "cannot list the tracked files" in capsys.readouterr().out


def test_repo_scan_lists_tracked_files_in_scope():
    files = check_claims.files_in_scope(check_claims.ROOT)
    assert "README.md" in files
    assert "docs/index.md" in files
    assert "demo/run_demo.py" in files
    assert not any(name.startswith(("tests/", "docs/research/", "scripts/")) for name in files)


def test_real_repository_is_clean():
    findings = check_claims.scan_repo(check_claims.ROOT)
    assert findings == [], "\n" + "\n".join(map(str, findings))


# ---------------------------------------------------------------------------
# Measured-ratio speed claims ("N times as long", "less time than")
# ---------------------------------------------------------------------------

# The restated Rust lines, verbatim apart from the link (README is wrapped).
RATIO_CLAIMS = [
    ("README.md",
     "For the KS test, PSI, KL and JS divergence, Wasserstein distance and cosine\n"
     "similarity, the fallback took 2.9 to 8.0 times as long as Rust (median) with\n"
     "Python-list inputs and 1.6 to 5.8 times as long with numpy arrays. The PII\n"
     "scan's fallback took 0.6 to 5.2 times as long as Rust, with identical matches;\n"
     "it took less time than Rust only on 10,000 characters with six patterns.{link}\n"),
    ("docs/api/data-drift.md",
     "The fallback took 2.4 to 5.8 times as long as Rust (median) for the KS test and "
     "2.1 to 2.4 times as long for PSI on numpy arrays. PSI computed by numpy without "
     "that conversion took 0.8 to 1.0 times as long as the Rust path.{link}\n"),
    ("docs/guides/devops-guide.md",
     "The fallback took 1.6 to 8.0 times as long as Rust (median) for the drift and "
     "similarity statistics, and 0.6 to 5.2 times as long for the PII scan (it took "
     "less time than Rust only on 10,000 characters with six patterns).{link}\n"),
]


@pytest.mark.parametrize(("path", "template"), RATIO_CLAIMS)
def test_measured_ratio_without_link_fails(path, template, tmp_path):
    findings = scan(template.format(link=""), tmp_path, path)
    assert findings
    assert {finding.rule for finding in findings} == {SPEED}


@pytest.mark.parametrize(("path", "template"), RATIO_CLAIMS)
def test_measured_ratio_with_results_link_now_fails(path, template, tmp_path):
    """The C2 lines as merged (a bare link to the run) no longer pass."""
    make_registry(tmp_path)
    findings = scan(template.format(link=f" [Run]({RESULTS_URL})."), tmp_path, path)
    assert findings
    assert {finding.rule for finding in findings} == {SPEED}


_DELIMITER = re.compile(r"<!--\s*/?claim[^>]*-->")


def _ratio_markers():
    for path in ("README.md", "docs/api/data-drift.md", "docs/guides/devops-guide.md"):
        text = (check_claims.ROOT / path).read_text(encoding="utf-8")
        for marker in check_claims.claims.parse(text)[0]:
            if marker.id.startswith(("drift-", "pii-")):
                yield path, marker.id


@pytest.mark.parametrize(("path", "claim_id"), list(_ratio_markers()))
def test_each_ratio_marker_on_the_real_pages_is_load_bearing(path, claim_id):
    """Unbinding any single ratio (e.g. the first range of a series) is a finding."""
    text = (check_claims.ROOT / path).read_text(encoding="utf-8")
    opening = f"<!-- claim:{claim_id} -->"
    start = text.index(opening)
    end = text.index("<!-- /claim -->", start)
    unbound = text[:start] + text[start + len(opening):end] + text[end + len("<!-- /claim -->"):]
    findings = check_claims.scan_text(unbound, path, check_claims.ROOT)
    assert {finding.rule for finding in findings} == {SPEED}, claim_id


@pytest.mark.parametrize("path", [
    "README.md", "docs/api/data-drift.md", "docs/guides/devops-guide.md",
])
def test_converted_speed_lines_are_bound_and_fail_without_markers(path):
    text = (check_claims.ROOT / path).read_text(encoding="utf-8")
    assert "<!-- claim:" in text
    assert check_claims.scan_text(text, path, check_claims.ROOT) == []
    unbound = check_claims.scan_text(_DELIMITER.sub("", text), path, check_claims.ROOT)
    assert unbound
    assert {finding.rule for finding in unbound} == {SPEED}


@pytest.mark.parametrize("text", [
    "The Rust path is 3 times as fast on lists.\n",
    "Numpy took 0.8 times as long.\n",
    "The fallback spends less time than Rust on small inputs.\n",
    "It needs more time than the budget allows on 1M rows.\n",
])
def test_ratio_shapes_fail_without_link(text, tmp_path):
    assert rules_by_line(scan(text, tmp_path)) == {(1, SPEED)}


@pytest.mark.parametrize(("path", "text"), [
    # Counts of repetitions, verbatim from the docs and sources: not timings.
    ("docs/api/s72-enhancements.md", "4. Repeat 200 times\n"),
    ("docs/api/agentic-trace.md",
     '    """Agent should not call the same tool more than 3 times in a row."""\n'),
    ("docs/api/data-distribution.md",
     "- **`duplicate_count` counts all copies**, not just extras. If user_id `2` appears "
     "3 times, all 3 rows are counted as duplicates (using `keep=False`).\n"),
    ("src/mltk/domains/llm/multi_agent.py",
     "        >>> # Loop detected -- A->B repeats 4 times\n"),
    ("docs/guides/developer-guide.md", "# Run 20 times and check stability\n"),
    # "time" not followed by "than", and "as long as" without a ratio.
    ("docs/api/example.md", "Give the reviewer more time to read the report.\n"),
    ("docs/api/example.md", "Keep the trace as long as the run is open.\n"),
])
def test_ratio_look_alikes_pass(path, text, tmp_path):
    assert scan(text, tmp_path, path) == []
