# MCP Server

Connect an AI coding agent to mltk through the Model Context Protocol. The
server exposes 13 tools: list assertions, run pytest files, run a
solver/scorer evaluation, inspect and import datasets, turn scan findings
into suggestions, pull requests and issues, scan container images, and
format results as a report.

**Since:** v0.11.1

**Module:** `mltk.mcp`

**Start it with:** `python -m mltk.mcp` (stdio transport)

---

## What the server does and does not do

Every tool returns a JSON string. A successful call has `"status": "ok"`, a
`workflow_hint` naming the usual next tools, and usually a
`suggested_next_step`. A failed call has `"status": "error"` (see
[Errors](#errors)).

Some tools do less than their names suggest. Read these before you rely on
them:

- **`mltk_scan` does not scan data or models.** It reads a scan report that
  `mltk scan-model --export-json` wrote, or lists the Python files under a
  path. A real scan needs a model and data, which only the CLI and the
  Python API take.
- **`mltk_test` does not run YAML suites.** A `.yaml`/`.yml` file is parsed
  and its tests are listed with `passed=0`, `failed=0`. Only a `.py` file is
  run, with pytest.
- **`mltk_report` writes no file.** It returns a Markdown report as text.
- **`mltk_eval` evaluates an echo model by default.** With
  `model_mode="passthrough"` the "model" returns each prompt unchanged, so
  the metrics test the pipeline, not a model. See
  [`mltk_eval`](#mltk_eval) for loading a real model.

!!! note "MCP Protocol"
    The server runs over stdio. It opens no network port and needs no
    authentication. See the
    [MCP specification](https://modelcontextprotocol.io/specification/2025-11-25)
    for the wire format.

---

## Quick Start

**Step 1 — Install mltk with the MCP extra:**

```bash
pip install "mlspec[mcp]"
```

The extra installs the MCP Python SDK (`mcp`, 1.21.1 or later; 1.x and 2.x
both work) and `jsonschema`.

**Step 2 — Add `.mcp.json` to your project root:**

```json
{
  "mcpServers": {
    "mltk": {
      "type": "stdio",
      "command": "python",
      "args": ["-m", "mltk.mcp"]
    }
  }
}
```

**Step 3 — Ask your agent:**

```
List the mltk assertions for data drift, then run tests/test_model.py
and summarize the failures as a report.
```

The agent calls `mltk_list`, `mltk_test` and `mltk_report`.

---

## Setup

### Claude Code

**Project scope** (committed to git, shared with the team): create
`.mcp.json` in the project root, as in the Quick Start.

**User scope** (personal, applies to all projects):

```bash
claude mcp add --scope user mltk python -m mltk.mcp
```

Check that the server is loaded:

```bash
claude mcp list
```

**Optional: add a workflow hint to your project's `CLAUDE.md`:**

```markdown
## ML Testing with mltk
- Call `mltk_workflow` first for the recommended tool order
- Use `mltk_list` to find assertions by keyword
- Use `mltk_test` to run pytest files (YAML suites are only parsed)
- Use `mltk_eval` for solver/scorer evaluation of a dataset
- Use `mltk_report` to format results as Markdown
```

---

### Cursor

Create `.cursor/mcp.json` in the project root (project scope) or
`~/.cursor/mcp.json` (global scope):

```json
{
  "mcpServers": {
    "mltk": {
      "command": "python",
      "args": ["-m", "mltk.mcp"]
    }
  }
}
```

!!! warning "Cursor tool limit"
    Cursor limits the number of tools across all connected MCP servers to
    about 40. mltk exposes 13, which leaves about 27 for other servers.
    You can switch individual tools off in **Settings → Tools & MCP**.

!!! warning "Required key"
    The `"mcpServers"` root key is mandatory in Cursor config. If it is
    absent, Cursor ignores the file without an error.

---

### VS Code

Create `.vscode/mcp.json` in the project root:

```json
{
  "servers": {
    "mltk": {
      "type": "stdio",
      "command": "python",
      "args": ["-m", "mltk.mcp"]
    }
  }
}
```

---

### Windows path note

On Windows without WSL, if the MCP client spawns processes through `cmd`,
prefix the command:

```json
{
  "mcpServers": {
    "mltk": {
      "command": "cmd",
      "args": ["/c", "python", "-m", "mltk.mcp"]
    }
  }
}
```

This avoids `ENOENT` spawn errors when the Python executable is not on the
`PATH` that the client process uses.

---

## Path access

The server confines local filesystem paths supplied to `mltk_scan`,
`mltk_test`, and `mltk_eval`, plus local `source`, `golden_path`, and
`output_path` values for `mltk_import`. Paths are resolved before they are
compared with the allowed roots; hub dataset identifiers such as `squad` and
`org/name` are passed to the importer unchanged.

By default, the current working directory is the only allowed root. Set
`MLTK_MCP_ROOTS` to an `os.pathsep`-separated list of roots. For example,
the separator is `:` on Unix-like systems and `;` on Windows. Set
`MLTK_MCP_UNRESTRICTED=1` (also `true`, `yes`, or `on`) to turn path checks
off for the server process. A leading `~` is expanded in both the roots and
the requested paths.

The check applies to the paths a tool is given. `mltk_test` runs pytest on
the confined file, and pytest looks for its configuration file and
`conftest.py` files in that file's parent directories, which can lie above
the root.
Generated `mltk_import` scaffolds keep `source` and `golden_path` as you
passed them, so a relative path stays relative; a leading `~` is expanded.
A `~/...` source always counts as a local path and is checked against the
roots.

`mltk_dataset` reads only the local dataset registry and takes a name, not
a path.

---

## Tools Reference

All 13 tools, in the order the server registers them. Every parameter is a
string, integer or boolean; none takes a callable.

| Tool | What it does |
|------|--------------|
| [`mltk_scan`](#mltk_scan) | Load a scan report JSON, or list Python files |
| [`mltk_test`](#mltk_test) | Run a `.py` file with pytest, or parse a YAML suite |
| [`mltk_list`](#mltk_list) | List assertions, filtered by keyword |
| [`mltk_eval`](#mltk_eval) | Run a solver/scorer evaluation on a CSV or JSON dataset |
| [`mltk_dataset`](#mltk_dataset) | Show a registered dataset's card and quality numbers |
| [`mltk_report`](#mltk_report) | Format results as a Markdown report |
| [`mltk_suggest`](#mltk_suggest) | Return the fix suggestions attached to a finding |
| [`mltk_experiment`](#mltk_experiment) | Rank a finding's fix suggestions by a heuristic |
| [`mltk_workflow`](#mltk_workflow) | Return the recommended tool order |
| [`mltk_create_pr`](#mltk_create_pr) | Open a GitHub pull request for a fix |
| [`mltk_create_issue`](#mltk_create_issue) | Open an issue in GitHub, Jira, Asana or Linear |
| [`mltk_container_scan`](#mltk_container_scan) | Scan a container image with Trivy |
| [`mltk_import`](#mltk_import) | Turn a dataset into a pytest scaffold and eval dataset |

---

### `mltk_scan`

Return findings from a scan report, or list Python files.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | `string` | *(required)* | A scan report `.json`, a Python file, or a directory |
| `scanners` | `string` | `"all"` | `"all"` (any case) or comma-separated scanner names, matched exactly: `data`, `drift`, `bias`, `overfit`, `calibration`, `robustness`, `leakage`, `slice`. For a report, names recorded in it (custom scanners) are valid too. Unknown names and an empty list are refused |

- **A `.json` path** is read as a report written by
  `mltk scan-model --export-json report.json`. The response has
  `scan_performed: true`, the report's `findings`, `scanners_run` and
  `duration_ms`. `suggested_next_step` depends on the worst severity:
  critical findings point to `mltk_suggest` → `mltk_experiment` →
  `mltk_create_pr`, warnings to `mltk_suggest` → `mltk_create_issue`, and
  anything else to `mltk_report`. When no scanner ran in the report, the
  next step says so instead, and a scanner that errored is named with its
  error.
- **With a scanner filter on a report**, `findings` keeps only the
  findings whose `scanner_name` is selected, and `scanners_run`,
  `scanners_errored` and `scanners_skipped` are filtered the same way.
  Findings with no `scanner_name` (older or hand-written reports) are not
  dropped: they come back in `unattributed_findings`.
  `scanners_not_in_report` lists selected names the report does not
  mention, and `suggested_next_step` says which selected scanners errored
  (with the error), were skipped or did not run, instead of reading as a
  clean result. The response also has `scanners_filter`. A report that is
  not a JSON object, or whose `findings` are not objects, is refused.
- **Any other path** returns `scan_performed: false`, a message that no scan
  ran, `scanners_available` (`data, drift, bias, overfit, calibration,
  robustness, leakage, slice`), `enabled` (the selected names, or
  `"all"`), `python_files` (up to 50, relative to a directory) and
  `file_count`.

```json
{
  "name": "mltk_scan",
  "arguments": {"path": "reports/scan.json"}
}
```

---

### `mltk_test`

Run a Python test file with pytest, or parse a YAML suite without running it.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `suite_path` | `string` | *(required)* | A `.py` file (run) or a `.yaml`/`.yml` file (parsed only) |
| `verbose` | `boolean` | `false` | `.py`: return the full pytest output. YAML: include each parsed test |

- **`.py`** runs `python -m pytest <file> --tb=short -q` (plus `-v` when
  `verbose`) with a 120-second timeout. The response has `mode: "pytest"`,
  `passed` and `failed` read from pytest's summary line, `total` (their
  sum: skipped and errored tests are not counted, so check `exit_code`),
  `exit_code`, and `output` (the last five lines, or the full log when
  `verbose`).
- **`.yaml`/`.yml`** must be a mapping with a `tests` list. The response has
  `mode: "parse_only"`, `suite`, `total`, `passed: 0`, `failed: 0`, and
  `results` (each test with `status: "parsed"`) when `verbose`. To run the
  suite, use pytest; see [YAML Tests](yaml-tests.md).
- Any other suffix, including a directory, is an error.

```json
{
  "name": "mltk_test",
  "arguments": {"suite_path": "tests/test_model.py"}
}
```

---

### `mltk_list`

List the assertions mltk can import, with the first line of each docstring.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `filter_text` | `string` | `""` | Case-insensitive substring matched against the assertion name, module path and docstring |
| `domain` | `string` | `""` | List only this domain (empty lists every domain) |

Valid domains: `data`, `model`, `container`, `cost`, `eval`, `llm`, `nlp`,
`cv`, `speech`, `tabular`, `rl`, `multimodal`, `recommendation`, `codegen`,
`healthcare`, `monitor`, `inference`, `pipeline`, `training`, `testing`,
`parity` and `compliance`. The display label (`"LLM Evaluation"`) works
too, in any case. An unknown domain is refused with this list.
`filter_text` then matches within that domain. A domain whose optional
extras are not installed lists nothing.

The response has `total`, `assertions` (each with `name`, `domain` — the
category label, such as `Data Quality` or `LLM Evaluation` — and
`description`), `domains`, the category labels that had a match, and
`domain_filter` (the domain key, or `"all"`).

```json
{
  "name": "mltk_list",
  "arguments": {"filter_text": "drift"}
}
```

---

### `mltk_eval`

Run an evaluation pipeline that separates the prompting strategy (solver)
from the grading (scorer) on a dataset.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_path` | `string` | *(required)* | A CSV or JSON dataset with an `input` column; `target` is optional |
| `scorer` | `string` | `"exact_match"` | `"exact_match"`, `"includes"` or `"pattern"`. An unsupported value is refused with a recoverable error — it is never replaced by a default. `"llm_judge"` is **not** available here; it needs a `judge_fn` callable (see below). |
| `solver` | `string` | `"generate"` | `"generate"` or `"chain_of_thought"`. An unsupported value is refused the same way. `"few_shot"` is **not** available here; it needs a list of examples (see below). |
| `model_mode` | `string` | `"passthrough"` | `"passthrough"` returns each prompt unchanged, which tests the pipeline, not a model. `"module"` imports a callable. |
| `model_ref` | `string` | `""` | Required when `model_mode="module"`, rejected otherwise. Format `package.module:callable_name`. The callable takes the prompt and returns the completion. |

**Enabling `model_mode="module"`**

Module mode is **disabled by default** and gated by the
`MLTK_MCP_MODEL_MODULES` environment variable — a comma-separated list of
allowed module prefixes, matched on package boundaries:

```bash
export MLTK_MCP_MODEL_MODULES="myorg.models,myorg.eval"
```

With the variable unset, any `model_mode="module"` call is refused. A
`model_ref` outside the allowlist is refused *before* the module is
imported, since importing executes the target's top-level code.

!!! warning "Why this is gated"
    `model_ref` resolves through `importlib` + `getattr`, and the solver
    passes each dataset `input` row to the resolved callable as its
    argument. Without the allowlist, an unrestricted ref such as
    `os:system` would turn dataset content — which can arrive from
    `mltk_import` — into arguments at a call sink. Allowlist only modules
    you control.

```json
{
  "name": "mltk_eval",
  "arguments": {
    "dataset_path": "data/qa_eval.csv",
    "scorer": "includes",
    "solver": "chain_of_thought",
    "model_mode": "module",
    "model_ref": "myorg.models.qa:answer"
  }
}
```

The response has:

- `metrics`: per scorer, `<Scorer>/accuracy` (the fraction of samples
  scoring at least 0.5) and `<Scorer>/mean`, for example
  `"IncludesScorer/accuracy": 0.82`
- `errors`: per scorer, the errored samples and error rate
- `sample_count`, `duration_ms`
- `solver`, `scorer`: the names that ran
- `model_mode`, `model` (`identity_passthrough`, or the `model_ref`) and
  `model_ref`

There is no pass/fail verdict and no threshold; compare `metrics` with your
own bar, or use `EvalTask.to_test_result()` from Python.

Judge-scored evaluation and few-shot prompting need Python, because
`LLMJudgeScorer` takes a `judge_fn` callable and `FewShotSolver` takes a
list of examples:

```python
from mltk.eval import ChainOfThoughtSolver, FewShotSolver, LLMJudgeScorer
from mltk.eval.task import EvalTask, load_dataset

task = EvalTask(
    name="rag-eval",
    solver=ChainOfThoughtSolver(),
    scorers=LLMJudgeScorer(judge_fn=my_judge, criterion="faithfulness"),
    dataset=load_dataset("data/rag_eval.csv"),
)
result = task.run(my_model)
```

For few-shot prompting, swap the solver for
`FewShotSolver(examples=[("2+2", "4"), ("3+3", "6")])`. See
[Solver/Scorer Evaluation Pipeline](eval-pipeline.md).

---

### `mltk_dataset`

Show a dataset saved in the local dataset registry.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | `string` | *(required)* | Registry dataset name (not a file path) |
| `version` | `string` | `""` | Version to show; empty means the latest |

The registry lives in `~/.mltk/datasets/`, or in `MLTK_DATASET_DIR` when
that is set. Datasets get there through `DatasetRegistry.save()` or
`mltk_import` with `register=true`.

The response has `info` (`name`, `version`, `card`), `quality`
(`sample_count`, `target_coverage`, `duplicate_rate` of the inputs,
`categories`, and the first 16 characters of the `fingerprint`) and
`versions`. An unknown name is an error that lists the registered names.

```json
{
  "name": "mltk_dataset",
  "arguments": {"name": "support-qa", "version": ""}
}
```

---

### `mltk_report`

Format results as a Markdown report and return it as text.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `title` | `string` | *(required)* | Report heading |
| `description` | `string` | `""` | What was tested; added under the heading |
| `results_json` | `string` | `""` | A JSON object or list of objects; any other JSON value, or a list item that is not an object, is refused |

Each result counts as passed when it has a true `passed` field or
`"status": "ok"`. Its line shows `name` and `message` (or `error`). The
response has `report_text` (Markdown with a summary table and one line per
result) and `summary` (`"5 results: 4 passed, 1 failed"`). Nothing is
written to disk.

`results_json` is not unpacked: passing a whole `mltk_test` response gives
one result, which counts as passed because its `status` is `"ok"`. Pass a
list of per-test objects to get one line per test.

```json
{
  "name": "mltk_report",
  "arguments": {
    "title": "Pre-merge quality check",
    "results_json": "[{\"name\": \"test_drift\", \"passed\": false, \"message\": \"PSI 0.31 > 0.2\"}]"
  }
}
```

---

### `mltk_suggest`

Return the fix suggestions already attached to one finding. It generates
nothing; a finding without `suggested_fixes` gets an empty list.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `finding_json` | `string` | *(required)* | One finding object, as in a scan report's `findings` list |
| `category` | `string` | `""` | Keep only fixes of this category: `code`, `config`, `data` or `process` (any case); other values are refused |
| `max_results` | `integer` | `5` | At most this many, clamped to 1–50 |

The response has `suggestions` (each with `category`, `title`,
`description`, `confidence` and `code_snippet`), `total` and
`filtered_by`. A JSON list instead of one object is an error.

---

### `mltk_experiment`

Rank one finding's fix suggestions with a fixed heuristic. Nothing is run.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `finding_json` | `string` | *(required)* | One finding object with `suggested_fixes` |
| `rank_by` | `string` | `"passed"` | `"passed"` (confidence first), `"delta"` (category first) or `"composite"`, in any case; empty means `"passed"` and other values are refused |
| `max_results` | `integer` | `5` | At most this many, clamped to 1–50 |
| `sandbox` | `boolean` | `false` | `true` is refused: a finding passed as JSON carries no assertion that could be re-run to confirm a fix |

Each fix is scored from its confidence (`high` 3, `medium` 2, `low` 1), its
category (`code` 4, `config` 3, `data` 2, `process` 1) and whether it has a
code snippet; `score` is `0.4 × confidence + 0.3 × category + 0.3 ×
snippet`. The response has `ranked_fixes` (each fix with `score` and
`rank`), `total` and `strategy`.

---

### `mltk_workflow`

Return the recommended tool order. It takes no parameters.

The response has `pipeline` (tool sequences for critical, medium and low
severity findings, and for evaluation and test runs), a `decision_tree`
string and `tool_count` (13). Agents can call it first to plan.

---

### `mltk_create_pr`

Create a branch with a fix applied, push it and open a GitHub pull request.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `finding_json` | `string` | *(required)* | The finding being fixed |
| `fix_json` | `string` | *(required)* | One fix suggestion (`category`, `title`, `description`, `confidence`, `code_snippet`) |
| `repo` | `string` | *(required)* | `owner/name` |
| `base_branch` | `string` | `"main"` | Branch to open the pull request against |
| `draft` | `boolean` | `true` | Open as a draft |

It needs the `git` CLI, a working directory inside a git repository and a
`GITHUB_TOKEN` environment variable. The response has `url`, `branch`,
`number` and `draft`. The finding's `severity` must be `critical`,
`warning` or `info` (any case; a missing severity counts as `warning`);
other values are refused. When creating the pull request raises a
`RuntimeError` (for example, a failed push), the error includes
`fallback_parameters: {"tool": "mltk_create_issue"}`.

---

### `mltk_create_issue`

Open an issue for a finding, skipping it when a matching issue exists.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `finding_json` | `string` | *(required)* | The finding |
| `tracker` | `string` | `"github"` | `"github"`, `"jira"`, `"asana"` or `"linear"` |
| `project` | `string` | `""` | Project key or ID: required for Jira and Asana, used by Linear when `team_id` is missing, ignored for GitHub |
| `config_json` | `string` | `"{}"` | Tracker credentials (below) |
| `pr_url` | `string` | `""` | A pull request to link to the new issue |

`config_json` keys:

| Tracker | Keys |
|---------|------|
| GitHub | `{"repo": "owner/name", "token": "..."}` |
| Jira | `{"url": "https://...", "email": "...", "token": "..."}` |
| Asana | `{"token": "...", "workspace_gid": "..."}` |
| Linear | `{"api_key": "...", "team_id": "..."}` |

Any other key is refused, with the tracker's key list. A misspelled key
used to be dropped: a GitHub `"tokn"` left the token unset, and the
adapter then fell back to the `GITHUB_TOKEN` environment variable. A
`config_json` that is not a JSON object is refused too, and so is a
finding `severity` other than `critical`, `warning` or `info`.

The response has `issue_key`, `issue_url` and `linked_pr`. `issue_url`
is the same value as `issue_key` (the key or ID the tracker returned), not
a link. Both are `null` when deduplication skipped the issue.

!!! warning "Credentials"
    `config_json` carries tokens as a tool argument, so they pass through
    the agent's context. Prefer a token with the narrowest scope the
    tracker allows.

---

### `mltk_container_scan`

Scan a container image for vulnerabilities and secrets with Trivy.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `image` | `string` | *(required)* | Image reference, such as `"alpine:3.18"` |
| `max_critical` | `integer` | `0` | Most CRITICAL CVEs allowed |
| `max_high` | `integer` | `0` | Most HIGH CVEs allowed |

It runs `assert_container_vulnerabilities` and `assert_no_secrets_in_image`
and needs `pip install "mlspec[container]"` and Trivy. An image over the
limits is still `"status": "ok"`; read `passed`. The response has `image`,
`passed`, and `vulnerabilities` and `secrets`, each with `passed`,
`message` and `details`. See [Container Scanning](../guides/container-scanning.md).

---

### `mltk_import`

Import a dataset, map its columns, classify the task and generate a pytest
scaffold. Needs `pip install "mlspec[importer]"`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `source` | `string` | *(required)* | A local CSV/JSON/Parquet file or a HuggingFace dataset id |
| `split` | `string` | `""` | Split for a HuggingFace source |
| `input_column` | `string` | `""` | Force this column to the input role |
| `target_column` | `string` | `""` | Force this column to the target role |
| `name` | `string` | `""` | Dataset name; defaults to the file stem |
| `golden_path` | `string` | `""` | Golden/reference file to bind (CSV/TSV/JSON/JSONL) |
| `golden_target_column` | `string` | `""` | Golden column with the reference answer; required with `golden_path` |
| `golden_key` | `string` | `""` | Sample-side join key (`"input"` or a metadata field); empty joins by row order |
| `golden_key_column` | `string` | `""` | Golden-side key column, when it differs from `golden_key` |
| `judge` | `boolean` | `false` | Emit an LLM-judge test for samples with no golden answer (needs `golden_path`) |

`judge`, `golden_key`, `golden_key_column` and `golden_target_column`
need `golden_path`; setting any of them without it is refused instead of
ignored.
| `register` | `boolean` | `false` | Save the dataset to the registry after a blocking quality gate |
| `output_path` | `string` | `""` | Write the generated pytest file here; otherwise it is only returned |

The response has `mapping_preview`, `task_type`, `dataset_name`,
`sample_count`, `assertion_count`, `generated_code`, `file_written`, and,
when used, `golden_binding` and `registration` (`saved`,
`quality_passed`, `reason`, `path`). A dataset with no column that can be
the input is an error that suggests `input_column`. See
[Smart Dataset Importer](dataset-importer.md).

---

## Errors

A tool that fails returns a JSON string, not a protocol-level error:

```json
{
  "status": "error",
  "error": "Path not found: data/train.csv",
  "recoverable": true,
  "suggested_action": "Provide a valid path."
}
```

Every error the server returns sets `recoverable: true`.
`mltk_create_pr` adds `fallback_parameters` when an issue is the better
next step. An unexpected exception is logged to stderr with its traceback;
the response carries only the exception message.

---

## Agent Workflows

### Find assertions, then evaluate

```
1. mltk_list(filter_text="faithfulness")
   → assert_faithfulness, assert_summary_faithfulness, ...

2. mltk_eval(dataset_path="data/rag_eval.csv", scorer="includes",
             model_mode="module", model_ref="myorg.models.rag:answer")
   → metrics: {"IncludesScorer/accuracy": ..., "IncludesScorer/mean": ...}

3. mltk_report(title="RAG eval", results_json=...)
   → report_text (Markdown)
```

### From a scan report to a fix

```
1. mltk scan-model ... --export-json reports/scan.json   (CLI, outside MCP)

2. mltk_scan(path="reports/scan.json")
   → findings, suggested_next_step by worst severity

3. mltk_suggest(finding_json=<one finding>)
   → the fixes attached to that finding

4. mltk_experiment(finding_json=<same finding>, rank_by="composite")
   → ranked_fixes

5. mltk_create_pr(finding_json=..., fix_json=<top fix>, repo="org/repo")
   or mltk_create_issue(finding_json=..., tracker="github", config_json=...)
```

### Run tests and report

```
1. mltk_test(suite_path="tests/test_model.py", verbose=true)
   → passed, failed, exit_code, output

2. mltk_report(title="Model tests", results_json=<per-test objects>)
   → report_text
```

---

## Configuration

### Environment variables

| Variable | Default | Used by | Description |
|----------|---------|---------|-------------|
| `MLTK_MCP_ROOTS` | the working directory | path-taking tools | Allowed roots, separated by `os.pathsep` (see [Path access](#path-access)) |
| `MLTK_MCP_UNRESTRICTED` | unset | path-taking tools | `1`, `true`, `yes` or `on` turns the path check off |
| `MLTK_MCP_MODEL_MODULES` | unset | `mltk_eval` | Comma-separated module prefixes that `model_mode="module"` may import |
| `MLTK_DATASET_DIR` | `~/.mltk/datasets` | `mltk_dataset`, `mltk_import` | Dataset registry directory |
| `GITHUB_TOKEN` | unset | `mltk_create_pr` | Token for the GitHub REST API |

Set them in the `env` block of your `.mcp.json`:

```json
{
  "mcpServers": {
    "mltk": {
      "type": "stdio",
      "command": "python",
      "args": ["-m", "mltk.mcp"],
      "env": {
        "MLTK_MCP_ROOTS": "/home/me/project",
        "MLTK_MCP_MODEL_MODULES": "myorg.models"
      }
    }
  }
}
```

### Transport

The server runs only over stdio (`python -m mltk.mcp`). There is no HTTP
mode.

### Logging

The server writes its diagnostics, including tracebacks of unexpected
errors, to **stderr**. Stdout carries the JSON-RPC stream, so nothing else
is written there. Your MCP client shows stderr in its server log.

---

## Agent-integration design

Tool descriptions follow arXiv:2602.14878 ("MCP Tool Descriptions Are
Smelly!", Feb 2026): they state the purpose, the parameters and what comes
back, and keep examples out of the descriptions.

---

## Research Citations

The design of this server draws on published MCP research and deployment
guides:

| Source | Finding Applied |
|--------|----------------|
| arXiv:2602.14878 — "MCP Tool Descriptions Are Smelly!" (Feb 2026) | Descriptions cover Purpose + Parameters + Returns only. Examples moved to this page. |
| arXiv:2506.01056 — "MCP-Zero: Active Tool Discovery" (Jun 2025) | ML-testing keywords in descriptions support semantic tool retrieval. |
| arXiv:2512.24565 — "MCPAgentBench" (Dec 2025) | Description clarity + flat schemas are primary agent-performance predictors. |
| [Block Engineering Playbook](https://engineering.block.xyz) | JSON over prose; `status` at response root; verb-first tool names. |
| [Alpic AI Engineering Blog](https://alpic.ai) | Error messages as agent instructions: specific + recoverable flag + action. |
| [MCP Spec 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25) | stdio transport and the tool-call message format. |
| [Claude Code MCP Docs](https://code.claude.com/docs/en/mcp) | `.mcp.json` scope and the `--scope user` CLI. |
| [Cursor MCP Docs](https://docs.cursor.com/context/model-context-protocol) | The tool limit; `"mcpServers"` root key required. |

---

## Related Pages

- [YAML Tests](yaml-tests.md) — the suite format `mltk_test` parses
- [Solver/Scorer Evaluation Pipeline](eval-pipeline.md) — the pipeline
  behind `mltk_eval`
- [Smart Dataset Importer](dataset-importer.md) — the pipeline behind
  `mltk_import`
- [MCP Evaluation Research](mcp-evaluation.md) — how to test MCP servers
  using mltk assertions
- [Scan API](scan.md) — the scanners behind the reports `mltk_scan` reads
- [Assertion Index](assertion-index.md) — the assertions `mltk_list`
  returns
