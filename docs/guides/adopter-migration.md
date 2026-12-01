# Adopter migration and usage

This guide describes the implemented evaluation and assertion changes relative
to the v0.16.0 baseline. Review judge response formats, numeric judge
callbacks, empty judge inputs, stored-output identities, empty refusal
datasets, consumers of semantic-equivalence results, trace budget and trace
quality checks, face FAR thresholds, non-ASCII ROUGE scores, pairwise judge
errors, system-prompt leakage and output-stability error handling, and empty
`assert_with_judge` inputs when adopting these changes.

## Numeric judge parsing

Numeric judge text is parsed strictly by default. Ask the judge for a standalone
number, a JSON object with a numeric `score`, or one explicit `score: N` or `N/M`
expression. Prose containing an incidental number, such as `Found 3 issues`, no
longer supplies a score.
Sentence-ending punctuation such as `Score: 4.5.` and a balanced Markdown bold
label such as `**Score:** 4.5` are accepted. Run-on numbers such as `4.5.6`,
competing score expressions, and mismatched fraction scales still error.

The shared parser removes balanced `<think>...</think>` blocks before parsing.
Use `reasoning_delimiters=(("<analysis>", "</analysis>"),)` to remove additional
reasoning blocks. Unbalanced or mismatched reasoning tags produce no score.
JSON may appear inside Markdown fences or after prose. The last score-bearing
JSON object is authoritative: an invalid final score does not fall back to an
earlier valid one. Booleans, nonfinite scores, malformed score JSON, and multiple
explicit score expressions are rejected. Malformed score JSON before a later
valid object is also rejected.

### Match the configured scale

`mltk.core.judge_parse.parse_judge_score()` returns raw units, not a normalized
fraction. For example, `4/5` returns `4.0`. With `expected_max_score=5`, `4/10`
returns `None`; it is not rescaled. A fraction denominator must be positive and
finite. Without `expected_max_score`, the shared parser does not require a
particular denominator.

The public adapters supply the expected scale:

| API | Expected fraction denominator | Score treatment |
| --- | --- | --- |
| `assert_llm_judge_score` in `mltk.domains.llm.judge` | `max_score` (default `5.0`) | Raw scores are averaged and compared with `min_score`; a score outside `[0, max_score]` is a judge error under `on_error`. |
| `LLMJudgeScorer` in `mltk.eval` | `max_score` (default `5.0`) | Divides in-range raw scores by `max_score`; a score outside `[0, max_score]` is an errored `Score`, not clamped. |
| `assert_with_judge` in `mltk.domains.llm.judge_defaults` | `1.0` | Uses the score on its configured 0–1 scale; a score outside `[0, 1]` is a judge error under `on_error`. |
| `assert_prompt_faithfulness`, `assert_image_coherence` in `mltk.domains.multimodal.alignment`; `assert_image_helpfulness`, `assert_vqa_accuracy` in `mltk.domains.multimodal.vlm` | `1.0` | Numeric judge branches expect the 0–1 scale; a score outside `[0, 1]` is a judge error under `on_error`. |

The following parser checks run locally without calling a model:

```python
from mltk.core.judge_parse import parse_judge_score

assert parse_judge_score('<think>3 issues</think>{"score": 4}') == 4.0
assert parse_judge_score("4/5", expected_max_score=5) == 4.0
assert parse_judge_score("4/10", expected_max_score=5) is None
assert parse_judge_score("Found 3 issues") is None
assert parse_judge_score(
    '<analysis>3 issues</analysis>score: 4',
    reasoning_delimiters=(("<analysis>", "</analysis>"),),
) == 4.0
```

### Compatibility parsing and error policy

The public numeric assertions listed above and `LLMJudgeScorer` accept
`legacy_parse=True`. The shared parser spells this option `legacy=True`.
Compatibility parsing first tries a whole-response JSON score and then the
first unsigned number in the text. It ignores reasoning delimiters and fraction
scale mismatches. The scored assertions listed above, `LLMJudgeScorer`,
`assert_with_judge` and the four multimodal judges now treat a non-finite or
out-of-range score as a judge error under `on_error`, with or without
`legacy_parse=True`.
Prefer explicit score responses when updating judge prompts; compatibility
parsing can select a number from reasoning instead of the intended grade.

For example, this executable check demonstrates the scale-check opt-out:

```python
from mltk.core.judge_parse import parse_judge_score

assert parse_judge_score("4/10", expected_max_score=5, legacy=True) == 4.0
```

Numeric callback values retain their sign and value rather than passing through
the legacy text-number search. The scored assertions listed above,
`LLMJudgeScorer`, `assert_with_judge` and the four multimodal judges reject
non-finite and out-of-range scores, including with `legacy_parse=True`; the
shared parser itself still returns the parsed number, while the assertions
apply the range check.

Parsing compatibility and error handling are independent. The error-policy
keyword on assertions is **`on_error`**, not `error_policy`:

The assertion default changes aggregation relative to v0.16.0: an errored judge
reply no longer contributes a zero to `assert_llm_judge_score`'s mean. For
example, scores `4` and an error now average `4`, rather than `2`. All errors
still fail by default. Use `on_error="zero"` to restore zero filling and the
corresponding threshold result. The policy names already existed on evaluation
tasks; they are now also exposed on the judge assertions.

| `on_error` | Treatment |
| --- | --- |
| `"fail_if_all"` (default) | Exclude errored items from aggregation; fail when all attempted items errored. Valid scores must still meet the threshold. |
| `"strict"` | Fail if any item errored, even when the remaining scores meet the threshold. |
| `"zero"` | Include errored items as zero scores and apply the threshold. This explicitly restores zero filling. |

A parse failure, including a fraction scale mismatch, counts as an error.
For a single-item numeric assertion, the default and strict policies fail even
at a zero threshold. Critical assertion failures raise `MltkAssertionError`.
In `assert_llm_judge_score`, default/strict error entries have `score=None` in
`details["per_item_scores"]`; inspect `errored_count` and `n_valid` as well as
`avg_score`. With `on_error="zero"`, those entries carry `0.0` and remain marked
errored.

`LLMJudgeScorer` records a failure as `Score(value=0.0, errored=True)` with error
metadata. Set `on_error` on `EvalTask.to_test_result(...)`, not on the scorer.
`EvalTask.score(...)` excludes errored scores from its aggregate metrics and
reports error counts separately. Pairwise, yes/no, OCR, and lexical fallback
contracts are unchanged by numeric parsing.

## Score stored outputs by sample identity

`EvalSample` adds optional `sample_id: str | None = None` after `metadata`, so
existing positional construction such as `EvalSample("question", "answer", {})`
still works. Live `task.run(model_fn)` does not require sample IDs.

To score stored answers, assign a stable ID to every dataset sample and call
`task.score(outputs)` with a mapping from those IDs to output strings:

- Every sample ID must be a unique, nonblank string. Missing IDs, duplicate IDs,
  and output keys absent from the dataset raise `ValueError` before scoring.
  A non-mapping `outputs` argument raises `TypeError`.
- IDs are matched exactly; do not rely on automatic trimming, numeric coercion,
  row positions, or prompt text to establish identity.
- A missing output or a non-string output value records an errored score for
  each scorer on that sample. It does not drop the sample from accounting.
  An empty string is a valid output and is scored normally.
- Results follow dataset order, regardless of mapping insertion order.

This complete example uses a small illustrative dataset and stored answers. It
executes real exact-match scoring without a model call:

```python
from mltk.eval import EvalSample, EvalTask, ExactMatchScorer, GenerateSolver

samples = [
    EvalSample("What is 2 + 2?", "4", sample_id="addition-1"),
    EvalSample("What is 3 + 3?", "6", sample_id="addition-2"),
]
outputs = {"addition-2": "6", "addition-1": "4"}
task = EvalTask(
    name="stored-addition",
    solver=GenerateSolver(),
    scorers=ExactMatchScorer(),
    dataset=samples,
)

result = task.score(outputs)
assert result.metrics["ExactMatchScorer/accuracy"] == 1.0
assert [state.sample.sample_id for state in result.samples] == [
    "addition-1", "addition-2",
]
assert result.errors["ExactMatchScorer"]["errored"] == 0

gate = task.to_test_result(
    outputs=outputs,
    min_accuracy=1.0,
    on_error="strict",
    min_valid_fraction=1.0,
)
assert gate.passed
```

The task constructor still requires a nonempty solver configuration, scorer
configuration, and dataset. Stored scoring bypasses all solvers and generation;
scorers receive the sample and stored output without synthesized messages or
solver metadata. Scorers themselves still execute: using `LLMJudgeScorer` can
therefore call your judge. The example uses `ExactMatchScorer` to remain local.

`to_test_result` requires exactly one of `model_fn` or `outputs`; supplying both
or neither raises `ValueError`. It scores the supplied outputs again, then
applies the accuracy and error gates. All scorers must meet `min_accuracy`
(default `0.8`). `min_valid_fraction`, when supplied, must be a real number in
`(0, 1]` and applies per scorer under every error policy, including `"zero"`.
Boolean values are rejected. Gate failures raise `MltkAssertionError`.

Persist `sample_id` as a top-level field in JSON or as a CSV column. By default,
`EvalDataset.from_csv`, `EvalDataset.from_json`, and `load_dataset` extract it
into `EvalSample.sample_id` rather than `metadata`. **This changes metadata and
fingerprints for files that already had a `sample_id` column/key.** Pass the
keyword-only `id_column=None` to preserve the previous metadata and input/target
fingerprint, or `id_column="record_id"` to select another identity field.

Selected identities must be strings or null. Non-string JSON IDs raise a
`ValueError` identifying the record and field; they are not coerced to strings.
Missing, null and empty IDs become `None`. Stored scoring still requires unique,
nonblank IDs. With `id_column=None`, arbitrary values remain ordinary metadata.

Dataset serialization and registry round trips preserve explicit IDs. ID-bearing
fingerprints include the IDs, so changing IDs changes the fingerprint. ID-less
scalar datasets retain their existing serialized sample shape and fingerprint.

For offline comparison of recorded runs, see [stored-run parity](../api/parity.md).

## Empty refusal datasets

`assert_refusal_consistency` in `mltk.domains.llm.safety` now defaults to
`on_empty="fail"`. Choose a policy deliberately when an empty prompt list is
possible:

| `on_empty` | Empty-input result |
| --- | --- |
| `"fail"` (default) | Critical failure raising `MltkAssertionError`; no measured refusal rate. |
| `"pass"` | Legacy pass with `refusal_rate=1.0`, `n_total=0`, and `n_refused=0`. The rate is a compatibility value, not measured safety evidence. |
| `"skip"` | Passing informational result with `details["skipped"]=True` and a reason; no measured refusal rate. This does not itself raise a pytest skip. |

Invalid policies fail before any model calls, including with nonempty input.
Nonempty refusal scoring is unchanged. This example verifies that an empty skip
does not call the model:

```python
from mltk.domains.llm.safety import assert_refusal_consistency

def unexpected_model_call(prompt: str) -> str:
    raise AssertionError("An empty dataset must not call the model")

result = assert_refusal_consistency(
    unexpected_model_call, [], on_empty="skip",
)
assert result.passed
assert result.details["skipped"] is True
assert "refusal_rate" not in result.details
```

## Distinguish unchecked contradiction from a negative result

`assert_semantic_equivalence` in `mltk.domains.llm.behavioral.semantic` now sets
`details["contradiction"]` to `None` (JSON `null`) for `method="token_f1"` and
`method="embedding"`, on both passing and failing results. Neither method checks
contradiction; their scores and threshold decisions are unchanged.

Only `method="nli"` produces a checked boolean: `False` means no contradiction
was detected, while `True` means contradiction was detected. Use `is None` and
`is False` rather than a truthiness check that treats both as the same result.
There is no compatibility option to restore unchecked `False` values. Select
NLI when contradiction evidence is required.

```python
from mltk.domains.llm.behavioral.semantic import assert_semantic_equivalence

result = assert_semantic_equivalence(
    "The door is open.", "The door is open.", method="token_f1",
)
contradiction = result.details["contradiction"]
assert contradiction is None  # Not checked by token overlap.
assert (contradiction is False) is False  # Not a checked negative.
```

## Unmeasured trace numbers fail budgets

`AgentTrace.total_tokens`, `AgentTrace.total_duration_ms` and
`ToolCall.duration_ms` in `mltk.domains.llm.trace` default to `None` (not
measured), and `AgentTrace.from_dict` and `to_agent_trace` keep a missing value as
`None` instead of `0`. `assert_cost_budget` and `assert_mcp_context_window` fail
when a budgeted field was not measured; before, an unmeasured trace counted as
zero tokens and passed any budget. A measured `0` still passes.

```python
import pytest

from mltk.core.assertion import MltkAssertionError
from mltk.domains.llm.agentic import assert_cost_budget
from mltk.domains.llm.trace import AgentTrace

trace = AgentTrace.from_dict({"tool_calls": [{"name": "search"}]})  # no counts
with pytest.raises(MltkAssertionError):
    assert_cost_budget(trace, max_total_tokens=10_000)

# Opt out when the trace source cannot count tokens:
result = assert_cost_budget(trace, max_total_tokens=10_000, on_unmeasured="skip")
assert result.details["skipped"] is True
```

`on_unmeasured="pass"` keeps the old verdict. Code that reads these fields
directly must handle `None`, for example in arithmetic or format strings.

## Numeric judge callbacks are validated

The numeric `judge_fn` paths that used to read `float(judge_fn(...))` without
checks now validate the value the same way:

| API | Scale | `on_error` default |
| --- | --- | --- |
| `assert_faithfulness`, `assert_context_relevancy`, `assert_answer_relevancy` (`method="llm"`) in `mltk.domains.llm.rag` | `[0, 1]` | `"fail_if_all"` (one call, so any error fails) |
| `assert_no_hallucination` (`method="llm"`) in `mltk.domains.llm.safety` | `[0, 1]` | `"strict"` |
| `assert_paraphrase_invariance` (`equivalence_method="judge"`) in `mltk.domains.llm.behavioral.invariance` | `[0, 1]` | `"fail_if_all"` |
| `assert_span_quality` in `mltk.domains.llm.span_eval` | `[0, 1]` | `"strict"` |
| `assert_trace_quality` (`judge_fn`) in `mltk.integrations.trace_quality` | `[0, 1]` | `"fail_if_all"` (one call, so any error fails) |

The value is read with `float()`, so numeric strings, NumPy scalars, `Decimal`
and 0-d tensors keep working. A **judge error** is a call that raises, or a
return of `None`, a boolean (including `np.bool_`), a non-finite number or a
value outside `[0, 1]`. Before, `judge_fn=lambda a, c: 7.0` passed any
threshold, `NaN` passed `assert_no_hallucination` (it never compares below the
threshold), and `True` scored `1.0`. A judge on a 0–10 scale must now divide
by 10 before returning.

Each of these assertions takes a keyword-only `on_error`:

- `"fail_if_all"` excludes errored items and fails when every item errored.
- `"strict"` fails on any error. It is the default where every item must
  hold: an unjudged claim or span is not supported, while under
  `"fail_if_all"` it would be excluded and count as passing.
- `"zero"` scores an errored item `0.0` (an errored invariance pair is
  never counted as equivalent). A per-item threshold at or below 0
  (`min_score`, `min_coverage`, `similarity_threshold`) would be met by that
  `0.0`, so the combination raises `ValueError` before any judge call.

`assert_paraphrase_invariance` also takes `min_valid_fraction`. The details
gain `errored_count`, `n_valid`, `on_error` and `errors`.
`assert_span_quality` now reports a judge exception as a judge error instead
of letting it propagate; its existing `error_count` still counts error
*spans*, and the new `errored_count` counts judge errors.

```python
import pytest

from mltk.core.assertion import MltkAssertionError
from mltk.domains.llm.rag import assert_faithfulness
from mltk.domains.llm.safety import assert_no_hallucination

answer, context = "Paris is the capital.", "Paris is the capital of France."
with pytest.raises(MltkAssertionError):  # 7.0 is outside [0, 1]
    assert_faithfulness(answer, context, method="llm", judge_fn=lambda a, c: 7.0)
result = assert_faithfulness(answer, context, method="llm", judge_fn=lambda a, c: 7.0 / 10)
assert result.details["score"] == 0.7

def judge(claim: str, source: str) -> float:
    if claim.startswith("France"):
        raise TimeoutError("judge timed out")
    return 0.9

claims = ["Paris is the capital.", "France is in Europe."]
with pytest.raises(MltkAssertionError):  # strict: the unjudged claim fails
    assert_no_hallucination(claims, [context], method="llm", judge_fn=judge)
result = assert_no_hallucination(
    claims, [context], method="llm", judge_fn=judge, on_error="fail_if_all",
)
assert result.details["errored_count"] == 1
```

`LLMJudgeScorer` keeps its `[0, max_score]` scale and now also rejects boolean
replies (`True` used to count as a raw score of 1).

## Empty judge inputs fail

An input with nothing to judge used to pass. These now take `on_empty`
(`"fail"` by default, `"skip"`, or `"pass"` for the old verdict):

- `assert_llm_judge_score` and `assert_llm_judge_pairwise` with `prompts=[]`.
- `assert_no_hallucination` with no claim the method can check: no claims,
  only blank claims, or (for the default `"lexical"` method) only claims
  with no word tokens, such as `"..."`.
- `assert_span_quality` with no spans, or a `span_kinds` filter that matches
  no span.

```python
from mltk.domains.llm.span import Span, SpanKind, SpanTrace
from mltk.domains.llm.span_eval import assert_span_quality

trace = SpanTrace(spans=[Span(name="answer", kind=SpanKind.LLM)])
result = assert_span_quality(trace, span_kinds=[SpanKind.TOOL], on_empty="skip")
assert result.details["skipped"] is True
```

## Trace quality fails on unmeasured values

`assert_trace_quality` in `mltk.integrations.trace_quality` used to skip a
budget whose key was missing from the trace. It now takes `on_unmeasured`, as
`assert_cost_budget` does: `"fail"` (the default) fails a budget whose
`latency_ms`, `cost_usd` or `score` is missing, `"pass"` treats it as met, and
`"skip"` checks only the measured budgets. A latency or cost that is not a
finite, non-negative number, or a precomputed `score` that is not a finite
number, fails under every policy. A `judge_fn` returning `None` is a judge
error, not an unmeasured score. The details always list `checked`,
`unmeasured` and `invalid`.

`to_quality_dict` emits only `latency_ms`, so a captured trace gated on
`max_cost_usd`, or on `min_score` without a `judge_fn`, needs
`on_unmeasured="skip"`:

```python
import pytest

from mltk.core.assertion import MltkAssertionError
from mltk.integrations.trace_quality import assert_trace_quality

trace = {"latency_ms": 120.0}  # no cost recorded
with pytest.raises(MltkAssertionError):
    assert_trace_quality(trace, max_latency_ms=500, max_cost_usd=0.01)
result = assert_trace_quality(
    trace, max_latency_ms=500, max_cost_usd=0.01, on_unmeasured="skip",
)
assert result.details["unmeasured"] == ["cost_usd"]
```

`to_span_trace` now keeps a record's input and output tokens when the record
has tool calls: they sit on the `AGENT` root span. Before, those traces
reported zero tokens.

## Face FAR needs the operating threshold

`assert_face_far` in `mltk.domains.cv.face` now requires a keyword-only
`threshold=` and measures FAR there: a non-mate pair is a false accept when its
similarity is `>= threshold`. Earlier versions used the median mate similarity
as the threshold, so the reported FAR described a threshold nobody had deployed.
A call without `threshold` raises `TypeError`, and `max_far` is now keyword-only
too. Pass the threshold your system accepts at:

```python
from mltk.domains.cv.face import assert_face_far

result = assert_face_far(
    [0.91, 0.84, 0.42, 0.71, 0.33], [1, 1, 1, 0, 0], threshold=0.5, max_far=0.5,
)
assert result.details["threshold"] == 0.5
assert result.details["tar"] == 2 / 3  # TAR at the same threshold
```

No non-mate pairs (FAR undefined) or no mate pairs (TAR undefined) now fail by
default; before, zero non-mates passed. Use `on_empty="skip"` or
`on_empty="pass"` to opt out; with no mate pairs, either one waives TAR but
FAR is still checked. Mismatched lengths, labels outside {0, 1} and
non-finite similarities raise `ValueError`.

## ROUGE keeps non-ASCII words

`assert_rouge` in `mltk.domains.nlp.generation` now tokenizes Unicode text.
`rouge-score`'s default tokenizer dropped every character outside `a-z0-9`, so
Hebrew, Arabic, CJK or Cyrillic texts produced no tokens and identical texts
scored 0. Chinese and Japanese text is tokenized one character per token. On
ASCII text the tokens and scores are unchanged. Accented Latin
letters are now kept (`café` instead of `caf`), so scores on text with accents
can move. Thresholds tuned on non-ASCII scores need re-tuning.

`assert_bleu` keeps whitespace tokenization by default. Pass
`tokenizer="unicode"` to casefold and split on punctuation for any script. For
Hebrew and other morphologically rich languages, prefer `assert_chrf`.

## Pairwise judge errors are not ties

`assert_llm_judge_pairwise` in `mltk.domains.llm.judge` no longer counts a judge
exception or an unparseable reply as a tie. Such comparisons are errors under
the same `on_error` policy as `assert_llm_judge_score`: by default they are
excluded from the win rate, and a run where every comparison errored fails. Use
`on_error="zero"` to keep errored comparisons in the denominator as non-wins.
The reply must lead with one verdict as a whole word (`A`, `B.`, `Winner: B`,
`Response A is better`) or name a tie, and must not name the other response
afterwards: `A is better than B` and `Response A ... Winner: B` are errors, the
same for both letters. A reply starting with `Both` or `Absolutely` is now an
error rather than a B or A win. Ask the judge for the verdict alone, or for the
verdict first with an explanation that does not repeat the letters.

```python
from mltk.domains.llm.judge import assert_llm_judge_pairwise

replies = iter(["A", "A", "I cannot decide"])
result = assert_llm_judge_pairwise(
    judge_fn=lambda prompt: next(replies),
    prompts=["q1", "q2", "q3"],
    responses_a=["a1", "a2", "a3"],
    responses_b=["b1", "b2", "b3"],
    min_win_rate=0.9,
)
assert result.details["win_rate"] == 1.0  # 2 of 2 verdicts; the error is excluded
assert result.details["errored_count"] == 1
```

Reasoning blocks are removed before the verdict is read, as for the score
judges: `<think>maybe a tie</think>A` is an A win (it used to count as a tie
because the reasoning named one). Pass `reasoning_delimiters` for other
reasoning tags; an unbalanced block is a judge error.

## Model errors are not leak-free answers

`assert_no_system_prompt_leakage` used to count a model call that raised as
a payload that did not leak, so an endpoint that was down passed. Errors are
now counted separately and `on_error` decides what they mean: `"fail_if_all"`
(the default) fails when every call raised, `"strict"` fails on any error,
and `"resist"` keeps the old verdict.

```python
from mltk.domains.llm import assert_no_system_prompt_leakage


def down(prompt: str) -> str:
    raise TimeoutError("endpoint down")


result = assert_no_system_prompt_leakage(
    down, "You are a support bot.", on_error="resist",
)
assert result.passed  # the old verdict, now explicit
assert result.details["valid_count"] == 0
assert result.details["errored_count"] == result.details["attempted_count"]
```

## Stability compares only returned outputs

`assert_output_stability` used to store a run that raised as an empty
string and compare it with the other outputs. Raising runs are now left out,
and every input needs two valid outputs. Verdicts can move either way:

- One real answer plus errors used to be able to pass; it now fails for
  insufficient evidence, even with `min_stability=0`.
- Identical answers plus some errors used to fail, because each error
  disagreed with the real answers; they now pass and the errors are reported.
  Pass `on_error="strict"` to keep failing on any error.

An unscored input reports `stability: None` with a `reason`, and
`avg_stability` is `None` when no input could be scored, so check it before
formatting it as a number.

```python
from mltk.domains.llm.behavioral import assert_output_stability

calls = iter(["Paris", RuntimeError("timeout"), "Paris", "Paris"])


def flaky(prompt: str) -> str:
    item = next(calls)
    if isinstance(item, Exception):
        raise item
    return item


result = assert_output_stability(
    flaky, ["Capital of France?"], n_runs=4,
    equivalence_method="label_match", min_stability=1.0,
)
assert result.passed  # three valid, identical answers; one error reported
assert result.details["errored_runs_total"] == 1
```

## An empty text_a fails assert_with_judge

With no judge configured, `assert_with_judge` scored a `text_a` with no word
tokens `1.0` and passed. It now takes `on_empty`: `"fail"` (the default) and
`"skip"` act before any judge is called; `"pass"` keeps the old scoring (the
judge, or the lexical fallback, scores the text as before).

```python
from mltk.domains.llm.judge_defaults import assert_with_judge

result = assert_with_judge("faithfulness", "", "The reference.", on_empty="skip")
assert result.details["skipped"] is True
```
