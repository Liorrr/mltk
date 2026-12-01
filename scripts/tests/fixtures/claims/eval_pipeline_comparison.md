
## Comparison with Competitors

mltk's eval pipeline is inspired by and compared against the major
frameworks in the field:

| Feature | Inspect AI | Braintrust | LangSmith | HELM | DeepEval | **mltk** |
|---------|-----------|-----------|-----------|------|---------|--------|
| Solver/scorer separation | Yes (async) | Partial | Partial | Yes | No | **Yes** |
| Pytest-native integration | No | No | No | No | No | **Yes** |
| Zero external dependencies | No | No | No | No | No | **Yes** |
| Provider-agnostic model call | Yes | Yes | Yes | Yes | Yes | **Yes** |
| Multi-scorer per task | Yes | Yes | Yes | Yes | Yes | **Yes** |
| Built-in LLM-as-judge | Yes | Yes | Yes | No | Yes | **Yes** |
| Pipeline short-circuiting | Yes | No | No | No | No | **Yes** |
| CSV/JSON dataset loading | Yes | Yes | Yes | Yes | Yes | **Yes** |
| Cloud platform required | No | Optional | Optional | No | Optional | **No** |
| Separate CLI/server | Yes | Yes | Yes | Yes | Optional | **No** |

### What mltk uniquely adds

**pytest-native** — No other framework integrates with pytest as a first
class citizen. `task.to_test_result()` produces a `TestResult` that
participates in `MltkSuite`, generates JUnit XML, and raises
`MltkAssertionError` exactly like all other mltk assertions. Eval results
live in the same output as data quality tests and model performance tests.

**Zero dependencies** — Inspect AI requires `inspect_ai` (13+ transitive
dependencies including `rich`, `click`, `pydantic`, async runtimes).
Braintrust and LangSmith require cloud accounts. mltk's eval pipeline uses
