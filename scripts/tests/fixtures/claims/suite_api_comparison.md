### vs Evidently TestSuite

| Feature | mltk MltkSuite | Evidently TestSuite |
|---------|----------------|---------------------|
| Scope | Any mltk assertion (121+ built-in) | Evidently's own test presets |
| Dependencies | Zero (pure Python core) | pandas, scipy, plotly |
| Export | JSON, HTML, JUnit XML | JSON, HTML |
| CI integration | JUnit XML native | Requires custom parsing |
| Custom assertions | Any function returning TestResult | Must use Evidently's test classes |
| Method chaining | Yes | Yes |

mltk's approach is lighter: any function that returns `TestResult` (or raises `MltkAssertionError`) works. No need to learn a test-class hierarchy.

### vs Great Expectations Suite

| Feature | mltk MltkSuite | Great Expectations Suite |
|---------|----------------|--------------------------|
| Setup | `MltkSuite("name")` | Requires data context, datasource, checkpoint |
| Learning curve | 3 methods: add, run, to_json | Dozens of concepts (expectations, validators, stores) |
| Assertion count | 121+ mltk assertions | 300+ expectations |
| Export | JSON, HTML, JUnit XML | JSON (Data Docs for HTML) |
| Overhead | Milliseconds | Seconds (heavier validation engine) |
