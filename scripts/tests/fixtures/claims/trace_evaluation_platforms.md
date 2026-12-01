### mltk's differentiator

Every major observability platform (Phoenix, Langfuse, Datadog, Braintrust)
has converged on span-granular evaluation as of 2026. What they all lack is
**pytest-native span assertions** — tests that run in your CI pipeline,
fail builds, and require no running observability server. mltk fills this
gap with four composable assertions that work directly against the
`SpanTrace` data model.

| Platform | Span eval anchor | pytest-native? | Self-hosted? |
|----------|-----------------|:--------------:|:------------:|
| mltk | `Span` dataclass | YES | YES |
| Arize Phoenix | `span_id` (SpanEvaluations) | NO | YES |
| Langfuse | `observation_id` + `trace_id` | NO | YES |
| Datadog LLM Obs | `span_id` via `export_span()` | NO | NO |
| Braintrust | `span_id` + scope config | NO | NO |

