## Competitor Comparison

| Feature | mltk | Arize Phoenix | Langfuse | Datadog LLM Obs | Braintrust |
|---------|:----:|:-------------:|:--------:|:---------------:|:----------:|
| pytest-native assertions | YES | NO | NO | NO | NO |
| No server required | YES | Optional | Optional | NO (SaaS) | NO (SaaS) |
| Span kind filtering | YES | YES | YES | YES | YES |
| Per-span judge scoring | YES | YES | YES | YES | YES |
| Latency gates in CI | YES | NO | NO | NO | NO |
| Cost gates in CI | YES | NO | NO | NO | NO |
| Structural (sequence) validation | YES | NO | NO | NO | NO |
| Tree navigation API | YES | NO | NO | NO | NO |
| Open source / self-hosted | YES | YES | YES | NO | NO |
| OpenInference span kinds | YES | YES | partial | NO | partial |
| Phoenix adapter | YES | — | N/A | N/A | N/A |
| Langfuse adapter | YES | N/A | — | N/A | N/A |

**Key differentiation:** mltk is the only library that provides span-level
assertions as first-class pytest constructs. All other platforms require a
running service, an async evaluation pipeline, or a SaaS account. mltk
span assertions run in 0 ms with zero infrastructure, making them suitable
for unit-test-speed CI gates.
