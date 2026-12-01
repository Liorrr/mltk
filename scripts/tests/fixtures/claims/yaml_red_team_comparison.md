
## Comparison with Competitors

The YAML red team config was designed after analyzing every competing tool
that offers declarative security testing (R-81A, April 2026).

| Capability | mltk | Promptfoo | Giskard | DeepEval/DeepTeam | Garak |
|-----------|------|-----------|---------|-------------------|-------|
| YAML config for red teaming | Yes | Yes | No | No | Env-only |
| Per-category thresholds | **Yes (unique)** | No | No | No | No |
| Combined ML + security YAML | **Yes (unique)** | No | No | No | No |
| Pytest-native results | **Yes** | No | No | No | No |
| Zero external dependencies | **Yes** | No (needs LLM) | No | No | Yes |
| Custom payloads in YAML | Yes | Yes (`custom` plugin) | No | No | No |
| CI-safe (offline base mode) | **Yes** | No | No | No | Yes |
| Multi-turn attacks | Yes | Yes (strategies) | Yes (GOAT) | Yes | No |
| `purpose` field | Yes | Yes | Partial | No | No |

**The gap Promptfoo cannot close:** Promptfoo's `redteam.yaml` runs via
`promptfoo redteam run` — a separate CLI tool with no pytest integration.
Results are HTML/JSON reports. They cannot be embedded as `TestResult`
objects in a standard CI test suite alongside data quality tests.

**The gap Giskard cannot close:** Giskard has no YAML config at all.
Every scan is configured in Python code, and every scan requires an
