## Competitive Comparison

| Capability | mltk | Promptfoo | Giskard GOAT | PyRIT | Garak |
|-----------|------|-----------|--------------|-------|-------|
| Static payload catalog | 55 / 7 categories | 135 plugins (dynamic) | ~50 probes | 100+ | 3,000+ (auto) |
| Multi-turn attacks | **Yes** | Yes (strategy plugins) | Yes (GOAT) | Yes (Crescendo) | No |
| Encoding mutations | **440+ (automated)** | Partial | No | Partial | Yes |
| Pytest-native assertions | **Yes** | No (CLI only) | No | No | No |
| Zero-dep base | **Yes** | No (requires LLM API) | No | No | No |
| LLM-as-attacker | **Yes (opt-in)** | Yes (required) | Yes (required) | Yes (required) | No |
| OWASP LLM mapping | **LLM01/02/06/07** | Yes (partial) | Yes (partial) | No | Partial |
| CI-safe (deterministic) | **Yes (base mode)** | No | No | No | Yes |
| Version comparison | **Yes** | No | No | No | No |
| First-mover | **pytest multi-turn** | YAML attack catalog | GOAT autonomous | Crescendo | Auto-generation |

**The gap Promptfoo cannot close:** Promptfoo runs as
a standalone CLI; attacks cannot be embedded as pytest
assertions in a standard CI test suite. Results are
HTML/JSON reports, not `TestResult` objects with
assertion semantics.

**The gap Giskard cannot close:** Giskard GOAT requires
their platform and an external LLM for every run. There
is no zero-dependency mode and no pytest-native output.

**mltk's unique position:** The only tool where
`assert_red_team_resilient` is a first-class test
assertion in CI -- embeddable, offline-capable, multi-
turn, and OWASP-mapped.
