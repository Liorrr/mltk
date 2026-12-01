## Two Modes

| Mode | When to use | Dependencies | Speed |
|------|-------------|-------------|-------|
| **Template** | CI/CD, smoke tests, deterministic fixtures | None (stdlib only) | Instant |
| **LLM** | Quality evals, diverse coverage, release testing | Any `str -> str` callable | ~1s/pair |

