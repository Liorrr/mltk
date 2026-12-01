### Batch performance

For large evaluation sets (100+ pairs), `embedding` is
significantly faster than `nli` because embedding models
encode all texts in a single batch, while cross-encoder NLI
evaluates each pair individually.

| Pairs | `lexical` | `embedding` | `nli` | `llm` |
|-------|-----------|-------------|-------|-------|
| 10 | <1ms | ~50ms | ~5s | ~30s |
| 100 | <1ms | ~200ms | ~50s | ~5min |
| 1000 | ~5ms | ~1.5s | ~8min | ~1hr |
