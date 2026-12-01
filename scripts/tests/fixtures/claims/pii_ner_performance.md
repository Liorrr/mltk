- **You just want everything caught**: `hybrid`. The
  performance cost of NER is the dominant factor anyway
  -- regex adds negligible overhead on top.

---

## Performance Characteristics

Approximate timings per text cell. Actual numbers depend
on text length, hardware, and model caching.

| Method | Per-text latency | First-call overhead | Dependencies |
|--------|-----------------|---------------------|--------------|
| `regex` | ~1ms | None | None |
| `ner` | ~50-100ms | ~5-10s (spaCy model download) | `presidio-analyzer`, `spacy` |
| `gliner` | ~100-200ms | ~5-10s (transformer download) | `gliner` |
| `hybrid` | ~100-150ms | ~5-10s (spaCy model download) | `presidio-analyzer`, `spacy` |

### Batch scaling

| Texts | `regex` | `ner` | `gliner` | `hybrid` |
|-------|---------|-------|----------|----------|
| 10 | <10ms | ~0.5-1s | ~1-2s | ~1-1.5s |
| 100 | ~100ms | ~5-10s | ~10-20s | ~10-15s |
| 1,000 | ~1s | ~50-100s | ~100-200s | ~100-150s |
| 10,000 | ~10s | ~8-17min | ~17-33min | ~17-25min |

