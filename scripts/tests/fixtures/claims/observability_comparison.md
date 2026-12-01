
## Competitive Comparison

mltk assertions as evaluators vs native platform evaluators:

| Dimension | Phoenix native evals | Langfuse scoring | mltk adapters |
|-----------|---------------------|-----------------|---------------|
| **LLM dependency** | Built-in LLM classifiers (OpenAI) | Manual score posting (any method) | `judge_fn` callable -- any backend |
| **Offline / air-gapped** | Requires LLM API | Manual (no API needed for scoring) | Lexical/embedding fallbacks work offline |
| **Assertion breadth** | LLM quality metrics (relevance, hallucination) | None built-in -- you post scores | 200+ assertions: drift, bias, schema, latency, LLM quality |
| **pytest native** | Not pytest-aware | Not pytest-aware | First-class pytest plugin |
| **CI/CD gate** | Custom post-processing needed | Custom post-processing needed | `assert_trace_quality` is a single pytest assert |
| **Vendor neutral** | Phoenix-specific | Langfuse-specific | Same assertion code works with any backend |
| **Self-hosted** | YES (local `px.launch_app()`) | YES (Docker) | YES (no SaaS dependency) |
