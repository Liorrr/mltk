## Comparison: mltk vs DeepEval

| Aspect | DeepEval | mltk |
|--------|----------|------|
| **LLM dependency** | Built-in OpenAI calls, requires API key at test time | `judge_fn` callable -- you own the LLM call |
| **Provider support** | OpenAI-first, others via config | Any provider via callable pattern |
| **Cost control** | Framework controls batching/caching | User controls everything |
| **Offline testing** | Requires real LLM or mock setup | Mock with `lambda: 4.0` -- zero infra |
| **Criteria** | Fixed metric classes (GEval, Faithfulness) | Open rubric strings -- any criterion |
| **CI/CD friendly** | Needs API key in CI secrets | Mock judge for free CI; real judge for staging |
| **Pairwise** | Not built-in (comparison not a first-class metric) | First-class `assert_llm_judge_pairwise` |
