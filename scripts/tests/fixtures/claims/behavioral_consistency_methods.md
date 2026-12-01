
| Method | What it does | Speed | Catches |
|--------|-------------|-------|---------|
| `"token_f1"` | Token-level F1 overlap | instant | Keyword matches |
| `"embedding"` | Cosine similarity via sentence-transformers | ~14ms/pair | Synonyms, paraphrases |
| `"entailment"` | Bidirectional NLI entailment | ~500ms/pair | Contradictions |
| `"judge"` | Your custom LLM-as-Judge function | ~2-5s/pair | Nuance, subjective quality |
| `"auto"` | Cosine first, NLI for ambiguous zone | varies | Auto-selects |
| `"label_match"` | Exact string match after normalization | instant | Classification tasks |
