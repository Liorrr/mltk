
```bash
# Fast CI gate — no LLM calls, runs in milliseconds
pytest tests/test_rag_pipeline.py -m "not llm_judge" -q
