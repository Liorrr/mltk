### DeepEval: LLM-as-Judge

DeepEval (8.6K GitHub stars) shipped the first
MCP-specific metrics in early 2025. Their approach
centers on two LLM-as-Judge metrics:

```python
# DeepEval's approach -- requires GPT-4o
from deepeval.metrics import MCPUseMetric

metric = MCPUseMetric(threshold=0.7)
# Sends the trace to GPT-4o for scoring
```

The LLM judge decides whether the agent "used MCP
tools appropriately." This is expensive (~$0.03 per
evaluation), non-deterministic (different runs give
different scores), requires network access (cannot run
in air-gapped CI), and cannot validate structural
correctness (the judge does not check JSON Schema).

**Citation:** DeepEval MCP docs (docs.confident-ai.com/
