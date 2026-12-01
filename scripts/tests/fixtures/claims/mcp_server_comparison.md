## Competitor Comparison

No other ML testing toolkit currently exposes an MCP server. The landscape
as of April 2026:

| Toolkit | MCP Server | Agent-native output | `suggested_next_step` |
|---------|-----------|---------------------|-----------------------|
| **mltk** | Yes (v0.9.0) | Yes (JSON) | Yes |
| DeepEval | No | No | No |
| Evidently AI | No | No | No |
| Great Expectations | No | No | No |
| Weights & Biases Weave | No | No | No |
| Ragas | No | No | No |

The absence of MCP support in competing frameworks means agents using those
libraries must write Python scripts, parse unstructured output, and manage
