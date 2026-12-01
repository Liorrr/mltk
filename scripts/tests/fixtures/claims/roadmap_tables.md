
We believe transparency builds trust. Here's what we have, what we don't, and who does.

### Where mltk LEADS (no competitor matches)

| Capability | mltk | Nearest Competitor | Gap |
|-----------|:----:|-------------------|:---:|
| Behavioral consistency testing | **6 assertions + ParaphraseGenerator** | Nobody | Only provider |
| Multi-method dispatch (lexical→NLI→LLM) | **Unified API** | Promptfoo (partial) | Major |
| Full ML lifecycle coverage | **245 assertions** | Evidently (monitoring) + DeepEval (LLM) | Nobody covers all stages |
| Compliance test frameworks | **7 built in + custom** | Giskard (platform certs) | Major |
| Rust acceleration (PyO3) | **Yes** | Nobody | Only provider |
| Training bug detection | **P0-P2 coverage** | Nobody | Only provider |
| Model scanning + test generation | **8 scanners** | Giskard (reports only) | We generate committable pytest files |
| VS Code extension | **Test Inspector** | Nobody (ML testing) | Only provider |
| YAML test definitions | **All assertion types** | Promptfoo (LLM-only) | Full lifecycle |
| ParaphraseGenerator | **Built-in** | Nobody | Only provider |

### Where mltk TRAILS (competitors are ahead)

| Capability | mltk Status | Who Leads | Their Approach | Gap Size | Feasibility |
|-----------|-------------|-----------|---------------|:--------:|:-----------:|
| **Synthetic test data generation** | `SyntheticQAGenerator` (template + optional `llm_fn`); residual gap vs RAGAS KG / Evol-Instruct product depth | RAGAS, DeepEval, Giskard | Evolutionary Q/A generation from documents | Medium | residual polish |
| **Dynamic red teaming** | `RedTeamSession` + 55 catalog payloads + mutations + optional `llm_attacker`; not full adaptive agent parity | Giskard (autonomous agents), Promptfoo (135 plugins) | Multi-turn adversarial attack chains that adapt mid-conversation | Large | residual vs GOAT/plugin scale |
| **MCP evaluation metrics** | **5** MCP-specific assertions shipped (`assert_mcp_*`) | DeepEval (first mover) | MCPUseMetric, MCPTaskCompletionMetric | Small | residual metrics only |
| **Multimodal evaluation** | Image-text alignment only | DeepEval (5 metrics), Kolena | Text-to-image quality, editing, coherence, helpfulness | Medium | 2 sprints |
| **LLM observability** | Basic OTLP export | Arize Phoenix, Langfuse (star counts: re-measure before citing) | Real-time trace visualization, span debugging | Large | Integrate, not build |
| **JSON schema validation** | **Shipped (S96):** `assert_valid_json`, `assert_json_schema`, `assert_pydantic_schema` (regex `assert_output_format` remains complementary) | DeepEval, Promptfoo | JSON Schema, Pydantic model validation | Closed | — |
| **Cost/token tracking** | **Shipped (S96):** `mltk.cost` + `assert_cost_within` / `assert_token_usage` | Promptfoo, Arize Phoenix | Token counts, dollar costs, budget alerts | Closed | — |
| **Data quality (standalone)** | ML-focused assertions | Great Expectations | ExpectAI, data profiling, 300+ expectations | N/A | Different market |

### Neutral Comparisons

| Capability | mltk | Competitors | Notes |
|-----------|:----:|:----------:|-------|
| RAG evaluation | 5 assertions + method dispatch | RAGAS (~10), DeepEval (similar) | Competitive; our method dispatch is unique |
| Agent evaluation | 10 agentic assertions | DeepEval (agent metrics), RAGAS (3) | Competitive |
| LLM safety | Toxicity + hallucination + refusal + taxonomy | Giskard (red team), Promptfoo (vuln scan) | Different approach: we test, they attack |
| Drift detection | 7 univariate + streaming (ADWIN/CUSUM) | Evidently (20+ methods) | We lead on streaming; they lead on variety |
| pytest integration | Native plugin | DeepEval (native), others (none) | Tied with DeepEval |

