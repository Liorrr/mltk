## Rust Acceleration

Optional Rust backend for 10-100x speedup on drift detection (KS test, PSI). Falls back to scipy/numpy automatically.

## Comparison

| Feature | Great Expectations | Deepchecks | Evidently | DeepEval | Giskard | Arize Phoenix | **mltk** |
|---|---|---|---|---|---|---|---|
| Data validation | Yes | Yes | Limited | No | Yes | No | **Yes** |
| Model testing | No | Yes | Limited | No | Yes (tabular) | No | **Yes** |
| Drift detection | No | Yes | Yes | No | No | No | **Yes (Rust)** |
| Streaming drift | No | No | No | No | No | No | **Yes (ADWIN/CUSUM)** |
| Bias/fairness | No | No | No | No | Yes | No | **Yes** |
| Inference testing | No | No | No | No | No | No | **Yes** |
| pytest native | No | No | No | Yes | Yes | No | **Yes** |
| CLI | Yes | No | No | Yes | Yes | Yes | **Yes** |
| Domain kits | No | Partial | No | No | No | No | **Yes** |
| ML Test Score | No | No | No | No | No | No | **Yes** |
| Rust acceleration | No | No | No | No | No | No | **Yes** |
| YAML test defs | No | No | No | No | No | No | **Yes** |
| Compliance frameworks | No | No | No | No | No | No | **Yes (7 built in, plus custom)** |
| Training bug detection | No | No | No | No | No | No | **Yes** |
| Conformal prediction | No | No | No | No | No | No | **Yes** |
| Composable TestSuite | No | No | No | No | No | No | **Yes** |
| Code Generation | No | No | No | No | No | No | **Yes (4 assertions)** |
| LLM evaluation | No | Yes (LLM-only) | No | **Yes (50+ metrics)** | Yes (OWASP scanner) | **Yes (tracing)** | **Yes (245 assertions)** |
| Behavioral consistency | No | No | No | No | No | No | **Yes (6 assertions + generator)** |
| NER PII detection | No | No | No | No | No | No | **Yes (4 methods)** |
| Agent trace testing | No | No | No | Yes (basic) | No | Yes (tracing) | **Yes (9 assertions)** |
| Multi-agent testing | No | No | No | No | No | No | **Yes** |
| Synthetic data validation | No | No | No | No | No | No | **Yes (4 assertions)** |
| Safety taxonomy | No | No | No | Yes (red-teaming) | Yes (OWASP) | No | **Yes (per-category)** |
| LLM observability | No | No | No | No | No | **Yes** | No |
| OWASP LLM scanning | No | No | No | No | **Yes** | No | **Yes** |
| License | Elastic | AGPL | Apache 2.0 | Apache 2.0 | Apache 2.0 | Elastic | **Elastic 2.0** |
| Core deps | Heavy | Heavy | Medium | Heavy (LLM) | Heavy | Heavy | **2 (numpy, pandas)** |
