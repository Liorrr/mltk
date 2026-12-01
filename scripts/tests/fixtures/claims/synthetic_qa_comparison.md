## Competitive Comparison

| Feature | mltk | RAGAS | DeepEval | Giskard |
|---------|:----:|:-----:|:--------:|:-------:|
| Zero-dep template mode | **Yes** | No | No | No |
| LLM coupling | `Callable[[str], str]` | `LangchainLLMWrapper` | `DeepEvalBaseLLM` subclass | Giskard LLM client |
| Out-of-scope questions (OSS) | **Yes** | No | No | Weak |
| pytest-native output | **Yes** | No | No | No |
| Direct assertion integration | **Yes** | No | No | No |
| Quality filter | Two-stage, 1 retry | Implicit | Two-stage, 3 retries | Implicit |
| Default chunk size | 512 words | 1000 tokens | 1024 tokens | Unspecified |
| Multi-hop questions | Yes | Yes | Yes (evolution) | Yes |
| Counterfactual questions | Yes | No | Yes (evolution) | No |
| Conversational goldens | **Yes (S77)** | No (v0.2.x) | Yes (2025) | Yes |
| Distracting questions (OSS) | **Yes (S77)** | No | No | No |

**Zero-dep template mode** is mltk's strongest
differentiator. All three competitors require an LLM API
call to generate anything. A CI pipeline that cannot
afford API calls or cannot reach external services gets
