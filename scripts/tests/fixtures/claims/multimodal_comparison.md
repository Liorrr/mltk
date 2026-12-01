## Competitive Comparison

| Capability | mltk | DeepEval | Promptfoo | Inspect AI | Giskard |
|-----------|------|----------|-----------|------------|---------|
| Pytest-native multimodal | **Yes** | No (custom runner) | No | No | No |
| LLM-judge assertions | **4** | 7 (GPT-4V only) | 0 | 0 | 0 |
| VQA accuracy assertion | **Yes (first-mover)** | No | No | No | No |
| Numerical CLIPScore | **Yes (v0.9.0)** | No | No | No | No |
| SSIM edit preservation | **Yes (v0.9.0)** | No | No | No | No |
| POPE hallucination probe | **Yes (v0.9.0)** | No | No | No | No |
| OCR accuracy (CER/WER) | **Yes (v0.9.0)** | No | No | No | No |
| NSFW safety gate | Planned | No | No | No | No |
| Zero-dep path | **Yes** | No | No | No | No |
| Offline / air-gapped | **Yes (text judge path)** | No | No | No | No |

**The gap DeepEval cannot close:** All 7 DeepEval
multimodal metrics require GPT-4V -- they are expensive,
require an OpenAI API key in CI, and cannot run in
air-gapped or cost-constrained environments. DeepEval has
no numerical metrics: no CLIPScore, no SSIM, no POPE. The
numerical path is mltk's first-mover differentiator.

**The gap no other tool has:** `assert_vqa_accuracy` is
the first pytest-native VQA accuracy assertion. No
existing open-source testing tool exposes VQA pass/fail
as a CI assertion.

