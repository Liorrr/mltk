
**The competitor gap.** DeepEval provides 7 multimodal
metrics, all using LLM-as-Judge (GPT-4V required). No
open-source tool provides a pytest-native VQA accuracy
assertion. No competitor provides CLIPScore,
edit-preservation SSIM, or POPE-style object hallucination
probing as CI assertions. mltk v0.8.0 establishes the
LLM-judge path; v0.9.0 delivers the differentiated
numerical path that DeepEval entirely lacks.
