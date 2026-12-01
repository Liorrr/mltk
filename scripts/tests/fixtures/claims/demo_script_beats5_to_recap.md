
#### AFTER (takeaway, 15 sec)
> "56 attacks in under a second. This is your security gate before deployment. All built-in, all pytest-native. No external attack tools needed."

#### Transition
> "Let's see the full picture."

---

### Beat 6: "The Full Picture" (~1 min)

#### BEFORE running (5 sec)
*Beat 6 starts automatically. Let the summary box render.*

#### WHILE it runs
- Point at each line of the summary box:
  - "4 issues found." (pause)
  - "8 tests passed, 4 failed." (pause)
  - "56 security checks." (pause)
  - Point at total time: "All of this in under a second."

#### AFTER (the close, 30 sec)
> "245 assertions. One pip install. Native pytest. You don't learn a new tool -- you write `assert_paraphrase_invariance` the same way you write `assert True`. It runs in CI, it runs locally, it runs in your existing test suite."

> "This is pytest for ML."

*Let the closing stars and `pip install mlspec[cli]` render. Pause. Let it land.*

---

## 4. Q&A Prep (Common Questions)

### "How does this compare to DeepEval / RAGAS / Promptfoo?"

> "They're LLM-only tools. DeepEval has ~50 LLM metrics, Promptfoo has prompt evaluation with 135 plugins. Both are strong in their lane. But they don't do data quality, drift detection, training bug detection, fairness testing, or compliance frameworks. mltk covers the full ML lifecycle -- 245 assertions from data ingestion to production monitoring. Plus we have 6 behavioral consistency assertions that nobody else ships. And our core has only 2 dependencies -- numpy and pandas. DeepEval requires an LLM for most assertions; mltk works offline by default."

### "Can I use this with my existing pytest suite?"

> "Yes, that's the point. It's a pytest plugin. `pip install mlspec` and it auto-registers. Your existing `conftest.py`, fixtures, markers, CI pipeline -- everything works. You just add `from mltk.data import assert_no_nulls` and write tests like you normally do. No new CLI to learn, no separate dashboard to check."

### "What about performance overhead?"

> "The demo you just saw ran 12 tests including 56 security payloads in under a second. For drift detection and BERTScore, we have a Rust backend via PyO3 that gives 10-100x speedup over pure Python. It falls back to scipy/numpy automatically if Rust isn't compiled. In CI, the overhead is negligible compared to model training time."

### "Is this open source? What's the license?"

> "Elastic License 2.0. Free for internal use — no usage limits, no telemetry. The repo is `Liorrr/mltk` on GitHub. Commercial licensing available for products built on top of it."

### "Does it work with LangChain / LlamaIndex?"

> "mltk is framework-agnostic. Any function that takes a string and returns a string works as a `model_fn`. So if you have a LangChain chain, wrap it: `def my_model(prompt): return chain.invoke(prompt)`. Same for LlamaIndex query engines. The RAG assertions work on any retriever output -- you provide the answer and context, mltk evaluates faithfulness and relevancy."

### "What about multimodal models / image generation?"

> "We have image-text alignment assertions today. Full multimodal evaluation -- text-to-image quality, image coherence, editing accuracy -- is on the roadmap. It's a 2-sprint effort. For now, LLM-as-Judge via `assert_llm_judge_score` can evaluate image outputs if you describe them to the judge."

### "How do I add this to my CI pipeline?"

> "Same as any pytest plugin. In your GitHub Actions YAML: `pip install mlspec[cli]`, then `pytest -m ml_data` for data tests, `pytest -m ml_model` for model tests. Add `--mltk-report` for an HTML report, `--mltk-export-json` for machine-readable results. We also have a GitHub App integration that posts results as PR comments."

---

## 5. Closing (1 min)

### Recap the 3 Differentiators (30 sec)
> "Three things to remember. First: **breadth**. 245 assertions covering the full ML lifecycle. No other tool does data quality AND model testing AND LLM evaluation AND security AND compliance in one package."

> "Second: **behavioral consistency**. 6 assertions that catch models memorizing phrasing instead of learning concepts. We're the first and only tool shipping this as pytest assertions."

> "Third: **red team plus multimodal, zero dependencies**. 56 attack payloads built in, encoding mutations, OWASP mapping -- all running offline with no external APIs. No other tool combines security scanning and evaluation testing in one pip install."

