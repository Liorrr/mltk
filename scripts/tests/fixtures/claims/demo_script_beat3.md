> "Data bugs are one thing. Behavioral bugs are another. This next one is our first-mover feature."

---

### Beat 3: "Behavioral Consistency" (~3 min) -- THE WOW MOMENT

#### BEFORE running (30 sec)
> "Behavioral consistency testing. **No other tool ships this as pytest assertions.** Not DeepEval, not Promptfoo, not Giskard. Nobody."

> "Here's the research: NAACL 2025 showed that simply rephrasing a question can swing model accuracy by 10%. Same question, different words, completely different answer. That's a production bug, and nobody tests for it."

*Beat 3 starts automatically.*

#### WHILE it runs -- SLOW DOWN, THIS IS THE PEAK

**Paraphrase invariance section:**
- When the four paraphrases and their outputs print, read them aloud:
> "Same question, four phrasings. 'What caused WW2?' 'Summarize the causes of World War 2.' 'What led to the second world war?' 'Explain the origins of WW2.'"

- **Point at the DIVERGENT output.** Raise your voice slightly:
> "Three of them give the right answer. But 'What led to the second world war' -- same question, different phrasing -- returns 'It started in 1939.' **Completely different answer.** The model memorized phrasing, not concepts."

- Point at the worst pair score: "Worst pair score: 0.00. Zero overlap. That's not a marginal failure. That's a catastrophic inconsistency."

**Output stability section:**
- "Same prompt, five runs. Run 3 adds ', FR' to the end. Stability drops below threshold."
- "In production, that means your users get different answers depending on when they ask."

#### AFTER (takeaway, 20 sec)
> "No other tool tests this. You write `assert_paraphrase_invariance`, push to CI, and every commit is checked for behavioral consistency. That's our first-mover advantage."
