ROUGE (Recall-Oriented Understudy for Gisting Evaluation) is the traditional summarization metric. Here is how mltk's metrics relate:

| Aspect | ROUGE | mltk summarization |
|--------|-------|--------------------|
| **Approach** | N-gram overlap (ROUGE-1, ROUGE-2, ROUGE-L) | Token-set overlap (unigram) |
| **Dependencies** | Requires `rouge-score` or similar library | Pure Python, zero dependencies |
| **Speed** | Fast | Faster (set operations only) |
| **Reference needed?** | Yes (gold reference summary) | No (compares against source directly) |
| **Precision/Recall** | ROUGE-P, ROUGE-R, ROUGE-F | Coverage (recall), Faithfulness (precision) |
| **Compression** | Not measured | Built-in `assert_summary_compression` |
| **N-gram order** | Captures bigram/trigram patterns | Unigram only (simpler, less sensitive to phrasing) |
