**Batch Inserts** — `save_run()` uses `executemany()` for result rows, which is significantly faster than per-row `execute()` for large test suites.
