### Batch Inserts

`save_run()` uses `executemany()` for inserting result rows, which is significantly faster than individual `execute()` calls for large test suites.
