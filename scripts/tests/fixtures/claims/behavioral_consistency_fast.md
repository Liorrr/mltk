1. **Zero dependencies.** Works on any machine, any CI
   runner, any Docker image. No GPU, no model download.
2. **Deterministic.** Same inputs always produce the same
   score. No model loading variance.
3. **Fast.** Instant computation. No 14ms-per-pair
   embedding overhead, no 500ms-per-pair NLI overhead.
