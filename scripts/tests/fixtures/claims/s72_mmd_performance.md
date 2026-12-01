### Performance

- ~2-4 seconds for 500 samples, 200 permutations
- O(n^2) in sample count (kernel matrix computation)
- Subsampling keeps runtime bounded regardless of dataset
- Fixed seed (`rng = default_rng(42)`) for CI determinism
