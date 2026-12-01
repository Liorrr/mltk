---

## Competitor Comparison

mltk's dataset registry is inspired by and compared against the major
versioning tools in the field:

| Feature | DVC | HF Datasets | lm-eval-harness | MLflow | **mltk** |
|---------|-----|-------------|----------------|--------|--------|
| Semantic versioning | Via Git tags | `revision=` (Git tags) | No (YAML-per-task) | No | **Yes (semver)** |
| Content fingerprint | MD5 per file | SHA-256 (auto on push) | No | Digest per run | **Yes (SHA-256)** |
| Dataset card / metadata | README.md (optional) | Mandatory YAML | Task YAML (partial) | No | **Yes (DatasetCard)** |
| Structural diff | No built-in | No built-in | No | No | **Yes (DatasetDiff)** |
| Quality gates | No | No | No | No | **Yes (assert_dataset_quality)** |
| Pytest-native | No | No | No | No | **Yes** |
| Zero external dependencies | No (DVC CLI + remote) | No (HF Hub) | No (HF Hub) | No (MLflow server) | **Yes** |
| Cloud account required | Optional (for remotes) | Optional | No | Optional | **No** |
| Per-category coverage check | No | No | No | No | **Yes** |
| Duplicate detection | No | No | No | No | **Yes** |
