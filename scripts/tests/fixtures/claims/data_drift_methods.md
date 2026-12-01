| Method | Best for | Strengths | Weaknesses |
|--------|----------|-----------|------------|
| **KS** | Continuous numeric | Non-parametric, no binning needed | Only univariate |
| **PSI** | Production monitoring | Industry standard, interpretable buckets | Sensitive to binning |
| **KL** | Information theory | Captures distributional shape | Asymmetric, undefined if P(x)=0 |
| **Chi2** | Categorical features | Handles discrete values natively | Needs sufficient samples per category |
| **JS** | Categorical (Evidently default) | Symmetric, bounded [0,1], handles zeros better than KL | Requires binning for continuous data |
| **Wasserstein** | Large numeric samples (n>1000) | Proportional to actual shift magnitude, Evidently default for numeric | Requires scipy, slower than KS |
| **Auto** | General-purpose | No method choice needed, picks best for your data | Less control over which test is used |
