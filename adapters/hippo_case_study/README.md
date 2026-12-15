# Multi-Cone Local RAG Case Study (`adapters/hippo_case_study/`)

Strictly **read-only** (`?mode=ro`, zero SQLite mutations) empirical evaluation of **Cone-RaBitQ** on real multi-domain `embeddinggemma-2` (`768d`) SQLite cones.

## What This Evaluates

1. **Real Anisotropy & Theorem 2 ($`\alpha^{\ast}`$ Dominance):** Measures per-cone centroid norm $`m_k = \|\boldsymbol{\mu}_k\|`$ across domain cones and compares Stage-1 raw-cosine RMSE/MSE for $\alpha = 0$ (single-sided), $\alpha = 1$ (IVF double-sided), and $`\alpha^{\ast}`$ (cone-axis orthogonal projection) on both **in-cone** queries and **cross-domain / out-of-cone** queries ($2\langle \mathbf{q}, \boldsymbol{\mu}_k \rangle < m_k^2$).
2. **Theorem 1 + Progressive `1+1` Plane-1 Pruning (`mode = vector`):** Measures Recall@10 and exact raw-vector hydration count for 1-bit + Spherical–Wilson and `1+1` Plane-1 + Spherical–Wilson vs. Gao & Long's linear bound.
3. **Theorem 3 Pythagorean Sub-Cone Splitting:** Evaluates 2-way and 4-way spherical k-means sub-cone splitting on a large multi-topic cone, verifying exact match between empirical residual variance drop and $`\Delta B_{\text{cones}} = \sum_j w_j \|\boldsymbol{\mu}_j - \boldsymbol{\mu}_k\|^2`$.
4. **Honest Falsified Regime (`K = 200` Flat Hybrid Shortlist):** Explicitly demonstrates why Wilson B&B over-hydrates when `K` is large (`K = 200` for flat RRF hybrid pools where 1-bit RaBitQ already saturates recall), motivating the production rule that restricts Wilson B&B to small-$`K`$ `vector` and graph-PPR regimes.

## Running

```powershell
uv run python adapters/hippo_case_study/bench_multicone_rag.py `
  --index-dir "$env:LOCALAPPDATA\hippo\indexes" `
  --out out/rag_case_study.json
```
