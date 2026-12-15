# Meta Faiss `IndexIVFRaBitQ` Adapter & Benchmark (`adapters/faiss/`)

Evaluates Meta **Faiss** (`IndexIVFRaBitQ` / `IndexIVFRaBitQFastScan` + `IndexRefineFlat`) head-to-head against **Cone-RaBitQ** (`cone_axis` $`\alpha^{\ast}`$ projection + `spherical_wilson` adaptive branch-and-bound pruning) sharing the **exact same** Faiss coarse quantizer (`faiss.IndexFlat` centroids and cluster routing).

## What This Measures

1. **Fixed `k_factor` over-fetching vs. adaptive Spherical–Wilson pruning:** Faiss `IndexRefineFlat` hydrates a fixed multiple `k_factor * k` candidates per query regardless of query difficulty. Plugging `spherical_wilson` lower/upper bounds on top of the exact same coarse IVF routing adapts the rerank count per query while preserving high Recall@10.
2. **Fixed $\alpha = 1$ vs. $`\alpha^{\ast}`$ cone-axis projection under modality gap:** Faiss `IndexIVFRaBitQ` uses fixed `by_residual = True` ($\alpha = 1$). On cross-modal / out-of-cone queries ($`2\langle \mathbf{q}, \mathbf{c}_k \rangle < \|\mathbf{c}_k\|^2`$), $`\alpha^{\ast}`$ strictly reduces Stage-1 RMSE and rerank work.

## Running in WSL2 / Linux

```bash
python adapters/faiss/bench_faiss_ivf_rabitq.py \
  --data data/gist_1000k/base.f32 --queries data/gist_1000k/query.f32 \
  --centroids data/gist_1000k/centroids.f32 --assign data/gist_1000k/assign.u32 \
  --gt data/gist_1000k/gt.u32 --n 1000000 --nq 1000 --dim 960 --clusters 1024 \
  --metric l2 --k 10 --nprobes 32,64 --k-factors 2,4,8,16,32,64 --out out/faiss_gist.json
```
