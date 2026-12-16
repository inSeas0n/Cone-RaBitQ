# Cone-RaBitQ (`v3.0.0`) Benchmarks & Regime Boundaries

Companion benchmark reference to [`../README.md`](../README.md). Raw JSON artifacts live in [`../results/`](../results/) (`CC0-1.0`).

## Headline Benchmarks (`v3.0.0`, Quiescent Single-Thread AVX-512+GFNI & RTX 4070 Ti SUPER `sm_89`)

| Benchmark / Host | Baseline | **Cone-RaBitQ `v3.0.0`** | Measured Gain |
| :--- | :--- | :--- | :--- |
| **GIST-1M (`1M × 960d`, L2) IVF-64** (`97.36%` R@10) | `Cone-RaBitQ-1b`: `1,109 QPS` (`116.4 MiB`) · `SS-8D`: `1,804 QPS` | **`GFNI-Leech-Shape3-0.75b`: `1,887 QPS` (`88.9 MiB` L3-resident)** | **`#1 QPS overall` (`+70.2%` vs 1b) · `0.0000` LBviol** |
| **GIST-1M (`1M × 960d`, L2) IVF-128** (`99.56%` R@10) | `SS-8D-1.0b`: `1,046 QPS` (`531.9` rer) · `1b`: `783 QPS` (`1,775` rer) | **`Progressive-2xGolay`: `1,183 QPS` (`487.3` rer, `59.2 MiB` S1)** · **`GFNI-2xGolay`: `453.4` rer** | **`+13.0%` QPS vs `SS-8D` · `-74.5%` reranks vs 1b** |
| **OpenAI-1536d (`100K × 1536d`) IVF-16/64** | `Cone-RaBitQ-1b`: `9,559 / 5,319 QPS` (`224 / 238` rer) | **`GFNI-2xGolay`: `11,493 QPS` (`135 / 140` rer)** · **`Prog-2xGolay`: `6,317 QPS` @ np=64** | **`-41%` reranks (lowest of 10) · `4.5 µs` LUT build** |
| **RTX 4070 Ti SUPER (`sm_89`) Cold-L2 — GIST-1M** | `FP16-Dense`: `0.15 Bv/s` (`6.80 ms`) · `1b`: `4.14 Bv/s` (`0.24 ms`) | **`GFNI-G8-0.333b`: `8.49 Bv/s` (`0.118 ms`)** · **`Prog-2xGolay`: `4.98 Bv/s` (`0.201 ms`)** | **`57.6×` over FP16 · `+20.4%` vs 1b via 21-op `lop3.b32`** |
| **GIST-1M vs Meta `Faiss 1.16.1`** (identical lists) | `Faiss` `k_f=64`: `640` reranks (`91.0%` / `96.7%` R@10) | **`Cone-RaBitQ`: `118.0` / `126.4` reranks (`91.4%` / `97.4%` R@10)** | **`5.43×` / `5.06×` fewer reranks + higher R@10** |
| **Formal & Cross-ISA Verification** | IEEE-754 scalar reference | **`MSVC` / `GCC 13.3` / `Clang 18.1` / `Python` / `WASM` / `CUDA sm_89`** | **`0.0f` bit-exact · 61 Lean 4.36.0 + Z3 proofs** |

## Honest Regime Boundaries

- **Low-Dimensional Padding (`T2I-200K`, $D=200$):** On $D=200$, `24D` algebraic blocks pad $200 \to 216$ while `SphereScan-8D` divides $200$ cleanly (`12,461` vs `11,663 QPS` for `GFNI-2xGolay`, though `GFNI-Golay-G24` still beats `SphereScan-16D` on both QPS and reranks at `np=32/64`), and Stage-1 `0.50b` survival rises to `~31%` — so `Progressive-2xGolay` should be gated to $D \ge 768$ where Stage-1 survival stays `<= 4%`.
- **Wide Flat Hybrid Shortlists (`K = 200`):** On wide flat hybrid shortlists, Wilson B&B trims only `1.1%–2.8%` because $\tau_{200}$ lies deep inside the bulk similarity mass.

## Archived Result Manifests

- [`../results/v3_gist_1000k.json`](../results/v3_gist_1000k.json) — GIST-1M (`1M × 960d`, L2) AVX-512+GFNI L3 V-Cache IVF-64 & IVF-128 runs.
- [`../results/v3_openai1536_100k.json`](../results/v3_openai1536_100k.json) — OpenAI-1536d (`100K × 1536d`) IVF-16/64 & HNSW runs.
- [`../results/v3_t2i_200k.json`](../results/v3_t2i_200k.json) — Text2Image-200K ($D=200$) boundary ablation.
- [`../results/v3_cuda_sm89_bench.json`](../results/v3_cuda_sm89_bench.json) — RTX 4070 Ti SUPER (`sm_89`) Cold-L2 `lop3.b32` batch scan & Progressive Stage-1/2 timings.
- [`../results/openai1536_ivf_track4.json`](../results/openai1536_ivf_track4.json) — `SphereScan` v2.0.0 antipodal codebook ablations.

## Full Verification & Benchmark Commands

```powershell
# 1. C++20 header-only tests (CMake + Ninja: scalar, AVX2, AVX-512+GFNI+VBMI)
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build
ctest --test-dir build --output-on-failure

# 2. Python nanobind extension + Formal Certificates (61 Lean 4 + Z3 + SymPy) + Cross-ISA Parity
uv sync --group dev
uv run pytest proofs/ tests/ -q

# 3. Lean 4.36.0 standalone proof check
lean proofs/lean/ConeRaBitQProof.lean
lean proofs/lean/AsymmetricLatticeProof.lean
lean proofs/lean/GolayLeechConeProof.lean

# 4. JS / WASM SIMD128 tests
node --test js/test.mjs
```
