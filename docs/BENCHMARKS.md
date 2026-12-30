# Cone-RaBitQ (`v3.1.0`) Benchmarks & Regime Boundaries

Companion benchmark reference to [`../README.md`](../README.md). Raw JSON artifacts live in [`../results/`](../results/) (`CC0-1.0`).

## `v3.1.0` Multi-Layer `GFNI-3xGolay` (1.5 bpd), `GFNI-4xGolay` (2.0 bpd) & Progressive `0.5b -> 1.5b/2.0b`

All `v3.1.0` codecs share a single `8 KiB` (`D=768`) to `16 KiB` (`D=1536`) `vpermb` 8-bit sextet LUT (`0` query-time `Lambda_24` CVP), fixed global integer weights (`w_3 = (4, 3, 2)`, `W_3 = 9`; `w_4 = (8, 6, 4, 3)`, `W_4 = 21`), `0.0f` bit-exact cross-ISA parity across C++20 scalar, AVX2, AVX-512+GFNI+VBMI, Python `nanobind`, and `sm_89` CUDA, and `0 B` PTX register spills.

### 1. Stage-0 Silicon Kill-Gate (CPU AVX-512+GFNI 8T Cold-L3 & `sm_89` CUDA Cold-L2)

Measured on AMD Ryzen 7 9800X3D (`AVX-512+GFNI+VBMI`, `200K` LB checks at $\delta = 10^{-4}$, `0.0f` parity) and NVIDIA RTX 4070 Ti SUPER (`sm_89`, `N = 524,288`, `128 MiB` GDDR6X L2 flush, `0 B` spills). Raw receipts: [`v31_stage0_cpu_avx512.json`](../results/v31_stage0_cpu_avx512.json), [`v31_stage0_cuda_sm89.json`](../results/v31_stage0_cuda_sm89.json).

| Dim | Method | bpd | SQNR (dB) | Raw R@10 | Reranks | CPU 8T Cold (Bv/s) | CPU Search QPS | GPU `sm_89` Cold (Bv/s) | Parity / LBviol |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `768` | `ExRaBitQ-2.0b` | `2.0` | `9.25` | `0.8203` | `241.3` | `0.313` | `25,645` | `2.09` | `0.0f` / `0.0000` |
| `768` | `E8Q-FS-1.0b` | `1.0` | `4.96` | `0.7102` | `262.2` | `0.713` | `32,355` | `4.03` | `0.0f` / `0.0000` |
| `768` | **`GFNI-3xGolay-1.5b`** | `1.5` | `7.43` | `0.7914` | `179.5` | **`0.448`** (`+43%`) | **`26,825`** | **`2.61`** (`+25%`) | `0.0f` / `0.0000` |
| `768` | **`GFNI-4xGolay-2.0b`** | `2.0` | **`9.84`** (`+0.59`) | **`0.8313`** | **`147.9`** (`-39%`) | **`0.339`** (`+8%`) | **`27,758`** (`+8%`) | `2.10` | `0.0f` / `0.0000` |
| `768` | **`Prog-3x / 4x (0.5->1.5/2.0b)`** | `1.5/2.0` | `7.43 / 9.84` | `0.791 / 0.831` | `185 / 151` | **`1.40 / 1.46`** (S1) | `11,208 / 8,777` | **`3.51 / 3.28`** | `0.0f` / `0.0000` |
| `960` | `ExRaBitQ-2.0b` | `2.0` | `9.25` | `0.8477` | `230.2` | `0.279` | `21,470` | `1.77` | `0.0f` / `0.0000` |
| `960` | `E8Q-FS-1.0b` | `1.0` | `4.96` | `0.7305` | `232.8` | `0.611` | `29,379` | `3.35` | `0.0f` / `0.0000` |
| `960` | **`GFNI-3xGolay-1.5b`** | `1.5` | `7.43` | `0.8070` | `164.7` | **`0.356`** (`+28%`) | **`26,000`** (`+21%`) | **`2.35`** (`+33%`) | `0.0f` / `0.0000` |
| `960` | **`GFNI-4xGolay-2.0b`** | `2.0` | **`9.85`** (`+0.60`) | **`0.8672`** | **`137.2`** (`-40%`) | `0.236` | **`23,230`** (`+8%`) | `1.80` (`446 GB/s`) | `0.0f` / `0.0000` |
| `960` | **`Prog-3x / 4x (0.5->1.5/2.0b)`** | `1.5/2.0` | `7.43 / 9.85` | `0.807 / 0.867` | `170 / 140` | **`1.09 / 1.02`** (S1) | `9,909 / 8,583` | **`3.56 / 3.26`** | `0.0f` / `0.0000` |
| `1536` | `ExRaBitQ-2.0b` | `2.0` | `9.26` | `0.8664` | `237.9` | `0.158` | `14,207` | `1.23` | `0.0f` / `0.0000` |
| `1536` | `E8Q-FS-1.0b` | `1.0` | `4.96` | `0.7664` | `215.6` | `0.360` | `18,425` | `2.24` | `0.0f` / `0.0000` |
| `1536` | **`GFNI-3xGolay-1.5b`** | `1.5` | `7.44` | `0.8320` | `158.8` | **`0.207`** (`+31%`) | **`17,465`** (`+23%`) | **`1.65`** (`+34%`) | `0.0f` / `0.0000` |
| `1536` | **`GFNI-4xGolay-2.0b`** | `2.0` | **`9.85`** (`+0.59`) | **`0.8828`** | **`137.1`** (`-42%`) | `0.149` | **`16,447`** (`+16%`) | **`1.31`** (`513 GB/s`) | `0.0f` / `0.0000` |
| `1536` | **`Prog-3x / 4x (0.5->1.5/2.0b)`** | `1.5/2.0` | `7.44 / 9.85` | `0.832 / 0.883` | `163 / 140` | **`0.73 / 0.75`** (S1) | `8,328 / 6,384` | **`2.63 / 2.38`** | `0.0f` / `0.0000` |

### 2. Real-Dataset AVX-512+GFNI Interleaved IVF Benchmarks ($\delta = 10^{-3}$, Median of 3 Rounds)

Raw receipts: [`v31_gist_1000k.json`](../results/v31_gist_1000k.json), [`v31_openai1536_100k.json`](../results/v31_openai1536_100k.json), [`v31_hippo_768d.json`](../results/v31_hippo_768d.json).

| Dataset (`nprobe`, R@10) | Method | QPS | P50 (ms) | LUT ($\mu$s) | Reranks | Align | S1 / Tot MiB | LBviol |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GIST-1M** (`np=32`, `91.18%`) | `ExRaBitQ-2.0b` | `1,256` | `0.77` | `3.9` | `1,251.2` | `0.9388` | `232.8 / 232.8` | `0.0000` |
| **GIST-1M** (`np=32`, `91.18%`) | `E8Q-FS-1.0b` | `2,893` | `0.34` | `4.3` | `475.2` | `0.8251` | `118.5 / 118.5` | `0.0000` |
| **GIST-1M** (`np=32`, `91.18%`) | **`GFNI-3xGolay-1.50b`** | **`2,223`** | `0.45` | `2.9` | **`285.8`** | `0.9052` | `177.7 / 177.7` | `0.0000` |
| **GIST-1M** (`np=32`, `91.18%`) | **`GFNI-4xGolay-2.00b`** | **`1,821`** | `0.55` | `2.9` | **`242.0`** | **`0.9468`** | `237.0 / 237.0` | `0.0000` |
| **GIST-1M** (`np=128`, `99.56%`) | `ExRaBitQ-2.0b` | `486` | `2.02` | `4.2` | `1,532.6` | `0.9388` | `232.8 / 232.8` | `0.0000` |
| **GIST-1M** (`np=128`, `99.56%`) | `E8Q-FS-1.0b` | `1,187` | `0.84` | `4.4` | `534.7` | `0.8251` | `118.5 / 118.5` | `0.0000` |
| **GIST-1M** (`np=128`, `99.56%`) | **`Prog-GFNI-3xGolay`** | **`1,091`** (`2.24×`) | `0.88` | `3.0` | **`323.4`** | `0.9052` | **`59.2`** `/ 173.7` | `0.0001` |
| **GIST-1M** (`np=128`, `99.56%`) | **`Prog-GFNI-4xGolay`** | **`1,017`** (`2.09×`) | `0.94` | `3.0` | **`266.5`** | **`0.9468`** | **`59.2`** `/ 230.9` | `0.0001` |
| **OpenAI-1536d** (`np=16`, `91.32%`) | `ExRaBitQ-2.0b` | `7,893` | `0.12` | `6.3` | `175.3` | `0.9388` | `38.1 / 38.1` | `0.0000` |
| **OpenAI-1536d** (`np=16`, `91.32%`) | **`GFNI-3xGolay-1.50b`** | **`9,976`** | `0.10` | `4.5` | **`107.1`** | `0.9052` | `29.7 / 29.7` | `0.0000` |
| **OpenAI-1536d** (`np=16`, `91.32%`) | **`GFNI-4xGolay-2.00b`** | **`8,733`** | `0.11` | `4.6` | **`95.3`** | **`0.9468`** | `39.5 / 39.5` | `0.0000` |
| **OpenAI-1536d** (`np=64`, `97.96%`) | `ExRaBitQ-2.0b` | `3,703` | `0.27` | `6.4` | `183.0` | `0.9388` | `38.1 / 38.1` | `0.0000` |
| **OpenAI-1536d** (`np=64`, `97.96%`) | **`Prog-GFNI-3x / 4x`** | **`5,288 / 4,932`** | `0.18 / 0.19` | `4.6` | **`113.6 / 99.8`** | `0.905 / 0.947` | **`9.9`** `/ 28.2–37.4` | `0.0001` |
| **Hippo-768d** (`np=16`, `99.16%`) | `ExRaBitQ-2.0b` | `16,583` | `0.06` | `3.2` | `182.2` | `0.9390` | `9.5 / 9.5` | `0.0000` |
| **Hippo-768d** (`np=16`, `99.16%`) | **`GFNI-3x / 4xGolay`** | **`20,116 / 17,828`** | `0.05` | `2.2` | **`105.3 / 93.7`** | `0.905 / 0.947` | `7.5 / 10.0` | `0.0000` |
| **Hippo-768d** (`np=64`, `99.96%`) | `ExRaBitQ-2.0b` | `7,146` | `0.14` | `3.2` | `184.9` | `0.9390` | `9.5 / 9.5` | `0.0000` |
| **Hippo-768d** (`np=64`, `99.96%`) | **`Prog-GFNI-3x / 4x`** | **`10,114 / 9,287`** | `0.09 / 0.10` | `2.3` | **`109.3 / 96.3`** | `0.905 / 0.947` | **`2.5`** `/ 7.1–9.4` | `0.0002` |

### 3. Real-Dataset RTX 4070 Ti SUPER (`sm_89`) Cold-L2 CUDA Benchmarks

Measured after 2-sample GPU quiescence check with `128 MiB` GDDR6X L2 flush (`0.0f` CPU↔GPU parity, `0 B` PTX register spills). Raw receipt: [`v31_cuda_sm89_bench.json`](../results/v31_cuda_sm89_bench.json).

| Dataset (`N × D`) | `ExRaBitQ-2.0b` | `E8Q-FS-1.0b` | `GFNI-3xGolay-1.5b` | **`Prog-3x (0.5->1.5b)`** | `GFNI-4xGolay-2.0b` | **`Prog-4x (0.5->2.0b)`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GIST-1M (`1M × 960d`)** | `2.17 Bv/s` (`0.461 ms`) | `3.70 Bv/s` (`0.270 ms`) | `2.68 Bv/s` (`504 GB/s`) | **`4.07 Bv/s` (`0.246 ms`)** | `2.15 Bv/s` (`533 GB/s`) | **`3.66 Bv/s` (`0.273 ms`)** |
| **OpenAI-1536d (`100K × 1536d`)** | `0.98 Bv/s` (`0.102 ms`) | `1.63 Bv/s` (`0.061 ms`) | `1.12 Bv/s` (`0.089 ms`) | **`1.18 Bv/s` (`0.085 ms`)** | `0.88 Bv/s` (`0.114 ms`) | **`1.01 Bv/s` (`0.099 ms`)** |
| **Hippo-768d (`262K × 768d`)** | `2.12 Bv/s` (`0.124 ms`) | `3.51 Bv/s` (`0.075 ms`) | `2.29 Bv/s` (`0.115 ms`) | **`2.64 Bv/s` (`0.099 ms`)** | `1.82 Bv/s` (`0.144 ms`) | **`2.25 Bv/s` (`0.116 ms`)** |

### 4. Head-to-Head vs Meta `Faiss 1.16.1` (`IndexIVFRaBitQ` / `FastScan`, Shared Coarse Clusters)

Evaluated on `OpenAI-1536d` (`100K × 1536d`, cosine, `K = 256`, `N_q = 500`, `k = 10`) sharing Meta `Faiss 1.16.1`'s exact coarse assignments (`adapters/faiss/bench_faiss_ivf_rabitq.py --include-golay-v31`). Raw receipt: [`v31_faiss_openai1536.json`](../results/v31_faiss_openai1536.json).

| Method (`nprobe = 16 / 32 / 64`) | R@10 (`np=16`) | R@10 (`np=32`) | R@10 (`np=64`) | Mean Reranks (`16 / 32 / 64`) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Meta `Faiss 1.16.1` `IndexIVFRaBitQ` (`kf=4`) | `0.9090` | `0.9516` | `0.9762` | `40.0 / 40.0 / 40.0` | Misses full IVF ceiling at `np=32/64` |
| Meta `Faiss 1.16.1` `IndexIVFRaBitQ` (`kf=8`) | `0.9090` | `0.9522` | `0.9770` | `80.0 / 80.0 / 80.0` | Minimum `kf` hitting full ceiling |
| Meta `Faiss 1.16.1` `IndexIVFRaBitQ` (`kf=64`) | `0.9090` | `0.9522` | `0.9770` | `640.0 / 640.0 / 640.0` | High-recall fixed-`kf` budget |
| `Cone-RaBitQ 1-bit` (Wilson, $\delta = 10^{-3}$) | `0.9090` | `0.9522` | `0.9770` | `58.4 / 61.3 / 62.9` | `-21.3%` reranks vs `Faiss kf=8` |
| **`Cone-RaBitQ v3.1.0 GFNI-3xGolay (1.5b)`** | **`0.9090`** | **`0.9522`** | **`0.9770`** | **`46.4 / 48.4 / 49.5`** | **`-38.1%` vs `kf=8` · `12.9×` vs `kf=64`** |
| **`Cone-RaBitQ v3.1.0 GFNI-4xGolay (2.0b)`** | **`0.9090`** | **`0.9522`** | **`0.9770`** | **`38.7 / 40.2 / 41.1`** | **`-48.6%` vs `kf=8` · lossless @ `~40` rer** |
| **`Cone-RaBitQ v3.1.0 Prog-4x (0.5->2.0b)`** | **`0.9090`** | **`0.9522`** | **`0.9770`** | **`40.1 / 41.7 / 42.6`** | **`-46.8%` vs `kf=8` · `0.5b` Stage-1** |

## Honest Regime Boundaries

- **`>= 4.0 bpd` Honest Kill Crossover (`~3.2 bpd`):** Fixed-weight multi-layer `GFNI-Golay` beats scalar `ExRaBitQ` through `2.0 bpd` (`+0.59 dB` SQNR, `+1.1%–1.9%` raw R@10, `-46.7%` to `-83.2%` fewer reranks) and stays competitive up to `~3.2 bpd`, where the rate-distortion curve crosses scalar quantization. At **`4.0 bpd`**, 8-layer `GFNI-Golay` reaches `18.30 dB` vs scalar 4-bit `ExRaBitQ-4b` `19.04 dB` (**`-0.74 dB` Honest Kill**) while incurring `8×` LUT passes. Use `ExRaBitQ-4b` for `>= 4.0 bpd` operating points.
- **Query-Time `Lambda_24` Voronoi CVP Boundary:** Exact Leech-lattice Voronoi CVP requires `~300–500 ops/24D` (`>100×` slower per vector than `vpermb` FastScan LUT evaluation at `~2–3 ns/vec`). `Cone-RaBitQ v3.1.0` confines `encode_g24` strictly to offline index construction (`0` query-time CVP) and keeps query scoring 100% LUT-driven.
- **Low-Dimensional Padding (`T2I-200K`, $D=200$):** On $D=200$, `24D` algebraic blocks pad $200 \to 216$ while `SphereScan-8D` divides $200$ cleanly (`12,461` vs `11,663 QPS` for `GFNI-2xGolay`), and Stage-1 `0.50b` survival rises to `~31%` — gate `Progressive` slabs to $D \ge 768$ where Stage-1 survival stays `<= 4%`.
- **Wide Flat Hybrid Shortlists (`K = 200`):** On wide flat hybrid shortlists, Wilson B&B trims only `1.1%–2.8%` because $\tau_{200}$ lies deep inside the bulk similarity mass.

## Archived Result Manifests

- [`../results/v31_stage0_cpu_avx512.json`](../results/v31_stage0_cpu_avx512.json) — `v3.1.0` Stage-0 CPU AVX-512+GFNI (`D = 768/960/1536`, 8T Cold-L3 + search QPS + SQNR + `0.0f` parity).
- [`../results/v31_stage0_cuda_sm89.json`](../results/v31_stage0_cuda_sm89.json) — `v3.1.0` Stage-0 RTX 4070 Ti SUPER `sm_89` CUDA (`N = 524,288`, Cold-L2, `0 B` spills).
- [`../results/v31_gist_1000k.json`](../results/v31_gist_1000k.json) — `v3.1.0` GIST-1M (`1M × 960d`, L2) head-to-head IVF-32/64/128 vs `ExRaBitQ-2.0b` & `E8Q-FS-1.0b`.
- [`../results/v31_openai1536_100k.json`](../results/v31_openai1536_100k.json) — `v3.1.0` OpenAI-1536d (`100K × 1536d`, cosine) head-to-head IVF-16/32/64.
- [`../results/v31_hippo_768d.json`](../results/v31_hippo_768d.json) — `v3.1.0` Hippo-768d (`50K × 768d`, cosine) head-to-head IVF-16/32/64.
- [`../results/v31_cuda_sm89_bench.json`](../results/v31_cuda_sm89_bench.json) — `v3.1.0` RTX 4070 Ti SUPER `sm_89` Cold-L2 real-dataset benchmark (`GIST-1M`, `OpenAI-1536d`, `Hippo-768d`).
- [`../results/v31_faiss_openai1536.json`](../results/v31_faiss_openai1536.json) — `v3.1.0` head-to-head vs Meta `Faiss 1.16.1` (`IndexIVFRaBitQ` / `FastScan`) on `OpenAI-1536d`.
- [`../results/v3_gist_1000k.json`](../results/v3_gist_1000k.json) · [`../results/v3_openai1536_100k.json`](../results/v3_openai1536_100k.json) · [`../results/v3_t2i_200k.json`](../results/v3_t2i_200k.json) · [`../results/v3_cuda_sm89_bench.json`](../results/v3_cuda_sm89_bench.json) — `v3.0.0` baseline manifests.

## Full Verification & Benchmark Commands

```powershell
# 1. C++20 header-only tests (CMake + Ninja: scalar, AVX2, AVX-512+GFNI+VBMI)
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build && ctest --test-dir build --output-on-failure

# 2. Python nanobind + Formal Certificates (112 Lean 4.36.0 + 6 neg gates + Z3 + SymPy) + Diffo Parity
uv sync --group dev && uv run pytest proofs/ tests/ -q

# 3. Lean 4.36.0 Palomar build + 5-kernel replay
(cd proofs/lean && lake build)
agy-verify publish-audit --repo Cone-RaBitQ --paranoid --palomar-ready --check-git-hygiene --check-ux --pretty

# 4. JS / WASM SIMD128 tests
node --test js/test.mjs
```
