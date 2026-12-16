# Cone-RaBitQ (`v3.0.0`) Architecture & Core Primitives

Companion deep-dive reference to [`../README.md`](../README.md). Machine-readable summary: [`../llms.txt`](../llms.txt).

## Core Primitives (`v3.0.0`)

| Module | Verification | Role |
| :--- | :--- | :--- |
| `golay_leech` & `cuda_golay` (`v3.0.0`) | **Theorem 4 + 15 Lean 4 + Z3 + `sm_89` `0/4096` parity** | Five zero-codebook algebraic 24D codecs synthesized on-the-fly via `vgf2p8affineqb` + `vpermb` (CPU) and 21-op `lop3.b32` (zero-SDK NVRTC `sm_89` GPU): **`GolayG8_033b`** (`0.333 bpd`), **`GolayG24_050b`** (`0.500 bpd`, exact Curtis MOG Hexacode encoder), **`LeechShape3_075b`** (`0.750 bpd`, exact $\Lambda_{24}$ norm² `32`), **`TwoGolay_100b`** (`1.000 bpd`, exact 5-value norm² lattice `{24, 216, 312, 408, 600}`), and **`ProgressiveTwoGolay`** (`0.50 -> 1.00 bpd` split-slab refinement sharing one 8-bit `q_max=255` butterfly sextet LUT under Bonferroni $\delta/2 + \delta/2$ union-bound soundness). |
| `spherical_wilson` | **Theorem 1 & Corollary 1** | Cone-agnostic exact spherical Beta/Student $t$ quantiles, self-normalized Spherical–Wilson upper confidence bounds (for 1-bit, `1+1` progressive, $B$-bit Extended RaBitQ, `SphereScan`, and `GFNI-Golay/Leech`), `0 B` $\tan\theta_1$ recovery, and monotone LUT perturbation propagation. |
| `cone_axis` | **Theorem 2 & Theorem 3** | Optimal $`\alpha^{\ast} = \langle \mathbf{q}, \boldsymbol{\mu}_k \rangle / \lVert\boldsymbol{\mu}_k\rVert^2`$ orthogonal cone-axis projection dominating both $\alpha = 0$ and IVF $\alpha = 1$ across `Cosine`, `IP`, and unnormalized `L2`, plus Pythagorean sub-cone variance split gain and Corollary 1 near-collinearity fallback guard ($\sin\phi_k \le 0.05$). |
| `spherescan_codebooks` | **OpenAI-1536d IVF & HNSW** | Built-in sub-1-bit & 1-bit antipodal spherical codebooks (1 byte per subspace: 7-bit line ID + sign bit): **`SphereScan-16D-NR16-0.5b`** (exact algebraic Kerdock $K(4)$ = Nordstrom–Robinson $N_{16}$ 8-coset zero-multiply FWHT16 at **0.50 bpd**), **`12D-Lloyd-0.67b`**, **`8D-Lloyd/Remez-1.0b`**, and **`24D-Lloyd-0.33b`**. |
| `rotator` | **12 Lean 4 & SymPy/Z3 certs** | Pluggable SIMD-accelerated orthogonal rotations: exact Haar $O(D)$, padded power-of-2 `PaddedFht`, zero-padding `Wht3Mix3` ($D = 3 \cdot 2^k$), and leak-free `KroneckerHadamard` (52-add Half-Skew-Williamson $H_{12}$, 142-op Paley-II $`\mathbb{F}_9`$ $`H_{20}`$, 51-op $`C_{10}`$, and $`H_{2^m}`$: zero padding on `200`/`384`/`400`/`640`/`768`/`960`/`1152`/`1280`/`1536`/`2560`/`3072`/`4096`). |
| `quantizer` & `fastscan` | **Cross-ISA Bit-Exact Parity CI** | 1-bit RaBitQ, `1+1` exact 2-bit Gaussian Lloyd-Max bipolar Plane-1 ($\tau_z = 0.98159883$), $B$-bit Extended RaBitQ, `SphereScan`, and `GFNI-Golay/Leech` FastScan (`AVX-512+GFNI+VBMI`, `AVX2`, `WASM SIMD128`, `CUDA sm_89`, and IEEE-754 scalar reference) with overflow-free `uint16_t` → `int32_t` accumulation. |
| `AsymmetricLatticeProof` | **22 Lean 4.36.0 Theorems** | Machine-checked arbitrary-dimension proofs for asymmetric order-margin inverted-index gain, Block-Max WAND & lazy negation bounds, thermometer bit-slice exactness, contrapositive dual-closed Belnap 4-valued bit-lattice (`HBL1`), fixed-weight $T_0$ quasi-metric (+ verified L1-normalized counterexample), quantization Lipschitz sandwich, SiftMax Lemma 4.1 Cauchy–Schwarz propagation & $`\alpha^{\ast}`$ dominance, joint 4-channel BnB pruning, and Bloom-cone pigeonhole bounds. |

## Repository Structure

- `include/cone_rabitq/` — Header-only C++20 SIMD core including `golay_leech.hpp` (`v3.0.0`) and `spherescan_codebooks.hpp` (`v2.0.0`), zero external runtime dependencies.
- `cuda/` — Zero-SDK runtime NVRTC `sm_89` CUDA `lop3.b32` batch FastScan & Progressive Stage-1/Stage-2 kernels (`cone_golay_sm89.cu`).
- `python/` — `nanobind` C++20 ↔ NumPy bindings, typed Python API (`cone_rabitq`), and zero-SDK `cuda_golay.py` driver wrapper.
- `js/` — Standalone ESM + inline WASM SIMD128 reference (`cone-rabitq-wasm.mjs`) with persistent `FastScanWasmWorkspace` and `>2 GiB` alignment guards.
- `proofs/` — **61 positive standalone `Init`/`Std`-only Lean 4.36.0 kernel theorems** (`ConeRaBitQProof.lean` [24] + `AsymmetricLatticeProof.lean` [22] + `GolayLeechConeProof.lean` [15], `0 sorryAx`, `0 native_decide`, `#print axioms` audited) paired with **3 mandatory failing negative soundness gates**, factored **Z3 `QF_NRA`**, and **SymPy/SciPy** formal certificates.
- `adapters/` — Drop-in host integrations for upstream `VectorDB-NTU/RaBitQ-Library` (native C++20 AVX-512), Meta `Faiss` (`IndexIVFRaBitQ` / `IndexIVFRaBitQFastScan`), and read-only multi-cone `embeddinggemma-2` RAG.
- `bench/` — Reproducible 4-regime dataset fetcher (`Text2Image`, `OpenAI-1536d`, `GIST-1M`), `bench_golay_leech_ivf_hnsw.cpp`, `bench_golay_leech_cuda.py`, `bench_spherescan_ivf_hnsw.cpp`, and unified ablation runners.
- `results/` — Archival JSON evaluation tables (`v3_gist_1000k.json`, `v3_openai1536_100k.json`, `v3_t2i_200k.json`, `v3_cuda_sm89_bench.json`, `openai1536_ivf_track4.json`, `CC0-1.0`).
- `paper/` — Standalone Technical Report LaTeX source (`paper/main.tex`, `generate_v3_artifacts.py`, `references.bib`, `tables/`, `figures/`, `CC-BY-4.0`).
- `tests/` — C++20 unit tests (`scalar`, `AVX2`, `AVX-512+GFNI+VBMI`), Python `test_golay_leech.py` (including optional `sm_89` CUDA verification), 3-way C++20 ↔ Python ↔ JS/WASM parity & fuzz CI.

## Technical Report & Formal Proofs

The standalone Technical Report ([`../paper/main.tex`](../paper/main.tex); 18-page open-access PDF at [jordanendres.com/papers/cone-rabitq.pdf](https://jordanendres.com/papers/cone-rabitq.pdf)) documents Theorems 1–4, Corollary 1, zero-LUT-rebuild shared-query factored $`\alpha^{\ast}`$, `SphereScan` v2.0.0 antipodal codebooks, `GFNI-Golay/Leech` & `Progressive Split-Slab 2xGolay` v3.0.0 codecs + `sm_89` CUDA kernels, 61 Lean 4.36.0 + Z3 formal certificates, and full multi-dataset empirical benchmarks.
