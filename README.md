<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="Cone-RaBitQ v3.0.0: Header-only C++20 AVX-512+GFNI / CUDA sm_89 / WASM vector quantization with 61 Lean 4 + Z3 proofs" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/Cone-RaBitQ/releases/tag/v3.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/Cone-RaBitQ?style=flat-square&color=3085ff&label=Release" alt="Release v3.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25184750"><img src="https://img.shields.io/badge/v3.0.0_DOI-10.5281%2Fzenodo.25184750-3085ff?style=flat-square" alt="v3.0.0 DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.24975817"><img src="https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.24975817-5c6370?style=flat-square" alt="Concept DOI"></a>
  <a href="https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/Cone-RaBitQ/ci.yml?branch=main&style=flat-square&label=CI" alt="Cone-RaBitQ CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-3085ff?style=flat-square" alt="Code License: MIT"></a>
  <a href="LICENSE-DATA-CC0"><img src="https://img.shields.io/badge/Data_%26_Proofs-CC0--1.0-30b89b?style=flat-square" alt="Data License: CC0-1.0"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/Report-CC--BY--4.0-e5a000?style=flat-square" alt="Report License: CC-BY-4.0"></a>
  <a href="https://orcid.org/0009-0007-1081-324X"><img src="https://img.shields.io/badge/ORCID-0009--0007--1081--324X-a6ce39?style=flat-square&logo=orcid&logoColor=white" alt="ORCID"></a>
  <a href="https://jordanendres.com/cone-rabitq"><img src="https://img.shields.io/badge/Theorem_Explorer-jordanendres.com-7472fe?style=flat-square" alt="Interactive Theorem Explorer"></a>
</p>

# Cone-RaBitQ (`v3.0.0`)

> **Cone-axis $`\alpha^{\ast}`$ projection, exact Spherical–Wilson error bounds, codebook-free algebraic 24D `GFNI-Golay/Leech` & `Progressive Split-Slab 2xGolay` codecs (`AVX-512+GFNI+VBMI` + zero-SDK `sm_89` CUDA `lop3.b32`), `SphereScan` sub-1-bit antipodal codebooks, zero-padding Kronecker–Hadamard rotators, and 61 machine-checked Lean 4.36.0 theorems for anisotropic and multi-cone vector search.**

`Cone-RaBitQ` is a lightweight, host-agnostic library of drop-in quantization, estimation, and pruning primitives across **Cosine**, **Inner Product (MIPS)**, and general unnormalized **$L_2$** search. It exposes composable mechanism-first primitives without imposing a storage engine or index container, plugging cleanly into `RaBitQ-Library`, `Faiss`, HNSW proximity graphs, GPU batch scanners, and multi-cone RAG runtimes.

- **Showcase & Interactive Explorer:** [https://jordanendres.com/cone-rabitq](https://jordanendres.com/cone-rabitq)
- **Zenodo `v3.0.0` DOI:** [`10.5281/zenodo.25184750`](https://doi.org/10.5281/zenodo.25184750) *(Concept DOI: [`10.5281/zenodo.24975817`](https://doi.org/10.5281/zenodo.24975817); `v2.0.0`: [`10.5281/zenodo.25025078`](https://doi.org/10.5281/zenodo.25025078); `v1.0.0`: [`10.5281/zenodo.24975818`](https://doi.org/10.5281/zenodo.24975818))*

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Cone-RaBitQ v3.0.0 benchmarks on GIST-1M AVX-512+GFNI L3 V-Cache IVF and RTX 4070 Ti SUPER sm_89 CUDA" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

### Headline Benchmarks (`v3.0.0`, Quiescent Single-Thread AVX-512+GFNI & RTX 4070 Ti SUPER `sm_89`)

| Benchmark / Host | Baseline | **Cone-RaBitQ `v3.0.0`** | Measured Gain |
| :--- | :--- | :--- | :--- |
| **GIST-1M (`1M × 960d`, L2) IVF-64** (`97.36%` R@10) | `Cone-RaBitQ-1b`: `1,109 QPS` (`116.4 MiB`) · `SS-8D`: `1,804 QPS` | **`GFNI-Leech-Shape3-0.75b`: `1,887 QPS` (`88.9 MiB` L3-resident)** | **`#1 QPS overall` (`+70.2%` vs 1b) · `0.0000` LBviol** |
| **GIST-1M (`1M × 960d`, L2) IVF-128** (`99.56%` R@10) | `SS-8D-1.0b`: `1,046 QPS` (`531.9` rer) · `1b`: `783 QPS` (`1,775` rer) | **`Progressive-2xGolay`: `1,183 QPS` (`487.3` rer, `59.2 MiB` S1)** · **`GFNI-2xGolay`: `453.4` rer** | **`+13.0%` QPS vs `SS-8D` · `-74.5%` reranks vs 1b** |
| **OpenAI-1536d (`100K × 1536d`) IVF-16/64** | `Cone-RaBitQ-1b`: `9,559 / 5,319 QPS` (`224 / 238` rer) | **`GFNI-2xGolay`: `11,493 QPS` (`135 / 140` rer)** · **`Prog-2xGolay`: `6,317 QPS` @ np=64** | **`-41%` reranks (lowest of 10) · `4.5 µs` LUT build** |
| **RTX 4070 Ti SUPER (`sm_89`) Cold-L2 — GIST-1M** | `FP16-Dense`: `0.15 Bv/s` (`6.80 ms`) · `1b`: `4.14 Bv/s` (`0.24 ms`) | **`GFNI-G8-0.333b`: `8.49 Bv/s` (`0.118 ms`)** · **`Prog-2xGolay`: `4.98 Bv/s` (`0.201 ms`)** | **`57.6×` over FP16 · `+20.4%` vs 1b via 21-op `lop3.b32`** |
| **GIST-1M vs Meta `Faiss 1.16.1`** (identical lists) | `Faiss` `k_f=64`: `640` reranks (`91.0%` / `96.7%` R@10) | **`Cone-RaBitQ`: `118.0` / `126.4` reranks (`91.4%` / `97.4%` R@10)** | **`5.43×` / `5.06×` fewer reranks + higher R@10** |
| **Formal & Cross-ISA Verification** | IEEE-754 scalar reference | **`MSVC` / `GCC 13.3` / `Clang 18.1` / `Python` / `WASM` / `CUDA sm_89`** | **`0.0f` bit-exact · 61 Lean 4.36.0 + Z3 proofs** |

> **Honest Regime Boundary (`T2I-200K`, $D=200$):** On low-dimensional $D=200$, `24D` algebraic blocks pad $200 \to 216$ while `SphereScan-8D` divides $200$ cleanly (`12,461` vs `11,663 QPS` for `GFNI-2xGolay`, though `GFNI-Golay-G24` still beats `SphereScan-16D` on both QPS and reranks at `np=32/64`), and Stage-1 `0.50b` survival rises to `~31%` — so `Progressive-2xGolay` should be gated to $D \ge 768$ where Stage-1 survival stays $`\le 4\%`$.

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
- `python/` — `nanobind` C++20 $\leftrightarrow$ NumPy bindings, typed Python API (`cone_rabitq`), and zero-SDK `cuda_golay.py` driver wrapper.
- `js/` — Standalone ESM + inline WASM SIMD128 reference (`cone-rabitq-wasm.mjs`) with persistent `FastScanWasmWorkspace` and `>2 GiB` alignment guards.
- `proofs/` — **61 positive standalone `Init`/`Std`-only Lean 4.36.0 kernel theorems** (`ConeRaBitQProof.lean` [24] + `AsymmetricLatticeProof.lean` [22] + `GolayLeechConeProof.lean` [15], `0 sorryAx`, `0 native_decide`, `#print axioms` audited) paired with **3 mandatory failing negative soundness gates**, factored **Z3 `QF_NRA`**, and **SymPy/SciPy** formal certificates.
- `adapters/` — Drop-in host integrations for upstream `VectorDB-NTU/RaBitQ-Library` (native C++20 AVX-512), Meta `Faiss` (`IndexIVFRaBitQ` / `IndexIVFRaBitQFastScan`), and read-only multi-cone `embeddinggemma-2` RAG.
- `bench/` — Reproducible 4-regime dataset fetcher (`Text2Image`, `OpenAI-1536d`, `GIST-1M`), `bench_golay_leech_ivf_hnsw.cpp`, `bench_golay_leech_cuda.py`, `bench_spherescan_ivf_hnsw.cpp`, and unified ablation runners.
- `results/` — Archival JSON evaluation tables (`v3_gist_1000k.json`, `v3_openai1536_100k.json`, `v3_t2i_200k.json`, `v3_cuda_sm89_bench.json`, `openai1536_ivf_track4.json`, `CC0-1.0`).
- `paper/` — Standalone Technical Report LaTeX source (`paper/main.tex`, `generate_v3_artifacts.py`, `references.bib`, `tables/`, `figures/`, `CC-BY-4.0`).
- `tests/` — C++20 unit tests (`scalar`, `AVX2`, `AVX-512+GFNI+VBMI`), Python `test_golay_leech.py` (including optional `sm_89` CUDA verification), 3-way C++20 $\leftrightarrow$ Python $\leftrightarrow$ JS/WASM parity & fuzz CI.

## Quick Verification

```powershell
# 1. C++20 header-only tests (CMake + Ninja: scalar, AVX2, AVX-512+GFNI+VBMI)
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build
ctest --test-dir build --output-on-failure

# 2. Python nanobind extension + Formal Certificates (61 Lean 4 + Z3 + SymPy) + Cross-ISA Parity
uv sync --group dev
uv run pytest proofs/ tests/ -q

# 3. JS / WASM SIMD128 tests
node --test js/test.mjs
```

## Technical Report & Citation

The standalone Technical Report (`paper/main.tex`) documents Theorems 1–4, Corollary 1, zero-LUT-rebuild shared-query factored $`\alpha^{\ast}`$, `SphereScan` v2.0.0 antipodal codebooks, `GFNI-Golay/Leech` & `Progressive Split-Slab 2xGolay` v3.0.0 codecs + `sm_89` CUDA kernels, 61 Lean 4.36.0 + Z3 formal certificates, and full multi-dataset empirical benchmarks.

See [CITATION.cff](CITATION.cff) for citation metadata.

## Author & Acknowledgments

**Jordan D. Endres** — Independent Researcher ([https://jordanendres.com](https://jordanendres.com), [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

This work made use of **Gemini 4 Neon xHigh** AI assistance for C++20/CUDA/Python/WASM implementation drafting, Lean 4 and Z3 formal proof scripting, benchmark harness automation, and technical report editing. All mathematical statements, formal kernel checks, experimental protocols, and reported empirical results were independently verified by the author.

**Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

## Licensing

- **Software & Source Code** (`include/`, `cuda/`, `python/`, `js/`, `adapters/`, `bench/`, `tests/`): **MIT License** — see [LICENSE](LICENSE).
- **Benchmark Result Tables & Formal Certificates** (`results/`, `paper/tables/`, `proofs/lean/`): **CC0 1.0 Universal (Public Domain)** — see [LICENSE-DATA-CC0](LICENSE-DATA-CC0).
- **Technical Report & Figures** (`paper/main.tex`, `paper/figures/`): **CC-BY-4.0**.
