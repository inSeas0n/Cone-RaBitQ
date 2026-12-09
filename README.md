# Cone-RaBitQ (`v2.0.0`)

[![v2.0.0 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25025078.svg)](https://doi.org/10.5281/zenodo.25025078) [![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24975817.svg)](https://doi.org/10.5281/zenodo.24975817) [![Cone-RaBitQ CI](https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/ci.yml/badge.svg)](https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/ci.yml)

> **Cone-axis $\alpha^*$ projection, exact Spherical–Wilson error bounds, SphereScan sub-1-bit antipodal codebooks, zero-padding Kronecker–Hadamard rotators, and 46 machine-checked Lean 4.36.0 theorems for anisotropic and multi-cone vector search.**

`Cone-RaBitQ` is a lightweight, host-agnostic library of drop-in quantization, estimation, and pruning primitives for RaBitQ, Extended RaBitQ, and sub-1-bit `SphereScan` antipodal vector quantization across **Cosine**, **Inner Product (MIPS)**, and general unnormalized **$L_2$** search. It exposes composable mechanism-first primitives without imposing a storage engine or index container, plugging cleanly into `RaBitQ-Library`, `Faiss`, HNSW proximity graphs, and multi-cone RAG runtimes.

- **Showcase:** [https://jordanendres.com/cone-rabitq](https://jordanendres.com/cone-rabitq)
- **Zenodo `v2.0.0` DOI:** [`10.5281/zenodo.25025078`](https://doi.org/10.5281/zenodo.25025078) *(Concept DOI: [`10.5281/zenodo.24975817`](https://doi.org/10.5281/zenodo.24975817); `v1.0.0`: [`10.5281/zenodo.24975818`](https://doi.org/10.5281/zenodo.24975818))*

## Core Primitives (`v2.0.0`)

| Module | Verification | Role |
| :--- | :--- | :--- |
| `spherical_wilson` | **Theorem 1 & Corollary 1** | Cone-agnostic exact spherical Beta/Student-$t$ quantiles, self-normalized Spherical–Wilson upper confidence bounds (for 1-bit, `1+1` progressive, $B$-bit Extended RaBitQ, and `SphereScan`), `0 B` $\tan\theta_1$ recovery, and monotone LUT perturbation propagation. |
| `cone_axis` | **Theorem 2 & Theorem 3** | Optimal $\alpha^* = \langle \mathbf{q}, \boldsymbol{\mu}_k \rangle / \|\boldsymbol{\mu}_k\|^2$ orthogonal cone-axis projection dominating both $\alpha = 0$ and IVF $\alpha = 1$ across `Cosine`, `IP`, and unnormalized `L2`, plus Pythagorean sub-cone variance split gain and Corollary 1 near-collinearity fallback guard ($\sin\phi_k \le 0.05$). |
| `spherescan_codebooks` | **OpenAI-1536d IVF & HNSW** | Built-in sub-1-bit & 1-bit antipodal spherical codebooks (1 byte per subspace: 7-bit line ID + sign bit): **`SphereScan-16D-NR16-0.5b`** (exact algebraic Kerdock $K(4)$ = Nordstrom–Robinson $N_{16}$ 8-coset zero-multiply FWHT16 at **0.50 bpd**, cutting code memory $2\times$ while raising IVF-64 QPS by $+37.2\%$ and HNSW `NbrBlk` QPS to `16,987` QPS), **`12D-Lloyd-0.67b`** (`0.67 bpd`, zero padding on `384/768/960/1536/3072d`), **`8D-Lloyd/Remez-1.0b`**, and **`24D-Lloyd-0.33b`**. |
| `rotator` | **12 Lean 4 & SymPy/Z3 certs** | Pluggable SIMD-accelerated orthogonal rotations: exact Haar $O(D)$, padded power-of-2 `PaddedFht`, zero-padding `Wht3Mix3` ($D = 3 \cdot 2^k$), and leak-free `KroneckerHadamard` (52-add Half-Skew-Williamson $H_{12}$, 142-op Paley-II $\mathbb{F}_9$ $H_{20}$, 51-op $C_{10}$, and $H_{2^m}$: zero padding on `200`/`384`/`400`/`640`/`768`/`960`/`1152`/`1280`/`1536`/`2560`/`3072`/`4096`). |
| `quantizer` & `fastscan` | **3-Way Bit-Exact Parity CI** | 1-bit RaBitQ, `1+1` exact 2-bit Gaussian Lloyd-Max bipolar Plane-1 ($\tau_z = 0.98159883$), $B$-bit Extended RaBitQ, and `SphereScan` 32-vector block FastScan (`AVX-512`, `AVX2`, `WASM SIMD128`, and IEEE-754 scalar reference) with unsigned `u16` accumulation (overflow-free up to $D = 4096$). |
| `AsymmetricLatticeProof` | **22 Lean 4.36.0 Theorems** | Machine-checked arbitrary-dimension proofs for asymmetric order-margin inverted-index gain, Block-Max WAND & lazy negation bounds, thermometer bit-slice exactness, contrapositive dual-closed Belnap 4-valued bit-lattice (`HBL1`), fixed-weight $T_0$ quasi-metric (+ verified L1-normalized counterexample), quantization Lipschitz sandwich, SiftMax Lemma 4.1 Cauchy–Schwarz propagation & $\alpha^*$ dominance, joint 4-channel BnB pruning, and Bloom-cone pigeonhole bounds. |

## Repository Structure

- `include/cone_rabitq/` — Header-only C++20 SIMD core including `spherescan_codebooks.hpp` (zero external runtime dependencies).
- `python/` — `nanobind` C++20 $\leftrightarrow$ NumPy bindings and typed Python API (`cone_rabitq`).
- `js/` — Standalone ESM + inline WASM SIMD128 reference (`cone-rabitq-wasm.mjs`) with persistent `FastScanWasmWorkspace` and `>2 GiB` alignment guards.
- `proofs/` — **46 positive standalone `Init`/`Std`-only Lean 4.36.0 kernel theorems** (`ConeRaBitQProof.lean` [24] + `AsymmetricLatticeProof.lean` [22], `0 sorryAx`, `0 native_decide`, `#print axioms` audited) paired with 2 mandatory failing negative soundness gates (`ConeRaBitQNeg.lean`, `AsymmetricLatticeNeg.lean`), factored **Z3 `QF_NRA`**, and **SymPy/SciPy** formal certificates.
- `adapters/` — Drop-in host integrations for upstream `VectorDB-NTU/RaBitQ-Library` (native C++20 AVX-512), Meta `Faiss` (`IndexIVFRaBitQ` / `IndexIVFRaBitQFastScan`), and read-only multi-cone `embeddinggemma-2` RAG.
- `bench/` — Reproducible 4-regime dataset fetcher (`Text2Image`, `OpenAI-1536d`, `GIST-1M`), `bench_spherescan_ivf_hnsw.cpp`, Haar-vs-structured transform calibration, and unified ablation runners.
- `results/` — Archival JSON evaluation tables (`openai1536_ivf_track4.json`, `CC0-1.0`).
- `paper/` — Standalone Technical Report LaTeX source (`paper/main.tex`, `references.bib`, `tables/`, `figures/`, `CC-BY-4.0`).
- `tests/` — C++20 unit tests (`scalar`, `AVX2`, `AVX-512`), 3-way C++20 $\leftrightarrow$ Python $\leftrightarrow$ JS/WASM parity & fuzz CI, and offline synthetic smoke benchmarks.

## Quick Verification

```powershell
# 1. C++20 header-only tests (CMake + Ninja: scalar, AVX2, AVX-512)
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build
ctest --test-dir build --output-on-failure

# 2. Python nanobind extension + Formal Certificates (Lean 4 + Z3 + SymPy) + 3-Way Parity CI
uv sync --group dev
uv run pytest proofs/ tests/ -q

# 3. JS / WASM SIMD128 tests
node --test js/test.mjs
```

## Technical Report & Citation

The standalone Technical Report (`paper/main.tex`) documents Theorems 1–3, Corollary 1, zero-LUT-rebuild shared-query factored $\alpha^*$, `SphereScan` v2.0.0 antipodal codebooks, 46 Lean 4.36.0 + Z3 formal certificates, and full 4-regime empirical benchmarks.

See [CITATION.cff](CITATION.cff) for citation metadata.

## Author & Acknowledgments

**Jordan D. Endres** — Independent Researcher ([https://jordanendres.com](https://jordanendres.com), [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

This work made use of **Gemini 4 Neon xHigh** AI assistance for C++20/Python/WASM implementation drafting, Lean 4 and Z3 formal proof scripting, benchmark harness automation, and technical report editing. All mathematical statements, formal kernel checks, experimental protocols, and reported empirical results were independently verified by the author.

## Licensing

- **Software & Source Code** (`include/`, `python/`, `js/`, `adapters/`, `bench/`, `tests/`): **MIT License** — see [LICENSE](LICENSE).
- **Benchmark Result Tables & Formal Certificates** (`results/`, `paper/tables/`, `proofs/lean/`): **CC0 1.0 Universal (Public Domain)** — see [LICENSE-DATA-CC0](LICENSE-DATA-CC0).
- **Technical Report & Figures** (`paper/main.tex`, `paper/figures/`): **CC-BY-4.0**.
