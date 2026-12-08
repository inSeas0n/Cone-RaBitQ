# Cone-RaBitQ

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24975818.svg)](https://doi.org/10.5281/zenodo.24975818)
[![Verify C++20, Python, WASM & Formal Proofs](https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/verify.yml/badge.svg)](https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Cone-axis $\alpha^*$ projection and exact Spherical–Wilson error bounds for anisotropic and multi-cone RaBitQ vector search.**

`Cone-RaBitQ` is a lightweight, host-agnostic library of drop-in quantization, estimation, and pruning primitives for RaBitQ and Extended RaBitQ across **Cosine**, **Inner Product (MIPS)**, and general unnormalized **$L_2$** search. It exposes composable mechanism-first primitives without imposing a storage engine or index container, plugging cleanly into `RaBitQ-Library`, `Faiss`, and multi-cone RAG runtimes.

## Core Primitives

| Module | Theorem | Role |
| :--- | :--- | :--- |
| `spherical_wilson` | **Theorem 1 & Corollary 1** | Cone-agnostic exact spherical Beta/Student-$t$ quantiles, self-normalized Spherical–Wilson upper confidence bounds (for 1-bit, `1+1` progressive, and $B$-bit Extended RaBitQ), `0 B` $\tan\theta_1$ recovery, and monotone LUT perturbation propagation. |
| `cone_axis` | **Theorem 2 & Theorem 3** | Optimal $\alpha^* = \langle \mathbf{q}, \boldsymbol{\mu}_k \rangle / \|\boldsymbol{\mu}_k\|^2$ orthogonal cone-axis projection dominating both $\alpha = 0$ and IVF $\alpha = 1$ across `Cosine`, `IP`, and unnormalized `L2`, plus Pythagorean sub-cone variance split gain. |
| `rotator` | — | Pluggable orthogonal rotations: exact Haar $O(D)$, padded power-of-2 `FHT` (arbitrary $D$), and zero-padding `WHT3+Mix3` for $D = 3 \cdot 2^k$ (`384`/`768`/`1536`/`3072`). |
| `quantizer` | — | 1-bit RaBitQ, `1+1` exact 2-bit Gaussian Lloyd-Max bipolar Plane-1 ($\tau_z = 0.98159883$), and $B$-bit Extended RaBitQ optimal critical-value quantization. |
| `fastscan` | — | 32-vector block `LUT6` FastScan (`AVX-512`, `AVX2`, `WASM SIMD128`, and IEEE-754 scalar reference) with unsigned `u16` accumulation (overflow-free up to $D = 4096$). |

## Repository Structure

- `include/cone_rabitq/` — Header-only C++20 SIMD core (zero external runtime dependencies).
- `python/` — `nanobind` C++20 $\leftrightarrow$ NumPy bindings and typed Python API (`cone_rabitq`).
- `js/` — Standalone ESM + inline WASM SIMD128 reference (`cone-rabitq-wasm.mjs`).
- `proofs/` — Machine-checked **Lean 4.36.0** (`Init`/`Std`-only positive + failing negative soundness pair), factored **Z3 `QF_NRA`**, and **SymPy/SciPy** formal certificates.
- `adapters/` — Drop-in host integrations for upstream `VectorDB-NTU/RaBitQ-Library` (native C++20 AVX-512), Meta `Faiss` (`IndexIVFRaBitQ` / `IndexIVFRaBitQFastScan`), and read-only multi-cone `embeddinggemma-2` RAG.
- `bench/` — Reproducible 4-regime dataset fetcher (`Text2Image`, `OpenAI-1536d`, `GIST-1M`), Haar-vs-structured transform calibration, and unified ablation matrix runner.
- `paper/` — Standalone Technical Report LaTeX source (`paper/main.tex`, `references.bib`) and deterministic JSON-driven vector figure/table generator (`generate_artifacts.py`).
- `tests/` — C++20 unit tests, 3-way C++20 $\leftrightarrow$ Python $\leftrightarrow$ JS/WASM parity CI, and offline synthetic smoke benchmarks.

## Quick Verification

```powershell
# 1. C++20 header-only tests (CMake + Ninja)
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build
ctest --test-dir build --output-on-failure

# 2. Python nanobind extension + Formal Certificates + 3-Way Parity CI
uv sync --group dev
uv run pytest proofs/ tests/ -q

# 3. JS / WASM SIMD128 tests
node --test js/test.mjs
```

## Technical Report & Citation

The standalone Technical Report (`paper/main.tex`, compiling to `Cone-RaBitQ-Technical-Report.pdf` attached to the `v1.0.0` GitHub Release) documents Theorems 1–3, Corollary 1, the zero-LUT-rebuild shared-query factored $\alpha^*$ algorithm, Lean 4.36.0 + Z3 formal certificates, and full 4-regime empirical benchmarks.

See [CITATION.cff](CITATION.cff) for citation metadata.

## Author & Acknowledgments

**Jordan D. Endres** (Independent Researcher — [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

This work made use of **Gemini 4 Neon xHigh** AI assistance for C++20/Python/WASM implementation drafting, Lean 4 and Z3 formal proof scripting, benchmark harness automation, and technical report editing. All mathematical statements, formal kernel checks, experimental protocols, and reported empirical results were independently verified by the author.

## License

MIT — see [LICENSE](LICENSE).
