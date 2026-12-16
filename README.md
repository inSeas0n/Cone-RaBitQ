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
  <a href="https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/Cone-RaBitQ/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-30b89b?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/cone-rabitq"><img src="https://img.shields.io/badge/Explorer-jordanendres.com-7472fe?style=flat-square" alt="Interactive Theorem Explorer"></a>
  <a href="https://jordanendres.com/papers/cone-rabitq.pdf"><img src="https://img.shields.io/badge/Preprint-18pp_PDF-0f9d58?style=flat-square" alt="18-Page Preprint PDF"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [Agent Index](llms.txt) · [All 16 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# Cone-RaBitQ (`v3.0.0`)

`Cone-RaBitQ` is a header-only C++20 (`AVX-512+GFNI+VBMI` / `AVX2`), Python `nanobind`, WASM SIMD128, and zero-SDK `sm_89` CUDA `lop3.b32` library for codebook-free vector quantization and pruning across Cosine, Inner Product (MIPS), and unnormalized L2 search. It pairs orthogonal cone-axis `α*` projection and exact Spherical–Wilson error bounds with algebraic 24D `GFNI-Golay/Leech` and `Progressive Split-Slab 2xGolay` codecs backed by 61 machine-checked Lean 4.36.0 theorems and Z3 `QF_NRA` proofs.

### Key Verified Results (`v3.0.0`)

| Benchmark / Gate | Baseline | **Cone-RaBitQ `v3.0.0`** | Measured Gain |
| :--- | :--- | :--- | :--- |
| **GIST-1M (`1M × 960d`) IVF-64** (`97.36%` R@10) | `1b`: `1,109 QPS` · `SS-8D`: `1,804 QPS` | **`GFNI-Leech-0.75b`: `1,887 QPS` (`88.9 MiB` L3)** | **`#1 QPS` (`+70.2%` vs 1b) · `0.0000` LBviol** |
| **GIST-1M (`1M × 960d`) IVF-128** (`99.56%` R@10) | `SS-8D`: `1,046 QPS` · `1b`: `1,775` rer | **`Prog-2xGolay`: `1,183 QPS`** · **`GFNI-2xGolay`: `453.4` rer** | **`+13.0%` QPS vs `SS-8D` · `-74.5%` reranks** |
| **OpenAI-1536d (`100K × 1536d`) IVF-16/64** | `1b`: `9,559 / 5,319 QPS` (`224/238` rer) | **`GFNI-2xGolay`: `11,493 QPS` (`135/140` rer)** | **`-41%` reranks · `4.5 µs` LUT build** |
| **RTX 4070 Ti SUPER (`sm_89`) Cold-L2** | `FP16`: `0.15 Bv/s` · `1b`: `4.14 Bv/s` | **`GFNI-G8-0.333b`: `8.49 Bv/s`** · **`Prog-2xGolay`: `4.98 Bv/s`** | **`57.6×` vs FP16 · `+20.4%` vs 1b (`lop3.b32`)** |
| **GIST-1M vs Meta `Faiss 1.16.1`** | `Faiss` `k_f=64`: `640` reranks | **`Cone-RaBitQ`: `118.0` / `126.4` reranks** | **`5.43×` / `5.06×` fewer reranks + higher R@10** |
| **Formal & Cross-ISA Parity** | IEEE-754 scalar reference | **C++20 / Python / WASM / CUDA `sm_89`** | **`0.0f` bit-exact · 61 Lean 4.36.0 + 3 neg gates** |

> **Honest Regime Boundary (`T2I-200K`, `D = 200`):** 24D blocks pad `200 -> 216` while `SphereScan-8D` divides `200` cleanly (`12,461` vs `11,663 QPS`); gate `Progressive-2xGolay` to `D >= 768` where Stage-1 survival stays `<= 4%`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Cone-RaBitQ v3.0.0 benchmarks on GIST-1M AVX-512+GFNI L3 V-Cache IVF and RTX 4070 Ti SUPER sm_89 CUDA" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```powershell
# 1. C++20 header-only tests (CMake + Ninja: scalar, AVX2, AVX-512+GFNI+VBMI)
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build && ctest --test-dir build --output-on-failure

# 2. Python nanobind bindings + 61 Lean 4 / Z3 / SymPy formal certificates + parity
uv sync --group dev && uv run pytest proofs/ tests/ -q

# 3. Standalone Lean 4.36.0 proof check & JS/WASM SIMD128 suite
lean proofs/lean/ConeRaBitQProof.lean
node --test js/test.mjs
```

## Deep-Dive Documentation

- **Core Primitives & Layout:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — `golay_leech`, `spherical_wilson`, `cone_axis`, `spherescan_codebooks`, `rotator`, `AsymmetricLatticeProof`, and directory layout.
- **Full Benchmarks & Boundaries:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete `GIST-1M`, `OpenAI-1536d`, `T2I-200K`, `sm_89` CUDA, and `Faiss 1.16.1` tables plus raw `results/` manifests.
- **Technical Report & Explorer:** [`paper/main.tex`](paper/main.tex) · [18-Page Preprint PDF](https://jordanendres.com/papers/cone-rabitq.pdf) · [Interactive Theorem Explorer](https://jordanendres.com/cone-rabitq).
- **Agent & Verification Metadata:** [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`CITATION.cff`](CITATION.cff) · Concept DOI [`10.5281/zenodo.24975817`](https://doi.org/10.5281/zenodo.24975817) (`v2.0.0`: [`25025078`](https://doi.org/10.5281/zenodo.25025078); `v1.0.0`: [`24975818`](https://doi.org/10.5281/zenodo.24975818)).

<details>
<summary>BibTeX Citation (Cone-RaBitQ v3.0.0)</summary>

```bibtex
@software{endres2026conerabitq,
  author       = {Jordan D. Endres},
  title        = {Cone-RaBitQ v3.0.0: Cone-Axis $\alpha^*$ Projection, Exact Spherical--Wilson Bounds, Algebraic 24D GFNI-Golay/Leech \& Progressive 2xGolay Codecs, and 61 Lean 4.36.0 Proofs},
  year         = {2026},
  month        = dec,
  version      = {3.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25184750},
  url          = {https://doi.org/10.5281/zenodo.25184750}
}
```

</details>

## Licensing & Attribution

- **Code** (`include/`, `cuda/`, `python/`, `js/`, `adapters/`, `bench/`, `tests/`): **MIT** ([LICENSE](LICENSE)). **Data & Proofs** (`results/`, `paper/tables/`, `proofs/lean/`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Report** (`paper/main.tex`, `paper/figures/`): **CC-BY-4.0**.
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and manuscript drafts are developed with AI assistance (Gemini 4 Neon xHigh); all mathematical statements, Lean 4 / Z3 proofs, and empirical benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
