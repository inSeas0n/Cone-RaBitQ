<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="Cone-RaBitQ v3.1.0: C++20 AVX-512+GFNI / CUDA sm_89 / WASM multi-layer Golay quantization with 112 Lean 4.36.0 proofs" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/Cone-RaBitQ/releases/tag/v3.1.0"><img src="https://img.shields.io/github/v/release/inSeas0n/Cone-RaBitQ?style=flat-square&color=3085ff&label=Release" alt="Release v3.1.0"></a>
  <a href="https://doi.org/10.5281/zenodo.24975817"><img src="https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.24975817-3085ff?style=flat-square" alt="Concept DOI"></a>
  <a href="https://github.com/inSeas0n/Cone-RaBitQ/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/Cone-RaBitQ/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-30b89b?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/cone-rabitq"><img src="https://img.shields.io/badge/Explorer-jordanendres.com-7472fe?style=flat-square" alt="Interactive Theorem Explorer"></a>
  <a href="https://jordanendres.com/papers/cone-rabitq.pdf"><img src="https://img.shields.io/badge/Preprint-18pp_PDF-0f9d58?style=flat-square" alt="18-Page Preprint PDF"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [Agent Index](llms.txt) · [All 16 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# Cone-RaBitQ (`v3.1.0`)

Header-only C++20 (`AVX-512+GFNI+VBMI` / `AVX2` / scalar), Python `nanobind`, WASM SIMD128, and zero-SDK `sm_89` CUDA library for codebook-free vector quantization and exact Spherical–Wilson pruning across Cosine, MIPS, and L2. `v3.1.0` adds **`GFNI-3xGolay` (`1.5 bpd`, `4:3:2`)**, **`GFNI-4xGolay` (`2.0 bpd`, `8:6:4:3`)**, and **`Progressive Split-Slab 0.5b -> 1.5b/2.0b`** sharing one `8 KiB` `vpermb` LUT (`0` query CVP), backed by **112 Pure-`Init` Lean `4.36.0` theorems** (`5`-kernel `C3/A`, `6` negative gates) and Z3 `QF_NRA` proofs.

### Key Verified Results (`v3.1.0` vs `ExRaBitQ-2.0b` & `E8Q-FS-1.0b`)

| Benchmark | Baseline (`ExRaBitQ-2.0b` / `E8Q-FS`) | **Cone-RaBitQ `v3.1.0`** | Measured Gain |
| :--- | :--- | :--- | :--- |
| **GIST-1M (`1M×960d`, L2)** | `ExRaBitQ-2b`: `1,256 / 486 QPS` (`1,251–1,533` rer) | **`GFNI-4x`: `242–257` rer (`1,821` @32)** · **`Prog-3x`: `1,091 QPS` @128** | **`5.97×` fewer reranks · `2.24×` QPS @99.56% R@10 · `0.0000` LBviol** |
| **OpenAI-1536d (`100K×1536d`)** | `ExRaBitQ-2b`: `7,893 / 3,703 QPS` (`175–183` rer) | **`GFNI-3x`: `9,976` QPS @16 (`107` rer)** · **`GFNI-4x`: `95–98` rer** | **`-46.7%` reranks · `+42.8%` QPS (`Prog-3x` @64) · `0.0000` LBviol** |
| **Hippo-768d (`50K×768d`)** | `ExRaBitQ-2b`: `16,583 / 7,146 QPS` (`182–185` rer) | **`GFNI-3x`: `20,116` QPS @16** · **`GFNI-4x`: `94` rer** · **`Prog-3x`: `10,114` @64** | **`-49.1%` reranks · `+41.5%` QPS @99.96% R@10** |
| **RTX 4070 Ti SUPER (`sm_89`)** | `ExRaBitQ-2b`: `2.17 Bv/s` · `E8Q-FS`: `3.70 Bv/s` | **`Prog-3x`: `4.07 Bv/s`** · **`Prog-4x`: `3.66 Bv/s`** (`GIST-1M` Cold-L2) | **`+87.6%` vs `ExRaBitQ-2b` · `+10.0%` vs `E8Q-FS` · `0 B` spills** |
| **Stage-0 (`D=768/960/1536`)** | `ExRaBitQ-2b`: `9.25 dB` (`0.313 Bv/s` @768) | **`GFNI-4x`: `9.85 dB` (`+0.59 dB`)** · **`GFNI-3x`: `0.448 Bv/s` (`+43%`)** | **Wins SQNR, raw R@10 (`+1.1–1.9%`), reranks & QPS simultaneously** |
| **Formal & Cross-ISA Parity** | Scalar IEEE-754 C++20 reference | **Scalar / AVX2 / AVX-512+GFNI / Python / WASM / CUDA `sm_89`** | **`0.0f` bit-exact · `112` Lean 4.36.0 (`16` new, `0` Classical.choice) + `6` neg** |

> **Honest Regime Boundaries:** (1) **`>= 4.0 bpd` Honest Kill (`~3.2 bpd` crossover):** Multi-layer `GFNI-Golay` leads through `2.0 bpd` (`+0.59 dB`), then loses to scalar `ExRaBitQ-4b` at `4.0 bpd` (`-0.74 dB`, `18.30` vs `19.04 dB`, `8×` LUT passes) — use `ExRaBitQ-4b` for `>= 4.0 bpd`. (2) **Query-time `Lambda_24` Voronoi CVP:** Exact CVP (`~300–500 ops/24D`) is `>100×` slower than `vpermb` LUT scan; `encode_g24` runs strictly offline (`0` query CVP). (3) **`D = 200` (`T2I-200K`):** 24D blocks pad `200 -> 216`; gate `Progressive` to `D >= 768` (`<= 4%` S1 survival).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Cone-RaBitQ GIST-1M AVX-512+GFNI and RTX 4070 Ti SUPER sm_89 benchmarks" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```powershell
cmake -B build -G Ninja -DCONE_RABITQ_BUILD_TESTS=ON -DCONE_RABITQ_BUILD_PYTHON=OFF
cmake --build build && ctest --test-dir build --output-on-failure
uv sync --group dev && uv run pytest proofs/ tests/ -q
(cd proofs/lean && lake build) && node --test js/test.mjs
```

## Documentation & Metadata

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`paper/main.tex`](paper/main.tex) · [18pp Preprint](https://jordanendres.com/papers/cone-rabitq.pdf) · [Theorem Explorer](https://jordanendres.com/cone-rabitq)
- [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`CITATION.cff`](CITATION.cff) · Concept DOI [`10.5281/zenodo.24975817`](https://doi.org/10.5281/zenodo.24975817) (`v3.0.0`: [`25184750`](https://doi.org/10.5281/zenodo.25184750); `v2.0.0`: [`25025078`](https://doi.org/10.5281/zenodo.25025078); `v1.0.0`: [`24975818`](https://doi.org/10.5281/zenodo.24975818))

<details>
<summary>BibTeX Citation (Cone-RaBitQ v3.1.0)</summary>

```bibtex
@software{endres2026conerabitq,
  author       = {Jordan D. Endres},
  title        = {Cone-RaBitQ v3.1.0: Multi-Layer Algebraic 24D GFNI-Golay (1.5/2.0 bpd), Progressive Split-Slab 0.5b->2.0b SIMD/CUDA Codecs, Exact Spherical--Wilson Bounds, and 112 Lean 4.36.0 Proofs},
  year         = {2026},
  month        = dec,
  version      = {3.1.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24975817},
  url          = {https://doi.org/10.5281/zenodo.24975817}
}
```

</details>

## Licensing & Attribution

- **Code** (`include/`, `cuda/`, `python/`, `js/`, `adapters/`, `bench/`, `tests/`): **MIT** ([LICENSE](LICENSE)). **Data & Proofs** (`results/`, `paper/tables/`, `proofs/lean/`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Report** (`paper/main.tex`, `paper/figures/`): **CC-BY-4.0**.
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and manuscript drafts are developed with AI assistance (Gemini 4 Neon xHigh); all mathematical statements, Lean 4 / Z3 proofs, and empirical benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
