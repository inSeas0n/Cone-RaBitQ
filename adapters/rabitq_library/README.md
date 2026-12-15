# RaBitQ-Library Native C++20 Adapter (`adapters/rabitq_library/`)

Zero-FFI-bias C++20 adapter plugging `Cone-RaBitQ` (`spherical_wilson` + zero-LUT-rebuild shared-query factored `cone_axis` $`\alpha^{\ast}`$) directly onto upstream `VectorDB-NTU/RaBitQ-Library`'s own compiled `AVX2`/`AVX-512` `split_batch_estdist` FastScan kernel and `FhtKacRotator`.

## Key Systems Insight: Zero Per-Cluster LUT Rebuilds

`RaBitQ-Library` builds one shared `SplitBatchQuery` LUT per query across all `nprobe` clusters, folding fixed $\alpha = 1$ centroid correction into `f_add`. By recovering $c_{\text{est}} = s_i \langle \bar{\mathbf{o}}_i, \mathbf{c}_k \rangle$ algebraically from `f_add` (`0.5 * (f_add - ||r||^2)` for $L_2$; `f_add - 1 + <r, c>` for IP), `cone_rabitq_ivf_adapter.hpp` evaluates:

```math
\widehat{\langle \mathbf{r}_i, \mathbf{q} - \alpha^{\ast} \mathbf{c}_k \rangle} = s_i \langle \bar{\mathbf{o}}_i, \mathbf{q} \rangle - \alpha^{\ast} c_{\text{est}}
```

using **the exact same single shared AVX-512 FastScan LUT** (zero LUT rebuilds across `nprobe` clusters and zero extra bytes on Cosine/IP), then propagates the estimate through `cone_rabitq::spherical_wilson_upper_bound`.

## Building on Linux / WSL2

```bash
# 1. Build upstream RaBitQ-Library (AVX2/AVX-512)
cmake -S third_party/RaBitQ-Library -B /tmp/rabitqlib_build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRABITQ_BUILD_SAMPLES=OFF -DRABITQ_BUILD_TESTS=OFF
cmake --build /tmp/rabitqlib_build -j

# 2. Build the zero-FFI-bias ablation benchmark binary
cmake -S adapters/rabitq_library -B /tmp/cr_rabitqlib_adapter -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRABITQ_BUILD_DIR=/tmp/rabitqlib_build
cmake --build /tmp/cr_rabitqlib_adapter -j
```
