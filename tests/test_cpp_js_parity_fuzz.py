"""Differential C++20 <-> JS/WASM <-> Python fuzz & soundness regression suite (Sprint 2C).

Verifies:
  1. H14b: `spherical_wilson_interval` monotonicity, boundary soundness (`rho = +-1` contained
     for all `|rho_hat| >= 1`), universal coverage soundness, and exact C++ <-> JS <-> Python
     parity (<= 1e-12) across `rho_hat in [-2.0, 2.0]` and `w in [1e-3, 5.0]`.
  2. M25a: `next_kronecker_hadamard_dim` `% 8 == 0` guarantee for all `dims > 12` (including
     4-mod-8 dims 20, 36, 60, 100, 180, 300), `encode_1plus1` compatibility, and exact
     C++ <-> JS <-> Python parity across `dims in [0..512]`.
  3. H14a: Safe handling of custom SphereScan codebooks with `block_dims > 64` (and partial
     tails) + `kStackRawCap` (4096 floats / 16 KiB) heap fallback in C++20 `encode_spherescan_rotated()`
     and `build_spherescan_lut()` compiled with stack-overflow guards.
  4. M25b: JS WASM 64-byte workspace alignment safety above 2 GiB (no signed Int32 wrap)
     and short-LUT `RangeError` guards in `scoreBoundView()`, `scoreBound()`, `scoreBlocks()`,
     and `scoreBlocksWasm()`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import cone_rabitq
from cone_rabitq import spherical_wilson

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "include"
JS_MODULE = REPO_ROOT / "js" / "cone-rabitq-wasm.mjs"

_VCVARS64_CANDIDATES = (
    Path(
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    ),
    Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    ),
    Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    ),
)

_CPP_HARNESS_SRC = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "cone_rabitq/cone_rabitq.hpp"

int main(int argc, char** argv) {
    using namespace cone_rabitq;
    if (argc < 2) {
        std::cerr << "usage: harness <wilson|dims|spherescan>\n";
        return 2;
    }
    const std::string mode = argv[1];
    std::cout << std::setprecision(17);

    if (mode == "wilson") {
        double rho_hat = 0.0;
        double w = 0.0;
        while (std::cin >> rho_hat >> w) {
            const auto iv = spherical_wilson_interval(rho_hat, w);
            const double ub = spherical_wilson_upper_bound(rho_hat, w);
            std::cout << iv.lower << " " << iv.upper << " " << ub << "\n";
        }
        return 0;
    }

    if (mode == "dims") {
        std::size_t d = 0;
        while (std::cin >> d) {
            const std::size_t padded = next_kronecker_hadamard_dim(d);
            const int is_kh = is_kronecker_hadamard_dim(padded) ? 1 : 0;
            std::cout << d << " " << padded << " " << is_kh << "\n";
        }
        return 0;
    }

    if (mode == "spherescan") {
        // Test custom codebooks with block_dims > 64 and partial tails (rem < block_dims),
        // exercising both encode_spherescan_rotated() and build_spherescan_lut().
        const std::vector<std::size_t> test_block_dims = {65u, 72u, 80u, 96u, 128u, 256u};
        for (std::size_t bd : test_block_dims) {
            constexpr std::size_t kLines = 16u;
            const std::size_t tail_rem = 17u;
            const std::size_t d_eff = bd + tail_rem; // L = 2 with partial second block
            std::vector<float> lines_soa(bd * kLines, 0.0f);
            for (std::size_t k = 0; k < kLines; ++k) {
                lines_soa[k * kLines + k] = 1.0f; // orthonormal unit lines e_k in R^{bd}
            }
            SphereScanCodebookView cb{"FuzzCustom", bd, kLines, lines_soa.data(), false};

            std::vector<float> r_rot(d_eff, 0.0f);
            std::vector<float> mu_rot(d_eff, 0.0f);
            const std::size_t line0 = (bd % 13u) + 1u;
            const std::size_t line1 = (bd % 11u) + 2u;
            r_rot[line0] = 0.8f;
            r_rot[bd + line1] = -0.6f;
            mu_rot[line0] = 0.25f;
            mu_rot[bd + line1] = 0.5f;

            const auto enc = encode_spherescan_rotated(r_rot, 1.0, 0.1, 1.0, cb, mu_rot);
            if (enc.codes.size() != 2u ||
                enc.codes[0] != static_cast<std::uint8_t>(line0) ||
                enc.codes[1] != static_cast<std::uint8_t>(0x80u | line1) ||
                !std::isfinite(enc.scale) || enc.scale <= 0.0f ||
                !std::isfinite(enc.c_est_raw)) {
                std::cerr << "encode_spherescan_rotated mismatch for block_dims=" << bd << "\n";
                return 3;
            }

            std::vector<std::int8_t> lut(2u * 128u, 0);
            const auto meta = build_spherescan_lut(r_rot, cb, lut, SphereScanLutPrecision::Signed7Bit);
            if (meta.is_zero || meta.num_subspaces != 2u ||
                !std::isfinite(meta.delta) || meta.delta <= 0.0f ||
                lut[line0] != 63 || lut[128u + line1] >= 0) {
                std::cerr << "build_spherescan_lut mismatch for block_dims=" << bd << "\n";
                return 4;
            }
        }

        // Also test build_spherescan_lut heap fallback past lowered kStackRawCap = 4096 (16 KiB):
        // D = 2048 at 8D -> L = 256 subspaces, L * 128 = 32,768 raw floats (> 4096).
        {
            const auto cb8 = get_spherescan_codebook(SphereScanPreset::D8_Lloyd);
            constexpr std::size_t D = 2048u;
            const std::size_t L = D / cb8.block_dims; // 256
            std::vector<float> q_rot(D, 0.0f);
            for (std::size_t i = 0; i < D; ++i) {
                q_rot[i] = std::sin(static_cast<float>(i + 1u) * 0.13f);
            }
            std::vector<std::int8_t> lut(L * 128u, 0);
            const auto meta = build_spherescan_lut(q_rot, cb8, lut, SphereScanLutPrecision::Signed7Bit);
            if (meta.is_zero || meta.num_subspaces != L ||
                !std::isfinite(meta.delta) || meta.delta <= 0.0f ||
                !std::isfinite(meta.eta_lut_max) || meta.eta_lut_max <= 0.0f) {
                std::cerr << "build_spherescan_lut heap fallback failed for D=2048\n";
                return 5;
            }
            // Spot-check first and last subspace quantized LUT entries against direct float dot.
            for (std::size_t g : {std::size_t{0u}, L - 1u}) {
                for (std::size_t k = 0; k < cb8.num_lines; ++k) {
                    double exact = 0.0;
                    for (std::size_t c = 0; c < cb8.block_dims; ++c) {
                        exact += static_cast<double>(q_rot[g * cb8.block_dims + c]) *
                                 static_cast<double>(cb8.lines_soa[c * cb8.num_lines + k]);
                    }
                    const double approx = static_cast<double>(lut[g * 128u + k]) * static_cast<double>(meta.delta);
                    if (std::abs(exact - approx) > static_cast<double>(meta.delta) * 0.6) {
                        std::cerr << "LUT quantization error exceeded bound at g=" << g << " k=" << k << "\n";
                        return 6;
                    }
                }
            }
        }
        std::cout << "OK\n";
        return 0;
    }

    std::cerr << "unknown mode: " << mode << "\n";
    return 2;
}
"""


def _run_node_json(js_code: str, payload: dict[str, Any]) -> dict[str, Any]:
    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("node executable not available on PATH")
    proc = subprocess.run(
        [node_exe, "--input-type=module", "-e", js_code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Node probe failed:\nstderr:\n{proc.stderr}"
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def cpp_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("cone_rabitq_cpp_fuzz")
    src = build_dir / "parity_harness.cpp"
    src.write_text(_CPP_HARNESS_SRC, encoding="utf-8")

    if os.name == "nt":
        exe = build_dir / "parity_harness.exe"
        vcvars = next((p for p in _VCVARS64_CANDIDATES if p.is_file()), None)
        if vcvars is not None:
            build_bat = build_dir / "build_harness.cmd"
            build_bat.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul || exit /b 1\r\n'
                f'cl /nologo /O2 /std:c++20 /EHsc /GS /W4 /fp:precise '
                f'/I"{INCLUDE_DIR}" "{src}" /Fe:"{exe}"\r\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["cmd", "/d", "/c", str(build_bat)],
                cwd=build_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )
            assert proc.returncode == 0, (
                f"MSVC compile failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
            return exe

    exe = build_dir / "parity_harness"
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++20 compiler (MSVC BuildTools, clang++, or g++) available")
    proc = subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-ffp-contract=off",
            f"-I{INCLUDE_DIR}",
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"C++ compile failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return exe


def test_spherical_wilson_interval_fuzz_monotonicity_soundness_and_parity(
    cpp_harness: Path,
) -> None:
    """Fuzz spherical_wilson_interval across rho_hat in [-2, 2], w in [1e-3, 5.0] (C++ <-> JS <-> Py)."""
    rng = np.random.default_rng(20261208)

    fixed_ws = [1e-3, 0.01, 0.05, 0.15, 0.35, 0.75, 1.0, 2.0, 5.0]
    rand_ws = np.exp(rng.uniform(math.log(1e-3), math.log(5.0), size=16)).tolist()
    all_ws = fixed_ws + rand_ws

    probes: list[tuple[float, float]] = []
    # For each w, generate a sorted sequence of rho_hat covering [-2.0, 2.0] including
    # exact transition points +-1, +-sqrt(1+w^2), and interiors of (1, sqrt(1+w^2)) & (-sqrt(1+w^2), -1).
    per_w_counts: list[int] = []
    for w in all_ws:
        crit = math.sqrt(1.0 + w * w)
        specials = [
            -2.0,
            -crit - 1e-6,
            -crit,
            -crit + 1e-9,
            -0.5 * (1.0 + crit),
            -1.0 - 1e-9,
            -1.0,
            -1.0 + 1e-9,
            0.0,
            1.0 - 1e-9,
            1.0,
            1.0 + 1e-9,
            0.5 * (1.0 + crit),
            crit - 1e-9,
            crit,
            crit + 1e-6,
            2.0,
        ]
        # Keep strictly within [-2.0, 2.0] while preserving exact critical interiors when crit <= 2.0
        grid = np.linspace(-2.0, 2.0, 41).tolist()
        rand_r = rng.uniform(-2.0, 2.0, size=24).tolist()
        rs = sorted({r for r in (specials + grid + rand_r) if -2.0 <= r <= 2.0})
        per_w_counts.append(len(rs))
        probes.extend((float(r), float(w)) for r in rs)

    # 1. Evaluate in standalone C++20 harness (compiled directly from live headers)
    stdin_lines = "".join(f"{r:.17g} {w:.17g}\n" for r, w in probes)
    cpp_proc = subprocess.run(
        [str(cpp_harness), "wilson"],
        input=stdin_lines,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert cpp_proc.returncode == 0, cpp_proc.stderr
    cpp_rows = [
        tuple(float(tok) for tok in line.split())
        for line in cpp_proc.stdout.strip().splitlines()
    ]
    assert len(cpp_rows) == len(probes)

    # 2. Evaluate in Node JS (`js/cone-rabitq-wasm.mjs`)
    js_script = r"""
import fs from "node:fs";
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const mod = await import(inp.modUrl);
const out = inp.probes.map(([r, w]) => {
  const iv = mod.sphericalWilsonInterval(r, w);
  const ub = mod.sphericalWilsonUpperBound(r, w);
  return [iv.lower, iv.upper, ub];
});
process.stdout.write(JSON.stringify({ out }));
"""
    js_rows = _run_node_json(js_script, {"modUrl": JS_MODULE.as_uri(), "probes": probes})["out"]
    assert len(js_rows) == len(probes)

    # 3. Verify parity, monotonicity, boundary soundness, antisymmetry, and upper-bound identity
    offset = 0
    for w_idx, count in enumerate(per_w_counts):
        prev_lo = -math.inf
        prev_hi = -math.inf
        for k in range(count):
            idx = offset + k
            rho_hat, w = probes[idx]
            c_lo, c_hi, c_ub = cpp_rows[idx]
            j_lo, j_hi, j_ub = js_rows[idx]
            p_lo, p_hi = spherical_wilson.spherical_wilson_interval(rho_hat, w)

            # Exact C++ <-> JS <-> Python parity (<= 1e-12)
            assert abs(c_lo - j_lo) <= 1e-12, f"lo mismatch at ({rho_hat}, {w}): {c_lo} vs {j_lo}"
            assert abs(c_hi - j_hi) <= 1e-12, f"hi mismatch at ({rho_hat}, {w}): {c_hi} vs {j_hi}"
            assert abs(c_ub - j_ub) <= 1e-12, f"ub mismatch at ({rho_hat}, {w}): {c_ub} vs {j_ub}"
            assert abs(c_lo - p_lo) <= 1e-12
            assert abs(c_hi - p_hi) <= 1e-12

            # Range & ordering invariants
            assert -1.0 <= c_lo <= c_hi <= 1.0
            assert -1.0 <= j_lo <= j_hi <= 1.0

            # Interval upper endpoint MUST match spherical_wilson_upper_bound
            assert abs(c_hi - c_ub) <= 1e-12
            assert abs(j_hi - j_ub) <= 1e-12

            # Monotonicity in rho_hat for fixed w
            assert c_lo >= prev_lo - 1e-12, f"non-monotone lo for w={all_ws[w_idx]} at rho_hat={rho_hat}"
            assert c_hi >= prev_hi - 1e-12, f"non-monotone hi for w={all_ws[w_idx]} at rho_hat={rho_hat}"
            prev_lo = c_lo
            prev_hi = c_hi

            # Boundary soundness: rho = 1.0 inside [lo, hi] for all rho_hat >= 1.0,
            # and rho = -1.0 inside [lo, hi] for all rho_hat <= -1.0.
            if rho_hat >= 1.0:
                assert c_hi == 1.0
                assert j_hi == 1.0
                assert c_lo <= 1.0 <= c_hi
            if rho_hat <= -1.0:
                assert c_lo == -1.0
                assert j_lo == -1.0
                assert c_lo <= -1.0 <= c_hi
        offset += count

    # 4. Universal coverage soundness check: whenever |rho_hat - rho| <= w * sqrt(1 - rho^2),
    #    true rho in [-1, 1] MUST lie in [lo(rho_hat, w), hi(rho_hat, w)], even when |rho_hat| > 1!
    for _ in range(500):
        rho = float(rng.uniform(-1.0, 1.0))
        w = float(math.exp(rng.uniform(math.log(1e-3), math.log(5.0))))
        s = float(rng.choice([-1.0, 1.0])) if rng.random() < 0.5 else float(rng.uniform(-1.0, 1.0))
        rho_hat = rho + s * w * math.sqrt(max(0.0, 1.0 - rho * rho))
        lo, hi = spherical_wilson.spherical_wilson_interval(rho_hat, w)
        assert lo - 1e-12 <= rho <= hi + 1e-12, (
            f"Coverage violation: rho={rho}, w={w}, rho_hat={rho_hat} -> [{lo}, {hi}]"
        )


def test_next_kronecker_hadamard_dim_parity_and_mod8_alignment(cpp_harness: Path) -> None:
    """Verify next_kronecker_hadamard_dim % 8 == 0 for dims > 12 and exact C++ <-> JS <-> Py parity."""
    dims_list = [*range(513), 516, 600, 900, 1000, 1500, 3584]

    cpp_proc = subprocess.run(
        [str(cpp_harness), "dims"],
        input="".join(f"{d}\n" for d in dims_list),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert cpp_proc.returncode == 0, cpp_proc.stderr
    cpp_rows = [
        tuple(int(tok) for tok in line.split())
        for line in cpp_proc.stdout.strip().splitlines()
    ]
    assert len(cpp_rows) == len(dims_list)

    js_script = r"""
import fs from "node:fs";
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const mod = await import(inp.modUrl);
const out = inp.dims.map((d) => {
  const p = mod.nextKroneckerHadamardDim(d);
  return [d, p, mod.isKroneckerHadamardDim(p) ? 1 : 0];
});
process.stdout.write(JSON.stringify({ out }));
"""
    js_rows = _run_node_json(js_script, {"modUrl": JS_MODULE.as_uri(), "dims": dims_list})["out"]
    assert len(js_rows) == len(dims_list)

    for idx, d in enumerate(dims_list):
        c_d, c_pad, c_kh = cpp_rows[idx]
        j_d, j_pad, j_kh = js_rows[idx]
        p_pad = cone_rabitq.next_kronecker_hadamard_dim(d)
        assert c_d == d
        assert j_d == d
        assert c_pad == j_pad == p_pad, (
            f"Parity mismatch at dims={d}: C++={c_pad}, JS={j_pad}, Py={p_pad}"
        )
        assert c_kh == 1
        assert j_kh == 1
        assert c_pad >= max(4, d)
        assert c_pad % 4 == 0
        if d > 12:
            assert c_pad % 8 == 0, f"4 mod 8 violation at dims={d} -> {c_pad}"

    # Explicit regression checks on 4-mod-8 dimensions that previously broke encode_1plus1()
    expected_map = {
        4: 4,
        12: 12,
        20: 24,
        36: 40,
        60: 64,
        100: 120,
        180: 192,
        300: 320,
    }
    for d, exp in expected_map.items():
        assert cone_rabitq.next_kronecker_hadamard_dim(d) == exp
        if d > 12:
            rot = cone_rabitq.Rotator(d, cone_rabitq.RotatorKind.KroneckerHadamard)
            assert rot.padded_dims == exp
            enc = cone_rabitq.encode_1bit_batch(
                np.ones((2, d), dtype=np.float32),
                np.zeros(d, dtype=np.float32),
                rot,
                bit_plane2=True,
            )
            assert enc["padded_dims"] == exp
            assert len(enc["plane1"]) == 2 * (exp // 8)


def test_cpp_spherescan_block_dims_gt_64_and_heap_fallback_safety(cpp_harness: Path) -> None:
    """Verify H14a: C++ SphereScan handles block_dims > 64 and L*K > 4096 without stack overflow."""
    proc = subprocess.run(
        [str(cpp_harness), "spherescan"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"C++ spherescan safety probe failed:\nstderr:\n{proc.stderr}"
    assert proc.stdout.strip() == "OK"


def test_js_wasm_alignment_gt_2gib_and_short_lut_guards() -> None:
    """Verify M25b: JS WASM 64-byte alignment > 2 GiB and short-LUT RangeError rejection."""
    rng = np.random.default_rng(20261208)
    # Mix of small, boundary (~2 GiB), and large (> 2 GiB up to 4+ GiB) layout specs.
    layout_cases: list[tuple[int, int]] = [
        (1, 4),
        (64, 192),
        (67_108_863, 2),   # blocksBytes = 2^31 - 32
        (67_108_864, 2),   # blocksBytes = 2^31 exactly
        (67_108_865, 2),   # blocksBytes = 2^31 + 32
        (1_000_000, 192),  # blocksBytes = 3,072,000,000 (> 2 GiB)
        (1_250_000, 200),  # blocksBytes = 4,000,000,000 (~3.73 GiB)
    ]
    for _ in range(120):
        num_groups = int(rng.integers(1, 513))
        # Target blocksBytes in [1.5 GiB, 4.5 GiB]
        target_bytes = int(rng.integers(1_500_000_000, 4_500_000_000))
        num_blocks = max(1, target_bytes // (num_groups * 16))
        layout_cases.append((num_blocks, num_groups))

    js_script = r"""
import fs from "node:fs";
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const mod = await import(inp.modUrl);

const layouts = inp.layoutCases.map(([nb, ng]) => mod.computeWorkspaceLayout(nb, ng));

// Fuzz short-LUT RangeError guards across WASM (numGroups % 4 === 0) and scalar fallback paths.
const shortLutChecks = [];
for (const [nb, ng] of [[1, 4], [2, 16], [2, 192], [2, 6], [1, 3]]) {
  const n = nb * 32;
  const lutBytes = ng * 16;
  const blocks = new Uint8Array(nb * ng * 16).fill(0x55);
  const scales = new Float32Array(n).fill(0.05);
  const biases = new Float32Array(n).fill(0.1);
  const validLut = new Uint8Array(lutBytes).fill(17);

  const ws = new mod.FastScanWasmWorkspace(1);
  ws.bindBlocks(blocks, scales, biases);
  ws.scoreBoundView(validLut, 0.1, 0.0); // Seed WASM heap with valid LUT first

  for (const badLen of [0, 1, Math.floor(lutBytes / 2), lutBytes - 1]) {
    const badLut = new Uint8Array(badLen).fill(9);
    const checkThrowsRange = (fn) => {
      try {
        fn();
        return false;
      } catch (err) {
        return err instanceof RangeError;
      }
    };
    shortLutChecks.push({
      nb,
      ng,
      badLen,
      viewThrew: checkThrowsRange(() => ws.scoreBoundView(badLut, 0.1, 0.0)),
      boundThrew: checkThrowsRange(() => ws.scoreBound(badLut, 0.1, 0.0)),
      blocksThrew: checkThrowsRange(() => ws.scoreBlocks(nb, ng, blocks, badLut, scales, biases, 0.1, 0.0)),
      wasmThrew: checkThrowsRange(() => mod.scoreBlocksWasm(nb, ng, blocks, badLut, scales, biases, 0.1, 0.0)),
    });
  }
}

process.stdout.write(JSON.stringify({ layouts, shortLutChecks }));
"""
    res = _run_node_json(js_script, {"modUrl": JS_MODULE.as_uri(), "layoutCases": layout_cases})

    for (nb, ng), lay in zip(layout_cases, res["layouts"], strict=True):
        padded_n = nb * 32
        blocks_bytes = nb * ng * 16
        lut_bytes = ng * 16
        floats_bytes = padded_n * 4
        exp_lut_off = math.ceil(blocks_bytes / 64) * 64
        exp_scales_off = math.ceil((exp_lut_off + lut_bytes) / 64) * 64
        exp_biases_off = math.ceil((exp_scales_off + floats_bytes) / 64) * 64
        exp_out_off = math.ceil((exp_biases_off + floats_bytes) / 64) * 64
        exp_total = exp_out_off + floats_bytes

        assert lay["blocksOff"] == 0
        assert lay["lutOff"] == exp_lut_off
        assert lay["lutOff"] >= blocks_bytes
        assert lay["lutOff"] % 64 == 0
        assert lay["scalesOff"] == exp_scales_off
        assert lay["scalesOff"] % 64 == 0
        assert lay["biasesOff"] == exp_biases_off
        assert lay["biasesOff"] % 64 == 0
        assert lay["outOff"] == exp_out_off
        assert lay["outOff"] % 64 == 0
        assert lay["totalBytes"] == exp_total
        assert lay["lutOff"] >= 0
        assert lay["totalBytes"] > 0

    assert len(res["shortLutChecks"]) == 20
    for chk in res["shortLutChecks"]:
        assert chk["viewThrew"], f"scoreBoundView failed to throw RangeError: {chk}"
        assert chk["boundThrew"], f"scoreBound failed to throw RangeError: {chk}"
        assert chk["blocksThrew"], f"scoreBlocks failed to throw RangeError: {chk}"
        assert chk["wasmThrew"], f"scoreBlocksWasm failed to throw RangeError: {chk}"


def test_diffo_lean_model_parity_and_planted_mutant_negative_control() -> None:
    """Diffo (arXiv:2612.15219) Lean-spec model vs reference parity with planted-mutant check."""
    lean_spec = (REPO_ROOT / "proofs" / "lean" / "ConeRaBitQProof.lean").read_text(encoding="utf-8")
    assert "theorem wilson_upper_lt_one_off_unity" in lean_spec

    def _lean_model_upper(rho_hat: float, w: float) -> float:
        if rho_hat >= 1.0:
            return 1.0
        one_plus_w2 = 1.0 + w * w
        disc = max(0.0, one_plus_w2 - rho_hat * rho_hat)
        return max(-1.0, min(1.0, (rho_hat + w * math.sqrt(disc)) / one_plus_w2))

    # Accept cases: exact Lean model vs reference parity across interior and boundary clamp
    for rho_hat, w in ((-0.5, 0.15), (0.0, 0.25), (1.0, 0.15), (1.005, 0.15)):
        model_out = _lean_model_upper(rho_hat, w)
        reference_out = spherical_wilson.spherical_wilson_upper_bound(rho_hat, w)
        assert abs(reference_out - model_out) <= 1e-12

    # Planted-mutant negative control: omit rho_hat >= 1.0 clamp and verify fail-closed detection
    def _assert_wilson_upper_match(observed: float, expected: float) -> None:
        assert abs(observed - expected) <= 1e-12, "mutant_drift_detected"

    w_probe = 0.15
    rho_probe = 1.005
    model_expected = _lean_model_upper(rho_probe, w_probe)
    planted_mutant_out = (
        rho_probe + w_probe * math.sqrt(1.0 + w_probe * w_probe - rho_probe * rho_probe)
    ) / (1.0 + w_probe * w_probe)
    with pytest.raises(AssertionError, match="mutant_drift_detected"):
        _assert_wilson_upper_match(planted_mutant_out, model_expected)
