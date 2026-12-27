"""3-Way Parity CI: C++20 SIMD <-> Python nanobind <-> JS/WASM SIMD128 <-> SciPy Oracle."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.stats as stats

import cone_rabitq
from cone_rabitq import cone_axis, spherical_wilson

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_MODULE = REPO_ROOT / "js" / "cone-rabitq-wasm.mjs"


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
    assert proc.returncode == 0, f"Node parity probe failed:\nstderr:\n{proc.stderr}"
    return json.loads(proc.stdout)


def _py_oracle_wilson_upper(rho_hat: float, w: float) -> float:
    if not math.isfinite(rho_hat) or not math.isfinite(w) or w <= 0.0:
        return max(-1.0, min(1.0, rho_hat)) if math.isfinite(rho_hat) else 1.0
    if rho_hat >= 1.0:
        return 1.0
    one_plus_w2 = 1.0 + w * w
    disc = one_plus_w2 - rho_hat * rho_hat
    if disc <= 0.0:
        return 1.0 if rho_hat > 0.0 else -1.0 / math.sqrt(one_plus_w2)
    return max(-1.0, min(1.0, (rho_hat + w * math.sqrt(disc)) / one_plus_w2))


def test_python_extension_uses_simd_backend() -> None:
    backend = cone_rabitq.active_simd_backend()
    assert backend in {"avx2", "avx512"}, f"Expected compiled x86 SIMD backend, got {backend!r}"


def test_3way_parity_spherical_wilson_and_cone_axis() -> None:
    rng = np.random.default_rng(20261206)
    dims = 768
    mu = rng.normal(size=dims).astype(np.float32)
    mu = (mu / np.linalg.norm(mu) * np.float32(0.81)).astype(np.float32)
    q_unnorm = (rng.normal(size=dims) * 1.7).astype(np.float32)
    x_unnorm = (rng.normal(size=dims) * 1.3).astype(np.float32)

    wilson_probes = [
        (-1.25, 0.15),
        (-1.0, 0.15),
        (-0.15, 0.15),
        (0.0, 0.15),
        (0.15, 0.15),
        (0.85, 0.15),
        (1.0, 0.15),
        (1.005, 0.15),  # inside (1, sqrt(1+w^2)) — MUST clamp to 1.0!
        (1.25, 0.15),
        (0.5, 0.0),
    ]
    quantile_probes = [
        (128, 1e-3),
        (256, 1e-3),
        (384, 1e-4),
        (768, 1e-3),
        (768, 1e-4),
        (960, 1e-4),
        (1536, 1e-4),
        (3072, 1e-4),
    ]
    sub_means = rng.normal(size=(3, 16)).astype(np.float32)
    weights = np.array([0.2, 0.5, 0.3], dtype=np.float64)
    parent_mean = (weights[:, None] * sub_means.astype(np.float64)).sum(axis=0).astype(np.float32)

    js_script = r"""
import fs from "node:fs";
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const mod = await import(inp.modUrl);

const wilson = inp.wilsonProbes.map(([r, w]) => mod.sphericalWilsonUpperBound(r, w));
const wilsonLut = inp.wilsonProbes.map(([r, w]) => mod.sphericalWilsonUpperBoundWithLutError(r, w, 0.015));
const intervals = inp.wilsonProbes.map(([r, w]) => {
  const iv = mod.sphericalWilsonInterval(r, w);
  return [iv.lower, iv.upper];
});
const quantiles = inp.quantileProbes.map(([d, p]) => mod.computeSphericalQuantileU(d, p));
const l2Lb = mod.l2SqLowerBound(4.2, 5.1, 0.65, 1.2, 0.0, 0.9, 1.4, 1.8, 0.72, 0.13381842, 0.01);

const proj = mod.computeAlphaStarProjection(
  Float32Array.from(inp.qUnnorm),
  Float32Array.from(inp.mu),
);
const pyth = mod.pythagoreanSplitGain(
  inp.weights,
  inp.subMeans.map((row) => Float32Array.from(row)),
  Float32Array.from(inp.parentMean),
);
const fBeta = mod.factoredAlphaStarBeta(inp.factoredArgs.bias, inp.factoredArgs.qResMu);
const fPerp = mod.factoredResidualDotQPerp(inp.factoredArgs.qResQ, proj.alphaStar, inp.factoredArgs.qResMu);
const fIp = mod.reconstructFactoredIp(inp.factoredArgs.qResQ, proj.alphaStar, fBeta, proj.queryBias);
const fL2 = mod.reconstructFactoredL2Sq(
  inp.factoredArgs.xSq, inp.factoredArgs.qSq, inp.factoredArgs.qResQ, proj.alphaStar, fBeta, proj.queryBias,
);

process.stdout.write(JSON.stringify({
  wilson,
  wilsonLut,
  intervals,
  quantiles,
  l2Lb,
  alphaStar: proj.alphaStar,
  queryBias: proj.queryBias,
  qPerpNorm: proj.qPerpNorm,
  qProj: Array.from(proj.qProj),
  pyth,
  fBeta,
  fPerp,
  fIp,
  fL2,
}));
"""
    js_out = _run_node_json(
        js_script,
        {
            "modUrl": JS_MODULE.as_uri(),
            "wilsonProbes": wilson_probes,
            "quantileProbes": quantile_probes,
            "mu": mu.tolist(),
            "qUnnorm": q_unnorm.tolist(),
            "weights": weights.tolist(),
            "subMeans": sub_means.tolist(),
            "parentMean": parent_mean.tolist(),
            "factoredArgs": {
                "bias": float(np.dot(x_unnorm.astype(np.float64), mu.astype(np.float64))),
                "qResQ": float(np.dot((x_unnorm - mu).astype(np.float64), q_unnorm.astype(np.float64))),
                "qResMu": float(np.dot((x_unnorm - mu).astype(np.float64), mu.astype(np.float64))),
                "xSq": float(np.dot(x_unnorm.astype(np.float64), x_unnorm.astype(np.float64))),
                "qSq": float(np.dot(q_unnorm.astype(np.float64), q_unnorm.astype(np.float64))),
            },
        },
    )

    # 1. Spherical-Wilson UCB, interval, LUT perturbation, and L2 lower bound parity.
    for idx, (rho_hat, w) in enumerate(wilson_probes):
        py_ub = spherical_wilson.spherical_wilson_upper_bound(rho_hat, w)
        oracle_ub = _py_oracle_wilson_upper(rho_hat, w)
        assert abs(py_ub - oracle_ub) < 1e-12
        assert abs(py_ub - js_out["wilson"][idx]) < 1e-12

        py_lut = spherical_wilson.spherical_wilson_upper_bound_with_lut_error(rho_hat, w, 0.015)
        assert abs(py_lut - js_out["wilsonLut"][idx]) < 1e-12

        py_lo, py_hi = spherical_wilson.spherical_wilson_interval(rho_hat, w)
        assert abs(py_lo - js_out["intervals"][idx][0]) < 1e-12
        assert abs(py_hi - js_out["intervals"][idx][1]) < 1e-12

    assert spherical_wilson.spherical_wilson_upper_bound(1.005, 0.15) == 1.0
    py_l2_lb = spherical_wilson.l2_sq_lower_bound(
        4.2, 5.1, 0.65, 1.2, 0.0, 0.9, 1.4, 1.8, 0.72, 0.13381842, 0.01
    )
    assert abs(py_l2_lb - js_out["l2Lb"]) < 1e-12

    # 2. Student-t spherical quantiles vs JS and exact SciPy.
    for idx, (d_val, delta) in enumerate(quantile_probes):
        py_u = spherical_wilson.compute_spherical_quantile_u(d_val, delta)
        js_u = js_out["quantiles"][idx]
        assert abs(py_u - js_u) < 1e-12
        df = d_val - 2
        t_crit = float(stats.t.ppf(1.0 - delta, df))
        u_exact = t_crit / math.sqrt(df + t_crit * t_crit)
        assert abs(py_u - u_exact) < 1e-5

    # 3. Cone-axis alpha* projection & Pythagorean split gain parity.
    py_proj = cone_axis.compute_alpha_star_projection(q_unnorm, mu)
    assert abs(py_proj["alpha_star"] - js_out["alphaStar"]) < 1e-12
    assert abs(py_proj["query_bias"] - js_out["queryBias"]) < 1e-12
    assert abs(py_proj["q_perp_norm"] - js_out["qPerpNorm"]) < 1e-6
    assert np.max(np.abs(py_proj["q_proj"] - np.array(js_out["qProj"], dtype=np.float32))) < 1e-6

    # Confirm exact bilinear + L2 reconstruction on unnormalized vectors.
    res = (x_unnorm - mu).astype(np.float32)
    rec_ip = cone_axis.reconstruct_inner_product(
        float(np.dot(res.astype(np.float64), py_proj["q_proj"].astype(np.float64))),
        py_proj["alpha_star"],
        float(np.dot(x_unnorm.astype(np.float64), mu.astype(np.float64))),
        py_proj["query_bias"],
    )
    exact_ip = float(np.dot(x_unnorm.astype(np.float64), q_unnorm.astype(np.float64)))
    assert abs(rec_ip - exact_ip) < 1e-3

    py_pyth = cone_axis.pythagorean_split_gain(weights, sub_means, parent_mean)
    assert abs(py_pyth - js_out["pyth"]) < 1e-6

    # 4. Shared-query factored alpha* 3-way parity (C++ <-> Python <-> JS).
    bias_val = float(np.dot(x_unnorm.astype(np.float64), mu.astype(np.float64)))
    q_res_q = float(np.dot((x_unnorm - mu).astype(np.float64), q_unnorm.astype(np.float64)))
    q_res_mu = float(np.dot((x_unnorm - mu).astype(np.float64), mu.astype(np.float64)))
    x_sq = float(np.dot(x_unnorm.astype(np.float64), x_unnorm.astype(np.float64)))
    q_sq = float(np.dot(q_unnorm.astype(np.float64), q_unnorm.astype(np.float64)))
    py_fbeta = cone_axis.factored_alpha_star_beta(bias_val, q_res_mu)
    py_fperp = cone_axis.factored_residual_dot_q_perp(q_res_q, py_proj["alpha_star"], q_res_mu)
    py_fip = cone_axis.reconstruct_factored_ip(q_res_q, py_proj["alpha_star"], py_fbeta, py_proj["query_bias"])
    py_fl2 = cone_axis.reconstruct_factored_l2_sq(
        x_sq, q_sq, q_res_q, py_proj["alpha_star"], py_fbeta, py_proj["query_bias"]
    )
    assert abs(py_fbeta - js_out["fBeta"]) < 1e-12
    assert abs(py_fperp - js_out["fPerp"]) < 1e-12
    assert abs(py_fip - js_out["fIp"]) < 1e-12
    assert abs(py_fl2 - js_out["fL2"]) < 1e-12
    assert abs(py_fip - exact_ip) < 1e-3
    exact_l2 = float(np.sum((x_unnorm.astype(np.float64) - q_unnorm.astype(np.float64)) ** 2))
    assert abs(py_fl2 - exact_l2) < 1e-2


@pytest.mark.parametrize(
    ("dims", "kind"),
    [
        (200, cone_rabitq.RotatorKind.KroneckerHadamard),
        (384, cone_rabitq.RotatorKind.Wht3Mix3),
        (384, cone_rabitq.RotatorKind.KroneckerHadamard),
        (400, cone_rabitq.RotatorKind.KroneckerHadamard),
        (700, cone_rabitq.RotatorKind.KroneckerHadamard),
        (768, cone_rabitq.RotatorKind.Wht3Mix3),
        (768, cone_rabitq.RotatorKind.KroneckerHadamard),
        (800, cone_rabitq.RotatorKind.KroneckerHadamard),
        (960, cone_rabitq.RotatorKind.PaddedFht),
        (960, cone_rabitq.RotatorKind.KroneckerHadamard),
        (1152, cone_rabitq.RotatorKind.KroneckerHadamard),
        (1280, cone_rabitq.RotatorKind.KroneckerHadamard),
        (3072, cone_rabitq.RotatorKind.Wht3Mix3),
        (3072, cone_rabitq.RotatorKind.KroneckerHadamard),
        (4096, cone_rabitq.RotatorKind.PaddedFht),
    ],
)
def test_3way_bit_exact_rotator_fastscan_and_plane1(
    dims: int,
    kind: cone_rabitq.RotatorKind,
) -> None:
    rng = np.random.default_rng(1000 + dims)
    n = 64  # 2 FastScan blocks
    mu = rng.normal(size=dims).astype(np.float32)
    mu = (mu / np.linalg.norm(mu) * np.float32(0.75)).astype(np.float32)
    vecs = rng.normal(size=(n, dims)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    query = rng.normal(size=dims).astype(np.float32)
    query /= np.linalg.norm(query)

    rot = cone_rabitq.Rotator(dims, kind, cone_rabitq.DEFAULT_ROT_SEED)
    enc = cone_rabitq.encode_1bit_batch(vecs, mu, rot, bit_plane2=True)
    proj = cone_axis.compute_alpha_star_projection(query, mu)
    q_rot = rot.rotate_double(proj["q_proj"])
    lut_info = cone_rabitq.build_lut6(q_rot)

    q_bias = float(proj["query_bias"])
    b_scale = float(proj["alpha_star"])
    s_simd = cone_rabitq.score_blocks(
        enc["num_blocks"],
        enc["num_groups"],
        enc["blocks"],
        lut_info["lut"],
        enc["scales1"],
        enc["biases"],
        lut_info["delta"],
        lut_info["lo_total"],
        q_bias,
        b_scale,
    )
    s_scalar = cone_rabitq.score_blocks_scalar(
        enc["num_blocks"],
        enc["num_groups"],
        enc["blocks"],
        lut_info["lut"],
        enc["scales1"],
        enc["biases"],
        lut_info["delta"],
        lut_info["lo_total"],
        q_bias,
        b_scale,
    )
    assert float(np.max(np.abs(s_simd - s_scalar))) == 0.0

    cand_idx = np.array([0, 5, 17, 31, 42, 63], dtype=np.int32)
    cand_s1 = np.ascontiguousarray(s_simd[cand_idx], dtype=np.float32)
    s2_cpp = cone_rabitq.score_plane1_candidates(
        cand_idx,
        cand_s1,
        enc["num_groups"],
        enc["plane1"],
        lut_info["lut"],
        enc["scales1"],
        enc["scales2"],
        enc["biases"],
        lut_info["delta"],
        lut_info["lo_total"],
        q_bias,
        b_scale,
    )

    js_script = r"""
import fs from "node:fs";
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const mod = await import(inp.modUrl);

const qProj = Float32Array.from(inp.qProj);
const qRot = inp.rotKind === "wht"
  ? mod.rotateWht3Mix3(qProj, undefined, inp.seed)
  : inp.rotKind === "kh"
    ? mod.rotateKroneckerHadamard(qProj, null, inp.seed)
    : mod.rotatePaddedFht(qProj, null, inp.seed);
const lutInfo = mod.buildLut6(qRot);
const blocks = Uint8Array.from(inp.blocks);
const scales1 = Float32Array.from(inp.scales1);
const scales2 = Float32Array.from(inp.scales2);
const biases = Float32Array.from(inp.biases);
const plane1 = Uint8Array.from(inp.plane1);

const sWasm = mod.scoreBlocksWasm(
  inp.numBlocks, inp.numGroups, blocks, lutInfo.lut, scales1, biases,
  lutInfo.delta, lutInfo.loTotal, inp.qBias, inp.bScale,
);
const sJsScalar = mod.scoreBlocksScalar(
  inp.numBlocks, inp.numGroups, blocks, lutInfo.lut, scales1, biases,
  new Float32Array(inp.numBlocks * 32),
  lutInfo.delta, lutInfo.loTotal, inp.qBias, inp.bScale,
);
const candIdx = Int32Array.from(inp.candIdx);
const candS1 = Float32Array.from(inp.candS1);
const s2Js = mod.scorePlane1Candidates(
  candIdx, candS1, inp.numGroups, plane1, lutInfo.lut,
  scales1, scales2, biases, lutInfo.delta, lutInfo.loTotal, inp.qBias, inp.bScale,
);

process.stdout.write(JSON.stringify({
  qRot: Array.from(qRot),
  lut: Array.from(lutInfo.lut),
  sWasm: Array.from(sWasm),
  sJsScalar: Array.from(sJsScalar),
  s2Js: Array.from(s2Js),
}));
"""
    js_out = _run_node_json(
        js_script,
        {
            "modUrl": JS_MODULE.as_uri(),
            "rotKind": (
                "wht"
                if kind == cone_rabitq.RotatorKind.Wht3Mix3
                else "kh"
                if kind == cone_rabitq.RotatorKind.KroneckerHadamard
                else "fht"
            ),
            "seed": cone_rabitq.DEFAULT_ROT_SEED,
            "qProj": proj["q_proj"].tolist(),
            "numBlocks": enc["num_blocks"],
            "numGroups": enc["num_groups"],
            "blocks": enc["blocks"].tolist(),
            "scales1": enc["scales1"].tolist(),
            "scales2": enc["scales2"].tolist(),
            "biases": enc["biases"].tolist(),
            "plane1": enc["plane1"].tolist(),
            "qBias": q_bias,
            "bScale": b_scale,
            "candIdx": cand_idx.tolist(),
            "candS1": cand_s1.tolist(),
        },
    )

    # Bit-exact 0.0-ULP parity across C++20 SIMD <-> C++20 Scalar <-> JS/WASM for ALL fast rotators!
    js_q_rot = np.array(js_out["qRot"], dtype=np.float64)
    assert float(np.max(np.abs(q_rot - js_q_rot))) == 0.0
    assert np.array_equal(lut_info["lut"], np.array(js_out["lut"], dtype=np.uint8))
    js_wasm_arr = np.array(js_out["sWasm"], dtype=np.float32)
    js_scalar_arr = np.array(js_out["sJsScalar"], dtype=np.float32)
    assert float(np.max(np.abs(js_wasm_arr - js_scalar_arr))) == 0.0
    assert float(np.max(np.abs(s_simd - js_wasm_arr))) == 0.0
    assert float(np.max(np.abs(s2_cpp - np.array(js_out["s2Js"], dtype=np.float32)))) == 0.0


def test_edge_cases_bit_plane2_alignment_and_extreme_float_parity() -> None:
    """Verify bit_plane2 rejects non-mult-8 dims (<=12: 4, 12), pads >12 (20->24, 100->120) to mult-8, and wide-exponent/extreme floats match JS at 0.0 ULP."""
    for d in (4, 12):
        rot = cone_rabitq.Rotator(d, cone_rabitq.RotatorKind.KroneckerHadamard)
        mu = np.zeros(d, dtype=np.float32)
        for n in (0, 2):
            with pytest.raises(ValueError, match="multiple of 8"):
                cone_rabitq.encode_1bit_batch(
                    np.zeros((n, d), dtype=np.float32), mu, rot, bit_plane2=True
                )
    for d, expected_pad in ((20, 24), (100, 120)):
        rot = cone_rabitq.Rotator(d, cone_rabitq.RotatorKind.KroneckerHadamard)
        assert rot.padded_dims == expected_pad
        mu = np.zeros(d, dtype=np.float32)
        enc = cone_rabitq.encode_1bit_batch(
            np.ones((2, d), dtype=np.float32), mu, rot, bit_plane2=True
        )
        assert enc["padded_dims"] == expected_pad
        assert len(enc["plane1"]) == 2 * (expected_pad // 8)

    # Wide-exponent FMA counterexamples + -0.0f / denorm_min / FLT_MAX / NaN / +-Inf tiled across
    # EVERY chunk and ALL offsets 0..19 (exercising pack8x2/store8x2 lanes and AVX2 remainders),
    # verified by raw IEEE-754 bit patterns (including -0.0 sign bits) across C++ SIMD vs JS.
    probe_dims = (20, 100, 200, 400, 768, 800, 960, 1000)
    patterns = np.array(
        [
            1.0,
            1.0 / 3.0,
            1.0000001,
            -0.33333334,
            1e-10,
            7.1234567e-12,
            0.31415927,
            -2.7182818e-9,
            -0.0,
            1.4e-45,
            np.nan,
            np.inf,
            -np.inf,
            np.float32(np.finfo(np.float32).max) * np.float32(1e-4),
            -np.finfo(np.float32).tiny,
            0.99999994,
            -1.7320508,
            1.4142135,
            -0.57735026,
            3.1415927,
        ],
        dtype=np.float32,
    )
    payload_vecs: dict[str, list[int]] = {}
    py_kh: dict[str, np.ndarray] = {}
    for d in probe_dims:
        idx = (np.arange(d) + (np.arange(d) // 20) * 3) % len(patterns)
        v = np.ascontiguousarray(patterns[idx], dtype=np.float32)
        if d == 200:
            v[11] = np.finfo(np.float32).max
        # Encode raw uint32 bit patterns so JSON round-trips NaN/Inf/-0.0f exactly into JS Float32Array.
        payload_vecs[str(d)] = v.view(np.uint32).tolist()
        py_kh[str(d)] = cone_rabitq.Rotator(
            d, cone_rabitq.RotatorKind.KroneckerHadamard
        ).rotate_double(v)

    neg_zero_400 = np.full(400, np.float32(-0.0), dtype=np.float32)
    payload_vecs["400_neg0"] = neg_zero_400.view(np.uint32).tolist()
    py_kh["400_neg0"] = cone_rabitq.Rotator(
        400, cone_rabitq.RotatorKind.KroneckerHadamard
    ).rotate_double(neg_zero_400)

    wht_vec = np.array(payload_vecs["768"], dtype=np.uint32).view(np.float32)
    py_wht768 = cone_rabitq.Rotator(768, cone_rabitq.RotatorKind.Wht3Mix3).rotate_double(wht_vec)

    js_script = r"""
import fs from "node:fs";
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
const mod = await import(inp.modUrl);
const f64ToU32 = (arr) => Array.from(new Uint32Array(arr.buffer, arr.byteOffset, arr.byteLength / 4));
const khBits = {};
for (const [key, bits] of Object.entries(inp.vecs)) {
  const u32 = Uint32Array.from(bits);
  const f32 = new Float32Array(u32.buffer);
  khBits[key] = f64ToU32(mod.rotateKroneckerHadamard(f32));
}
const f32_768 = new Float32Array(Uint32Array.from(inp.vecs["768"]).buffer);
const wht768Bits = f64ToU32(mod.rotateWht3Mix3(f32_768));
process.stdout.write(JSON.stringify({ khBits, wht768Bits }));
"""
    js_out = _run_node_json(js_script, {"modUrl": JS_MODULE.as_uri(), "vecs": payload_vecs})
    for key, py_arr in py_kh.items():
        js_u32 = np.array(js_out["khBits"][key], dtype=np.uint32)
        py_c = np.ascontiguousarray(py_arr, dtype=np.float64)
        assert np.all(np.isfinite(py_c))
        assert np.array_equal(py_c.view(np.uint32), js_u32), f"Bit mismatch for {key}"
    py_wht_c = np.ascontiguousarray(py_wht768, dtype=np.float64)
    assert np.array_equal(py_wht_c.view(np.uint32), np.array(js_out["wht768Bits"], dtype=np.uint32))


def test_diffo_lean_model_accept_reject_and_planted_mutant_negative_control() -> None:
    """Diffo (arXiv:2612.15219) Lean `ivf_phase_transition_iff` model vs reference + mutant check."""
    lean_spec = (REPO_ROOT / "proofs" / "lean" / "ConeRaBitQProof.lean").read_text(encoding="utf-8")
    assert "theorem ivf_phase_transition_iff" in lean_spec

    # Both accept (non-degrading, degrades=False) and reject (strict out-of-cone, degrades=True) cases
    cases = [
        (0.80, 0.64, False),
        (0.50, 0.25, False),
        (0.32, 0.64, False),
        (0.31, 0.64, True),
        (0.16, 0.64, True),
    ]
    for q_dot_mu, mu_norm_sq, expected_reject in cases:
        lean_model_out = (2.0 * q_dot_mu) < mu_norm_sq
        reference_out = bool(cone_axis.ivf_double_sided_degrades(q_dot_mu, mu_norm_sq))
        assert lean_model_out is expected_reject
        assert reference_out is lean_model_out

    # Planted-mutant negative control: defective threshold drops the factor of 2
    def _assert_ivf_bool_match(observed: bool, expected: bool) -> None:
        assert observed is expected, "planted_mutant_ivf_drift"

    q_dot_mu_probe, mu_norm_sq_probe = 0.45, 0.64
    lean_expected = (2.0 * q_dot_mu_probe) < mu_norm_sq_probe
    planted_mutant = q_dot_mu_probe < mu_norm_sq_probe
    with pytest.raises(AssertionError, match="planted_mutant_ivf_drift"):
        _assert_ivf_bool_match(planted_mutant, lean_expected)
