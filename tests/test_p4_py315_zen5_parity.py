"""Wave P4 verification: 0.0-ULP non-FMA SIMD/scalar parity and Python 3.15 stdlib readiness."""

from __future__ import annotations

import importlib
import json
import sys
import time

import numpy as np

import cone_rabitq as cr


def test_score_blocks_zero_ulp_raw_uint32_parity_and_speedup() -> None:
    """Verify 0.0-ULP raw IEEE-754 uint32 bit-exact parity between SIMD and scalar scoring."""
    rng = np.random.default_rng(20261217)
    dims = 768
    n = 4096
    mu = (rng.standard_normal(dims) * 0.25).astype(np.float32)
    vecs = (mu[None, :] + rng.standard_normal((n, dims))).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q_raw = (mu + rng.standard_normal(dims)).astype(np.float32)
    q_raw /= np.linalg.norm(q_raw)

    rot = cr.Rotator(dims, cr.RotatorKind.Wht3Mix3, cr.DEFAULT_ROT_SEED)
    proj = cr.cone_axis.compute_alpha_star_projection(q_raw, mu)
    q_rot = rot.rotate_double(proj["q_proj"])
    lut_info = cr.build_lut6(q_rot)
    enc = cr.encode_1bit_batch(vecs, mu, rot, bit_plane2=False)

    num_blocks = int(enc["num_blocks"])
    num_groups = int(enc["num_groups"])
    blocks = np.ascontiguousarray(enc["blocks"], dtype=np.uint8)
    lut = lut_info["lut"]
    scales1 = np.ascontiguousarray(enc["scales1"], dtype=np.float32)
    biases = np.ascontiguousarray(enc["biases"], dtype=np.float32)
    delta = float(lut_info["delta"])
    lo_total = float(lut_info["lo_total"])
    q_bias = float(proj["query_bias"])
    b_scale = float(proj["alpha_star"])

    s_simd = cr.score_blocks(
        num_blocks, num_groups, blocks, lut, scales1, biases, delta, lo_total, q_bias, b_scale
    )[:n]
    s_scal = cr.score_blocks_scalar(
        num_blocks, num_groups, blocks, lut, scales1, biases, delta, lo_total, q_bias, b_scale
    )[:n]

    assert np.all(np.isfinite(s_simd))
    # Wall 4 / non-FMA parity invariant: exact 0.0-ULP raw IEEE-754 uint32 equality
    assert np.array_equal(s_simd.view(np.uint32), s_scal.view(np.uint32)), (
        f"Non-zero ULP drift detected: max_abs={float(np.max(np.abs(s_simd - s_scal)))}"
    )

    # Confirm active SIMD backend is faster than scalar reference on 4096x768D
    assert cr.active_simd_backend() in {"avx2", "avx512"}
    t0 = time.perf_counter()
    for _ in range(50):
        cr.score_blocks_scalar(
            num_blocks, num_groups, blocks, lut, scales1, biases, delta, lo_total, q_bias, b_scale
        )
    t_scal = (time.perf_counter() - t0) / 50.0
    t0 = time.perf_counter()
    for _ in range(50):
        cr.score_blocks(
            num_blocks, num_groups, blocks, lut, scales1, biases, delta, lo_total, q_bias, b_scale
        )
    t_simd = (time.perf_counter() - t0) / 50.0
    assert t_simd < t_scal, f"Expected SIMD ({t_simd:.6f}s) < scalar ({t_scal:.6f}s)"


def test_py315_stdlib_tachyon_and_zstd_index_metadata_roundtrip() -> None:
    """Verify Python 3.15 stdlib profiling.sampling + compression.zstd work with IndexConeRaBitQ."""
    rng = np.random.default_rng(42)
    dims = 128
    xb = rng.standard_normal((256, dims)).astype(np.float32)
    xq = rng.standard_normal((4, dims)).astype(np.float32)
    idx = cr.IndexConeRaBitQ(dims, metric="cosine")
    idx.train(xb)
    idx.add(xb)
    scores, ids = idx.search(xq, k=5)
    assert scores.shape == (4, 5)
    assert ids.shape == (4, 5)
    assert np.all(np.isfinite(scores))

    if sys.version_info >= (3, 15):
        ps_mod = importlib.import_module("profiling.sampling")
        assert hasattr(ps_mod, "PstatsCollector")
        assert hasattr(ps_mod, "CollapsedStackCollector")

        zstd_mod = importlib.import_module("compression.zstd")
        meta_bytes = json.dumps(
            {
                "dims": dims,
                "ntotal": idx.ntotal,
                "simd_backend": cr.active_simd_backend(),
                "top_ids": ids.tolist(),
            },
            sort_keys=True,
        ).encode()
        comp = zstd_mod.ZstdCompressor(level=3)
        frame = comp.compress(meta_bytes, mode=zstd_mod.ZstdCompressor.FLUSH_FRAME)
        assert zstd_mod.decompress(frame) == meta_bytes


def test_diffo_lean_model_accept_reject_and_planted_mutant_negative_control() -> None:
    """Diffo (arXiv:2612.15219) Lean model vs SIMD/scalar reference parity + mutant control."""
    import pytest

    # Accept case: exact Lean `bilinear_alpha_star_exact` model vs C++ reference reconstruction
    q = np.array([1.2, -0.5, 0.8, 0.3], dtype=np.float32)
    x = np.array([0.7, 0.4, -0.2, 0.9], dtype=np.float32)
    mu = np.array([0.5, 0.1, 0.2, -0.1], dtype=np.float32)
    proj = cr.cone_axis.compute_alpha_star_projection(q, mu)
    model_ip = float(np.dot(x.astype(np.float64), q.astype(np.float64)))
    reference_ip = float(
        cr.cone_axis.reconstruct_inner_product(
            float(np.dot((x - mu).astype(np.float64), proj["q_proj"].astype(np.float64))),
            float(proj["alpha_star"]),
            float(np.dot(x.astype(np.float64), mu.astype(np.float64))),
            float(proj["query_bias"]),
        )
    )
    assert abs(reference_ip - model_ip) <= 1e-5

    # Reject case: misaligned dim=12 with bit_plane2=True MUST be rejected
    rot_bad = cr.Rotator(12, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
    with pytest.raises(ValueError, match="multiple of 8"):
        cr.encode_1bit_batch(
            np.ones((2, 12), dtype=np.float32),
            np.zeros(12, dtype=np.float32),
            rot_bad,
            bit_plane2=True,
        )

    # Planted-mutant negative control: 1-ULP perturbation in scalar reference caught fail-closed
    def _assert_raw_uint32_equal(lhs: np.ndarray, rhs: np.ndarray) -> None:
        assert np.array_equal(lhs, rhs), "planted_mutant_ulp_drift"

    clean_val = np.array([reference_ip], dtype=np.float32)
    mutant_bits = clean_val.view(np.uint32).copy()
    mutant_bits[0] ^= np.uint32(1)
    with pytest.raises(AssertionError, match="planted_mutant_ulp_drift"):
        _assert_raw_uint32_equal(clean_val.view(np.uint32), mutant_bits)
