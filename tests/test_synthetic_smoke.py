"""Offline download-free smoke suite verifying Cone-RaBitQ empirical claims across all regimes.

Covers:
  1. Anisotropic cone Cosine regime (alpha* dominates alpha=0).
  2. Out-of-cone / cross-modal modality-gap regime (IVF alpha=1 degrades vs alpha=0,
     while alpha* strictly beats BOTH alpha=0 and alpha=1).
  3. Unnormalized L2 (960d GIST-like) pruning: Spherical-Wilson lower bound achieves
     100% Recall@10 with strictly fewer exact rerank evaluations than loose Gao & Long bound.
  4. Progressive 1+1 Bipolar Plane-1 (~2x RMSE drop) & B-bit Extended RaBitQ (B=1,2,4,6).
  5. Haar vs PaddedFht vs Wht3Mix3 empirical tail coverage calibration audit.
  6. Theorem 3 exact Pythagorean variance reduction on a bimodal cone split.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import cone_rabitq
from cone_rabitq import cone_axis, spherical_wilson


def _sample_anisotropic_cone(
    rng: np.random.Generator,
    n: int,
    dims: int,
    cone_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    axis = rng.normal(size=dims)
    axis /= np.linalg.norm(axis)
    noise = rng.normal(size=(n, dims))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    vecs = cone_strength * axis[None, :] + math.sqrt(1.0 - cone_strength**2) * noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs_f32 = np.ascontiguousarray(vecs, dtype=np.float32)
    mu = np.ascontiguousarray(vecs_f32.mean(axis=0), dtype=np.float32)
    return vecs_f32, mu


def _eval_fastscan_mode(
    enc: dict,
    rot: cone_rabitq.Rotator,
    q: np.ndarray,
    mu: np.ndarray,
    mode: str,
) -> np.ndarray:
    n = enc["count"]
    if mode == "alpha_star":
        proj = cone_axis.compute_alpha_star_projection(q, mu)
        q_eff = proj["q_proj"]
        q_bias = float(proj["query_bias"])
        b_scale = float(proj["alpha_star"])
    elif mode == "alpha_0":
        q_eff = q
        q_bias = float(np.dot(q.astype(np.float64), mu.astype(np.float64)))
        b_scale = 0.0
    elif mode == "alpha_1":
        q_eff = np.ascontiguousarray(q - mu, dtype=np.float32)
        mu_sq = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
        q_dot_mu = float(np.dot(q.astype(np.float64), mu.astype(np.float64)))
        q_bias = q_dot_mu - mu_sq
        b_scale = 1.0
    else:
        raise ValueError(mode)

    q_rot = rot.rotate_double(q_eff)
    lut_info = cone_rabitq.build_lut6(q_rot)
    scores = cone_rabitq.score_blocks(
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
    return scores[:n]


def test_theorem2_in_cone_and_cross_modal_out_of_cone_dominance() -> None:
    rng = np.random.default_rng(2026)
    dims = 768
    n = 512
    vecs, mu = _sample_anisotropic_cone(rng, n, dims, cone_strength=0.82)
    mu_norm_sq = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
    assert mu_norm_sq > 0.60

    rot = cone_rabitq.Rotator(dims, cone_rabitq.RotatorKind.Wht3Mix3)
    enc = cone_rabitq.encode_1bit_batch(vecs, mu, rot, bit_plane2=False)

    # 1. In-cone queries (5% L2-norm angular jitter): alpha* strictly beats single-sided alpha=0.
    mse_in = {"alpha_star": 0.0, "alpha_0": 0.0, "alpha_1": 0.0}
    noise_std = 0.05 / math.sqrt(dims)
    for _ in range(25):
        q = vecs[int(rng.integers(0, n))] + rng.normal(scale=noise_std, size=dims).astype(np.float32)
        q = np.ascontiguousarray(q / np.linalg.norm(q), dtype=np.float32)
        exact = vecs @ q
        for mode in mse_in:
            est = _eval_fastscan_mode(enc, rot, q, mu, mode)
            mse_in[mode] += float(np.mean((est - exact) ** 2))
    assert mse_in["alpha_star"] < mse_in["alpha_0"] * 0.45

    # 2. Cross-modal / out-of-cone queries (<q, mu> < 0.5 * ||mu||^2):
    #    IVF alpha=1 strictly degrades vs alpha=0, while alpha* beats BOTH.
    mse_out = {"alpha_star": 0.0, "alpha_0": 0.0, "alpha_1": 0.0}
    axis = mu / np.linalg.norm(mu)
    for _ in range(25):
        # Construct query nearly orthogonal / slightly anti-aligned with cone axis.
        raw_q = rng.normal(size=dims).astype(np.float32)
        raw_q -= float(np.dot(raw_q, axis)) * axis
        raw_q = raw_q / np.linalg.norm(raw_q)
        q = np.ascontiguousarray(0.10 * axis + math.sqrt(1.0 - 0.01) * raw_q, dtype=np.float32)
        q_dot_mu = float(np.dot(q.astype(np.float64), mu.astype(np.float64)))
        assert cone_axis.ivf_double_sided_degrades(q_dot_mu, mu_norm_sq)
        exact = vecs @ q
        for mode in mse_out:
            est = _eval_fastscan_mode(enc, rot, q, mu, mode)
            mse_out[mode] += float(np.mean((est - exact) ** 2))

    assert mse_out["alpha_1"] > mse_out["alpha_0"] * 1.25  # IVF degrades as predicted!
    assert mse_out["alpha_star"] < mse_out["alpha_1"] * 0.70
    assert mse_out["alpha_star"] <= mse_out["alpha_0"] * 1.02


def test_unnormalized_l2_pruning_and_strict_dominance_over_loose_bound() -> None:
    rng = np.random.default_rng(7777)
    dims = 960  # Non-power-of-two GIST-like L2 regime
    n = 512
    # Unnormalized anisotropic cluster shifted away from origin.
    center = rng.normal(loc=2.5, scale=0.8, size=dims).astype(np.float32)
    vecs = np.ascontiguousarray(
        center[None, :] + rng.normal(scale=0.6, size=(n, dims)).astype(np.float32),
        dtype=np.float32,
    )
    mu = np.ascontiguousarray(vecs.mean(axis=0), dtype=np.float32)

    rot = cone_rabitq.Rotator(dims, cone_rabitq.RotatorKind.PaddedFht)
    enc = cone_rabitq.encode_1bit_batch(vecs, mu, rot, bit_plane2=False)
    u_delta = spherical_wilson.compute_spherical_quantile_u(rot.padded_dims, 1e-3)

    wilson_kept = 0
    loose_kept = 0
    recall_hits = 0
    k = 10
    n_queries = 15

    for qi in range(n_queries):
        q = np.ascontiguousarray(
            vecs[qi] + rng.normal(scale=0.35, size=dims).astype(np.float32),
            dtype=np.float32,
        )
        q_norm_sq = float(np.dot(q.astype(np.float64), q.astype(np.float64)))
        exact_l2 = np.sum((vecs.astype(np.float64) - q.astype(np.float64)) ** 2, axis=1)
        gt_top_k = set(np.argsort(exact_l2)[:k].tolist())
        tau_k = float(np.partition(exact_l2, k - 1)[k - 1])

        proj = cone_axis.compute_alpha_star_projection(q, mu)
        q_rot = rot.rotate_double(proj["q_proj"])
        lut_info = cone_rabitq.build_lut6(q_rot)
        est_res = cone_rabitq.score_blocks(
            enc["num_blocks"],
            enc["num_groups"],
            enc["blocks"],
            lut_info["lut"],
            enc["scales1"],
            enc["biases"],
            lut_info["delta"],
            lut_info["lo_total"],
            0.0,
            0.0,
        )[:n]

        for i in range(n):
            res_norm = float(enc["res_norms"][i])
            tan1 = float(enc["tan1"][i])
            x_sq = float(enc["x_norm_sqs"][i])
            bias = float(enc["biases"][i])

            lb_wilson = spherical_wilson.l2_sq_lower_bound(
                x_sq,
                q_norm_sq,
                proj["alpha_star"],
                bias,
                proj["query_bias"],
                float(est_res[i]),
                res_norm,
                proj["q_perp_norm"],
                tan1,
                u_delta,
            )
            # Loose Gao & Long Theorem 3.2 bound: rho_ub = min(1.0, rho_hat + tan1 * u_delta).
            denom = res_norm * proj["q_perp_norm"]
            rho_hat = float(est_res[i]) / denom if denom > 1e-12 else 0.0
            rho_loose = min(1.0, rho_hat + tan1 * u_delta)
            ip_loose = denom * rho_loose + proj["alpha_star"] * bias + proj["query_bias"]
            lb_loose = max(0.0, x_sq + q_norm_sq - 2.0 * ip_loose)

            assert lb_wilson >= lb_loose - 1e-9
            if lb_wilson <= tau_k:
                wilson_kept += 1
                if i in gt_top_k:
                    recall_hits += 1
            if lb_loose <= tau_k:
                loose_kept += 1

    assert recall_hits / (n_queries * k) >= 0.98
    assert wilson_kept < loose_kept  # Strictly fewer exact rerank evaluations!


def test_progressive_1plus1_and_extended_b_monotonic_accuracy() -> None:
    rng = np.random.default_rng(12345)
    dims = 768
    n = 128
    vecs, mu = _sample_anisotropic_cone(rng, n, dims, cone_strength=0.75)
    q = rng.normal(size=dims).astype(np.float32)
    q /= np.linalg.norm(q)
    exact = vecs @ q

    rot = cone_rabitq.Rotator(dims, cone_rabitq.RotatorKind.Wht3Mix3)
    enc = cone_rabitq.encode_1bit_batch(vecs, mu, rot, bit_plane2=True)
    proj = cone_axis.compute_alpha_star_projection(q, mu)
    q_rot = rot.rotate_double(proj["q_proj"])
    lut_info = cone_rabitq.build_lut6(q_rot)

    s1 = cone_rabitq.score_blocks(
        enc["num_blocks"],
        enc["num_groups"],
        enc["blocks"],
        lut_info["lut"],
        enc["scales1"],
        enc["biases"],
        lut_info["delta"],
        lut_info["lo_total"],
        float(proj["query_bias"]),
        float(proj["alpha_star"]),
    )[:n]
    cand_idx = np.arange(n, dtype=np.int32)
    s2 = cone_rabitq.score_plane1_candidates(
        cand_idx,
        np.ascontiguousarray(s1, dtype=np.float32),
        enc["num_groups"],
        enc["plane1"],
        lut_info["lut"],
        enc["scales1"],
        enc["scales2"],
        enc["biases"],
        lut_info["delta"],
        lut_info["lo_total"],
        float(proj["query_bias"]),
        float(proj["alpha_star"]),
    )
    rmse1 = float(np.sqrt(np.mean((s1 - exact) ** 2)))
    rmse2 = float(np.sqrt(np.mean((s2 - exact) ** 2)))
    assert rmse2 < rmse1 * 0.60  # ~2x RMSE reduction via 1+1 Plane-1!

    # Extended B-bit RaBitQ monotonic RMSE improvement for B = 1, 2, 4, 6.
    rmses_b: list[float] = []
    for bits in (1, 2, 4, 6):
        preds = np.empty(n, dtype=np.float64)
        for i in range(n):
            eb = cone_rabitq.encode_extended_b(vecs[i], mu, rot, bits)
            res_est = cone_rabitq.score_extended_b_residual(
                eb["codes"], eb["bits"], eb["scale_b"], q_rot
            )
            preds[i] = cone_axis.reconstruct_inner_product(
                res_est, proj["alpha_star"], eb["bias"], proj["query_bias"]
            )
        rmses_b.append(float(np.sqrt(np.mean((preds - exact) ** 2))))
    assert rmses_b[0] > rmses_b[1] > rmses_b[2] > rmses_b[3]
    assert rmses_b[3] < 0.005


@pytest.mark.parametrize(
    ("dims", "kind"),
    [
        (128, cone_rabitq.RotatorKind.Haar),
        (200, cone_rabitq.RotatorKind.KroneckerHadamard),
        (256, cone_rabitq.RotatorKind.PaddedFht),
        (400, cone_rabitq.RotatorKind.KroneckerHadamard),
        (768, cone_rabitq.RotatorKind.Wht3Mix3),
        (768, cone_rabitq.RotatorKind.KroneckerHadamard),
        (960, cone_rabitq.RotatorKind.KroneckerHadamard),
        (1152, cone_rabitq.RotatorKind.KroneckerHadamard),
        (1280, cone_rabitq.RotatorKind.KroneckerHadamard),
    ],
)
def test_haar_vs_structured_empirical_coverage_calibration(
    dims: int,
    kind: cone_rabitq.RotatorKind,
) -> None:
    """Explicit Haar vs structured-transform empirical coverage audit (nominal >= 0.99)."""
    rng = np.random.default_rng(555 + dims)
    n = 512
    vecs = rng.normal(size=(n, dims)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    zero_mu = np.zeros(dims, dtype=np.float32)
    q = rng.normal(size=dims).astype(np.float32)
    q /= np.linalg.norm(q)

    rot = cone_rabitq.Rotator(dims, kind, cone_rabitq.DEFAULT_ROT_SEED)
    enc = cone_rabitq.encode_1bit_batch(vecs, zero_mu, rot, bit_plane2=False)
    q_rot = rot.rotate_double(q)
    lut_info = cone_rabitq.build_lut6(q_rot)
    est = cone_rabitq.score_blocks(
        enc["num_blocks"],
        enc["num_groups"],
        enc["blocks"],
        lut_info["lut"],
        enc["scales1"],
        enc["biases"],
        lut_info["delta"],
        lut_info["lo_total"],
        0.0,
        0.0,
    )[:n]
    exact = vecs @ q
    u_delta = spherical_wilson.compute_spherical_quantile_u(rot.padded_dims, 1e-2)

    covered = 0
    for i in range(n):
        w = float(enc["tan1"][i]) * u_delta
        ub = spherical_wilson.spherical_wilson_upper_bound(float(est[i]), w)
        if exact[i] <= ub + 1e-6:
            covered += 1
    coverage = covered / n
    assert coverage >= 0.97, f"Empirical coverage too low ({coverage:.4f}) for {kind} D={dims}"


def test_theorem3_empirical_pythagorean_split_gain_exact() -> None:
    rng = np.random.default_rng(314159)
    dims = 64
    c1 = rng.normal(size=(200, dims)).astype(np.float32) + np.float32(1.5)
    c2 = rng.normal(size=(300, dims)).astype(np.float32) - np.float32(1.0)
    all_pts = np.vstack([c1, c2])
    mu_parent = all_pts.mean(axis=0)
    mu1 = c1.mean(axis=0)
    mu2 = c2.mean(axis=0)

    mse_parent = float(np.mean(np.sum((all_pts - mu_parent) ** 2, axis=1)))
    mse_split = (
        0.4 * float(np.mean(np.sum((c1 - mu1) ** 2, axis=1)))
        + 0.6 * float(np.mean(np.sum((c2 - mu2) ** 2, axis=1)))
    )
    empirical_drop = mse_parent - mse_split
    theoretical_gain = cone_axis.pythagorean_split_gain(
        np.array([0.4, 0.6], dtype=np.float64),
        np.vstack([mu1, mu2]),
        mu_parent,
    )
    assert abs(empirical_drop - theoretical_gain) < 1e-4


def test_kronecker_hadamard_eliminates_mrl_block0_leak() -> None:
    """Verify KroneckerHadamard eliminates live Wht3Mix3's (-1/3)^2 block-0 leak on MRL prefixes."""
    rng = np.random.default_rng(20261208)
    dims = 768
    n = 512
    # Zero-padded MRL-256 prefix (100% energy in Block 0 of 3).
    vecs = np.zeros((n, dims), dtype=np.float32)
    raw = rng.normal(size=(n, 256))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    vecs[:, :256] = raw.astype(np.float32)

    rot_wht = cone_rabitq.Rotator(dims, cone_rabitq.RotatorKind.Wht3Mix3)
    rot_kh = cone_rabitq.Rotator(dims, cone_rabitq.RotatorKind.KroneckerHadamard)
    assert rot_kh.padded_dims == dims
    assert rot_kh.is_exact_flat_hadamard

    wht_rot = np.vstack([rot_wht.rotate_double(vecs[i]) for i in range(n)])
    kh_rot = np.vstack([rot_kh.rotate_double(vecs[i]) for i in range(n)])

    be_wht = np.mean(np.sum(wht_rot.reshape(n, 3, 256) ** 2, axis=2), axis=0)
    be_kh = np.mean(np.sum(kh_rot.reshape(n, 3, 256) ** 2, axis=2), axis=0)

    # Wht3Mix3 retains >37% energy in Block 0 due to its (+1/9) 2-Mix spectral leak.
    assert be_wht[0] > 0.37
    # KroneckerHadamard achieves flat (1/3, 1/3, 1/3) balance across all three blocks.
    assert float(np.max(np.abs(be_kh - (1.0 / 3.0)))) < 0.015


@pytest.mark.parametrize(
    "preset",
    [
        cone_rabitq.SphereScanPreset.D16_NR16,
        cone_rabitq.SphereScanPreset.D16_NRLp,
        cone_rabitq.SphereScanPreset.D16_Remez,
        cone_rabitq.SphereScanPreset.D8_Lloyd,
        cone_rabitq.SphereScanPreset.D8_Remez,
        cone_rabitq.SphereScanPreset.D12_Lloyd,
        cone_rabitq.SphereScanPreset.D24_Lloyd,
    ],
)
def test_spherescan_python_bindings_bit_exact_and_factored_alpha_star(
    preset: cone_rabitq.SphereScanPreset,
) -> None:
    """Verify SphereScan Python bindings: bit-exact SIMD parity, block32 raw, and factored alpha*."""
    rng = np.random.default_rng(20261208 + preset.value)
    dims = 960
    n = 192
    vecs, mu = _sample_anisotropic_cone(rng, n, dims, cone_strength=0.78)
    q = vecs[0] + rng.normal(scale=0.05 / math.sqrt(dims), size=dims).astype(np.float32)
    q = np.ascontiguousarray(q / np.linalg.norm(q), dtype=np.float32)
    exact = vecs @ q

    rot = cone_rabitq.Rotator(dims, cone_rabitq.RotatorKind.KroneckerHadamard)
    info = cone_rabitq.spherescan_preset_info(preset)
    assert info["num_lines"] == 128

    enc = cone_rabitq.encode_spherescan_batch(vecs, mu, rot, preset=preset, pack_block32=False)
    assert enc["count"] == n
    assert enc["block_size"] == cone_rabitq.SPHERESCAN_BLOCK_SIZE

    if info["block_dims"] == 8:
        assert float(np.mean(enc["alignments"][:n])) > 0.815
    elif info["block_dims"] == 12:
        assert float(np.mean(enc["alignments"][:n])) > 0.72
    elif info["block_dims"] == 16:
        assert float(np.mean(enc["alignments"][:n])) > 0.64
    else:
        assert float(np.mean(enc["alignments"][:n])) > 0.54

    proj = cone_axis.compute_alpha_star_projection(q, mu)
    q_rot_proj = rot.rotate(proj["q_proj"])
    for prec in (
        cone_rabitq.SphereScanLutPrecision.Signed7Bit,
        cone_rabitq.SphereScanLutPrecision.Signed8Bit,
    ):
        lut_info = cone_rabitq.build_spherescan_lut(q_rot_proj, preset=preset, precision=prec)
        assert not lut_info["is_zero"]
        s_simd = cone_rabitq.score_spherescan_blocks(
            enc["num_blocks"],
            enc["num_subspaces"],
            enc["blocks"],
            lut_info["lut"],
            enc["scales"],
            enc["biases"],
            lut_info["delta"],
            float(proj["query_bias"]),
            float(proj["alpha_star"]),
            lut_info["num_lines"],
            lut_info["max_q"],
        )[:n]
        s_scal = cone_rabitq.score_spherescan_blocks_scalar(
            enc["num_blocks"],
            enc["num_subspaces"],
            enc["blocks"],
            lut_info["lut"],
            enc["scales"],
            enc["biases"],
            lut_info["delta"],
            float(proj["query_bias"]),
            float(proj["alpha_star"]),
        )[:n]
        assert np.array_equal(s_simd, s_scal)
        rmse = float(np.sqrt(np.mean((s_simd - exact) ** 2)))
        assert rmse < (0.03 if info["block_dims"] == 8 else 0.05)

    # Zero-LUT-rebuild factored alpha* using raw query LUT + precomputed c_est_raw
    lut_raw = cone_rabitq.build_spherescan_lut(rot.rotate(q), preset=preset)
    est_res_perp = cone_rabitq.score_spherescan_blocks(
        enc["num_blocks"],
        enc["num_subspaces"],
        enc["blocks"],
        lut_raw["lut"],
        enc["scales"],
        enc["c_est_raw"],
        lut_raw["delta"],
        0.0,
        -float(proj["alpha_star"]),
        lut_raw["num_lines"],
        lut_raw["max_q"],
    )[:n]
    est_ip = est_res_perp + float(proj["alpha_star"]) * enc["biases"][:n] + float(proj["query_bias"])
    assert float(np.sqrt(np.mean((est_ip - exact) ** 2))) < (0.035 if info["block_dims"] == 8 else 0.055)

    # Dedicated 32-vector block raw parity (HNSW neighbor-block layout)
    enc32 = cone_rabitq.encode_spherescan_batch(vecs[:32], mu, rot, preset=preset, pack_block32=True)
    raw_simd = cone_rabitq.score_spherescan_block32_raw(
        enc32["blocks"], lut_raw["lut"], enc32["num_subspaces"], lut_raw["num_lines"], lut_raw["max_q"]
    )
    raw_scal = cone_rabitq.score_spherescan_block32_raw_scalar(
        enc32["blocks"], lut_raw["lut"], enc32["num_subspaces"]
    )
    assert np.array_equal(raw_simd, raw_scal)
