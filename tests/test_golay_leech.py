"""Cone-RaBitQ v3.0.0 unit tests for Algebraic GFNI-Golay/Leech & Progressive 2xGolay.

Verifies:
  1. Bit-exact SIMD vs scalar parity across all 5 presets and D in {200, 768, 960, 1536}.
  2. Exact 5-value norm lattice {24, 216, 312, 408, 600} for 2xGolay.
  3. Exact Progressive Stage-2 equivalence against full 2xGolay (shared 8 KiB LUT).
  4. Optional RTX `sm_89` CUDA NVRTC `lop3.b32` parity (auto-skipped if CUDA unavailable).
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import cone_rabitq as cr


def test_golay_leech_preset_metadata_and_norm_lattice() -> None:
    assert cr.GOLAY_BLOCK_SIZE == 64
    for preset in (
        cr.GolayLeechPreset.GolayG8_033b,
        cr.GolayLeechPreset.GolayG24_050b,
        cr.GolayLeechPreset.LeechShape3_075b,
        cr.GolayLeechPreset.TwoGolay_100b,
        cr.GolayLeechPreset.ProgressiveTwoGolay,
    ):
        info = cr.golay_leech_preset_info(preset)
        assert info["block_dims"] == 24
        assert 0.3 <= info["bits_per_dim"] <= 1.0

    allowed = {24, 216, 312, 408, 600}
    for m1 in range(0, 4096, 61):
        for m2 in range(0, 4096, 97):
            assert cr.twogolay_block_norm_sq(m1, m2) in allowed


@pytest.mark.parametrize("dims", [200, 768, 960, 1536])
def test_golay_leech_bit_exact_and_progressive_stage2(dims: int) -> None:
    rng = np.random.default_rng(202600 + dims)
    n = 135
    mu = (rng.standard_normal(dims) * 0.2).astype(np.float32)
    vecs = (mu[None, :] + rng.standard_normal((n, dims))).astype(np.float32)
    q_raw = (mu + rng.standard_normal(dims)).astype(np.float32)

    rot = cr.Rotator(dims, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
    q_rot = rot.rotate(q_raw)
    alpha_star = float(cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["alpha_star"])

    for preset in (
        cr.GolayLeechPreset.GolayG8_033b,
        cr.GolayLeechPreset.GolayG24_050b,
        cr.GolayLeechPreset.LeechShape3_075b,
        cr.GolayLeechPreset.TwoGolay_100b,
        cr.GolayLeechPreset.ProgressiveTwoGolay,
    ):
        batch = cr.encode_golay_leech_batch(vecs, mu, rot, preset)
        assert batch["num_vectors"] == n
        n_blk_pad = int(batch["n_blk24_pad"])

        if preset == cr.GolayLeechPreset.LeechShape3_075b:
            lut_d = cr.build_leech_shape3_lut(q_rot, n_blk_pad)
            sex_lut = lut_d["sex_lut"]
            spk_lut = lut_d["spk_lut"]
        else:
            lut_d = cr.build_golay_sextet_lut(q_rot, n_blk_pad, 255)
            sex_lut = lut_d["lut"]
            spk_lut = np.empty(0, dtype=np.uint8)

        sc_simd, raw_simd = cr.score_golay_leech_blocks(
            preset,
            n,
            n_blk_pad,
            batch["codes_stripe"],
            batch["codes_stripe_m2"],
            sex_lut,
            spk_lut,
            batch["scales"],
            batch["c_est_raw"],
            float(lut_d["delta"]),
            float(lut_d["lo_total"]),
            -alpha_star,
            0.0,
        )
        sc_scalar, raw_scalar = cr.score_golay_leech_blocks_scalar(
            preset,
            n,
            n_blk_pad,
            batch["codes_stripe"],
            batch["codes_stripe_m2"],
            sex_lut,
            spk_lut,
            batch["scales"],
            batch["c_est_raw"],
            float(lut_d["delta"]),
            float(lut_d["lo_total"]),
            -alpha_star,
            0.0,
        )
        assert np.array_equal(raw_simd, raw_scalar)
        assert np.array_equal(sc_simd, sc_scalar)

        if preset == cr.GolayLeechPreset.ProgressiveTwoGolay:
            full_2g = cr.encode_golay_leech_batch(
                vecs, mu, rot, cr.GolayLeechPreset.TwoGolay_100b
            )
            full_sc, _ = cr.score_golay_leech_blocks(
                cr.GolayLeechPreset.TwoGolay_100b,
                n,
                n_blk_pad,
                full_2g["codes_stripe"],
                full_2g["codes_stripe_m2"],
                sex_lut,
                spk_lut,
                full_2g["scales"],
                full_2g["c_est_raw"],
                float(lut_d["delta"]),
                float(lut_d["lo_total"]),
                -alpha_star,
                0.0,
            )
            cands = np.arange(n, dtype=np.int32)
            s2_sc = cr.score_progressive_2xgolay_stage2(
                cands,
                raw_simd,
                batch["codes_row_m2"],
                sex_lut,
                batch["scales_s2"],
                batch["c_est_raw_s2"],
                n_blk_pad,
                float(lut_d["delta"]),
                float(lut_d["lo_total"]),
                alpha_star,
            )
            assert np.allclose(s2_sc, full_sc, atol=1e-5)


def test_cuda_sm89_golay_lop3_and_progressive_parity() -> None:
    from cone_rabitq.cuda_golay import (
        CudaGolayEngine,
        build_g24_parity_table,
        build_gpu_nibble_lut_f16,
        pack_g24_messages_to_gpu_soa,
        unpack_stripe64_g24_to_messages,
    )

    try:
        gpu = CudaGolayEngine("sm_89")
    except Exception as exc:
        pytest.skip(f"CUDA NVRTC sm_89 not available on this host: {exc}")

    with gpu:
        assert gpu.verify_lop3_parity_all_4096() == 0
        g24_par = build_g24_parity_table()
        d_par = gpu.alloc_upload(g24_par)
        try:
            rng = np.random.default_rng(777)
            n, d = 192, 960
            mu = (rng.standard_normal(d) * 0.2).astype(np.float32)
            vecs = (mu[None, :] + rng.standard_normal((n, d))).astype(np.float32)
            q_raw = (mu + rng.standard_normal(d)).astype(np.float32)
            rot = cr.Rotator(d, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
            q_rot = rot.rotate(q_raw)
            alpha_star = float(
                cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["alpha_star"]
            )

            b2g = cr.encode_golay_leech_batch(vecs, mu, rot, cr.GolayLeechPreset.TwoGolay_100b)
            bp = cr.encode_golay_leech_batch(
                vecs, mu, rot, cr.GolayLeechPreset.ProgressiveTwoGolay
            )
            m1_soa = pack_g24_messages_to_gpu_soa(
                unpack_stripe64_g24_to_messages(b2g["codes_stripe"], n, b2g["n_blk24_pad"])
            )
            m2_soa = pack_g24_messages_to_gpu_soa(
                unpack_stripe64_g24_to_messages(b2g["codes_stripe_m2"], n, b2g["n_blk24_pad"])
            )
            ng8 = m1_soa.shape[0] // 3
            nib_lut = build_gpu_nibble_lut_f16(q_rot, ng8 * 8)

            d_c1 = gpu.alloc_upload(m1_soa)
            d_c2 = gpu.alloc_upload(m2_soa)
            d_l = gpu.alloc_upload(nib_lut)
            d_s = gpu.alloc_upload(b2g["scales"][:n])
            d_ce = gpu.alloc_upload(b2g["c_est_raw"][:n])
            d_o = gpu.alloc_empty(n * 4)
            d_s1 = gpu.alloc_upload(bp["scales"][:n])
            d_nb1 = gpu.alloc_upload((bp["bias_x_mu"][:n] - bp["c_est_raw"][:n]).astype(np.float32))
            d_rt1 = gpu.alloc_upload((bp["res_norm"][:n] * bp["tan_theta"][:n]).astype(np.float32))
            d_ids = gpu.alloc_empty(n * 4)
            d_a1 = gpu.alloc_empty(n * 4)
            d_cnt = gpu.alloc_empty(4)
            d_os2 = gpu.alloc_empty(n * 4)
            try:
                gpu.launch(
                    "k_cone_2xgolay_100b_scan",
                    ((n + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(d_c1),
                        ctypes.c_uint64(d_c2),
                        ctypes.c_uint64(d_par),
                        ctypes.c_uint64(d_l),
                        ctypes.c_uint64(d_s),
                        ctypes.c_uint64(d_ce),
                        ctypes.c_uint64(d_o),
                        ctypes.c_uint32(n),
                        ctypes.c_uint32(ng8),
                        ctypes.c_float(-alpha_star),
                    ],
                )
                gpu.memset_u32(d_cnt, 0, 1)
                gpu.launch(
                    "k_cone_progressive_stage1_compact",
                    ((n + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(d_c1),
                        ctypes.c_uint64(d_par),
                        ctypes.c_uint64(d_l),
                        ctypes.c_uint64(d_s1),
                        ctypes.c_uint64(d_nb1),
                        ctypes.c_uint64(d_rt1),
                        ctypes.c_uint64(d_ids),
                        ctypes.c_uint64(d_a1),
                        ctypes.c_uint64(d_cnt),
                        ctypes.c_uint32(n),
                        ctypes.c_uint32(ng8),
                        ctypes.c_float(alpha_star),
                        ctypes.c_float(0.1),
                        ctypes.c_float(-1e9),
                        ctypes.c_uint32(n),
                    ],
                )
                gpu.sync()
                cnt = int(gpu.download(d_cnt, (1,), np.uint32)[0])
                assert cnt == n
                gpu.launch(
                    "k_cone_progressive_stage2_refine",
                    ((cnt + 255) // 256, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(d_c2),
                        ctypes.c_uint64(d_par),
                        ctypes.c_uint64(d_l),
                        ctypes.c_uint64(d_s),
                        ctypes.c_uint64(d_ce),
                        ctypes.c_uint64(d_ids),
                        ctypes.c_uint64(d_a1),
                        ctypes.c_uint64(d_os2),
                        ctypes.c_uint32(n),
                        ctypes.c_uint32(cnt),
                        ctypes.c_uint32(ng8),
                        ctypes.c_float(-alpha_star),
                    ],
                )
                gpu.sync()
                full_gpu = gpu.download(d_o, (n,), np.float32)
                surv_ids = gpu.download(d_ids, (cnt,), np.uint32)
                surv_sc = gpu.download(d_os2, (cnt,), np.float32)
                assert float(np.max(np.abs(surv_sc - full_gpu[surv_ids]))) == 0.0
            finally:
                for ptr in (
                    d_c1, d_c2, d_l, d_s, d_ce, d_o, d_s1, d_nb1, d_rt1, d_ids, d_a1, d_cnt, d_os2
                ):
                    gpu.free(ptr)
        finally:
            gpu.free(d_par)
