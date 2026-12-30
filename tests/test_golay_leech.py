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
        cr.GolayLeechPreset.ThreeGolay_150b,
        cr.GolayLeechPreset.FourGolay_200b,
        cr.GolayLeechPreset.ProgressiveThreeGolay,
        cr.GolayLeechPreset.ProgressiveFourGolay,
    ):
        info = cr.golay_leech_preset_info(preset)
        assert info["block_dims"] == 24
        assert 0.3 <= info["bits_per_dim"] <= 2.0

    allowed = {24, 216, 312, 408, 600}
    for m1 in range(0, 4096, 61):
        for m2 in range(0, 4096, 97):
            assert cr.twogolay_block_norm_sq(m1, m2) in allowed
    for m1 in range(0, 4096, 571):
        for m2 in range(0, 4096, 733):
            for m3 in range(0, 4096, 1021):
                ns3 = cr.threegolay_block_norm_sq(m1, m2, m3)
                assert 24 <= ns3 <= 1944
                ns4 = cr.fourgolay_block_norm_sq(m1, m2, m3, (m1 ^ m2 ^ m3 ^ 0x5A5) & 0xFFF)
                assert 24 <= ns4 <= 10584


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
        cr.GolayLeechPreset.ThreeGolay_150b,
        cr.GolayLeechPreset.FourGolay_200b,
        cr.GolayLeechPreset.ProgressiveThreeGolay,
        cr.GolayLeechPreset.ProgressiveFourGolay,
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

        m3_arg = batch["codes_stripe_m3"] if batch["codes_stripe_m3"].size > 0 else None
        m4_arg = batch["codes_stripe_m4"] if batch["codes_stripe_m4"].size > 0 else None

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
            m3_arg,
            m4_arg,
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
            m3_arg,
            m4_arg,
        )
        assert np.array_equal(raw_simd, raw_scalar)
        assert np.array_equal(sc_simd, sc_scalar)

        prog_map = {
            cr.GolayLeechPreset.ProgressiveTwoGolay: cr.GolayLeechPreset.TwoGolay_100b,
            cr.GolayLeechPreset.ProgressiveThreeGolay: cr.GolayLeechPreset.ThreeGolay_150b,
            cr.GolayLeechPreset.ProgressiveFourGolay: cr.GolayLeechPreset.FourGolay_200b,
        }
        if preset in prog_map:
            full_p = prog_map[preset]
            full_b = cr.encode_golay_leech_batch(vecs, mu, rot, full_p)
            full_sc, _ = cr.score_golay_leech_blocks(
                full_p,
                n,
                n_blk_pad,
                full_b["codes_stripe"],
                full_b["codes_stripe_m2"],
                sex_lut,
                spk_lut,
                full_b["scales"],
                full_b["c_est_raw"],
                float(lut_d["delta"]),
                float(lut_d["lo_total"]),
                -alpha_star,
                0.0,
                full_b["codes_stripe_m3"] if full_b["codes_stripe_m3"].size > 0 else None,
                full_b["codes_stripe_m4"] if full_b["codes_stripe_m4"].size > 0 else None,
            )
            cands = np.arange(n, dtype=np.int32)
            s2_sc = cr.score_progressive_golay_stage2(
                preset,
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
            assert np.array_equal(s2_sc, full_sc)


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


def test_cuda_sm89_multilayer_3x_4x_bit_exact_cpu_parity_and_zero_spills() -> None:
    """Assert 0 B PTX register spills AND 0.0f bit-exact CPU <-> sm_89 CUDA parity for 3x/4x & Progressive."""
    from cone_rabitq.cuda_golay import (
        CudaGolayEngine,
        build_g24_parity_table,
        pack_g24_messages_to_gpu_soa,
        pad_sex_lut_for_gpu,
        unpack_row_extra_g24_to_messages,
        unpack_stripe64_g24_to_messages,
    )

    try:
        gpu = CudaGolayEngine("sm_89")
    except Exception as exc:
        pytest.skip(f"CUDA NVRTC sm_89 not available on this host: {exc}")

    with gpu:
        # 1. Assert strictly 0 B local-memory register spills across every v3.1.0 kernel!
        for kname in (
            "k_cone_g24_050b_sex_scan",
            "k_cone_2xgolay_100b_sex_scan",
            "k_cone_3xgolay_150b_sex_scan",
            "k_cone_4xgolay_200b_sex_scan",
            "k_cone_progressive_stage1_sex_compact",
            "k_cone_progressive_3xgolay_stage2_sex_refine",
            "k_cone_progressive_4xgolay_stage2_sex_refine",
            "k_exrabitq_2b_scan",
            "k_e8q_fs_1b_scan",
        ):
            attrs = gpu.get_kernel_attributes(kname)
            assert attrs["local_bytes"] == 0, f"{kname} spilled {attrs['local_bytes']} B to local memory!"

        # 2. Verify 0.0f bit-exact CPU <-> GPU parity for 3xGolay, 4xGolay, Progressive 3x & 4x across D=768, 960, 1536
        g24_par = build_g24_parity_table()
        d_par = gpu.alloc_upload(g24_par)
        try:
            for dims in (768, 960, 1536):
                rng = np.random.default_rng(31000 + dims)
                n = 192
                mu = (rng.standard_normal(dims) * 0.2).astype(np.float32)
                vecs = (mu[None, :] + rng.standard_normal((n, dims))).astype(np.float32)
                q_raw = (mu + rng.standard_normal(dims)).astype(np.float32)
                rot = cr.Rotator(dims, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
                q_rot = rot.rotate(q_raw)
                alpha_star = float(cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["alpha_star"])

                b3 = cr.encode_golay_leech_batch(vecs, mu, rot, cr.GolayLeechPreset.ThreeGolay_150b)
                b4 = cr.encode_golay_leech_batch(vecs, mu, rot, cr.GolayLeechPreset.FourGolay_200b)
                bp3 = cr.encode_golay_leech_batch(vecs, mu, rot, cr.GolayLeechPreset.ProgressiveThreeGolay)
                bp4 = cr.encode_golay_leech_batch(vecs, mu, rot, cr.GolayLeechPreset.ProgressiveFourGolay)

                n_blk_pad = int(b3["n_blk24_pad"])
                lut_d = cr.build_golay_sextet_lut(q_rot, n_blk_pad, 255)
                sex_lut = lut_d["lut"]
                delta = float(lut_d["delta"])
                lo_total = float(lut_d["lo_total"])
                eta_max = float(lut_d["eta_lut_max"])

                cpu_s3, cpu_r3 = cr.score_golay_leech_blocks(
                    cr.GolayLeechPreset.ThreeGolay_150b, n, n_blk_pad,
                    b3["codes_stripe"], b3["codes_stripe_m2"], sex_lut, np.empty(0, np.uint8),
                    b3["scales"], b3["c_est_raw"], delta, lo_total, -alpha_star, 0.0,
                    b3["codes_stripe_m3"], None,
                )
                cpu_s4, cpu_r4 = cr.score_golay_leech_blocks(
                    cr.GolayLeechPreset.FourGolay_200b, n, n_blk_pad,
                    b4["codes_stripe"], b4["codes_stripe_m2"], sex_lut, np.empty(0, np.uint8),
                    b4["scales"], b4["c_est_raw"], delta, lo_total, -alpha_star, 0.0,
                    b4["codes_stripe_m3"], b4["codes_stripe_m4"],
                )

                m1_3 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b3["codes_stripe"], n, n_blk_pad))
                m2_3 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b3["codes_stripe_m2"], n, n_blk_pad))
                m3_3 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b3["codes_stripe_m3"], n, n_blk_pad))
                ng8 = m1_3.shape[0] // 3
                gpu_sex = pad_sex_lut_for_gpu(sex_lut, ng8)

                m1_4 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b4["codes_stripe"], n, n_blk_pad))
                m2_4 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b4["codes_stripe_m2"], n, n_blk_pad))
                m3_4 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b4["codes_stripe_m3"], n, n_blk_pad))
                m4_4 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b4["codes_stripe_m4"], n, n_blk_pad))

                # Also verify row-extra unpacking matches full 3x/4x stripes
                ex3 = unpack_row_extra_g24_to_messages(bp3["codes_row_m2"], n, n_blk_pad, 2)
                assert np.array_equal(pack_g24_messages_to_gpu_soa(ex3[0]), m2_3)
                assert np.array_equal(pack_g24_messages_to_gpu_soa(ex3[1]), m3_3)
                ex4 = unpack_row_extra_g24_to_messages(bp4["codes_row_m2"], n, n_blk_pad, 3)
                assert np.array_equal(pack_g24_messages_to_gpu_soa(ex4[0]), m2_4)
                assert np.array_equal(pack_g24_messages_to_gpu_soa(ex4[1]), m3_4)
                assert np.array_equal(pack_g24_messages_to_gpu_soa(ex4[2]), m4_4)

                ptrs: list[int] = []

                def _up(a: np.ndarray, _ptrs: list[int] = ptrs) -> int:
                    p = gpu.alloc_upload(a)
                    _ptrs.append(p)
                    return p

                def _em(nb: int, _ptrs: list[int] = ptrs) -> int:
                    p = gpu.alloc_empty(nb)
                    _ptrs.append(p)
                    return p

                try:
                    d_lut = _up(gpu_sex)
                    d_m1_3, d_m2_3, d_m3_3 = _up(m1_3), _up(m2_3), _up(m3_3)
                    d_s3, d_c3 = _up(b3["scales"][:n]), _up(b3["c_est_raw"][:n])
                    d_o3, d_r3 = _em(n * 4), _em(n * 4)
                    gpu.launch(
                        "k_cone_3xgolay_150b_sex_scan",
                        ((n + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_uint64(d_m1_3), ctypes.c_uint64(d_m2_3), ctypes.c_uint64(d_m3_3),
                            ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                            ctypes.c_uint64(d_s3), ctypes.c_uint64(d_c3),
                            ctypes.c_uint64(d_o3), ctypes.c_uint64(d_r3),
                            ctypes.c_uint32(n), ctypes.c_uint32(ng8),
                            ctypes.c_float(delta), ctypes.c_float(lo_total),
                            ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
                        ],
                    )

                    d_m1_4, d_m2_4, d_m3_4, d_m4_4 = _up(m1_4), _up(m2_4), _up(m3_4), _up(m4_4)
                    d_s4, d_c4 = _up(b4["scales"][:n]), _up(b4["c_est_raw"][:n])
                    d_o4, d_r4 = _em(n * 4), _em(n * 4)
                    gpu.launch(
                        "k_cone_4xgolay_200b_sex_scan",
                        ((n + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_uint64(d_m1_4), ctypes.c_uint64(d_m2_4),
                            ctypes.c_uint64(d_m3_4), ctypes.c_uint64(d_m4_4),
                            ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                            ctypes.c_uint64(d_s4), ctypes.c_uint64(d_c4),
                            ctypes.c_uint64(d_o4), ctypes.c_uint64(d_r4),
                            ctypes.c_uint32(n), ctypes.c_uint32(ng8),
                            ctypes.c_float(delta), ctypes.c_float(lo_total),
                            ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
                        ],
                    )

                    # Progressive 0.5b -> 1.5b exact parity
                    d_s1_3 = _up(bp3["scales"][:n])
                    d_nb1_3 = _up((bp3["bias_x_mu"][:n] - bp3["c_est_raw"][:n]).astype(np.float32))
                    d_rt1_3 = _up((bp3["res_norm"][:n] * bp3["tan_theta"][:n]).astype(np.float32))
                    d_ids3, d_a1_3, d_cnt3, d_op3 = _em(n * 4), _em(n * 4), _em(4), _em(n * 4)
                    gpu.memset_u32(d_cnt3, 0, 1)
                    gpu.launch(
                        "k_cone_progressive_stage1_sex_compact",
                        ((n + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_uint64(d_m1_3), ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                            ctypes.c_uint64(d_s1_3), ctypes.c_uint64(d_nb1_3), ctypes.c_uint64(d_rt1_3),
                            ctypes.c_uint64(d_ids3), ctypes.c_uint64(d_a1_3), ctypes.c_uint64(d_cnt3),
                            ctypes.c_uint32(n), ctypes.c_uint32(ng8),
                            ctypes.c_float(delta), ctypes.c_float(lo_total + eta_max),
                            ctypes.c_float(alpha_star), ctypes.c_float(0.1),
                            ctypes.c_float(-1e9), ctypes.c_uint32(n),
                        ],
                    )
                    gpu.sync()
                    cnt3 = int(gpu.download(d_cnt3, (1,), np.uint32)[0])
                    assert cnt3 == n
                    gpu.launch(
                        "k_cone_progressive_3xgolay_stage2_sex_refine",
                        ((cnt3 + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_uint64(d_m2_3), ctypes.c_uint64(d_m3_3),
                            ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                            ctypes.c_uint64(d_s3), ctypes.c_uint64(d_c3),
                            ctypes.c_uint64(d_ids3), ctypes.c_uint64(d_a1_3), ctypes.c_uint64(d_op3),
                            ctypes.c_uint32(n), ctypes.c_uint32(cnt3), ctypes.c_uint32(ng8),
                            ctypes.c_float(delta), ctypes.c_float(lo_total),
                            ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
                        ],
                    )

                    # Progressive 0.5b -> 2.0b exact parity
                    d_s1_4 = _up(bp4["scales"][:n])
                    d_nb1_4 = _up((bp4["bias_x_mu"][:n] - bp4["c_est_raw"][:n]).astype(np.float32))
                    d_rt1_4 = _up((bp4["res_norm"][:n] * bp4["tan_theta"][:n]).astype(np.float32))
                    d_ids, d_a1, d_cnt = _em(n * 4), _em(n * 4), _em(4)
                    d_op4 = _em(n * 4)
                    gpu.memset_u32(d_cnt, 0, 1)
                    gpu.launch(
                        "k_cone_progressive_stage1_sex_compact",
                        ((n + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_uint64(d_m1_4), ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                            ctypes.c_uint64(d_s1_4), ctypes.c_uint64(d_nb1_4), ctypes.c_uint64(d_rt1_4),
                            ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_cnt),
                            ctypes.c_uint32(n), ctypes.c_uint32(ng8),
                            ctypes.c_float(delta), ctypes.c_float(lo_total + eta_max),
                            ctypes.c_float(alpha_star), ctypes.c_float(0.1),
                            ctypes.c_float(-1e9), ctypes.c_uint32(n),
                        ],
                    )
                    gpu.sync()
                    cnt = int(gpu.download(d_cnt, (1,), np.uint32)[0])
                    assert cnt == n
                    gpu.launch(
                        "k_cone_progressive_4xgolay_stage2_sex_refine",
                        ((cnt + 255) // 256, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_uint64(d_m2_4), ctypes.c_uint64(d_m3_4), ctypes.c_uint64(d_m4_4),
                            ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                            ctypes.c_uint64(d_s4), ctypes.c_uint64(d_c4),
                            ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_op4),
                            ctypes.c_uint32(n), ctypes.c_uint32(cnt), ctypes.c_uint32(ng8),
                            ctypes.c_float(delta), ctypes.c_float(lo_total),
                            ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
                        ],
                    )
                    gpu.sync()

                    gpu_s3 = gpu.download(d_o3, (n,), np.float32)
                    gpu_r3 = gpu.download(d_r3, (n,), np.int32)
                    gpu_s4 = gpu.download(d_o4, (n,), np.float32)
                    gpu_r4 = gpu.download(d_r4, (n,), np.int32)
                    surv_ids3 = gpu.download(d_ids3, (cnt3,), np.uint32)
                    gpu_sp3 = gpu.download(d_op3, (cnt3,), np.float32)
                    surv_ids = gpu.download(d_ids, (cnt,), np.uint32)
                    gpu_sp4 = gpu.download(d_op4, (cnt,), np.float32)

                    assert np.array_equal(gpu_r3, cpu_r3)
                    assert float(np.max(np.abs(gpu_s3 - cpu_s3))) == 0.0
                    assert float(np.max(np.abs(gpu_sp3 - cpu_s3[surv_ids3]))) == 0.0
                    assert np.array_equal(gpu_r4, cpu_r4)
                    assert float(np.max(np.abs(gpu_s4 - cpu_s4))) == 0.0
                    assert float(np.max(np.abs(gpu_sp4 - cpu_s4[surv_ids]))) == 0.0
                finally:
                    for ptr in ptrs:
                        gpu.free(ptr)
        finally:
            gpu.free(d_par)
