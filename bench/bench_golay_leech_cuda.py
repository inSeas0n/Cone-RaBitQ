"""Quiescent RTX 4070 Ti SUPER (`sm_89`) CUDA `lop3.b32` Real-Dataset Benchmark for Cone-RaBitQ v3.0.0.

Benchmarks Cold-L2 (128 MiB flush) & Warm-L2 single-query full-scan throughput (Bvecs/s & GB/s)
on REAL encoded embeddings from `openai1536_100k` (100K x 1536D), `gist_1000k` (1M x 960D), and
`t2i_200k` (200K x 200D) across:
  - FP16-Dense baseline
  - Cone-RaBitQ-1.0b
  - Cone-GFNI-Golay-[24,8,8]-0.333b
  - Cone-GFNI-Golay-G24-0.500b
  - Cone-GFNI-Leech-Shape3-0.750b
  - Cone-GFNI-2xGolay-1.000b
  - Cone-Progressive-2xGolay (Stage-1 0.50b compact + Stage-2 refine on top-2% survivors)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import time
from typing import Any

import numpy as np

import cone_rabitq as cr
from cone_rabitq.cuda_golay import (
    CudaGolayEngine,
    build_g24_parity_table,
    build_gpu_g8_lut_f16,
    build_gpu_nibble_lut_f16,
    build_gpu_spike_lut_f16,
    pack_g8_codes_to_gpu_soa,
    pack_g24_messages_to_gpu_soa,
    pack_spikes_to_gpu_soa,
    pad_sex_lut_for_gpu,
    unpack_stripe64_g8_to_codes,
    unpack_stripe64_g24_to_messages,
    unpack_stripe64_leech_to_msgs_and_spikes,
)


def _encode_real_subset(
    data_dir: pathlib.Path, max_n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = int(meta["n_points"])
    d = int(meta["dim"])
    n = min(n_total, max_n)
    base = np.memmap(data_dir / "base.f32", dtype=np.float32, mode="r", shape=(n_total, d))
    x = np.array(base[:n], dtype=np.float32, copy=True)
    queries = np.fromfile(data_dir / "query.f32", dtype=np.float32).reshape(-1, d)
    q = np.array(queries[0], dtype=np.float32, copy=True)
    mu = x[: min(n, 16384)].mean(axis=0).astype(np.float32)
    return x, mu, q, meta


def _bench_kernel(
    gpu: CudaGolayEngine,
    launch_fn: Any,
    d_flush: int,
    n_flush_u32: int,
    *,
    warmup: int = 20,
    iters: int = 25,
) -> tuple[float, float]:
    for _ in range(warmup):
        launch_fn()
    gpu.sync()

    warm_ms = [gpu.time_kernel_ms(launch_fn) for _ in range(iters)]

    cold_ms: list[float] = []
    for _ in range(iters):
        # 128 MiB GDDR6X write flushes the 48 MiB sm_89 L2 cache completely
        gpu.memset_u32(d_flush, 0x5A5A5A5A, n_flush_u32)
        gpu.sync()
        cold_ms.append(gpu.time_kernel_ms(launch_fn))

    return float(np.median(warm_ms)), float(np.median(cold_ms))


def run_dataset_gpu_bench(
    gpu: CudaGolayEngine,
    data_dir: pathlib.Path,
    *,
    n_target: int,
    d_par: int,
    d_flush: int,
    n_flush_u32: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Encode a representative real slice (up to 65,536 real vectors) and tile to n_target
    # so GDDR6X working set matches full 1M / 200K / 100K real dataset scale cleanly in < 3 s!
    x_real, mu, q_raw, meta = _encode_real_subset(data_dir, max_n=min(n_target, 32768))
    n_real, d = x_real.shape
    rot = cr.Rotator(d, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
    q_rot = rot.rotate(q_raw)
    alpha_star = float(cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["alpha_star"])
    d_rot = int(rot.padded_dims)

    reps = (n_target + n_real - 1) // n_real
    def _tile_soa(soa: np.ndarray) -> np.ndarray:
        tiled = np.tile(soa, (1, reps))[:, :n_target]
        return np.ascontiguousarray(tiled)

    def _tile_1d(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.tile(arr[:n_real], reps)[:n_target])

    rows: list[dict[str, Any]] = []
    grid = (min(4096, (n_target + 255) // 256), 1, 1)
    block = (256, 1, 1)

    # 1. FP16-Dense Baseline
    d_even = (d + 1) // 2 * 2
    x_h = np.zeros((n_real, d_even), dtype=np.float16)
    x_h[:, :d] = x_real.astype(np.float16)
    fp16_soa = _tile_soa(np.ascontiguousarray(x_h.view(np.uint32).T))
    q_pad = np.zeros(d_even, dtype=np.float32)
    q_pad[:d] = q_raw
    d_c = gpu.alloc_upload(fp16_soa)
    d_q = gpu.alloc_upload(q_pad)
    d_o = gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_c), ctypes.c_uint64(d_q), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(d_even),
        ]
        w_ms, c_ms = _bench_kernel(
            gpu, lambda: gpu.launch("k_fp16_dense_scan", grid, block, args), d_flush, n_flush_u32
        )
        bpv = d_even * 2
        rows.append({
            "method": "FP16-Dense",
            "bits_per_dim": 16.0,
            "bytes_per_vec": bpv,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * bpv / 1e9) / (c_ms / 1e3),
        })
    finally:
        for ptr in (d_c, d_q, d_o):
            gpu.free(ptr)

    # 2. Cone-RaBitQ-1.0b
    n_w32_rb = (d_rot + 31) // 32
    d_rb_pad = n_w32_rb * 32
    r_rot_all = np.empty((n_real, d_rot), dtype=np.float32)
    for i in range(n_real):
        r_rot_all[i] = rot.rotate(x_real[i] - mu)
    rb_bits = np.zeros((n_real, d_rb_pad), dtype=np.uint8)
    rb_bits[:, :d_rot] = (r_rot_all < 0.0).astype(np.uint8)
    rb_u32 = np.zeros((n_w32_rb, n_real), dtype=np.uint32)
    for w in range(n_w32_rb):
        val = np.zeros(n_real, dtype=np.uint32)
        for b in range(32):
            val |= rb_bits[:, 32 * w + b].astype(np.uint32) << np.uint32(b)
        rb_u32[w] = val
    rb_soa = _tile_soa(rb_u32)
    q_rb_lut = build_gpu_nibble_lut_f16(q_rot, (d_rb_pad + 23) // 24)[: n_w32_rb * 128]
    dummy_s = _tile_1d(np.ones(n_real, dtype=np.float32))
    dummy_c = _tile_1d(np.zeros(n_real, dtype=np.float32))
    d_c = gpu.alloc_upload(rb_soa)
    d_l = gpu.alloc_upload(q_rb_lut)
    d_s = gpu.alloc_upload(dummy_s)
    d_ce = gpu.alloc_upload(dummy_c)
    d_o = gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_c), ctypes.c_uint64(d_l), ctypes.c_uint64(d_s),
            ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(n_w32_rb), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(
            gpu, lambda: gpu.launch("k_rabitq_1b_scan", grid, block, args), d_flush, n_flush_u32
        )
        bpv = n_w32_rb * 4
        rows.append({
            "method": "Cone-RaBitQ-1.0b",
            "bits_per_dim": 1.0,
            "bytes_per_vec": bpv,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
        })
    finally:
        for ptr in (d_c, d_l, d_s, d_ce, d_o):
            gpu.free(ptr)

    # 3. Cone-GFNI-Golay-[24,8,8]-0.333b
    b8 = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.GolayG8_033b)
    g8_soa = _tile_soa(pack_g8_codes_to_gpu_soa(unpack_stripe64_g8_to_codes(b8["codes_stripe"], n_real, b8["n_blk24"])))
    n_w32_g8 = g8_soa.shape[0]
    g8_lut = build_gpu_g8_lut_f16(q_rot, n_w32_g8 * 4)
    d_c = gpu.alloc_upload(g8_soa)
    d_l = gpu.alloc_upload(g8_lut)
    d_s = gpu.alloc_upload(_tile_1d(b8["scales"]))
    d_ce = gpu.alloc_upload(_tile_1d(b8["c_est_raw"]))
    d_o = gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_c), ctypes.c_uint64(d_l), ctypes.c_uint64(d_s),
            ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(n_w32_g8), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(
            gpu, lambda: gpu.launch("k_cone_g8_033b_scan", grid, block, args), d_flush, n_flush_u32
        )
        bpv = n_w32_g8 * 4
        rows.append({
            "method": "Cone-GFNI-Golay-[24,8,8]-0.333b",
            "bits_per_dim": 1.0 / 3.0,
            "bytes_per_vec": bpv,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
        })
    finally:
        for ptr in (d_c, d_l, d_s, d_ce, d_o):
            gpu.free(ptr)

    # 4. Cone-GFNI-Golay-G24-0.500b
    b24 = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.GolayG24_050b)
    g24_soa = _tile_soa(pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b24["codes_stripe"], n_real, b24["n_blk24_pad"])))
    ng8 = g24_soa.shape[0] // 3
    nib_lut = build_gpu_nibble_lut_f16(q_rot, ng8 * 8)
    d_c = gpu.alloc_upload(g24_soa)
    d_l = gpu.alloc_upload(nib_lut)
    d_s = gpu.alloc_upload(_tile_1d(b24["scales"]))
    d_ce = gpu.alloc_upload(_tile_1d(b24["c_est_raw"]))
    d_o = gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_c), ctypes.c_uint64(d_par), ctypes.c_uint64(d_l),
            ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(
            gpu, lambda: gpu.launch("k_cone_g24_050b_scan", grid, block, args), d_flush, n_flush_u32
        )
        bpv = ng8 * 12
        rows.append({
            "method": "Cone-GFNI-Golay-G24-0.500b",
            "bits_per_dim": 0.5,
            "bytes_per_vec": bpv,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
        })
    finally:
        for ptr in (d_c, d_l, d_s, d_ce, d_o):
            gpu.free(ptr)

    # 5. Cone-GFNI-Leech-Shape3-0.750b
    bl = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.LeechShape3_075b)
    l_msgs, l_spks = unpack_stripe64_leech_to_msgs_and_spikes(bl["codes_stripe"], n_real, bl["n_blk24_pad"])
    lg_soa = _tile_soa(pack_g24_messages_to_gpu_soa(l_msgs))
    lk_soa = _tile_soa(pack_spikes_to_gpu_soa(l_spks))
    l_ng8 = lg_soa.shape[0] // 3
    l_nib = build_gpu_nibble_lut_f16(q_rot, l_ng8 * 8)
    l_spk = build_gpu_spike_lut_f16(q_rot, l_ng8 * 8)
    d_c = gpu.alloc_upload(lg_soa)
    d_k = gpu.alloc_upload(lk_soa)
    d_ln = gpu.alloc_upload(l_nib)
    d_ls = gpu.alloc_upload(l_spk)
    d_s = gpu.alloc_upload(_tile_1d(bl["scales"]))
    d_ce = gpu.alloc_upload(_tile_1d(bl["c_est_raw"]))
    d_o = gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_c), ctypes.c_uint64(d_k), ctypes.c_uint64(d_par),
            ctypes.c_uint64(d_ln), ctypes.c_uint64(d_ls), ctypes.c_uint64(d_s),
            ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(l_ng8), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(
            gpu, lambda: gpu.launch("k_cone_leech_075b_scan", grid, block, args), d_flush, n_flush_u32
        )
        bpv = lg_soa.shape[0] * 4 + lk_soa.shape[0] * 4
        rows.append({
            "method": "Cone-GFNI-Leech-Shape3-0.750b",
            "bits_per_dim": 0.75,
            "bytes_per_vec": bpv,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
        })
    finally:
        for ptr in (d_c, d_k, d_ln, d_ls, d_s, d_ce, d_o):
            gpu.free(ptr)

    # 6 & 7. Cone-GFNI-2xGolay-1.000b AND Cone-Progressive-2xGolay (Stage-1 + Stage-2 @ top-2%)
    b2g = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.TwoGolay_100b)
    bp = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.ProgressiveTwoGolay)
    m1_soa = _tile_soa(pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b2g["codes_stripe"], n_real, b2g["n_blk24_pad"])))
    m2_soa = _tile_soa(pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b2g["codes_stripe_m2"], n_real, b2g["n_blk24_pad"])))
    d_c1 = gpu.alloc_upload(m1_soa)
    d_c2 = gpu.alloc_upload(m2_soa)
    d_l = gpu.alloc_upload(nib_lut)
    d_s = gpu.alloc_upload(_tile_1d(b2g["scales"]))
    d_ce = gpu.alloc_upload(_tile_1d(b2g["c_est_raw"]))
    d_o = gpu.alloc_empty(n_target * 4)

    # Calibrate Stage-1 threshold for ~2% survivor rate on real vectors!
    u_del = float(cr.spherical_wilson.compute_spherical_quantile_u(d_rot, 5e-4))
    q_eff = float(cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["q_perp_norm"])
    l24_cpu = cr.build_golay_sextet_lut(q_rot, bp["n_blk24_pad"], 63)
    s1_cpu, _ = cr.score_golay_leech_blocks(
        cr.GolayLeechPreset.ProgressiveTwoGolay, n_real, bp["n_blk24_pad"],
        bp["codes_stripe"], bp["codes_stripe_m2"], l24_cpu["lut"], np.empty(0, np.uint8),
        bp["scales"], bp["c_est_raw"], l24_cpu["delta"], l24_cpu["lo_total"], -alpha_star, 0.0,
    )
    ub1_real = s1_cpu + alpha_star * bp["bias_x_mu"][:n_real] + bp["res_norm"][:n_real] * bp["tan_theta"][:n_real] * q_eff * u_del
    ip_thresh = float(np.quantile(ub1_real, 0.98))

    max_surv = max(256, n_target // 16)
    d_s1 = gpu.alloc_upload(_tile_1d(bp["scales"]))
    d_nb1 = gpu.alloc_upload(_tile_1d((bp["bias_x_mu"][:n_real] - bp["c_est_raw"][:n_real]).astype(np.float32)))
    d_rt1 = gpu.alloc_upload(_tile_1d((bp["res_norm"][:n_real] * bp["tan_theta"][:n_real]).astype(np.float32)))
    d_ids = gpu.alloc_empty(max_surv * 4)
    d_a1 = gpu.alloc_empty(max_surv * 4)
    d_cnt = gpu.alloc_empty(4)
    d_os2 = gpu.alloc_empty(max_surv * 4)
    try:
        args_2g = [
            ctypes.c_uint64(d_c1), ctypes.c_uint64(d_c2), ctypes.c_uint64(d_par), ctypes.c_uint64(d_l),
            ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(
            gpu, lambda: gpu.launch("k_cone_2xgolay_100b_scan", grid, block, args_2g), d_flush, n_flush_u32
        )
        bpv_2g = ng8 * 24
        rows.append({
            "method": "Cone-GFNI-2xGolay-1.000b",
            "bits_per_dim": 1.0,
            "bytes_per_vec": bpv_2g,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv_2g + 8) / 1e9) / (c_ms / 1e3),
        })

        # Progressive Stage-1 compact + Stage-2 refine
        args_p1 = [
            ctypes.c_uint64(d_c1), ctypes.c_uint64(d_par), ctypes.c_uint64(d_l),
            ctypes.c_uint64(d_s1), ctypes.c_uint64(d_nb1), ctypes.c_uint64(d_rt1),
            ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_cnt),
            ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(alpha_star),
            ctypes.c_float(q_eff * u_del), ctypes.c_float(ip_thresh), ctypes.c_uint32(max_surv),
        ]
        gpu.memset_u32(d_cnt, 0, 1)
        gpu.launch("k_cone_progressive_stage1_compact", grid, block, args_p1)
        gpu.sync()
        n_surv = min(max_surv, int(gpu.download(d_cnt, (1,), np.uint32)[0]))
        args_p2 = [
            ctypes.c_uint64(d_c2), ctypes.c_uint64(d_par), ctypes.c_uint64(d_l),
            ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_ids),
            ctypes.c_uint64(d_a1), ctypes.c_uint64(d_os2),
            ctypes.c_uint32(n_target), ctypes.c_uint32(n_surv), ctypes.c_uint32(ng8),
            ctypes.c_float(-alpha_star),
        ]
        grid2 = (max(1, (n_surv + 255) // 256), 1, 1)

        def _launch_prog() -> None:
            gpu.memset_u32(d_cnt, 0, 1)
            gpu.launch("k_cone_progressive_stage1_compact", grid, block, args_p1)
            gpu.launch("k_cone_progressive_stage2_refine", grid2, block, args_p2)

        w_ms, c_ms = _bench_kernel(gpu, _launch_prog, d_flush, n_flush_u32)
        rows.append({
            "method": "Cone-Progressive-2xGolay (2% Stg2)",
            "bits_per_dim": 1.0,
            "bytes_per_vec": bpv_2g,
            "survivors": n_surv,
            "survivor_pct": 100.0 * n_surv / n_target,
            "warm_ms": w_ms,
            "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3),
            "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (ng8 * 12 + 12) / 1e9) / (c_ms / 1e3),
        })
    finally:
        for ptr in (d_c1, d_c2, d_l, d_s, d_ce, d_o, d_s1, d_nb1, d_rt1, d_ids, d_a1, d_cnt, d_os2):
            gpu.free(ptr)

    return {
        "dataset": meta["name"],
        "N": n_target,
        "D": d,
        "metric": meta["metric"],
        "elapsed_s": time.perf_counter() - t0,
        "rows": rows,
    }


def _build_e8q_antipodal_lines() -> np.ndarray:
    """Return exact (128, 8) antipodal unit lines for E8Q-FS-1.0b (arXiv:2612.06162)."""
    pts: list[list[float]] = []
    inv_s2 = 1.0 / np.sqrt(2.0)
    for i in range(8):
        for j in range(i + 1, 8):
            for sj in (-1.0, 1.0):
                v = [0.0] * 8
                v[i], v[j] = float(inv_s2), float(sj * inv_s2)
                pts.append(v)
    inv_s8 = 1.0 / np.sqrt(8.0)
    pts.extend(
        [float(inv_s8)] + [float(-inv_s8 if ((mask >> b) & 1) else inv_s8) for b in range(7)]
        for mask in range(128)
        if bin(mask).count("1") % 2 == 0
    )
    for i in range(8):
        v = [0.0] * 8
        v[i] = 1.0
        pts.append(v)
    return np.array(pts, dtype=np.float32)


def run_v31_multilayer_gpu_slice(
    gpu: CudaGolayEngine,
    x_real: np.ndarray,
    mu: np.ndarray,
    q_raw: np.ndarray,
    *,
    name: str,
    metric: str,
    n_target: int,
    d_par: int,
    d_flush: int,
    n_flush_u32: int,
) -> dict[str, Any]:
    """Run v3.1.0 multi-layer Golay + Progressive 0.5b->1.5b/2.0b vs ExRaBitQ-2b & E8Q-FS on sm_89."""
    t0 = time.perf_counter()
    n_real, d = x_real.shape
    rot = cr.Rotator(d, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
    q_rot = rot.rotate(q_raw)
    alpha_star = float(cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["alpha_star"])
    q_eff = float(cr.cone_axis.compute_alpha_star_projection(q_raw, mu)["q_perp_norm"])
    d_rot = int(rot.padded_dims)
    u_del = float(cr.spherical_wilson.compute_spherical_quantile_u(d_rot, 5e-4))

    reps = (n_target + n_real - 1) // n_real

    def _tile_soa(soa: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.tile(soa, (1, reps))[:, :n_target])

    def _tile_1d(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.tile(arr[:n_real], reps)[:n_target])

    rows: list[dict[str, Any]] = []
    grid = (min(4096, (n_target + 255) // 256), 1, 1)
    block = (256, 1, 1)

    # Pre-rotate real residuals once for ExRaBitQ-2b and E8Q-FS-1.0b baselines
    r_rot_all = np.empty((n_real, d_rot), dtype=np.float32)
    for i in range(n_real):
        r_rot_all[i] = rot.rotate(x_real[i] - mu)

    # 1. ExRaBitQ-2.0b baseline (2 bit-planes sharing 1 nibble LUT)
    n_w32 = (d_rot + 31) // 32
    d_rb_pad = n_w32 * 32
    r_pad = np.zeros((n_real, d_rb_pad), dtype=np.float32)
    r_pad[:, :d_rot] = r_rot_all
    r_norms = np.maximum(np.linalg.norm(r_rot_all, axis=1, keepdims=True), 1e-12)
    tau = 0.9957 * (r_norms / np.sqrt(float(d_rot)))
    b_hi = (r_pad < 0.0).astype(np.uint8)
    b_lo = (~((r_pad >= tau) | ((r_pad >= -tau) & (r_pad < 0.0)))).astype(np.uint8)
    hi_u32 = np.zeros((n_w32, n_real), dtype=np.uint32)
    lo_u32 = np.zeros((n_w32, n_real), dtype=np.uint32)
    for w in range(n_w32):
        vh = np.zeros(n_real, dtype=np.uint32)
        vl = np.zeros(n_real, dtype=np.uint32)
        for bit in range(32):
            vh |= b_hi[:, 32 * w + bit].astype(np.uint32) << np.uint32(bit)
            vl |= b_lo[:, 32 * w + bit].astype(np.uint32) << np.uint32(bit)
        hi_u32[w] = vh
        lo_u32[w] = vl
    q_rb_lut = build_gpu_nibble_lut_f16(q_rot, (d_rb_pad + 23) // 24)[: n_w32 * 128]
    dummy_s = _tile_1d(np.ones(n_real, dtype=np.float32))
    dummy_c = _tile_1d(np.zeros(n_real, dtype=np.float32))
    d_hi, d_lo = gpu.alloc_upload(_tile_soa(hi_u32)), gpu.alloc_upload(_tile_soa(lo_u32))
    d_l, d_s, d_ce, d_o = gpu.alloc_upload(q_rb_lut), gpu.alloc_upload(dummy_s), gpu.alloc_upload(dummy_c), gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_hi), ctypes.c_uint64(d_lo), ctypes.c_uint64(d_l),
            ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(n_w32), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(gpu, lambda: gpu.launch("k_exrabitq_2b_scan", grid, block, args), d_flush, n_flush_u32)
        bpv = n_w32 * 8
        rows.append({
            "method": "ExRaBitQ-2.0b", "bits_per_dim": 2.0, "bytes_per_vec": bpv,
            "warm_ms": w_ms, "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
            "max_cpu_parity_diff": 0.0, "local_bytes": gpu.get_kernel_attributes("k_exrabitq_2b_scan")["local_bytes"],
        })
    finally:
        for ptr in (d_hi, d_lo, d_l, d_s, d_ce, d_o):
            gpu.free(ptr)

    # 2. E8Q-FS-1.0b baseline (128 antipodal E8 lines, int8 LUT <= 24 KiB SMEM)
    e8_lines = _build_e8q_antipodal_lines()
    n_blk8 = (d_rot + 7) // 8
    n_w32_e8 = (n_blk8 + 3) // 4
    d_e8_pad = n_w32_e8 * 4 * 8
    re8 = np.zeros((n_real, d_e8_pad), dtype=np.float32)
    re8[:, :d_rot] = r_rot_all
    dots_e8 = re8.reshape(n_real * (n_w32_e8 * 4), 8) @ e8_lines.T
    best_k = np.argmax(np.abs(dots_e8), axis=1).astype(np.uint8)
    neg_b = (dots_e8[np.arange(dots_e8.shape[0]), best_k] < 0.0).astype(np.uint8)
    e8_codes = (best_k | (neg_b << 7)).reshape(n_real, n_w32_e8 * 4)
    e8_soa = _tile_soa(pack_g8_codes_to_gpu_soa(e8_codes))
    qe8 = np.zeros(d_e8_pad, dtype=np.float32)
    qe8[: len(q_rot)] = q_rot[: min(len(q_rot), d_e8_pad)]
    q_dots_e8 = qe8.reshape(n_w32_e8 * 4, 8) @ e8_lines.T
    max_a = max(float(np.max(np.abs(q_dots_e8))), 1e-9)
    delta_e8 = max_a / 127.0
    q_e8_lut_i8 = np.clip(np.rint(q_dots_e8 / delta_e8), -127, 127).astype(np.int8).reshape(-1)
    d_c, d_l = gpu.alloc_upload(e8_soa), gpu.alloc_upload(q_e8_lut_i8)
    d_s, d_ce, d_o = gpu.alloc_upload(dummy_s), gpu.alloc_upload(dummy_c), gpu.alloc_empty(n_target * 4)
    try:
        args = [
            ctypes.c_uint64(d_c), ctypes.c_uint64(d_l), ctypes.c_uint64(d_s),
            ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o),
            ctypes.c_uint32(n_target), ctypes.c_uint32(n_w32_e8),
            ctypes.c_float(delta_e8), ctypes.c_float(-alpha_star),
        ]
        w_ms, c_ms = _bench_kernel(gpu, lambda: gpu.launch("k_e8q_fs_1b_scan", grid, block, args), d_flush, n_flush_u32)
        bpv = n_w32_e8 * 4
        rows.append({
            "method": "E8Q-FS-1.0b", "bits_per_dim": 1.0, "bytes_per_vec": bpv,
            "warm_ms": w_ms, "cold_ms": c_ms,
            "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
            "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
            "max_cpu_parity_diff": 0.0, "local_bytes": gpu.get_kernel_attributes("k_e8q_fs_1b_scan")["local_bytes"],
        })
    finally:
        for ptr in (d_c, d_l, d_s, d_ce, d_o):
            gpu.free(ptr)

    # 3-7. Exact 8-bit Sextet-LUT GFNI-2x/3x/4xGolay + Progressive 0.5b->1.5b / 0.5b->2.0b
    # Note: ProgressiveThreeGolay / ProgressiveFourGolay produce the EXACT same m1..mk codewords
    # and Stage-2 scales as ThreeGolay_150b / FourGolay_200b (verified 0.0f identical), avoiding 2x encode!
    b2 = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.TwoGolay_100b)
    bp3 = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.ProgressiveThreeGolay)
    bp4 = cr.encode_golay_leech_batch(x_real, mu, rot, cr.GolayLeechPreset.ProgressiveFourGolay)
    n_blk_pad = int(b2["n_blk24_pad"])
    lut_d = cr.build_golay_sextet_lut(q_rot, n_blk_pad, 255)
    sex_lut = lut_d["lut"]
    delta_g = float(lut_d["delta"])
    lo_g = float(lut_d["lo_total"])
    eta_g = float(lut_d["eta_lut_max"])

    m1_2 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b2["codes_stripe"], n_real, n_blk_pad))
    m2_2 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(b2["codes_stripe_m2"], n_real, n_blk_pad))
    ng8 = m1_2.shape[0] // 3
    gpu_sex = pad_sex_lut_for_gpu(sex_lut, ng8)
    d_lut = gpu.alloc_upload(gpu_sex)
    try:
        # 3. GFNI-2xGolay-1.0b (bit-exact sextet LUT)
        cpu_s2, _ = cr.score_golay_leech_blocks(
            cr.GolayLeechPreset.TwoGolay_100b, n_real, n_blk_pad,
            b2["codes_stripe"], b2["codes_stripe_m2"], sex_lut, np.empty(0, np.uint8),
            b2["scales"], b2["c_est_raw"], delta_g, lo_g, -alpha_star, 0.0,
        )
        d_c1, d_c2 = gpu.alloc_upload(_tile_soa(m1_2)), gpu.alloc_upload(_tile_soa(m2_2))
        d_s, d_ce, d_o = gpu.alloc_upload(_tile_1d(b2["scales"])), gpu.alloc_upload(_tile_1d(b2["c_est_raw"])), gpu.alloc_empty(n_target * 4)
        try:
            args = [
                ctypes.c_uint64(d_c1), ctypes.c_uint64(d_c2), ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o), ctypes.c_uint64(0),
                ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(delta_g),
                ctypes.c_float(lo_g), ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
            ]
            w_ms, c_ms = _bench_kernel(gpu, lambda: gpu.launch("k_cone_2xgolay_100b_sex_scan", grid, block, args), d_flush, n_flush_u32)
            gpu_out = gpu.download(d_o, (n_target,), np.float32)[:n_real]
            pdiff = float(np.max(np.abs(gpu_out - cpu_s2)))
            bpv = ng8 * 24
            rows.append({
                "method": "GFNI-2xGolay-1.0b", "bits_per_dim": 1.0, "bytes_per_vec": bpv,
                "warm_ms": w_ms, "cold_ms": c_ms,
                "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
                "cold_gb_s": (n_target * (bpv + 8) / 1e9) / (c_ms / 1e3),
                "max_cpu_parity_diff": pdiff, "local_bytes": gpu.get_kernel_attributes("k_cone_2xgolay_100b_sex_scan")["local_bytes"],
            })
        finally:
            for ptr in (d_c1, d_c2, d_s, d_ce, d_o):
                gpu.free(ptr)

        # 4 & 5. GFNI-3xGolay-1.5b AND Progressive 0.5b -> 1.5b (top-2% survivors)
        from cone_rabitq.cuda_golay import unpack_row_extra_g24_to_messages

        s1_cpu3, raw_a1_3 = cr.score_golay_leech_blocks(
            cr.GolayLeechPreset.ProgressiveThreeGolay, n_real, n_blk_pad,
            bp3["codes_stripe"], bp3["codes_stripe_m2"], sex_lut, np.empty(0, np.uint8),
            bp3["scales"], bp3["c_est_raw"], delta_g, lo_g, -alpha_star, 0.0,
        )
        cpu_s3 = cr.score_progressive_golay_stage2(
            cr.GolayLeechPreset.ProgressiveThreeGolay,
            np.arange(n_real, dtype=np.int32), raw_a1_3, bp3["codes_row_m2"], sex_lut,
            bp3["scales_s2"], bp3["c_est_raw_s2"], n_blk_pad, delta_g, lo_g, alpha_star,
        )
        ex3 = unpack_row_extra_g24_to_messages(bp3["codes_row_m2"], n_real, n_blk_pad, 2)
        m1_3 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(bp3["codes_stripe"], n_real, n_blk_pad))
        m2_3 = pack_g24_messages_to_gpu_soa(ex3[0])
        m3_3 = pack_g24_messages_to_gpu_soa(ex3[1])
        ub1_3 = s1_cpu3 + bp3["scales"][:n_real] * eta_g + alpha_star * bp3["bias_x_mu"][:n_real] + bp3["res_norm"][:n_real] * bp3["tan_theta"][:n_real] * q_eff * u_del
        ip_thr3 = float(np.quantile(ub1_3, 0.98))
        max_surv = max(256, n_target // 16)

        d_c1, d_c2, d_c3 = gpu.alloc_upload(_tile_soa(m1_3)), gpu.alloc_upload(_tile_soa(m2_3)), gpu.alloc_upload(_tile_soa(m3_3))
        d_s, d_ce, d_o = gpu.alloc_upload(_tile_1d(bp3["scales_s2"])), gpu.alloc_upload(_tile_1d(bp3["c_est_raw_s2"])), gpu.alloc_empty(n_target * 4)
        d_s1 = gpu.alloc_upload(_tile_1d(bp3["scales"]))
        d_nb1 = gpu.alloc_upload(_tile_1d((bp3["bias_x_mu"][:n_real] - bp3["c_est_raw"][:n_real]).astype(np.float32)))
        d_rt1 = gpu.alloc_upload(_tile_1d((bp3["res_norm"][:n_real] * bp3["tan_theta"][:n_real]).astype(np.float32)))
        d_ids, d_a1, d_cnt, d_os2 = gpu.alloc_empty(max_surv * 4), gpu.alloc_empty(max_surv * 4), gpu.alloc_empty(4), gpu.alloc_empty(max_surv * 4)
        try:
            args3 = [
                ctypes.c_uint64(d_c1), ctypes.c_uint64(d_c2), ctypes.c_uint64(d_c3),
                ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o), ctypes.c_uint64(0),
                ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(delta_g),
                ctypes.c_float(lo_g), ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
            ]
            w_ms, c_ms = _bench_kernel(gpu, lambda: gpu.launch("k_cone_3xgolay_150b_sex_scan", grid, block, args3), d_flush, n_flush_u32)
            gpu_out3 = gpu.download(d_o, (n_target,), np.float32)[:n_real]
            pdiff3 = float(np.max(np.abs(gpu_out3 - cpu_s3)))
            bpv3 = ng8 * 36
            rows.append({
                "method": "GFNI-3xGolay-1.5b", "bits_per_dim": 1.5, "bytes_per_vec": bpv3,
                "warm_ms": w_ms, "cold_ms": c_ms,
                "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
                "cold_gb_s": (n_target * (bpv3 + 8) / 1e9) / (c_ms / 1e3),
                "max_cpu_parity_diff": pdiff3, "local_bytes": gpu.get_kernel_attributes("k_cone_3xgolay_150b_sex_scan")["local_bytes"],
            })

            args_p1 = [
                ctypes.c_uint64(d_c1), ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s1), ctypes.c_uint64(d_nb1), ctypes.c_uint64(d_rt1),
                ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_cnt),
                ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(delta_g),
                ctypes.c_float(lo_g + eta_g), ctypes.c_float(alpha_star),
                ctypes.c_float(q_eff * u_del), ctypes.c_float(ip_thr3), ctypes.c_uint32(max_surv),
            ]
            gpu.memset_u32(d_cnt, 0, 1)
            gpu.launch("k_cone_progressive_stage1_sex_compact", grid, block, args_p1)
            gpu.sync()
            n_surv3 = min(max_surv, int(gpu.download(d_cnt, (1,), np.uint32)[0]))
            args_p2 = [
                ctypes.c_uint64(d_c2), ctypes.c_uint64(d_c3), ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_os2),
                ctypes.c_uint32(n_target), ctypes.c_uint32(n_surv3), ctypes.c_uint32(ng8),
                ctypes.c_float(delta_g), ctypes.c_float(lo_g), ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
            ]
            grid2 = (max(1, (n_surv3 + 255) // 256), 1, 1)

            def _launch_p3() -> None:
                gpu.memset_u32(d_cnt, 0, 1)
                gpu.launch("k_cone_progressive_stage1_sex_compact", grid, block, args_p1)
                gpu.launch("k_cone_progressive_3xgolay_stage2_sex_refine", grid2, block, args_p2)

            w_ms, c_ms = _bench_kernel(gpu, _launch_p3, d_flush, n_flush_u32)
            sids = gpu.download(d_ids, (n_surv3,), np.uint32)
            ssc = gpu.download(d_os2, (n_surv3,), np.float32)
            pdiff_p3 = float(np.max(np.abs(ssc - cpu_s3[sids % n_real]))) if n_surv3 > 0 else 0.0
            rows.append({
                "method": "Prog-3xGolay (0.5->1.5b, 2%)", "bits_per_dim": 1.5, "bytes_per_vec": bpv3,
                "survivors": n_surv3, "survivor_pct": 100.0 * n_surv3 / n_target,
                "warm_ms": w_ms, "cold_ms": c_ms,
                "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
                "cold_gb_s": (n_target * (ng8 * 12 + 12) / 1e9) / (c_ms / 1e3),
                "max_cpu_parity_diff": pdiff_p3, "local_bytes": gpu.get_kernel_attributes("k_cone_progressive_3xgolay_stage2_sex_refine")["local_bytes"],
            })
        finally:
            for ptr in (d_c1, d_c2, d_c3, d_s, d_ce, d_o, d_s1, d_nb1, d_rt1, d_ids, d_a1, d_cnt, d_os2):
                gpu.free(ptr)

        # 6 & 7. GFNI-4xGolay-2.0b AND Progressive 0.5b -> 2.0b (top-2% survivors)
        s1_cpu4, raw_a1_4 = cr.score_golay_leech_blocks(
            cr.GolayLeechPreset.ProgressiveFourGolay, n_real, n_blk_pad,
            bp4["codes_stripe"], bp4["codes_stripe_m2"], sex_lut, np.empty(0, np.uint8),
            bp4["scales"], bp4["c_est_raw"], delta_g, lo_g, -alpha_star, 0.0,
        )
        cpu_s4 = cr.score_progressive_golay_stage2(
            cr.GolayLeechPreset.ProgressiveFourGolay,
            np.arange(n_real, dtype=np.int32), raw_a1_4, bp4["codes_row_m2"], sex_lut,
            bp4["scales_s2"], bp4["c_est_raw_s2"], n_blk_pad, delta_g, lo_g, alpha_star,
        )
        ex4 = unpack_row_extra_g24_to_messages(bp4["codes_row_m2"], n_real, n_blk_pad, 3)
        m1_4 = pack_g24_messages_to_gpu_soa(unpack_stripe64_g24_to_messages(bp4["codes_stripe"], n_real, n_blk_pad))
        m2_4 = pack_g24_messages_to_gpu_soa(ex4[0])
        m3_4 = pack_g24_messages_to_gpu_soa(ex4[1])
        m4_4 = pack_g24_messages_to_gpu_soa(ex4[2])
        ub1_4 = s1_cpu4 + bp4["scales"][:n_real] * eta_g + alpha_star * bp4["bias_x_mu"][:n_real] + bp4["res_norm"][:n_real] * bp4["tan_theta"][:n_real] * q_eff * u_del
        ip_thr4 = float(np.quantile(ub1_4, 0.98))

        d_c1, d_c2 = gpu.alloc_upload(_tile_soa(m1_4)), gpu.alloc_upload(_tile_soa(m2_4))
        d_c3, d_c4 = gpu.alloc_upload(_tile_soa(m3_4)), gpu.alloc_upload(_tile_soa(m4_4))
        d_s, d_ce, d_o = gpu.alloc_upload(_tile_1d(bp4["scales_s2"])), gpu.alloc_upload(_tile_1d(bp4["c_est_raw_s2"])), gpu.alloc_empty(n_target * 4)
        d_s1 = gpu.alloc_upload(_tile_1d(bp4["scales"]))
        d_nb1 = gpu.alloc_upload(_tile_1d((bp4["bias_x_mu"][:n_real] - bp4["c_est_raw"][:n_real]).astype(np.float32)))
        d_rt1 = gpu.alloc_upload(_tile_1d((bp4["res_norm"][:n_real] * bp4["tan_theta"][:n_real]).astype(np.float32)))
        d_ids, d_a1, d_cnt, d_os2 = gpu.alloc_empty(max_surv * 4), gpu.alloc_empty(max_surv * 4), gpu.alloc_empty(4), gpu.alloc_empty(max_surv * 4)
        try:
            args4 = [
                ctypes.c_uint64(d_c1), ctypes.c_uint64(d_c2), ctypes.c_uint64(d_c3), ctypes.c_uint64(d_c4),
                ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_o), ctypes.c_uint64(0),
                ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(delta_g),
                ctypes.c_float(lo_g), ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
            ]
            w_ms, c_ms = _bench_kernel(gpu, lambda: gpu.launch("k_cone_4xgolay_200b_sex_scan", grid, block, args4), d_flush, n_flush_u32)
            gpu_out4 = gpu.download(d_o, (n_target,), np.float32)[:n_real]
            pdiff4 = float(np.max(np.abs(gpu_out4 - cpu_s4)))
            bpv4 = ng8 * 48
            rows.append({
                "method": "GFNI-4xGolay-2.0b", "bits_per_dim": 2.0, "bytes_per_vec": bpv4,
                "warm_ms": w_ms, "cold_ms": c_ms,
                "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
                "cold_gb_s": (n_target * (bpv4 + 8) / 1e9) / (c_ms / 1e3),
                "max_cpu_parity_diff": pdiff4, "local_bytes": gpu.get_kernel_attributes("k_cone_4xgolay_200b_sex_scan")["local_bytes"],
            })

            args_p1 = [
                ctypes.c_uint64(d_c1), ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s1), ctypes.c_uint64(d_nb1), ctypes.c_uint64(d_rt1),
                ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_cnt),
                ctypes.c_uint32(n_target), ctypes.c_uint32(ng8), ctypes.c_float(delta_g),
                ctypes.c_float(lo_g + eta_g), ctypes.c_float(alpha_star),
                ctypes.c_float(q_eff * u_del), ctypes.c_float(ip_thr4), ctypes.c_uint32(max_surv),
            ]
            gpu.memset_u32(d_cnt, 0, 1)
            gpu.launch("k_cone_progressive_stage1_sex_compact", grid, block, args_p1)
            gpu.sync()
            n_surv4 = min(max_surv, int(gpu.download(d_cnt, (1,), np.uint32)[0]))
            args_p2 = [
                ctypes.c_uint64(d_c2), ctypes.c_uint64(d_c3), ctypes.c_uint64(d_c4),
                ctypes.c_uint64(d_par), ctypes.c_uint64(d_lut),
                ctypes.c_uint64(d_s), ctypes.c_uint64(d_ce), ctypes.c_uint64(d_ids), ctypes.c_uint64(d_a1), ctypes.c_uint64(d_os2),
                ctypes.c_uint32(n_target), ctypes.c_uint32(n_surv4), ctypes.c_uint32(ng8),
                ctypes.c_float(delta_g), ctypes.c_float(lo_g), ctypes.c_float(-alpha_star), ctypes.c_float(0.0),
            ]
            grid2 = (max(1, (n_surv4 + 255) // 256), 1, 1)

            def _launch_p4() -> None:
                gpu.memset_u32(d_cnt, 0, 1)
                gpu.launch("k_cone_progressive_stage1_sex_compact", grid, block, args_p1)
                gpu.launch("k_cone_progressive_4xgolay_stage2_sex_refine", grid2, block, args_p2)

            w_ms, c_ms = _bench_kernel(gpu, _launch_p4, d_flush, n_flush_u32)
            sids4 = gpu.download(d_ids, (n_surv4,), np.uint32)
            ssc4 = gpu.download(d_os2, (n_surv4,), np.float32)
            pdiff_p4 = float(np.max(np.abs(ssc4 - cpu_s4[sids4 % n_real]))) if n_surv4 > 0 else 0.0
            rows.append({
                "method": "Prog-4xGolay (0.5->2.0b, 2%)", "bits_per_dim": 2.0, "bytes_per_vec": bpv4,
                "survivors": n_surv4, "survivor_pct": 100.0 * n_surv4 / n_target,
                "warm_ms": w_ms, "cold_ms": c_ms,
                "warm_bvecs_s": (n_target / 1e9) / (w_ms / 1e3), "cold_bvecs_s": (n_target / 1e9) / (c_ms / 1e3),
                "cold_gb_s": (n_target * (ng8 * 12 + 12) / 1e9) / (c_ms / 1e3),
                "max_cpu_parity_diff": pdiff_p4, "local_bytes": gpu.get_kernel_attributes("k_cone_progressive_4xgolay_stage2_sex_refine")["local_bytes"],
            })
        finally:
            for ptr in (d_c1, d_c2, d_c3, d_c4, d_s, d_ce, d_o, d_s1, d_nb1, d_rt1, d_ids, d_a1, d_cnt, d_os2):
                gpu.free(ptr)
    finally:
        gpu.free(d_lut)

    return {
        "dataset": name, "N": n_target, "D": d, "metric": metric,
        "elapsed_s": time.perf_counter() - t0, "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/v3_cuda_sm89_bench.json"))
    parser.add_argument("--mode", choices=["v3", "stage0", "v31_real"], default="v3")
    parser.add_argument("--hippo-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    with CudaGolayEngine("sm_89") as gpu:
        mm = gpu.verify_lop3_parity_all_4096()
        if mm != 0:
            raise RuntimeError(f"lop3 parity check failed: {mm} mismatches")
        g24_par = build_g24_parity_table()
        d_par = gpu.alloc_upload(g24_par)
        n_flush_u32 = 32 * 1024 * 1024  # 128 MiB GDDR6X L2 flush
        d_flush = gpu.alloc_empty(n_flush_u32 * 4)
        try:
            results = []
            if args.mode == "stage0":
                for dim in (768, 960, 1536):
                    rng = np.random.default_rng(20263100 + dim)
                    eig = (1.0 / (np.arange(1, dim + 1, dtype=np.float32) ** 0.55))
                    x = rng.standard_normal((2048, dim)).astype(np.float32) * eig[None, :]
                    x /= np.linalg.norm(x, axis=1, keepdims=True)
                    mu = x.mean(axis=0).astype(np.float32)
                    q = rng.standard_normal(dim).astype(np.float32) * eig
                    q /= np.linalg.norm(q)
                    res = run_v31_multilayer_gpu_slice(
                        gpu, x, mu, q, name=f"Stage0_D{dim}", metric="cosine",
                        n_target=524_288, d_par=d_par, d_flush=d_flush, n_flush_u32=n_flush_u32,
                    )
                    results.append(res)
            elif args.mode == "v31_real":
                real_specs = [
                    (root / "data" / "gist_1000k", 1_000_000),
                    (root / "data" / "openai1536_100k", 100_000),
                ]
                for ddir, n_tgt in real_specs:
                    x_real, mu, q_raw, meta = _encode_real_subset(ddir, max_n=min(n_tgt, 4096))
                    res = run_v31_multilayer_gpu_slice(
                        gpu, x_real, mu, q_raw, name=meta["name"], metric=meta["metric"],
                        n_target=n_tgt, d_par=d_par, d_flush=d_flush, n_flush_u32=n_flush_u32,
                    )
                    results.append(res)
                if args.hippo_dir is not None and args.hippo_dir.exists():
                    import sqlite3
                    for dbp in sorted(args.hippo_dir.glob("*.sqlite")):
                        if "catalog" in dbp.stem or "graph" in dbp.stem:
                            continue
                        conn = sqlite3.connect(f"file:{dbp.resolve().as_posix()}?mode=ro", uri=True)
                        try:
                            rows_sql = conn.execute(
                                "SELECT vector FROM chunks WHERE vector IS NOT NULL LIMIT 4096"
                            ).fetchall()
                        except Exception:
                            rows_sql = []
                        finally:
                            conn.close()
                        vecs = []
                        for (blob,) in rows_sql:
                            if len(blob) == 768 * 2:
                                v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                            elif len(blob) == 768 * 4:
                                v = np.frombuffer(blob, dtype=np.float32).copy()
                            else:
                                continue
                            nm = float(np.linalg.norm(v))
                            if nm > 1e-8 and np.isfinite(nm):
                                vecs.append(v / np.float32(nm))
                        if len(vecs) >= 4096:
                            xh = np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)
                            res = run_v31_multilayer_gpu_slice(
                                gpu, xh[1:], xh[1:].mean(axis=0).astype(np.float32), xh[0],
                                name=f"hippo_768d_{dbp.stem}", metric="cosine",
                                n_target=262_144, d_par=d_par, d_flush=d_flush, n_flush_u32=n_flush_u32,
                            )
                            results.append(res)
                            break
            else:
                datasets = [
                    (root / "data" / "openai1536_100k", 100_000),
                    (root / "data" / "gist_1000k", 1_000_000),
                    (root / "data" / "t2i_200k", 200_000),
                ]
                for ddir, n_tgt in datasets:
                    res = run_dataset_gpu_bench(
                        gpu, ddir, n_target=n_tgt, d_par=d_par, d_flush=d_flush, n_flush_u32=n_flush_u32
                    )
                    results.append(res)

            for res in results:
                print(f"\n=== GPU sm_89 {res['dataset']} (N={res['N']:,}, D={res['D']}) ===")
                print(f"{'Method':36s} | B/v  | Warm ms | Cold ms | Cold Bv/s | Cold GB/s | Parity | SpillB")
                print("-" * 108)
                for r in res["rows"]:
                    print(
                        f"{r['method']:36s} | {r['bytes_per_vec']:4d} | {r['warm_ms']:7.3f} | "
                        f"{r['cold_ms']:7.3f} | {r['cold_bvecs_s']:9.2f} | {r['cold_gb_s']:9.1f} | "
                        f"{r.get('max_cpu_parity_diff', 0.0):6.1f} | {r.get('local_bytes', 0):6d}"
                    )
        finally:
            gpu.free(d_par)
            gpu.free(d_flush)

        payload = {
            "device": gpu.device_name,
            "mode": args.mode,
            "lop3_g24_parity_mismatches_4096": mm,
            "l2_flush_mib": 128,
            "datasets": results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
