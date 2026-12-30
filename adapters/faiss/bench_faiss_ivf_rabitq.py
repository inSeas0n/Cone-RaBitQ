"""Head-to-head Faiss IndexIVFRaBitQ(FastScan) vs. Cone-RaBitQ IVF adapter benchmark.

Shares identical coarse IVF centroids, cluster assignments, and exact ground truth
between Meta Faiss (`IndexIVFRaBitQ`, `IndexIVFRaBitQFastScan`, `IndexRefineFlat`)
and `cone_rabitq` (`cone_axis` alpha* + `spherical_wilson` adaptive pruning).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_f32(path: Path, rows: int, cols: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size != rows * cols:
        raise ValueError(f"{path}: expected {rows * cols} f32 values, got {arr.size}")
    return np.ascontiguousarray(arr.reshape(rows, cols))


def _load_u32(path: Path, count: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.uint32)
    if arr.size != count:
        raise ValueError(f"{path}: expected {count} u32 values, got {arr.size}")
    return np.ascontiguousarray(arr)


def _compute_recall(pred_ids: np.ndarray, gt_ids: np.ndarray, k: int) -> float:
    nq = pred_ids.shape[0]
    hits = 0
    for i in range(nq):
        gt_set = {int(x) for x in gt_ids[i, :k]}
        for pid in pred_ids[i, :k]:
            if int(pid) in gt_set:
                hits += 1
    return hits / float(nq * k)


def benchmark_faiss_baselines(
    data: np.ndarray,
    queries: np.ndarray,
    centroids: np.ndarray,
    gt: np.ndarray,
    *,
    metric: str,
    k: int,
    nprobes: list[int],
    k_factors: list[float],
    qb: int = 4,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    faiss: Any = importlib.import_module("faiss")

    _, dim = data.shape
    nlist = centroids.shape[0]
    is_ip = metric in {"ip", "cosine"}
    f_metric = faiss.METRIC_INNER_PRODUCT if is_ip else faiss.METRIC_L2

    # Compute exact Faiss coarse quantizer assignment once so Cone-RaBitQ uses 100% identical lists.
    faiss.omp_set_num_threads(8)
    ref_quantizer = faiss.IndexFlat(dim, f_metric)
    ref_quantizer.add(centroids)
    _, raw_assign = ref_quantizer.search(data, 1)
    faiss_assign = np.ascontiguousarray(raw_assign[:, 0], dtype=np.uint32)

    results: list[dict[str, Any]] = []
    for cls_name in ("IndexIVFRaBitQ", "IndexIVFRaBitQFastScan"):
        faiss.omp_set_num_threads(8)
        quantizer = faiss.IndexFlat(dim, f_metric)
        quantizer.add(centroids)
        if cls_name == "IndexIVFRaBitQ":
            base_idx = faiss.IndexIVFRaBitQ(quantizer, dim, nlist, f_metric)
            base_idx.qb = qb
        else:
            base_idx = faiss.IndexIVFRaBitQFastScan(quantizer, dim, nlist, f_metric)
            base_idx.qb = qb

        # Construct IndexRefineFlat BEFORE add() so base_idx and refine_idx populate in sync.
        base_idx.cp.niter = 0
        base_idx.train(data)
        quantizer.reset()
        quantizer.add(centroids)
        base_idx.is_trained = True

        refine_idx = faiss.IndexRefineFlat(base_idx)
        refine_idx.add(data)

        # Strictly single-threaded query timing (matching C++ bench_ivf_rabitq).
        faiss.omp_set_num_threads(1)

        for nprobe in nprobes:
            base_idx.nprobe = nprobe
            # 1. Raw 1-bit Faiss (no reranking)
            _ = base_idx.search(queries[: min(8, len(queries))], k)
            t0 = time.perf_counter()
            _, ids_raw = base_idx.search(queries, k)
            elapsed = time.perf_counter() - t0
            results.append(
                {
                    "host": f"faiss_{cls_name}",
                    "mode": "1bit_no_rerank",
                    "nprobe": nprobe,
                    "k_factor": 0.0,
                    "mean_reranks": 0.0,
                    "recall_at_k": _compute_recall(ids_raw, gt, k),
                    "qps": len(queries) / max(elapsed, 1e-9),
                    "mean_ms": (elapsed * 1000.0) / len(queries),
                }
            )

            # 2. Fixed k_factor exact reranking sweep
            for kf in k_factors:
                refine_idx.k_factor = kf
                _ = refine_idx.search(queries[: min(8, len(queries))], k)
                t0 = time.perf_counter()
                _, ids_ref = refine_idx.search(queries, k)
                elapsed = time.perf_counter() - t0
                results.append(
                    {
                        "host": f"faiss_{cls_name}",
                        "mode": f"refine_kf_{kf:g}",
                        "nprobe": nprobe,
                        "k_factor": kf,
                        "mean_reranks": float(math.ceil(k * kf)),
                        "recall_at_k": _compute_recall(ids_ref, gt, k),
                        "qps": len(queries) / max(elapsed, 1e-9),
                        "mean_ms": (elapsed * 1000.0) / len(queries),
                    }
                )
    return results, faiss_assign


def benchmark_cone_rabitq_on_faiss_clusters(
    data: np.ndarray,
    queries: np.ndarray,
    centroids: np.ndarray,
    assign: np.ndarray,
    gt: np.ndarray,
    *,
    metric: str,
    k: int,
    nprobes: list[int],
    deltas: list[float],
) -> list[dict[str, Any]]:
    import cone_rabitq
    from cone_rabitq import cone_axis, spherical_wilson

    _, dim = data.shape
    nlist = centroids.shape[0]
    is_ip = metric in {"ip", "cosine"}
    rk = (
        cone_rabitq.RotatorKind.Wht3Mix3
        if (dim >= 6 and dim % 3 == 0 and (dim // 3) & ((dim // 3) - 1) == 0)
        else cone_rabitq.RotatorKind.PaddedFht
    )
    rot = cone_rabitq.Rotator(dim, rk, cone_rabitq.DEFAULT_ROT_SEED)

    # Encode per-cluster slices once using Cone-RaBitQ C++20 SIMD core.
    clusters: list[dict[str, Any]] = []
    for c in range(nlist):
        ids = np.flatnonzero(assign == c).astype(np.uint32)
        if ids.size == 0:
            clusters.append({"ids": ids, "enc": None, "raw": None, "mu": centroids[c]})
            continue
        raw_c = np.ascontiguousarray(data[ids], dtype=np.float32)
        mu_c = np.ascontiguousarray(centroids[c], dtype=np.float32)
        enc_c = cone_rabitq.encode_1bit_batch(raw_c, mu_c, rot, bit_plane2=False)
        clusters.append({"ids": ids, "enc": enc_c, "raw": raw_c, "mu": mu_c})

    # Precompute coarse routing identical to Faiss IndexFlat coarse quantizer.
    if is_ip:
        coarse_scores = queries @ centroids.T
        probe_orders = np.argsort(-coarse_scores, axis=1)
    else:
        c_sq = np.sum(centroids.astype(np.float64) ** 2, axis=1)
        q_sq_all = np.sum(queries.astype(np.float64) ** 2, axis=1)
        coarse_d2 = q_sq_all[:, None] + c_sq[None, :] - 2.0 * (queries @ centroids.T)
        probe_orders = np.argsort(coarse_d2, axis=1)

    # Evaluate ALL queries (100% apples-to-apples with Faiss & C++ bench_ivf_rabitq).
    nq_eval = len(queries)
    results: list[dict[str, Any]] = []
    for nprobe in nprobes:
        for delta in deltas:
            u_delta = spherical_wilson.compute_spherical_quantile_u(rot.padded_dims, delta)
            for use_wilson in (False, True):
                total_reranks = 0
                pred_all = np.empty((nq_eval, k), dtype=np.uint32)
                t0 = time.perf_counter()

                for qi in range(nq_eval):
                    q = queries[qi]
                    q_norm_sq = float(np.dot(q.astype(np.float64), q.astype(np.float64)))
                    best_scores: list[tuple[float, int]] = []  # min-distance ordering
                    tau_k = float("inf")

                    for cid in probe_orders[qi, :nprobe]:
                        cl = clusters[int(cid)]
                        enc = cl["enc"]
                        if enc is None:
                            continue
                        cnt = enc["count"]
                        proj = cone_axis.compute_alpha_star_projection(q, cl["mu"])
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
                        )[:cnt]

                        alpha = proj["alpha_star"]
                        q_bias = proj["query_bias"]
                        q_perp = proj["q_perp_norm"]
                        res_norms = enc["res_norms"][:cnt].astype(np.float64)
                        biases = enc["biases"][:cnt].astype(np.float64)
                        tan1s = enc["tan1"][:cnt].astype(np.float64)
                        x_sqs = enc["x_norm_sqs"][:cnt].astype(np.float64)

                        denoms = res_norms * q_perp
                        valid = denoms > 1e-12
                        rho_hats = np.where(valid, est_res.astype(np.float64) / np.where(valid, denoms, 1.0), 0.0)
                        ws = tan1s * u_delta
                        if use_wilson:
                            one_plus_w2 = 1.0 + ws * ws
                            disc = np.maximum(0.0, one_plus_w2 - rho_hats * rho_hats)
                            raw_ub = (rho_hats + ws * np.sqrt(disc)) / one_plus_w2
                            rho_ubs = np.where(
                                rho_hats >= 1.0,
                                1.0,
                                np.where(
                                    one_plus_w2 - rho_hats * rho_hats <= 0.0,
                                    np.where(rho_hats > 0.0, 1.0, -1.0 / np.sqrt(one_plus_w2)),
                                    np.clip(raw_ub, -1.0, 1.0),
                                ),
                            )
                        else:
                            rho_ubs = np.minimum(1.0, rho_hats + ws)

                        bias_terms = alpha * biases + q_bias
                        ip_ubs = np.where(valid, denoms * rho_ubs + bias_terms, bias_terms)
                        if is_ip:
                            lbs = 1.0 - ip_ubs
                        else:
                            lbs = np.maximum(0.0, x_sqs + q_norm_sq - 2.0 * ip_ubs)

                        # Process candidates in ascending lower-bound order for sharpest pruning.
                        cand_slots = np.flatnonzero(lbs < tau_k)
                        if cand_slots.size == 0:
                            continue
                        order = cand_slots[np.argsort(lbs[cand_slots])]
                        raw_c = cl["raw"]
                        ids_c = cl["ids"]
                        for slot in order:
                            if float(lbs[slot]) >= tau_k:
                                break
                            total_reranks += 1
                            xv = raw_c[slot]
                            if is_ip:
                                exact_d = 1.0 - float(np.dot(xv, q))
                            else:
                                diff = xv - q
                                exact_d = float(np.dot(diff, diff))
                            if len(best_scores) < k:
                                best_scores.append((exact_d, int(ids_c[slot])))
                                if len(best_scores) == k:
                                    best_scores.sort(key=lambda t: t[0])
                                    tau_k = best_scores[-1][0]
                            elif exact_d < tau_k:
                                best_scores[-1] = (exact_d, int(ids_c[slot]))
                                best_scores.sort(key=lambda t: t[0])
                                tau_k = best_scores[-1][0]

                    best_scores.sort(key=lambda t: t[0])
                    for r_i in range(k):
                        pred_all[qi, r_i] = best_scores[r_i][1] if r_i < len(best_scores) else 0

                elapsed = time.perf_counter() - t0
                results.append(
                    {
                        "host": "cone_rabitq_on_faiss_ivf",
                        "mode": "cone_rabitq_wilson" if use_wilson else "cone_rabitq_linear",
                        "nprobe": nprobe,
                        "delta": delta,
                        "n_queries_eval": nq_eval,
                        "mean_reranks": total_reranks / float(nq_eval),
                        "recall_at_k": _compute_recall(pred_all, gt[:nq_eval], k),
                        "qps": nq_eval / max(elapsed, 1e-9),
                        "mean_ms": (elapsed * 1000.0) / nq_eval,
                    }
                )
    return results


def benchmark_golay_multilayer_on_faiss_clusters(
    data: np.ndarray,
    queries: np.ndarray,
    centroids: np.ndarray,
    assign: np.ndarray,
    gt: np.ndarray,
    *,
    metric: str,
    k: int,
    nprobes: list[int],
    delta: float = 1e-3,
) -> list[dict[str, Any]]:
    """Evaluate GFNI-3xGolay (1.5b), GFNI-4xGolay (2.0b), and Progressive 0.5b->2.0b on identical Faiss clusters."""
    import cone_rabitq
    from cone_rabitq import cone_axis, spherical_wilson

    _, dim = data.shape
    nlist = centroids.shape[0]
    is_ip = metric in {"ip", "cosine"}
    rot = cone_rabitq.Rotator(dim, cone_rabitq.RotatorKind.KroneckerHadamard, cone_rabitq.DEFAULT_ROT_SEED)

    if is_ip:
        coarse_scores = queries @ centroids.T
        probe_orders = np.argsort(-coarse_scores, axis=1)
    else:
        c_sq = np.sum(centroids.astype(np.float64) ** 2, axis=1)
        q_sq_all = np.sum(queries.astype(np.float64) ** 2, axis=1)
        coarse_d2 = q_sq_all[:, None] + c_sq[None, :] - 2.0 * (queries @ centroids.T)
        probe_orders = np.argsort(coarse_d2, axis=1)

    nq_eval = len(queries)
    results: list[dict[str, Any]] = []
    presets = [
        ("gfni_3xgolay_1.5b", cone_rabitq.GolayLeechPreset.ThreeGolay_150b),
        ("gfni_4xgolay_2.0b", cone_rabitq.GolayLeechPreset.FourGolay_200b),
        ("progressive_4xgolay_0.5_to_2.0b", cone_rabitq.GolayLeechPreset.ProgressiveFourGolay),
    ]
    for mode_name, preset in presets:
        is_prog = preset == cone_rabitq.GolayLeechPreset.ProgressiveFourGolay
        w_pri = float(cone_rabitq.golay_primary_weight_sum(preset))
        w_s2 = float(cone_rabitq.golay_stage2_weight_sum(preset))
        u_del = spherical_wilson.compute_spherical_quantile_u(
            rot.padded_dims, (0.5 * delta) if is_prog else delta
        )
        clusters: list[dict[str, Any]] = []
        for c in range(nlist):
            ids = np.flatnonzero(assign == c).astype(np.uint32)
            if ids.size == 0:
                clusters.append({"ids": ids, "enc": None, "raw": None, "mu": centroids[c]})
                continue
            raw_c = np.ascontiguousarray(data[ids], dtype=np.float32)
            mu_c = np.ascontiguousarray(centroids[c], dtype=np.float32)
            enc_c = cone_rabitq.encode_golay_leech_batch(raw_c, mu_c, rot, preset, False)
            clusters.append({"ids": ids, "enc": enc_c, "raw": raw_c, "mu": mu_c})

        for nprobe in nprobes:
            total_reranks = 0
            total_stage2 = 0
            pred_all = np.empty((nq_eval, k), dtype=np.uint32)
            t0 = time.perf_counter()
            for qi in range(nq_eval):
                q = queries[qi]
                q_norm_sq = float(np.dot(q.astype(np.float64), q.astype(np.float64)))
                q_rot = rot.rotate(q)
                best_scores: list[tuple[float, int]] = []
                tau_k = float("inf")
                lut_cache: dict[int, dict[str, Any]] = {}

                for cid in probe_orders[qi, :nprobe]:
                    cl = clusters[int(cid)]
                    enc = cl["enc"]
                    if enc is None:
                        continue
                    cnt = int(enc["num_vectors"])
                    n_blk_pad = int(enc["n_blk24_pad"])
                    if n_blk_pad not in lut_cache:
                        lut_cache[n_blk_pad] = cone_rabitq.build_golay_sextet_lut(q_rot, n_blk_pad, 255)
                    lut_d = lut_cache[n_blk_pad]
                    proj = cone_axis.compute_alpha_star_projection(q, cl["mu"])
                    alpha = float(proj["alpha_star"])
                    q_bias = float(proj["query_bias"])
                    q_perp = float(proj["q_perp_norm"])

                    m3_arg = enc["codes_stripe_m3"] if enc["codes_stripe_m3"].size > 0 else None
                    m4_arg = enc["codes_stripe_m4"] if enc["codes_stripe_m4"].size > 0 else None
                    est_res, raw_a1 = cone_rabitq.score_golay_leech_blocks(
                        preset, cnt, n_blk_pad,
                        enc["codes_stripe"], enc["codes_stripe_m2"], lut_d["lut"], np.empty(0, np.uint8),
                        enc["scales"], enc["c_est_raw"], float(lut_d["delta"]), float(lut_d["lo_total"]),
                        -alpha, 0.0, m3_arg, m4_arg,
                    )

                    res_norms = enc["res_norm"][:cnt].astype(np.float64)
                    biases = enc["bias_x_mu"][:cnt].astype(np.float64)
                    tans = enc["tan_theta"][:cnt].astype(np.float64)
                    scales = enc["scales"][:cnt].astype(np.float64)
                    x_sqs = enc["x_norm_sq"][:cnt].astype(np.float64)

                    denoms = res_norms * q_perp
                    valid = denoms > 1e-12
                    safe_den = np.where(valid, denoms, 1.0)
                    eta_rho = (scales * (w_pri * float(lut_d["eta_lut_max"]))) / safe_den
                    rho_hats = np.where(valid, est_res.astype(np.float64) / safe_den, 0.0)
                    rho_eff = rho_hats + eta_rho
                    ws = tans * u_del
                    one_plus_w2 = 1.0 + ws * ws
                    disc = np.maximum(0.0, one_plus_w2 - rho_eff * rho_eff)
                    raw_ub = (rho_eff + ws * np.sqrt(disc)) / one_plus_w2
                    rho_ubs = np.where(
                        rho_eff >= 1.0, 1.0,
                        np.where(one_plus_w2 - rho_eff * rho_eff <= 0.0, np.where(rho_eff > 0.0, 1.0, -1.0 / np.sqrt(one_plus_w2)), np.clip(raw_ub, -1.0, 1.0)),
                    )
                    bias_terms = alpha * biases + q_bias
                    ip_ubs = np.where(valid, denoms * rho_ubs + bias_terms, bias_terms)
                    lbs = (1.0 - ip_ubs) if is_ip else np.maximum(0.0, x_sqs + q_norm_sq - 2.0 * ip_ubs)

                    cand_slots = np.flatnonzero(lbs < tau_k)
                    if cand_slots.size == 0:
                        continue

                    if is_prog:
                        total_stage2 += int(cand_slots.size)
                        s2_res = cone_rabitq.score_progressive_golay_stage2(
                            preset, cand_slots.astype(np.int32), raw_a1[cand_slots].astype(np.int32),
                            enc["codes_row_m2"], lut_d["lut"], enc["scales_s2"], enc["c_est_raw_s2"],
                            n_blk_pad, float(lut_d["delta"]), float(lut_d["lo_total"]), alpha,
                        )
                        den_c = denoms[cand_slots]
                        val_c = den_c > 1e-12
                        sden_c = np.where(val_c, den_c, 1.0)
                        eta_c = (enc["scales_s2"][cand_slots].astype(np.float64) * (w_s2 * float(lut_d["eta_lut_max"]))) / sden_c
                        rh_c = np.where(val_c, s2_res.astype(np.float64) / sden_c, 0.0) + eta_c
                        ws_c = enc["tan_theta_s2"][cand_slots].astype(np.float64) * u_del
                        opw2 = 1.0 + ws_c * ws_c
                        dc = np.maximum(0.0, opw2 - rh_c * rh_c)
                        rub_c = np.where(rh_c >= 1.0, 1.0, np.clip((rh_c + ws_c * np.sqrt(dc)) / opw2, -1.0, 1.0))
                        ip_c = np.where(val_c, den_c * rub_c + bias_terms[cand_slots], bias_terms[cand_slots])
                        lbs_c = (1.0 - ip_c) if is_ip else np.maximum(0.0, x_sqs[cand_slots] + q_norm_sq - 2.0 * ip_c)
                        keep = lbs_c < tau_k
                        cand_slots = cand_slots[keep]
                        lbs_sel = lbs_c[keep]
                    else:
                        lbs_sel = lbs[cand_slots]

                    if cand_slots.size == 0:
                        continue
                    order = np.argsort(lbs_sel)
                    raw_c = cl["raw"]
                    ids_c = cl["ids"]
                    for pos in order:
                        if float(lbs_sel[pos]) >= tau_k:
                            break
                        slot = int(cand_slots[pos])
                        total_reranks += 1
                        xv = raw_c[slot]
                        if is_ip:
                            exact_d = 1.0 - float(np.dot(xv, q))
                        else:
                            diff = xv - q
                            exact_d = float(np.dot(diff, diff))
                        if len(best_scores) < k:
                            best_scores.append((exact_d, int(ids_c[slot])))
                            if len(best_scores) == k:
                                best_scores.sort(key=lambda t: t[0])
                                tau_k = best_scores[-1][0]
                        elif exact_d < tau_k:
                            best_scores[-1] = (exact_d, int(ids_c[slot]))
                            best_scores.sort(key=lambda t: t[0])
                            tau_k = best_scores[-1][0]

                best_scores.sort(key=lambda t: t[0])
                for r_i in range(k):
                    pred_all[qi, r_i] = best_scores[r_i][1] if r_i < len(best_scores) else 0

            elapsed = time.perf_counter() - t0
            results.append(
                {
                    "host": "cone_rabitq_v31_golay_on_faiss_ivf",
                    "mode": mode_name,
                    "nprobe": nprobe,
                    "delta": delta,
                    "n_queries_eval": nq_eval,
                    "mean_stage2_checks": total_stage2 / float(nq_eval),
                    "mean_reranks": total_reranks / float(nq_eval),
                    "recall_at_k": _compute_recall(pred_all, gt[:nq_eval], k),
                    "qps": nq_eval / max(elapsed, 1e-9),
                    "mean_ms": (elapsed * 1000.0) / nq_eval,
                }
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Faiss IndexIVFRaBitQ vs Cone-RaBitQ benchmark")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--centroids", type=Path, required=True)
    parser.add_argument("--assign", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--nq", type=int, required=True)
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--clusters", type=int, required=True)
    parser.add_argument("--gt-k", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", choices=["l2", "ip", "cosine"], default="l2")
    parser.add_argument("--nprobes", default="16,32")
    parser.add_argument("--k-factors", default="2,4,8,16,32,64")
    parser.add_argument("--deltas", default="0.01,0.001,0.0001")
    parser.add_argument("--include-golay-v31", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    data = _load_f32(args.data, args.n, args.dim)
    queries = _load_f32(args.queries, args.nq, args.dim)
    centroids = _load_f32(args.centroids, args.clusters, args.dim)
    _ = _load_u32(args.assign, args.n)  # validated; Faiss's own coarse assignment is shared below.
    gt = _load_u32(args.gt, args.nq * args.gt_k).reshape(args.nq, args.gt_k)

    nprobes = [int(x) for x in args.nprobes.split(",") if x]
    k_factors = [float(x) for x in args.k_factors.split(",") if x]
    deltas = [float(x) for x in args.deltas.split(",") if x]

    faiss_rows, faiss_assign = benchmark_faiss_baselines(
        data, queries, centroids, gt,
        metric=args.metric, k=args.k, nprobes=nprobes, k_factors=k_factors,
    )
    cone_rows = benchmark_cone_rabitq_on_faiss_clusters(
        data, queries, centroids, faiss_assign, gt,
        metric=args.metric, k=args.k, nprobes=nprobes, deltas=deltas,
    )
    golay_rows = (
        benchmark_golay_multilayer_on_faiss_clusters(
            data, queries, centroids, faiss_assign, gt,
            metric=args.metric, k=args.k, nprobes=nprobes, delta=deltas[0],
        )
        if args.include_golay_v31
        else []
    )

    payload = {
        "dim": args.dim,
        "n_points": args.n,
        "n_queries": args.nq,
        "n_clusters": args.clusters,
        "metric": args.metric,
        "k": args.k,
        "results": faiss_rows + cone_rows + golay_rows,
    }
    text = json.dumps(payload, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
