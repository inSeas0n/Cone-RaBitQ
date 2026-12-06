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

    payload = {
        "dim": args.dim,
        "n_points": args.n,
        "n_queries": args.nq,
        "n_clusters": args.clusters,
        "metric": args.metric,
        "k": args.k,
        "results": faiss_rows + cone_rows,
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
