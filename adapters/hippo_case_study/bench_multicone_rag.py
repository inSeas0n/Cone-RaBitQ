"""Read-only empirical case study on real multi-cone 768d embedding SQLite indexes.

Opens every SQLite database strictly read-only (`?mode=ro`) with zero writes or
network calls. Configure the index directory via `--index-dir` or `$RAG_INDEX_DIR`
(no host-specific paths are hardcoded).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

import cone_rabitq
from cone_rabitq import cone_axis, spherical_wilson


def _open_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def _decode_vec_blob(blob: bytes, expected_dims: int = 768) -> np.ndarray | None:
    n_bytes = len(blob)
    if n_bytes == expected_dims * 2:
        vec = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    elif n_bytes == expected_dims * 4:
        vec = np.frombuffer(blob, dtype=np.float32).copy()
    else:
        return None
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None
    vec /= np.float32(norm)
    return vec


def _load_cones_from_dir(
    index_dir: Path,
    *,
    max_cones: int = 6,
    min_chunks: int = 1500,
    max_chunks_per_cone: int = 12_000,
    dims: int = 768,
) -> list[tuple[str, np.ndarray]]:
    """Load unit-normalized 768d vectors from read-only standalone or multi-cone SQLite files."""
    cones: list[tuple[str, np.ndarray]] = []
    sqlite_files = sorted(index_dir.glob("*.sqlite"))
    for db_path in sqlite_files:
        if len(cones) >= max_cones:
            break
        if "catalog" in db_path.stem or "graph" in db_path.stem:
            continue
        conn = _open_ro(db_path)
        try:
            cur = conn.cursor()
            tables = {
                row[0]
                for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "chunks" not in tables:
                continue
            cols = {row[1] for row in cur.execute("PRAGMA table_info(chunks)").fetchall()}
            if "vector" not in cols:
                continue

            if "cone_id" in cols and "cones" in tables:
                cone_rows = cur.execute("SELECT cone_id FROM cones ORDER BY cone_id").fetchall()
                cone_ids = [str(r[0]) for r in cone_rows]
                for cid in cone_ids:
                    if len(cones) >= max_cones:
                        break
                    cnt = int(
                        cur.execute(
                            "SELECT COUNT(*) FROM chunks WHERE cone_id = ? AND vector IS NOT NULL",
                            (cid,),
                        ).fetchone()[0]
                    )
                    if cnt < min_chunks:
                        continue
                    rows = cur.execute(
                        "SELECT vector FROM chunks WHERE cone_id = ? AND vector IS NOT NULL LIMIT ?",
                        (cid, max_chunks_per_cone),
                    ).fetchall()
                    vecs = [v for (b,) in rows if (v := _decode_vec_blob(b, dims)) is not None]
                    if len(vecs) >= min_chunks:
                        cones.append((cid, np.ascontiguousarray(np.vstack(vecs), dtype=np.float32)))
            else:
                cnt = int(
                    cur.execute("SELECT COUNT(*) FROM chunks WHERE vector IS NOT NULL").fetchone()[0]
                )
                if cnt < min_chunks:
                    continue
                rows = cur.execute(
                    "SELECT vector FROM chunks WHERE vector IS NOT NULL LIMIT ?",
                    (max_chunks_per_cone,),
                ).fetchall()
                vecs = [v for (b,) in rows if (v := _decode_vec_blob(b, dims)) is not None]
                if len(vecs) >= min_chunks:
                    cones.append(
                        (db_path.stem, np.ascontiguousarray(np.vstack(vecs), dtype=np.float32))
                    )
        finally:
            conn.close()
    return cones


def _score_mode_fastscan(
    enc: dict[str, Any],
    rot: cone_rabitq.Rotator,
    q: np.ndarray,
    mu: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, dict[str, Any], float, float]:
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
    )[:n]
    return scores, lut_info, q_bias, b_scale


def _evaluate_wilson_pruning_for_k(
    vecs: np.ndarray,
    mu: np.ndarray,
    enc: dict[str, Any],
    rot: cone_rabitq.Rotator,
    queries: np.ndarray,
    *,
    k: int,
    delta: float,
    use_plane1: bool,
) -> dict[str, float]:
    n = vecs.shape[0]
    u_delta = spherical_wilson.compute_spherical_quantile_u(rot.padded_dims, delta)
    res_norms = enc["res_norms"][:n].astype(np.float64)
    biases = enc["biases"][:n].astype(np.float64)
    tan1s = enc["tan1"][:n].astype(np.float64)
    tan2s = enc["tan2"][:n].astype(np.float64) if use_plane1 else tan1s

    wilson_reranks = 0
    linear_reranks = 0
    wilson_hits = 0
    linear_hits = 0

    for q in queries:
        exact = vecs @ q
        gt_set = set(np.argsort(-exact)[:k].tolist())
        proj = cone_axis.compute_alpha_star_projection(q, mu)
        q_rot = rot.rotate_double(proj["q_proj"])
        lut_info = cone_rabitq.build_lut6(q_rot)
        q_bias = float(proj["query_bias"])
        b_scale = float(proj["alpha_star"])

        s1 = cone_rabitq.score_blocks(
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
        )[:n]

        if use_plane1:
            # Stage-1.5 refine top max(k*8, 400) candidates with Plane-1 reusing L1 LUT.
            m_cand = min(n, max(k * 8, 400))
            cand_idx = np.argpartition(-s1, m_cand - 1)[:m_cand].astype(np.int32)
            cand_s1 = np.ascontiguousarray(s1[cand_idx], dtype=np.float32)
            s_eff = cone_rabitq.score_plane1_candidates(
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
            eval_slots = cand_idx
            tans_eval = tan2s[eval_slots]
        else:
            eval_slots = np.arange(n, dtype=np.int32)
            s_eff = s1
            tans_eval = tan1s

        bias_terms = b_scale * biases[eval_slots] + q_bias
        denoms = res_norms[eval_slots] * proj["q_perp_norm"]
        valid = denoms > 1e-12
        rho_hats = np.where(
            valid, (s_eff.astype(np.float64) - bias_terms) / np.where(valid, denoms, 1.0), 0.0
        )
        ws = tans_eval * u_delta

        # Spherical-Wilson upper bound
        one_plus_w2 = 1.0 + ws * ws
        disc = np.maximum(0.0, one_plus_w2 - rho_hats * rho_hats)
        raw_ub = (rho_hats + ws * np.sqrt(disc)) / one_plus_w2
        rho_ub_w = np.where(
            rho_hats >= 1.0,
            1.0,
            np.where(
                one_plus_w2 - rho_hats * rho_hats <= 0.0,
                np.where(rho_hats > 0.0, 1.0, -1.0 / np.sqrt(one_plus_w2)),
                np.clip(raw_ub, -1.0, 1.0),
            ),
        )
        ub_wilson = np.where(valid, denoms * rho_ub_w + bias_terms, bias_terms)
        ub_linear = np.where(valid, denoms * np.minimum(1.0, rho_hats + ws) + bias_terms, bias_terms)

        # Simulate greedy descending-estimate B&B hydration for both bounds.
        order = np.argsort(-s_eff)
        for is_w, ubs in ((True, ub_wilson), (False, ub_linear)):
            heap_scores: list[tuple[float, int]] = []
            tau = -float("inf")
            reranks = 0
            for pos in order:
                if float(ubs[pos]) < tau:
                    continue
                slot = int(eval_slots[pos])
                reranks += 1
                ex = float(exact[slot])
                if len(heap_scores) < k:
                    heap_scores.append((ex, slot))
                    if len(heap_scores) == k:
                        heap_scores.sort(key=lambda t: t[0])
                        tau = heap_scores[0][0]
                elif ex > tau:
                    heap_scores[0] = (ex, slot)
                    heap_scores.sort(key=lambda t: t[0])
                    tau = heap_scores[0][0]
            hits = sum(1 for _, slot in heap_scores if slot in gt_set)
            if is_w:
                wilson_reranks += reranks
                wilson_hits += hits
            else:
                linear_reranks += reranks
                linear_hits += hits

    nq = len(queries)
    return {
        "k": float(k),
        "delta": delta,
        "plane1": float(use_plane1),
        "wilson_recall": wilson_hits / float(nq * k),
        "wilson_mean_reranks": wilson_reranks / float(nq),
        "linear_recall": linear_hits / float(nq * k),
        "linear_mean_reranks": linear_reranks / float(nq),
        "rerank_reduction_pct": 100.0
        * (1.0 - (wilson_reranks / max(1.0, float(linear_reranks)))),
    }


def _evaluate_pythagorean_split(vecs: np.ndarray, k_sub: int, seed: int = 42) -> dict[str, float]:
    """Run deterministic spherical k-means split and verify Theorem 3 Pythagorean gain."""
    rng = np.random.default_rng(seed)
    n, _ = vecs.shape
    mu_parent = vecs.mean(axis=0).astype(np.float32)
    centroids = vecs[rng.choice(n, size=k_sub, replace=False)].copy()
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(15):
        sims = vecs @ centroids.T
        assign = np.argmax(sims, axis=1).astype(np.int32)
        for j in range(k_sub):
            mask = assign == j
            if np.any(mask):
                c = vecs[mask].mean(axis=0)
                cn = float(np.linalg.norm(c))
                centroids[j] = (c / cn) if cn > 1e-8 else centroids[j]

    sub_means = []
    weights = []
    mse_split = 0.0
    for j in range(k_sub):
        mask = assign == j
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        w = cnt / float(n)
        mj = vecs[mask].mean(axis=0).astype(np.float32)
        sub_means.append(mj)
        weights.append(w)
        mse_split += w * float(np.mean(np.sum((vecs[mask] - mj) ** 2, axis=1)))

    mse_parent = float(np.mean(np.sum((vecs - mu_parent) ** 2, axis=1)))
    empirical_drop = mse_parent - mse_split
    theo_gain = cone_axis.pythagorean_split_gain(
        np.array(weights, dtype=np.float64),
        np.vstack(sub_means).astype(np.float32),
        mu_parent,
    )
    return {
        "k_sub": float(k_sub),
        "parent_residual_mse": mse_parent,
        "split_residual_mse": mse_split,
        "empirical_drop": empirical_drop,
        "theorem3_pythagorean_gain": theo_gain,
        "identity_abs_error": abs(empirical_drop - theo_gain),
        "variance_reduction_pct": 100.0 * empirical_drop / max(mse_parent, 1e-12),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Multi-Cone 768d RAG Case Study")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Directory of read-only SQLite cone indexes (or set RAG_INDEX_DIR).",
    )
    parser.add_argument("--max-cones", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=8000)
    parser.add_argument("--n-queries", type=int, default=60)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    idx_dir = args.index_dir
    if idx_dir is None:
        env_dir = os.environ.get("RAG_INDEX_DIR") or os.environ.get("HIPPO_INDEX_DIR")
        if not env_dir:
            raise SystemExit("Pass --index-dir or set RAG_INDEX_DIR.")
        idx_dir = Path(env_dir)

    cones = _load_cones_from_dir(
        idx_dir, max_cones=args.max_cones, max_chunks_per_cone=args.max_chunks
    )
    if len(cones) < 2:
        raise SystemExit(f"Need at least 2 valid 768d cones in {idx_dir}, found {len(cones)}.")

    rng = np.random.default_rng(20261206)
    rot = cone_rabitq.Rotator(768, cone_rabitq.RotatorKind.Wht3Mix3, cone_rabitq.DEFAULT_ROT_SEED)
    cone_reports: list[dict[str, Any]] = []

    for idx, (cone_name, vecs) in enumerate(cones):
        n = vecs.shape[0]
        # Hold out n_queries vectors as in-cone queries, and draw cross-domain queries from another cone.
        perm = rng.permutation(n)
        q_in = np.ascontiguousarray(vecs[perm[: args.n_queries]], dtype=np.float32)
        db = np.ascontiguousarray(vecs[perm[args.n_queries :]], dtype=np.float32)
        other_name, other_vecs = cones[(idx + 1) % len(cones)]
        q_cross = np.ascontiguousarray(
            other_vecs[rng.choice(len(other_vecs), size=args.n_queries, replace=False)],
            dtype=np.float32,
        )

        mu = np.ascontiguousarray(db.mean(axis=0), dtype=np.float32)
        mu_norm = float(np.linalg.norm(mu))
        enc = cone_rabitq.encode_1bit_batch(db, mu, rot, bit_plane2=True)

        # Theorem 2: alpha=0 vs alpha=1 vs alpha* on in-cone and cross-domain queries.
        rmse_in: dict[str, float] = {}
        rmse_cross: dict[str, float] = {}
        for mode in ("alpha_0", "alpha_1", "alpha_star"):
            se_in = 0.0
            se_cr = 0.0
            for qi in q_in:
                s, _, _, _ = _score_mode_fastscan(enc, rot, qi, mu, mode)
                se_in += float(np.mean((s - (db @ qi)) ** 2))
            for qc in q_cross:
                s, _, _, _ = _score_mode_fastscan(enc, rot, qc, mu, mode)
                se_cr += float(np.mean((s - (db @ qc)) ** 2))
            rmse_in[mode] = math.sqrt(se_in / len(q_in))
            rmse_cross[mode] = math.sqrt(se_cr / len(q_cross))

        out_of_cone_cross_frac = float(
            np.mean([cone_axis.ivf_double_sided_degrades(float(np.dot(qc, mu)), mu_norm**2) for qc in q_cross])
        )

        # Theorem 1 + Plane-1 pruning at small K=10 (vector mode) vs large K=200 (falsified flat-hybrid regime T0-0c).
        prune_k10_1bit = _evaluate_wilson_pruning_for_k(
            db, mu, enc, rot, q_in, k=10, delta=1e-4, use_plane1=False
        )
        prune_k10_p1 = _evaluate_wilson_pruning_for_k(
            db, mu, enc, rot, q_in, k=10, delta=1e-4, use_plane1=True
        )
        prune_k200_p1 = _evaluate_wilson_pruning_for_k(
            db, mu, enc, rot, q_in, k=200, delta=1e-4, use_plane1=True
        )

        # Theorem 3 Pythagorean sub-cone split on the first cone.
        pyth_splits = (
            [
                _evaluate_pythagorean_split(db, 2),
                _evaluate_pythagorean_split(db, 4),
            ]
            if idx == 0
            else []
        )

        cone_reports.append(
            {
                "cone_id": f"cone_{idx}" if os.environ.get("CONE_RABITQ_BLIND") == "1" else cone_name,
                "cross_query_source": f"cone_{(idx + 1) % len(cones)}"
                if os.environ.get("CONE_RABITQ_BLIND") == "1"
                else other_name,
                "n_db": len(db),
                "n_queries": len(q_in),
                "mu_norm": mu_norm,
                "out_of_cone_cross_frac": out_of_cone_cross_frac,
                "rmse_in_cone": rmse_in,
                "rmse_cross_cone": rmse_cross,
                "alpha_star_vs_alpha0_mse_gain_in": (rmse_in["alpha_0"] / max(rmse_in["alpha_star"], 1e-12)) ** 2,
                "alpha_star_vs_alpha1_mse_gain_cross": (rmse_cross["alpha_1"] / max(rmse_cross["alpha_star"], 1e-12)) ** 2,
                "pruning_k10_1bit": prune_k10_1bit,
                "pruning_k10_plane1": prune_k10_p1,
                "falsified_regime_k200_plane1": prune_k200_p1,
                "pythagorean_splits": pyth_splits,
            }
        )

    payload = {
        "dims": 768,
        "rotator": "Wht3Mix3",
        "simd_backend": cone_rabitq.active_simd_backend(),
        "cones": cone_reports,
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
