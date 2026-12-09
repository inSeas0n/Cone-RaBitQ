"""Haar O(D) vs. Structured Fast Transforms (PaddedFHT, WHT3+Mix3, KroneckerHadamard) empirical coverage audit.

Theorem 1's exact Beta spherical tail assumes Haar-random orthogonal P in O(D).
This script audits empirical one-sided coverage and bound tightness when replacing
exact Haar O(D) with O(D log D) structured fast transforms across both isotropic
and real anisotropic data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import cone_rabitq
from cone_rabitq import cone_axis, spherical_wilson


def audit_rotator_coverage(
    vecs: np.ndarray,
    queries: np.ndarray,
    mu: np.ndarray,
    kind: cone_rabitq.RotatorKind,
    deltas: list[float],
    *,
    seed: int = cone_rabitq.DEFAULT_ROT_SEED,
) -> list[dict[str, Any]]:
    n, dims = vecs.shape
    rot = cone_rabitq.Rotator(dims, kind, seed)
    enc = cone_rabitq.encode_1bit_batch(vecs, mu, rot, bit_plane2=False)

    res_norms = enc["res_norms"][:n].astype(np.float64)
    biases = enc["biases"][:n].astype(np.float64)
    tan1s = enc["tan1"][:n].astype(np.float64)

    rows: list[dict[str, Any]] = []
    for delta in deltas:
        u_delta = spherical_wilson.compute_spherical_quantile_u(rot.padded_dims, delta)
        wilson_viol = 0
        linear_viol = 0
        total = 0
        width_ratio_sum = 0.0

        for q in queries:
            exact_ip = vecs.astype(np.float64) @ q.astype(np.float64)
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
            )[:n].astype(np.float64)

            denoms = res_norms * proj["q_perp_norm"]
            valid = denoms > 1e-12
            rho_hats = np.where(valid, est_res / np.where(valid, denoms, 1.0), 0.0)
            ws = tan1s * u_delta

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
            rho_ub_l = np.minimum(1.0, rho_hats + ws)

            bias_terms = proj["alpha_star"] * biases + proj["query_bias"]
            ip_ub_w = np.where(valid, denoms * rho_ub_w + bias_terms, bias_terms)
            ip_ub_l = np.where(valid, denoms * rho_ub_l + bias_terms, bias_terms)

            wilson_viol += int(np.sum(exact_ip > ip_ub_w + 1e-5))
            linear_viol += int(np.sum(exact_ip > ip_ub_l + 1e-5))
            total += n

            # Average Spherical-Wilson half-width ratio W_new / w = sqrt(1 + w^2 - rho^2) / (1 + w^2)
            ratios = np.sqrt(disc) / one_plus_w2
            width_ratio_sum += float(np.mean(ratios))

        rows.append(
            {
                "rotator": kind.name,
                "dims": dims,
                "padded_dims": rot.padded_dims,
                "delta_nominal": delta,
                "wilson_empirical_violation": wilson_viol / float(total),
                "linear_empirical_violation": linear_viol / float(total),
                "mean_wilson_vs_linear_width_ratio": width_ratio_sum / float(len(queries)),
                "total_pairs": total,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Haar vs FHT vs WHT3+Mix3 vs KroneckerHadamard coverage audit")
    parser.add_argument("--dims", type=int, default=768)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--nq", type=int, default=64)
    parser.add_argument("--cone-strength", type=float, default=0.80)
    parser.add_argument("--mrl-prefix", type=int, default=0, help="Optional zero-padded MRL active prefix dims")
    parser.add_argument("--deltas", default="0.01,0.001,0.0001")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.dims < 4:
        parser.error(f"--dims must be >= 4, got {args.dims}")
    if args.n <= 0 or args.nq <= 0:
        parser.error(f"--n and --nq must be > 0, got n={args.n}, nq={args.nq}")
    if args.mrl_prefix < 0 or args.mrl_prefix > args.dims:
        parser.error(f"--mrl-prefix must be in [0, {args.dims}], got {args.mrl_prefix}")

    rng = np.random.default_rng(20261206)
    active_dims = args.mrl_prefix if 0 < args.mrl_prefix < args.dims else args.dims
    axis = rng.normal(size=active_dims)
    axis /= np.linalg.norm(axis)
    noise = rng.normal(size=(args.n + args.nq, active_dims))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    c = args.cone_strength
    active_vecs = c * axis[None, :] + float(np.sqrt(max(0.0, 1.0 - c * c))) * noise
    active_vecs /= np.linalg.norm(active_vecs, axis=1, keepdims=True)
    all_vecs = np.zeros((args.n + args.nq, args.dims), dtype=np.float64)
    all_vecs[:, :active_dims] = active_vecs
    all_f32 = np.ascontiguousarray(all_vecs, dtype=np.float32)

    db = all_f32[: args.n]
    queries = all_f32[args.n :]
    mu = np.ascontiguousarray(db.mean(axis=0), dtype=np.float32)
    deltas = [float(x) for x in args.deltas.split(",") if x]

    kinds = [
        cone_rabitq.RotatorKind.Haar,
        cone_rabitq.RotatorKind.PaddedFht,
        cone_rabitq.RotatorKind.KroneckerHadamard,
    ]
    if args.dims >= 6 and args.dims % 3 == 0 and (args.dims // 3) & ((args.dims // 3) - 1) == 0:
        kinds.append(cone_rabitq.RotatorKind.Wht3Mix3)

    results: list[dict[str, Any]] = []
    for k in kinds:
        results.extend(audit_rotator_coverage(db, queries, mu, k, deltas))

    payload = {
        "dims": args.dims,
        "mrl_prefix": args.mrl_prefix,
        "n_db": args.n,
        "n_queries": args.nq,
        "cone_strength": args.cone_strength,
        "mu_norm": float(np.linalg.norm(mu)),
        "results": results,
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
