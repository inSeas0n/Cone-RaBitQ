"""Unified Phase 2 ablation orchestrator across RaBitQ-Library (C++ AVX-512) and Faiss.

Runs a prepared `data/<name>/` dataset through:
  1. Upstream `VectorDB-NTU/RaBitQ-Library` + `Cone-RaBitQ` C++20 native adapter (`bench_ivf_rabitq`)
     across all 5 ablation modes (`rabitq_orig_1p9`, `rabitq_linear_delta`, `rabitq_wilson_only`,
     `rabitq_alpha_star_linear`, `cone_rabitq`).
  2. Meta `Faiss` (`IndexIVFRaBitQ`, `IndexIVFRaBitQFastScan`, `IndexRefineFlat`) vs. `Cone-RaBitQ`
     sharing the exact same IVF centroids (`adapters/faiss/bench_faiss_ivf_rabitq.py`).
  3. Extended B-bit (`B = 1, 2, 4, 6`) Cone-RaBitQ vs. fixed-alpha=1 MSE & Spherical-Wilson tightening.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

import cone_rabitq
from cone_rabitq import cone_axis, spherical_wilson

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_extended_b_ablation(
    data_dir: Path,
    meta: dict[str, Any],
    *,
    sample_n: int = 256,
    sample_nq: int = 32,
) -> list[dict[str, Any]]:
    """Measure B-bit Extended RaBitQ (B=1,2,4,6) RMSE and Spherical-Wilson bound width."""
    dim = int(meta["dim"])
    n = int(meta["n_points"])
    nq = int(meta["n_queries"])
    k_cl = int(meta["n_clusters"])

    base = np.fromfile(data_dir / "base.f32", dtype=np.float32).reshape(n, dim)
    queries = np.fromfile(data_dir / "query.f32", dtype=np.float32).reshape(nq, dim)
    centroids = np.fromfile(data_dir / "centroids.f32", dtype=np.float32).reshape(k_cl, dim)
    assign = np.fromfile(data_dir / "assign.u32", dtype=np.uint32)

    # Pick the largest cluster as a representative cone.
    counts = np.bincount(assign, minlength=k_cl)
    cid = int(np.argmax(counts))
    members = np.flatnonzero(assign == cid)[:sample_n]
    vecs = np.ascontiguousarray(base[members], dtype=np.float32)
    mu = np.ascontiguousarray(centroids[cid], dtype=np.float32)
    qs = np.ascontiguousarray(queries[:sample_nq], dtype=np.float32)

    rk = (
        cone_rabitq.RotatorKind.Wht3Mix3
        if (dim >= 6 and dim % 3 == 0 and (dim // 3) & ((dim // 3) - 1) == 0)
        else cone_rabitq.RotatorKind.PaddedFht
    )
    rot = cone_rabitq.Rotator(dim, rk, cone_rabitq.DEFAULT_ROT_SEED)
    u_delta = spherical_wilson.compute_spherical_quantile_u(rot.padded_dims, 1e-3)

    rows: list[dict[str, Any]] = []
    for bits in (1, 2, 4, 6):
        encs = [cone_rabitq.encode_extended_b(vecs[i], mu, rot, bits) for i in range(len(vecs))]
        mean_cb = float(np.mean([e["alignment_cb"] for e in encs]))
        mean_tan = float(np.mean([e["tan_b"] for e in encs]))

        se_alpha_star = 0.0
        se_alpha_1 = 0.0
        width_ratios: list[float] = []
        cnt = 0
        mu_sq = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))

        for q in qs:
            exact = vecs.astype(np.float64) @ q.astype(np.float64)
            proj = cone_axis.compute_alpha_star_projection(q, mu)
            q_rot_star = rot.rotate_double(proj["q_proj"])

            q_ivf = np.ascontiguousarray(q - mu, dtype=np.float32)
            q_rot_ivf = rot.rotate_double(q_ivf)
            q_bias_ivf = float(np.dot(q.astype(np.float64), mu.astype(np.float64))) - mu_sq

            for i, e in enumerate(encs):
                res_star = cone_rabitq.score_extended_b_residual(
                    e["codes"], e["bits"], e["scale_b"], q_rot_star
                )
                ip_star = cone_axis.reconstruct_inner_product(
                    res_star, proj["alpha_star"], e["bias"], proj["query_bias"]
                )
                res_ivf = cone_rabitq.score_extended_b_residual(
                    e["codes"], e["bits"], e["scale_b"], q_rot_ivf
                )
                ip_ivf = cone_axis.reconstruct_inner_product(res_ivf, 1.0, e["bias"], q_bias_ivf)

                se_alpha_star += (ip_star - exact[i]) ** 2
                se_alpha_1 += (ip_ivf - exact[i]) ** 2
                denom = float(e["res_norm"]) * proj["q_perp_norm"]
                if denom > 1e-12:
                    rho_hat = res_star / denom
                    w = float(e["tan_b"]) * u_delta
                    lo, hi = spherical_wilson.spherical_wilson_interval(rho_hat, w)
                    width_ratios.append((hi - lo) / max(2.0 * w, 1e-12))
                cnt += 1

        rows.append(
            {
                "bits": bits,
                "mean_alignment_cb": mean_cb,
                "mean_tan_b": mean_tan,
                "rmse_alpha_star": float(np.sqrt(se_alpha_star / max(cnt, 1))),
                "rmse_alpha_1": float(np.sqrt(se_alpha_1 / max(cnt, 1))),
                "mean_wilson_vs_linear_width_ratio": float(np.mean(width_ratios))
                if width_ratios
                else 1.0,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full Phase 2 ablation matrix on a dataset")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--rabitqlib-bin",
        type=Path,
        default=Path(os.environ.get("HOME", "")) / ".cache" / "cone-rabitq" / "adapter_build" / "bench_ivf_rabitq",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--nprobes", default="16,32")
    parser.add_argument("--deltas", default="0.01,0.001,0.0001")
    parser.add_argument("--k-factors", default="2,4,8,16,32,64")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))

    # 1. Native C++20 RaBitQ-Library AVX-512 adapter benchmark
    rbq_out: dict[str, Any] = {}
    if args.rabitqlib_bin.is_file():
        cmd = [
            str(args.rabitqlib_bin),
            "--data", str(args.data_dir / "base.f32"),
            "--queries", str(args.data_dir / "query.f32"),
            "--centroids", str(args.data_dir / "centroids.f32"),
            "--assign", str(args.data_dir / "assign.u32"),
            "--gt", str(args.data_dir / "gt.u32"),
            "--n", str(meta["n_points"]),
            "--nq", str(meta["n_queries"]),
            "--dim", str(meta["dim"]),
            "--clusters", str(meta["n_clusters"]),
            "--gt-k", str(meta["gt_k"]),
            "--k", str(args.k),
            "--metric", str(meta["metric"]),
            "--nprobes", args.nprobes,
            "--deltas", args.deltas,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rbq_out = json.loads(proc.stdout)

    # 2. Meta Faiss adapter benchmark (if faiss is installed in current Python env)
    faiss_out: dict[str, Any] = {}
    faiss_script = REPO_ROOT / "adapters" / "faiss" / "bench_faiss_ivf_rabitq.py"
    if faiss_script.is_file():
        f_cmd = [
            sys.executable,
            str(faiss_script),
            "--data", str(args.data_dir / "base.f32"),
            "--queries", str(args.data_dir / "query.f32"),
            "--centroids", str(args.data_dir / "centroids.f32"),
            "--assign", str(args.data_dir / "assign.u32"),
            "--gt", str(args.data_dir / "gt.u32"),
            "--n", str(meta["n_points"]),
            "--nq", str(meta["n_queries"]),
            "--dim", str(meta["dim"]),
            "--clusters", str(meta["n_clusters"]),
            "--gt-k", str(meta["gt_k"]),
            "--k", str(args.k),
            "--metric", str(meta["metric"]),
            "--nprobes", args.nprobes,
            "--k-factors", args.k_factors,
            "--deltas", args.deltas,
        ]
        f_proc = subprocess.run(f_cmd, capture_output=True, text=True, check=False)
        if f_proc.returncode == 0 and f_proc.stdout.strip():
            faiss_out = json.loads(f_proc.stdout)
        else:
            faiss_out = {"error": f_proc.stderr.strip() or f"exit={f_proc.returncode}"}

    # 3. Extended B-bit ablation
    ext_b = run_extended_b_ablation(args.data_dir, meta)

    combined = {
        "dataset": meta,
        "rabitq_library_cpp_avx512": rbq_out,
        "faiss_comparison": faiss_out,
        "extended_b_ablation": ext_b,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote ablation report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
