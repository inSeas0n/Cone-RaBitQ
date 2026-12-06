"""Download and prepare the 4-regime public ANN benchmark datasets with shared Faiss IVF clusters.

Produces uniform binary files per dataset under `data/<name>/`:
  - `base.f32`       : float32[N, D]
  - `query.f32`      : float32[NQ, D]
  - `centroids.f32`  : float32[K, D] (trained via Faiss Kmeans)
  - `assign.u32`     : uint32[N]     (nearest centroid IDs)
  - `gt.u32`         : uint32[NQ, gt_k] (exact brute-force ground truth IDs)
  - `meta.json`      : dataset schema, metric, anisotropy statistics (mean ||mu_k||, out-of-cone %)

Supported datasets:
  - `gist`          : Official ANN-benchmarks GIST-1M (960d unnormalized L2).
  - `openai1536`    : Qdrant/dbpedia OpenAI text-embedding-3-large (1536d cosine).
  - `t2i`           : NeurIPS Big-ANN Yandex Text2Image (200d cross-modal IP/cosine).
  - `synthetic`     : Offline synthetic 4-regime smoke bundle (zero network).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import struct
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"

GIST_HDF5_URL = "https://ann-benchmarks.com/gist-960-euclidean.hdf5"
OPENAI1536_PARQUET_API = (
    "https://huggingface.co/api/datasets/"
    "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M/parquet"
)
T2I_BASE_URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.10M.fbin"
T2I_QUERY_URL = (
    "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.public.100K.fbin"
)


def _download_file(url: str, dest: Path, *, max_bytes: int | None = None) -> Path:
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// URLs are allowed, got: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (
        dest.is_file()
        and dest.stat().st_size > 0
        and (max_bytes is None or dest.stat().st_size >= max_bytes)
    ):
        return dest
    headers = {"User-Agent": "cone-rabitq/0.1"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)  # noqa: S310
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fout:  # noqa: S310
        remaining = max_bytes
        while True:
            chunk_sz = 1 << 20
            if remaining is not None:
                chunk_sz = min(chunk_sz, remaining)
                if chunk_sz <= 0:
                    break
            buf = resp.read(chunk_sz)
            if not buf:
                break
            fout.write(buf)
            if remaining is not None:
                remaining -= len(buf)
    tmp.replace(dest)
    return dest


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr.astype(np.float64), axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray((arr / norms).astype(np.float32))


def _prepare_ivf_and_save(
    out_dir: Path,
    name: str,
    base: np.ndarray,
    queries: np.ndarray,
    *,
    metric: str,
    n_clusters: int,
    gt_k: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    faiss: Any = importlib.import_module("faiss")
    out_dir.mkdir(parents=True, exist_ok=True)

    base = np.ascontiguousarray(base, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    n, dim = base.shape
    nq = queries.shape[0]
    is_ip = metric in {"ip", "cosine"}

    # Train shared IVF centroids using Faiss Kmeans.
    km = faiss.Kmeans(dim, n_clusters, niter=20, verbose=False, spherical=False, seed=seed)
    train_n = min(n, max(n_clusters * 64, 100_000))
    rng = np.random.default_rng(seed)
    train_idx = rng.choice(n, size=train_n, replace=False) if train_n < n else np.arange(n)
    km.train(np.ascontiguousarray(base[train_idx], dtype=np.float32))
    centroids = np.ascontiguousarray(km.centroids, dtype=np.float32)

    # Assign every base vector to its nearest centroid (L2 for L2; IP/L2 for cosine).
    assign_idx = faiss.IndexFlatL2(dim)
    assign_idx.add(centroids)
    _, raw_assign = assign_idx.search(base, 1)
    assign = np.ascontiguousarray(raw_assign[:, 0], dtype=np.uint32)

    # Recompute exact arithmetic cluster means so centroids == exact E[x | cluster]!
    for c in range(n_clusters):
        members = np.flatnonzero(assign == c)
        if members.size > 0:
            centroids[c] = base[members].mean(axis=0, dtype=np.float64).astype(np.float32)

    # Exact brute-force ground truth via Faiss IndexFlat.
    flat = faiss.IndexFlatIP(dim) if is_ip else faiss.IndexFlatL2(dim)
    flat.add(base)
    _, gt_raw = flat.search(queries, gt_k)
    gt = np.ascontiguousarray(gt_raw, dtype=np.uint32)

    # Compute dataset anisotropy & out-of-cone phase-transition diagnostics.
    c_norms = np.linalg.norm(centroids.astype(np.float64), axis=1)
    c_norm_sq = c_norms**2
    q_dot_c = queries.astype(np.float64) @ centroids.astype(np.float64).T
    # Measure out-of-cone fraction on top-16 probed clusters per query.
    if is_ip:
        top_c = np.argsort(-q_dot_c, axis=1)[:, : min(16, n_clusters)]
    else:
        q_sq = np.sum(queries.astype(np.float64) ** 2, axis=1)
        d2 = q_sq[:, None] + c_norm_sq[None, :] - 2.0 * q_dot_c
        top_c = np.argsort(d2, axis=1)[:, : min(16, n_clusters)]
    ooc_flags = [
        bool(2.0 * q_dot_c[qi, cid] < c_norm_sq[cid])
        for qi in range(nq)
        for cid in top_c[qi]
    ]

    base.tofile(out_dir / "base.f32")
    queries.tofile(out_dir / "query.f32")
    centroids.tofile(out_dir / "centroids.f32")
    assign.tofile(out_dir / "assign.u32")
    gt.tofile(out_dir / "gt.u32")

    meta = {
        "name": name,
        "metric": metric,
        "n_points": int(n),
        "n_queries": int(nq),
        "dim": int(dim),
        "n_clusters": int(n_clusters),
        "gt_k": int(gt_k),
        "mean_centroid_norm": float(np.mean(c_norms)),
        "median_centroid_norm": float(np.median(c_norms)),
        "top16_out_of_cone_frac": float(np.mean(ooc_flags)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def fetch_gist(n_points: int, n_queries: int, n_clusters: int) -> dict[str, Any]:
    h5py: Any = importlib.import_module("h5py")
    raw_dir = DATA_ROOT / "_downloads"
    hdf5_path = _download_file(GIST_HDF5_URL, raw_dir / "gist-960-euclidean.hdf5")
    with h5py.File(hdf5_path, "r") as f:
        base = np.asarray(f["train"][:n_points], dtype=np.float32)
        queries = np.asarray(f["test"][:n_queries], dtype=np.float32)
    return _prepare_ivf_and_save(
        DATA_ROOT / f"gist_{n_points // 1000}k",
        f"gist_{n_points // 1000}k",
        base,
        queries,
        metric="l2",
        n_clusters=n_clusters,
    )


def fetch_openai1536(n_points: int, n_queries: int, n_clusters: int) -> dict[str, Any]:
    pq: Any = importlib.import_module("pyarrow.parquet")
    raw_dir = DATA_ROOT / "_downloads" / "openai1536"
    req = urllib.request.Request(OPENAI1536_PARQUET_API, headers={"User-Agent": "cone-rabitq/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        info = json.loads(resp.read().decode("utf-8"))
    shard_urls: list[str] = info["default"]["train"]

    needed = n_points + n_queries
    chunks: list[np.ndarray] = []
    collected = 0
    for idx, url in enumerate(shard_urls):
        if collected >= needed:
            break
        shard_path = _download_file(url, raw_dir / f"shard_{idx:03d}.parquet")
        tbl = pq.read_table(shard_path, columns=["text-embedding-3-large-1536-embedding"])
        col = tbl["text-embedding-3-large-1536-embedding"]
        # Convert Arrow list<float/double> to 2D float32 array cleanly.
        rows = np.asarray(col.to_pylist(), dtype=np.float32)
        chunks.append(rows)
        collected += rows.shape[0]

    all_vecs = _l2_normalize_rows(np.vstack(chunks)[:needed])
    rng = np.random.default_rng(2026)
    perm = rng.permutation(all_vecs.shape[0])
    queries = all_vecs[perm[:n_queries]]
    base = all_vecs[perm[n_queries : n_queries + n_points]]
    return _prepare_ivf_and_save(
        DATA_ROOT / f"openai1536_{n_points // 1000}k",
        f"openai1536_{n_points // 1000}k",
        base,
        queries,
        metric="cosine",
        n_clusters=n_clusters,
    )


def _read_fbin_prefix(path: Path, max_rows: int) -> np.ndarray:
    with path.open("rb") as f:
        header = f.read(8)
        n_total, dim = struct.unpack("<II", header)
        n_take = min(n_total, max_rows)
        data = np.fromfile(f, dtype=np.float32, count=n_take * dim)
    return np.ascontiguousarray(data.reshape(n_take, dim))


def fetch_t2i(n_points: int, n_queries: int, n_clusters: int) -> dict[str, Any]:
    raw_dir = DATA_ROOT / "_downloads" / "t2i"
    dim = 200
    base_bytes = 8 + n_points * dim * 4
    query_bytes = 8 + max(n_queries, 2000) * dim * 4
    base_path = _download_file(
        T2I_BASE_URL, raw_dir / f"base_{n_points}.fbin", max_bytes=base_bytes
    )
    query_path = _download_file(
        T2I_QUERY_URL, raw_dir / "query_prefix.fbin", max_bytes=query_bytes
    )
    # Text2Image-10M is an official MIPS / inner-product cross-modal dataset;
    # keep raw vectors (or L2-normalize for cosine cross-modal comparison).
    base = _l2_normalize_rows(_read_fbin_prefix(base_path, n_points))
    queries = _l2_normalize_rows(_read_fbin_prefix(query_path, n_queries))
    return _prepare_ivf_and_save(
        DATA_ROOT / f"t2i_{n_points // 1000}k",
        f"t2i_{n_points // 1000}k",
        base,
        queries,
        metric="cosine",
        n_clusters=n_clusters,
    )


def build_synthetic(n_points: int, n_queries: int, n_clusters: int) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    dim = 256
    # Cross-modal cone geometry: base vectors sit in tight cones; queries exhibit modality gap.
    axes = _l2_normalize_rows(rng.normal(size=(n_clusters, dim)).astype(np.float32))
    assign_true = rng.integers(0, n_clusters, size=n_points)
    noise = _l2_normalize_rows(rng.normal(size=(n_points, dim)).astype(np.float32))
    base = _l2_normalize_rows(0.78 * axes[assign_true] + math.sqrt(1.0 - 0.78**2) * noise)
    q_assign = rng.integers(0, n_clusters, size=n_queries)
    q_noise = _l2_normalize_rows(rng.normal(size=(n_queries, dim)).astype(np.float32))
    # Modality gap: query aligns weakly (0.28) with target image cone (< 0.5 * m^2)
    queries = _l2_normalize_rows(0.28 * axes[q_assign] + math.sqrt(1.0 - 0.28**2) * q_noise)
    return _prepare_ivf_and_save(
        DATA_ROOT / "synthetic_crossmodal",
        "synthetic_crossmodal",
        base,
        queries,
        metric="cosine",
        n_clusters=n_clusters,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and prepare Cone-RaBitQ benchmark datasets")
    parser.add_argument(
        "--dataset",
        choices=["gist", "openai1536", "t2i", "synthetic"],
        required=True,
    )
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--nq", type=int, default=500)
    parser.add_argument("--clusters", type=int, default=256)
    args = parser.parse_args(argv)

    if args.dataset == "gist":
        meta = fetch_gist(args.n, args.nq, args.clusters)
    elif args.dataset == "openai1536":
        meta = fetch_openai1536(args.n, args.nq, args.clusters)
    elif args.dataset == "t2i":
        meta = fetch_t2i(args.n, args.nq, args.clusters)
    else:
        meta = build_synthetic(args.n, args.nq, args.clusters)

    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
