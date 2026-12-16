"""Drop-in FAISS-style high-level Index wrapper for Cone-RaBitQ.

Provides a zero-switching-cost `train` / `add` / `add_with_ids` / `search` / `save` / `load`
API backed by the compiled C++20 `_cone_rabitq_ext` kernels (`encode_1bit_batch`,
`compute_alpha_star_projection`, `build_lut6`, `score_blocks`, `score_plane1_candidates`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cone_rabitq import cone_axis
from cone_rabitq._cone_rabitq_ext import (
    DEFAULT_ROT_SEED,
    Metric,
    Rotator,
    RotatorKind,
    build_lut6,
    encode_1bit_batch,
    is_kronecker_hadamard_dim,
    is_wht3_mix3_dim,
    score_blocks,
    score_plane1_candidates,
)

_METRIC_ALIASES: dict[str, Metric] = {
    "cosine": Metric.Cosine,
    "cos": Metric.Cosine,
    "ip": Metric.InnerProduct,
    "inner_product": Metric.InnerProduct,
    "innerproduct": Metric.InnerProduct,
    "l2": Metric.L2,
}


def _resolve_metric(metric: Metric | str) -> Metric:
    if isinstance(metric, Metric):
        return metric
    key = str(metric).strip().lower()
    if key not in _METRIC_ALIASES:
        raise ValueError(f"Unsupported metric {metric!r}; expected 'cosine', 'ip', 'l2', or Metric enum")
    return _METRIC_ALIASES[key]


def _default_rotator_kind(dims: int) -> RotatorKind:
    if is_wht3_mix3_dim(dims):
        return RotatorKind.Wht3Mix3
    if is_kronecker_hadamard_dim(dims):
        return RotatorKind.KroneckerHadamard
    return RotatorKind.PaddedFht


def _as_2d_f32(arr: npt.ArrayLike, dims: int, *, name: str) -> npt.NDArray[np.float32]:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2D (n, {dims}), got shape {out.shape}")
    if out.shape[1] != dims:
        raise ValueError(f"{name} dimension mismatch: expected {dims}, got {out.shape[1]}")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return out


def _safe_l2_normalize(vecs: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    out = np.where(norms > 1e-12, vecs / safe_norms, 0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


@dataclass(slots=True)
class _EncodedChunk:
    count: int
    num_blocks: int
    num_groups: int
    blocks: npt.NDArray[np.uint8]
    scales1: npt.NDArray[np.float32]
    biases: npt.NDArray[np.float32]
    ids: npt.NDArray[np.int64]
    x_norm_sq: npt.NDArray[np.float32]
    plane1: npt.NDArray[np.uint8] | None = None
    scales2: npt.NDArray[np.float32] | None = None
    raw_vectors: npt.NDArray[np.float32] | None = None


class IndexConeRaBitQ:
    """FAISS-compatible drop-in Cone-RaBitQ vector index (CPU SIMD FastScan + Theorem 2 alpha*)."""

    def __init__(
        self,
        d: int,
        metric: Metric | str = Metric.Cosine,
        *,
        rotator_kind: RotatorKind | None = None,
        seed: int = DEFAULT_ROT_SEED,
        bit_plane2: bool = False,
        keep_raw_vectors: bool = False,
        use_cone_axis: bool = True,
    ) -> None:
        if d <= 0:
            raise ValueError(f"Dimension d must be positive, got {d}")
        self.d: int = int(d)
        self.metric: Metric = _resolve_metric(metric)
        self.rotator_kind: RotatorKind = rotator_kind if rotator_kind is not None else _default_rotator_kind(self.d)
        self.seed: int = int(seed)
        self.bit_plane2: bool = bool(bit_plane2)
        self.keep_raw_vectors: bool = bool(keep_raw_vectors)
        self.use_cone_axis: bool = bool(use_cone_axis)

        self._rotator: Rotator = Rotator(self.d, self.rotator_kind, self.seed)
        self._mean_vec: npt.NDArray[np.float32] | None = None
        self._mu_norm_sq: float = 0.0
        self._chunks: list[_EncodedChunk] = []
        self._ntotal: int = 0
        self._next_id: int = 0

    @property
    def is_trained(self) -> bool:
        return self._mean_vec is not None

    @property
    def ntotal(self) -> int:
        return self._ntotal

    @property
    def mean_vec(self) -> npt.NDArray[np.float32]:
        if self._mean_vec is None:
            raise RuntimeError("IndexConeRaBitQ is not trained yet; call train(xb) first")
        return self._mean_vec.copy()

    def reset(self) -> None:
        """Remove all indexed vectors while retaining trained cone centroid and rotator."""
        self._chunks.clear()
        self._ntotal = 0
        self._next_id = 0

    def train(self, xb: npt.ArrayLike) -> None:
        """Fit the cone-axis centroid `mu` from training vectors `xb` (shape `(n, d)`)."""
        arr = _as_2d_f32(xb, self.d, name="xb")
        if arr.shape[0] == 0:
            raise ValueError("train(xb) requires at least 1 vector")
        eff = _safe_l2_normalize(arr) if self.metric == Metric.Cosine else arr
        mu = np.ascontiguousarray(eff.mean(axis=0, dtype=np.float64), dtype=np.float32)
        self._mean_vec = mu
        self._mu_norm_sq = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))

    def add(self, xb: npt.ArrayLike) -> None:
        """Encode and append vectors `xb` with sequential int64 IDs `[ntotal, ntotal + n)`."""
        arr = _as_2d_f32(xb, self.d, name="xb")
        n = arr.shape[0]
        ids = np.arange(self._next_id, self._next_id + n, dtype=np.int64)
        self.add_with_ids(arr, ids)

    def add_with_ids(self, xb: npt.ArrayLike, ids: npt.ArrayLike) -> None:
        """Encode and append vectors `xb` paired with explicit int64 `ids`."""
        if self._mean_vec is None:
            raise RuntimeError("IndexConeRaBitQ must be trained before calling add/add_with_ids")
        arr = _as_2d_f32(xb, self.d, name="xb")
        id_arr = np.ascontiguousarray(ids, dtype=np.int64)
        if id_arr.ndim != 1 or id_arr.shape[0] != arr.shape[0]:
            raise ValueError(f"ids must have shape ({arr.shape[0]},), got {id_arr.shape}")
        n = arr.shape[0]
        if n == 0:
            return

        eff = _safe_l2_normalize(arr) if self.metric == Metric.Cosine else arr
        x_norm_sq = np.ascontiguousarray(np.einsum("ij,ij->i", eff, eff), dtype=np.float32)
        enc = encode_1bit_batch(eff, self._mean_vec, self._rotator, bit_plane2=self.bit_plane2)

        chunk = _EncodedChunk(
            count=int(enc["count"]),
            num_blocks=int(enc["num_blocks"]),
            num_groups=int(enc["num_groups"]),
            blocks=np.ascontiguousarray(enc["blocks"], dtype=np.uint8),
            scales1=np.ascontiguousarray(enc["scales1"], dtype=np.float32),
            biases=np.ascontiguousarray(enc["biases"], dtype=np.float32),
            ids=id_arr.copy(),
            x_norm_sq=x_norm_sq,
            plane1=np.ascontiguousarray(enc["plane1"], dtype=np.uint8) if self.bit_plane2 and "plane1" in enc else None,
            scales2=np.ascontiguousarray(enc["scales2"], dtype=np.float32) if self.bit_plane2 and "scales2" in enc else None,
            raw_vectors=eff.copy() if self.keep_raw_vectors else None,
        )
        self._chunks.append(chunk)
        self._ntotal += n
        self._next_id = max(self._next_id + n, int(id_arr.max()) + 1)

    def _score_single_query(
        self,
        q_eff: npt.NDArray[np.float32],
        k: int,
        *,
        plane1_top: int,
        rerank_k: int,
        use_cone_axis: bool,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        mu = self._mean_vec
        if mu is None:
            raise RuntimeError("IndexConeRaBitQ is not trained yet; call train(xb) first")
        if use_cone_axis and self._mu_norm_sq > 1e-12:
            proj = cone_axis.compute_alpha_star_projection(q_eff, mu)
            q_proj = proj["q_proj"]
            q_bias = float(proj["query_bias"])
            b_scale = float(proj["alpha_star"])
        else:
            q_proj = q_eff
            q_bias = float(np.dot(q_eff.astype(np.float64), mu.astype(np.float64)))
            b_scale = 0.0

        q_rot = self._rotator.rotate_double(q_proj)
        lut_info = build_lut6(q_rot)
        lut = lut_info["lut"]
        delta = float(lut_info["delta"])
        lo_total = float(lut_info["lo_total"])
        q_norm_sq = float(np.dot(q_eff.astype(np.float64), q_eff.astype(np.float64)))

        is_l2 = self.metric == Metric.L2
        all_scores: list[npt.NDArray[np.float32]] = []
        all_ids: list[npt.NDArray[np.int64]] = []
        all_raw: list[npt.NDArray[np.float32]] = []

        for chunk in self._chunks:
            ip_est = score_blocks(
                chunk.num_blocks,
                chunk.num_groups,
                chunk.blocks,
                lut,
                chunk.scales1,
                chunk.biases,
                delta,
                lo_total,
                q_bias,
                b_scale,
            )[: chunk.count]

            if self.bit_plane2 and plane1_top > 0 and chunk.plane1 is not None and chunk.scales2 is not None:
                c_top = min(chunk.count, max(k, plane1_top))
                if is_l2:
                    coarse_dist = chunk.x_norm_sq + np.float32(q_norm_sq) - np.float32(2.0) * ip_est
                    cand_idx = np.argpartition(coarse_dist, c_top - 1)[:c_top].astype(np.int32)
                else:
                    cand_idx = np.argpartition(-ip_est, c_top - 1)[:c_top].astype(np.int32)
                refined_ip = score_plane1_candidates(
                    cand_idx,
                    ip_est[cand_idx],
                    chunk.num_groups,
                    chunk.plane1,
                    lut,
                    chunk.scales1,
                    chunk.scales2,
                    chunk.biases,
                    delta,
                    lo_total,
                    q_bias,
                    b_scale,
                )
                ip_est = ip_est.copy()
                ip_est[cand_idx] = refined_ip

            if is_l2:
                dist = np.maximum(0.0, chunk.x_norm_sq + np.float32(q_norm_sq) - np.float32(2.0) * ip_est)
                all_scores.append(dist.astype(np.float32, copy=False))
            else:
                all_scores.append(ip_est.astype(np.float32, copy=False))
            all_ids.append(chunk.ids)
            if chunk.raw_vectors is not None:
                all_raw.append(chunk.raw_vectors)

        scores_cat = np.concatenate(all_scores) if len(all_scores) > 1 else all_scores[0]
        ids_cat = np.concatenate(all_ids) if len(all_ids) > 1 else all_ids[0]
        n = scores_cat.shape[0]
        eff_k = min(k, n)

        if self.keep_raw_vectors and rerank_k > 0 and all_raw:
            raw_cat = np.concatenate(all_raw, axis=0) if len(all_raw) > 1 else all_raw[0]
            r_top = min(n, max(eff_k, rerank_k))
            pool = (
                np.argpartition(scores_cat, r_top - 1)[:r_top]
                if is_l2
                else np.argpartition(-scores_cat, r_top - 1)[:r_top]
            )
            pool_vecs = raw_cat[pool]
            if is_l2:
                diff = pool_vecs - q_eff[None, :]
                exact_vals = np.einsum("ij,ij->i", diff, diff).astype(np.float32)
                order = np.argsort(exact_vals, kind="stable")[:eff_k]
            else:
                exact_vals = (pool_vecs @ q_eff).astype(np.float32)
                order = np.argsort(-exact_vals, kind="stable")[:eff_k]
            chosen_vals = exact_vals[order]
            chosen_ids = ids_cat[pool[order]]
        else:
            if is_l2:
                top_idx = np.argpartition(scores_cat, eff_k - 1)[:eff_k]
                order = np.argsort(scores_cat[top_idx], kind="stable")
            else:
                top_idx = np.argpartition(-scores_cat, eff_k - 1)[:eff_k]
                order = np.argsort(-scores_cat[top_idx], kind="stable")
            chosen_vals = scores_cat[top_idx[order]]
            chosen_ids = ids_cat[top_idx[order]]

        fill_val = np.float32(np.inf if is_l2 else -np.inf)
        out_dist = np.full((k,), fill_val, dtype=np.float32)
        out_ids = np.full((k,), -1, dtype=np.int64)
        out_dist[:eff_k] = chosen_vals
        out_ids[:eff_k] = chosen_ids
        return out_dist, out_ids

    def search(
        self,
        xq: npt.ArrayLike,
        k: int,
        *,
        plane1_top: int = 0,
        rerank_k: int = 0,
        use_cone_axis: bool | None = None,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Search `xq` (shape `(nq, d)`) returning `(distances, indices)` of shape `(nq, k)`."""
        if self._mean_vec is None:
            raise RuntimeError("IndexConeRaBitQ is not trained yet; call train(xb) first")
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q_arr = _as_2d_f32(xq, self.d, name="xq")
        nq = q_arr.shape[0]
        is_l2 = self.metric == Metric.L2
        fill_val = np.float32(np.inf if is_l2 else -np.inf)
        out_d = np.full((nq, k), fill_val, dtype=np.float32)
        out_i = np.full((nq, k), -1, dtype=np.int64)
        if nq == 0 or self._ntotal == 0:
            return out_d, out_i

        q_eff_all = _safe_l2_normalize(q_arr) if self.metric == Metric.Cosine else q_arr
        eff_cone = self.use_cone_axis if use_cone_axis is None else bool(use_cone_axis)
        eff_p1 = plane1_top if plane1_top > 0 else (max(k * 4, 32) if self.bit_plane2 else 0)

        for qi in range(nq):
            d_row, i_row = self._score_single_query(
                q_eff_all[qi],
                k,
                plane1_top=eff_p1,
                rerank_k=rerank_k,
                use_cone_axis=eff_cone,
            )
            out_d[qi] = d_row
            out_i[qi] = i_row
        return out_d, out_i

    def save(self, path: str | Path) -> Path:
        """Persist index to a pickle-free `.npz` archive."""
        if self._mean_vec is None:
            raise RuntimeError("Cannot save untrained IndexConeRaBitQ")
        target = Path(path)
        if target.suffix != ".npz":
            target = target.with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)

        meta: dict[str, Any] = {
            "schema_version": "cone_rabitq_index.v1",
            "d": self.d,
            "metric": self.metric.name,
            "rotator_kind": self.rotator_kind.name,
            "seed": self.seed,
            "bit_plane2": self.bit_plane2,
            "keep_raw_vectors": self.keep_raw_vectors,
            "use_cone_axis": self.use_cone_axis,
            "ntotal": self._ntotal,
            "next_id": self._next_id,
            "num_chunks": len(self._chunks),
            "chunk_meta": [
                {
                    "count": c.count,
                    "num_blocks": c.num_blocks,
                    "num_groups": c.num_groups,
                    "has_plane1": c.plane1 is not None,
                    "has_raw": c.raw_vectors is not None,
                }
                for c in self._chunks
            ],
        }
        payload: dict[str, Any] = {
            "meta_json": np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8),
            "mean_vec": self._mean_vec,
        }
        for idx, c in enumerate(self._chunks):
            payload[f"c{idx}_blocks"] = c.blocks
            payload[f"c{idx}_scales1"] = c.scales1
            payload[f"c{idx}_biases"] = c.biases
            payload[f"c{idx}_ids"] = c.ids
            payload[f"c{idx}_x_norm_sq"] = c.x_norm_sq
            if c.plane1 is not None and c.scales2 is not None:
                payload[f"c{idx}_plane1"] = c.plane1
                payload[f"c{idx}_scales2"] = c.scales2
            if c.raw_vectors is not None:
                payload[f"c{idx}_raw"] = c.raw_vectors

        np.savez(target, **payload)
        return target

    @classmethod
    def load(cls, path: str | Path) -> IndexConeRaBitQ:
        """Load an `IndexConeRaBitQ` from a pickle-free `.npz` archive (`allow_pickle=False`)."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Index archive not found: {src}")
        with np.load(src, allow_pickle=False) as data:
            meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))
            if meta.get("schema_version") != "cone_rabitq_index.v1":
                raise ValueError(f"Unsupported schema_version: {meta.get('schema_version')!r}")
            index = cls(
                d=int(meta["d"]),
                metric=Metric[str(meta["metric"])],
                rotator_kind=RotatorKind[str(meta["rotator_kind"])],
                seed=int(meta["seed"]),
                bit_plane2=bool(meta["bit_plane2"]),
                keep_raw_vectors=bool(meta["keep_raw_vectors"]),
                use_cone_axis=bool(meta["use_cone_axis"]),
            )
            mu = np.ascontiguousarray(data["mean_vec"], dtype=np.float32)
            index._mean_vec = mu
            index._mu_norm_sq = float(np.dot(mu.astype(np.float64), mu.astype(np.float64)))
            index._ntotal = int(meta["ntotal"])
            index._next_id = int(meta["next_id"])
            for idx, cm in enumerate(meta["chunk_meta"]):
                chunk = _EncodedChunk(
                    count=int(cm["count"]),
                    num_blocks=int(cm["num_blocks"]),
                    num_groups=int(cm["num_groups"]),
                    blocks=np.ascontiguousarray(data[f"c{idx}_blocks"], dtype=np.uint8),
                    scales1=np.ascontiguousarray(data[f"c{idx}_scales1"], dtype=np.float32),
                    biases=np.ascontiguousarray(data[f"c{idx}_biases"], dtype=np.float32),
                    ids=np.ascontiguousarray(data[f"c{idx}_ids"], dtype=np.int64),
                    x_norm_sq=np.ascontiguousarray(data[f"c{idx}_x_norm_sq"], dtype=np.float32),
                    plane1=np.ascontiguousarray(data[f"c{idx}_plane1"], dtype=np.uint8) if cm["has_plane1"] else None,
                    scales2=np.ascontiguousarray(data[f"c{idx}_scales2"], dtype=np.float32) if cm["has_plane1"] else None,
                    raw_vectors=np.ascontiguousarray(data[f"c{idx}_raw"], dtype=np.float32) if cm["has_raw"] else None,
                )
                index._chunks.append(chunk)
        return index


__all__ = ["IndexConeRaBitQ"]
