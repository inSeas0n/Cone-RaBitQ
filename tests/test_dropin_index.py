"""Unit and hard-negative tests for the FAISS-style drop-in `IndexConeRaBitQ` wrapper."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from cone_rabitq import IndexConeRaBitQ, Metric

if TYPE_CHECKING:
    from pathlib import Path


def _sample_cone(rng: np.random.Generator, n: int, dims: int, strength: float = 0.8) -> np.ndarray:
    axis = rng.normal(size=dims)
    axis /= np.linalg.norm(axis)
    noise = rng.normal(size=(n, dims))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    vecs = strength * axis[None, :] + math.sqrt(1.0 - strength**2) * noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.ascontiguousarray(vecs, dtype=np.float32)


def test_dropin_cosine_cone_axis_recall_and_plane2(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    dims = 384
    xb = _sample_cone(rng, 256, dims, strength=0.82)
    xq = xb[:16] + rng.normal(scale=0.02 / math.sqrt(dims), size=(16, dims)).astype(np.float32)
    xq /= np.linalg.norm(xq, axis=1, keepdims=True)

    idx = IndexConeRaBitQ(dims, metric="cosine", bit_plane2=True)
    assert idx.is_trained is False
    idx.train(xb)
    assert idx.is_trained is True

    # Test multi-batch incremental add + add_with_ids parity.
    idx.add(xb[:128])
    idx.add_with_ids(xb[128:], np.arange(1000, 1128, dtype=np.int64))
    assert idx.ntotal == 256

    dists, ids = idx.search(xq, k=5)
    assert dists.shape == (16, 5)
    assert ids.shape == (16, 5)
    assert dists.dtype == np.float32
    assert ids.dtype == np.int64

    # Exact top-1 self-match should dominate recall.
    top1_hits = sum(int(ids[i, 0]) == i for i in range(16))
    assert top1_hits >= 14

    # Pickle-free save/load bit-exact roundtrip.
    saved = idx.save(tmp_path / "cone_idx")
    reloaded = IndexConeRaBitQ.load(saved)
    assert reloaded.ntotal == idx.ntotal
    d2, i2 = reloaded.search(xq, k=5)
    np.testing.assert_array_equal(i2, ids)
    np.testing.assert_allclose(d2, dists, rtol=0.0, atol=0.0)


def test_dropin_l2_and_ip_with_exact_rerank() -> None:
    rng = np.random.default_rng(2026)
    dims = 128
    xb = rng.normal(loc=2.5, scale=0.6, size=(200, dims)).astype(np.float32)
    xq = xb[:10] + rng.normal(scale=0.05, size=(10, dims)).astype(np.float32)

    idx_l2 = IndexConeRaBitQ(dims, metric=Metric.L2, keep_raw_vectors=True)
    idx_l2.train(xb)
    idx_l2.add(xb)
    dists, ids = idx_l2.search(xq, k=5, rerank_k=40)
    assert np.all(dists >= 0.0)
    assert np.all(np.diff(dists, axis=1) >= -1e-6)
    assert sum(int(ids[i, 0]) == i for i in range(10)) == 10

    idx_ip = IndexConeRaBitQ(dims, metric="ip", keep_raw_vectors=True)
    idx_ip.train(xb)
    idx_ip.add(xb)
    ip_d, ip_i = idx_ip.search(xq, k=5, rerank_k=40)
    assert np.all(np.diff(ip_d, axis=1) <= 1e-6)
    gt_top1 = np.argmax(xq @ xb.T, axis=1)
    assert sum(int(ip_i[i, 0]) == int(gt_top1[i]) for i in range(10)) >= 9


def test_dropin_hard_negatives_and_edge_cases() -> None:
    idx = IndexConeRaBitQ(64, metric="cosine")
    with pytest.raises(RuntimeError, match="trained"):
        idx.add(np.ones((4, 64), dtype=np.float32))
    with pytest.raises(RuntimeError, match="trained"):
        idx.search(np.ones((2, 64), dtype=np.float32), k=3)
    with pytest.raises(ValueError, match="dimension mismatch"):
        idx.train(np.ones((4, 32), dtype=np.float32))
    bad = np.ones((4, 64), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        idx.train(bad)

    # Zero-centroid fallback (alpha=0) must never divide by zero.
    idx.train(np.zeros((4, 64), dtype=np.float32))
    d_empty, i_empty = idx.search(np.ones((2, 64), dtype=np.float32), k=3)
    assert d_empty.shape == (2, 3)
    assert np.all(i_empty == -1)

    with pytest.raises(ValueError, match="positive"):
        idx.search(np.ones((2, 64), dtype=np.float32), k=0)
    with pytest.raises(ValueError, match="Unsupported metric"):
        IndexConeRaBitQ(64, metric="hamming")
