"""Cone-RaBitQ: Cone-axis alpha* projection and exact Spherical-Wilson bounds for RaBitQ."""

from __future__ import annotations

from cone_rabitq import cone_axis, spherical_wilson
from cone_rabitq._cone_rabitq_ext import (
    BLOCK_SIZE,
    DEFAULT_ROT_SEED,
    GROUP_DIMS,
    PLANE1_TAU_Z,
    WILSON_U_768_1E3,
    WILSON_U_768_1E4,
    Metric,
    Rotator,
    RotatorKind,
    active_simd_backend,
    build_lut6,
    encode_1bit_batch,
    encode_extended_b,
    score_blocks,
    score_blocks_scalar,
    score_extended_b_residual,
    score_plane1_candidates,
)

__version__ = "0.1.0"

__all__ = [
    "BLOCK_SIZE",
    "DEFAULT_ROT_SEED",
    "GROUP_DIMS",
    "PLANE1_TAU_Z",
    "WILSON_U_768_1E3",
    "WILSON_U_768_1E4",
    "Metric",
    "Rotator",
    "RotatorKind",
    "__version__",
    "active_simd_backend",
    "build_lut6",
    "cone_axis",
    "encode_1bit_batch",
    "encode_extended_b",
    "score_blocks",
    "score_blocks_scalar",
    "score_extended_b_residual",
    "score_plane1_candidates",
    "spherical_wilson",
]
