"""Spherical-Wilson exact-tail error bounds (Theorem 1 & Corollary 1)."""

from __future__ import annotations

from cone_rabitq._cone_rabitq_ext import (
    PLANE1_TAU_Z,
    WILSON_U_768_1E3,
    WILSON_U_768_1E4,
    compute_rabitq_1bit_tan,
    compute_spherical_quantile_u,
    compute_tan_from_alignment,
    inner_product_upper_bound,
    l2_sq_lower_bound,
    recover_unit_residual_norm,
    spherical_wilson_interval,
    spherical_wilson_upper_bound,
    spherical_wilson_upper_bound_with_lut_error,
)

__all__ = [
    "PLANE1_TAU_Z",
    "WILSON_U_768_1E3",
    "WILSON_U_768_1E4",
    "compute_rabitq_1bit_tan",
    "compute_spherical_quantile_u",
    "compute_tan_from_alignment",
    "inner_product_upper_bound",
    "l2_sq_lower_bound",
    "recover_unit_residual_norm",
    "spherical_wilson_interval",
    "spherical_wilson_upper_bound",
    "spherical_wilson_upper_bound_with_lut_error",
]
