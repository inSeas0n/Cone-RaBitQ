"""Cone-axis alpha* orthogonal projection & Pythagorean split gain (Theorems 2 & 3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from cone_rabitq._cone_rabitq_ext import (
    compute_alpha_star_projection as _compute_alpha_star_projection,
)
from cone_rabitq._cone_rabitq_ext import (
    factored_alpha_star_beta,
    factored_residual_dot_q_perp,
    ivf_double_sided_degrades,
    reconstruct_factored_ip,
    reconstruct_factored_l2_sq,
    reconstruct_inner_product,
    reconstruct_l2_sq,
)
from cone_rabitq._cone_rabitq_ext import (
    pythagorean_split_gain as _pythagorean_split_gain,
)


def compute_alpha_star_projection(
    query: npt.ArrayLike,
    mean_vec: npt.ArrayLike,
) -> dict[str, Any]:
    """Compute alpha* = <q, mu> / ||mu||^2 and orthogonal residual q_proj = q - alpha* * mu."""
    q_arr = np.ascontiguousarray(query, dtype=np.float32)
    m_arr = np.ascontiguousarray(mean_vec, dtype=np.float32)
    return _compute_alpha_star_projection(q_arr, m_arr)


def pythagorean_split_gain(
    weights: npt.ArrayLike,
    sub_means: npt.ArrayLike,
    parent_mean: npt.ArrayLike,
) -> float:
    """Compute exact Theorem 3 variance reduction Delta B_cones = sum_j w_j ||mu_j - mu_k||^2."""
    w_arr = np.ascontiguousarray(weights, dtype=np.float64)
    s_arr = np.ascontiguousarray(sub_means, dtype=np.float32)
    p_arr = np.ascontiguousarray(parent_mean, dtype=np.float32)
    return float(_pythagorean_split_gain(w_arr, s_arr, p_arr))


__all__ = [
    "compute_alpha_star_projection",
    "factored_alpha_star_beta",
    "factored_residual_dot_q_perp",
    "ivf_double_sided_degrades",
    "pythagorean_split_gain",
    "reconstruct_factored_ip",
    "reconstruct_factored_l2_sq",
    "reconstruct_inner_product",
    "reconstruct_l2_sq",
]
