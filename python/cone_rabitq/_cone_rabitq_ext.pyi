"""Type stubs for the compiled C++20 nanobind extension `_cone_rabitq_ext`."""

from __future__ import annotations

from enum import Enum
from typing import Any, overload

import numpy as np
import numpy.typing as npt

DEFAULT_ROT_SEED: int
BLOCK_SIZE: int
SPHERESCAN_BLOCK_SIZE: int
SPHERESCAN_BLOCK_SIZE32: int
GOLAY_BLOCK_SIZE: int
GROUP_DIMS: int
PLANE1_TAU_Z: float
WILSON_U_768_1E3: float
WILSON_U_768_1E4: float

def active_simd_backend() -> str: ...
def active_golay_simd_backend() -> str: ...

class Metric(Enum):
    Cosine = 0
    InnerProduct = 1
    L2 = 2

class RotatorKind(Enum):
    Haar = 0
    PaddedFht = 1
    Wht3Mix3 = 2
    KroneckerHadamard = 3

class SphereScanPreset(Enum):
    D16_NR16 = 0
    D16_NRLp = 1
    D16_Remez = 2
    D8_Lloyd = 3
    D8_Remez = 4
    D12_Lloyd = 5
    D24_Lloyd = 6

class SphereScanLutPrecision(Enum):
    Signed7Bit = 63
    Signed8Bit = 127

class GolayLeechPreset(Enum):
    GolayG8_033b = 0
    GolayG24_050b = 1
    LeechShape3_075b = 2
    TwoGolay_100b = 3
    ProgressiveTwoGolay = 4
    ThreeGolay_150b = 5
    FourGolay_200b = 6
    ProgressiveThreeGolay = 7
    ProgressiveFourGolay = 8

def is_wht3_mix3_dim(dims: int) -> bool: ...
def is_kronecker_hadamard_dim(dims: int) -> bool: ...
def is_exact_flat_hadamard_dim(dims: int) -> bool: ...
def next_kronecker_hadamard_dim(dims: int) -> int: ...

def compute_spherical_quantile_u(dims: int, delta: float = ...) -> float: ...
def compute_tan_from_alignment(alignment_c: float) -> float: ...
def compute_rabitq_1bit_tan(res_norm: float, scale1: float, dims: int) -> float: ...
def recover_unit_residual_norm(bias_x_mu: float, mu_norm_sq: float) -> float: ...
def spherical_wilson_interval(rho_hat: float, w: float) -> tuple[float, float]: ...
def spherical_wilson_upper_bound(rho_hat: float, w: float) -> float: ...
def spherical_wilson_upper_bound_with_lut_error(
    rho_hat_lut: float, w: float, eta_lut: float
) -> float: ...
def inner_product_upper_bound(
    est_res_dot_q_perp: float,
    res_norm: float,
    q_perp_norm: float,
    tan_theta: float,
    u_delta: float,
    bias_term: float,
    eta_lut_rho: float = ...,
) -> float: ...
def l2_sq_lower_bound(
    x_norm_sq: float,
    q_norm_sq: float,
    alpha_star: float,
    bias_x_mu: float,
    query_bias: float,
    est_res_dot_q_perp: float,
    res_norm: float,
    q_perp_norm: float,
    tan_theta: float,
    u_delta: float,
    eta_lut_rho: float = ...,
) -> float: ...
def compute_alpha_star_projection(
    query: npt.NDArray[np.float32],
    mean_vec: npt.NDArray[np.float32],
) -> dict[str, Any]: ...
def reconstruct_inner_product(
    res_dot_q_proj: float,
    alpha_star: float,
    bias_x_mu: float,
    query_bias: float = ...,
) -> float: ...
def reconstruct_l2_sq(
    x_norm_sq: float,
    q_norm_sq: float,
    res_dot_q_proj: float,
    alpha_star: float,
    bias_x_mu: float,
    query_bias: float = ...,
) -> float: ...
def factored_alpha_star_beta(bias_x_mu: float, quantized_res_dot_mu: float) -> float: ...
def factored_residual_dot_q_perp(
    quantized_res_dot_q: float,
    alpha_star: float,
    quantized_res_dot_mu: float,
) -> float: ...
def reconstruct_factored_ip(
    quantized_res_dot_q: float,
    alpha_star: float,
    beta_i: float,
    query_bias: float = ...,
) -> float: ...
def reconstruct_factored_l2_sq(
    x_norm_sq: float,
    q_norm_sq: float,
    quantized_res_dot_q: float,
    alpha_star: float,
    beta_i: float,
    query_bias: float = ...,
) -> float: ...
def ivf_double_sided_degrades(q_dot_mu: float, mu_norm_sq: float) -> bool: ...
def pythagorean_split_gain(
    weights: npt.NDArray[np.float64],
    sub_means: npt.NDArray[np.float32],
    parent_mean: npt.NDArray[np.float32],
) -> float: ...

class Rotator:
    def __init__(
        self,
        dims: int,
        kind: RotatorKind = ...,
        seed: int = ...,
    ) -> None: ...
    @property
    def dims(self) -> int: ...
    @property
    def padded_dims(self) -> int: ...
    @property
    def kind(self) -> RotatorKind: ...
    @property
    def seed(self) -> int: ...
    @property
    def is_exact_flat_hadamard(self) -> bool: ...
    def rotate(self, vec: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...
    def rotate_double(self, vec: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]: ...
    def haar_matrix(self) -> npt.NDArray[np.float64]: ...

def encode_1bit_batch(
    vectors: npt.NDArray[np.float32],
    mean_vec: npt.NDArray[np.float32],
    rotator: Rotator,
    bit_plane2: bool = ...,
) -> dict[str, Any]: ...
def encode_extended_b(
    vec: npt.NDArray[np.float32],
    mean_vec: npt.NDArray[np.float32],
    rotator: Rotator,
    bits: int,
) -> dict[str, Any]: ...
def score_extended_b_residual(
    codes: npt.NDArray[np.uint8],
    bits: int,
    scale_b: float,
    q_rot: npt.NDArray[np.float64],
) -> float: ...
def build_lut6(q_rot: npt.NDArray[np.float64]) -> dict[str, Any]: ...
def score_blocks(
    num_blocks: int,
    num_groups: int,
    blocks: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.uint8],
    scales: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
    delta: float,
    lo_total: float,
    query_bias: float = ...,
    bias_scale: float = ...,
) -> npt.NDArray[np.float32]: ...
def score_blocks_scalar(
    num_blocks: int,
    num_groups: int,
    blocks: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.uint8],
    scales: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
    delta: float,
    lo_total: float,
    query_bias: float = ...,
    bias_scale: float = ...,
) -> npt.NDArray[np.float32]: ...
def score_plane1_candidates(
    cand_indices: npt.NDArray[np.int32],
    cand_s1: npt.NDArray[np.float32],
    num_groups: int,
    plane1: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.uint8],
    scales1: npt.NDArray[np.float32],
    scales2: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
    delta: float,
    lo_total: float,
    query_bias: float = ...,
    bias_scale: float = ...,
) -> npt.NDArray[np.float32]: ...

def spherescan_preset_info(preset: SphereScanPreset) -> dict[str, Any]: ...
def encode_spherescan_batch(
    vectors: npt.NDArray[np.float32],
    mean_vec: npt.NDArray[np.float32],
    rotator: Rotator,
    preset: SphereScanPreset = ...,
    pack_block32: bool = ...,
) -> dict[str, Any]: ...
@overload
def build_spherescan_lut(
    q_rot: npt.NDArray[np.float32],
    preset: SphereScanPreset = ...,
    precision: SphereScanLutPrecision = ...,
) -> dict[str, Any]: ...
@overload
def build_spherescan_lut(
    q_rot: npt.NDArray[np.float64],
    preset: SphereScanPreset = ...,
    precision: SphereScanLutPrecision = ...,
) -> dict[str, Any]: ...
def score_spherescan_blocks(
    num_blocks: int,
    num_subspaces: int,
    blocks: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.int8],
    scales: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
    delta: float,
    query_bias: float = ...,
    bias_scale: float = ...,
    num_lines: int = ...,
    max_q: int = ...,
) -> npt.NDArray[np.float32]: ...
def score_spherescan_blocks_scalar(
    num_blocks: int,
    num_subspaces: int,
    blocks: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.int8],
    scales: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
    delta: float,
    query_bias: float = ...,
    bias_scale: float = ...,
) -> npt.NDArray[np.float32]: ...
def score_spherescan_block32_raw(
    block_codes: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.int8],
    num_subspaces: int,
    num_lines: int = ...,
    max_q: int = ...,
) -> npt.NDArray[np.int32]: ...
def score_spherescan_block32_raw_scalar(
    block_codes: npt.NDArray[np.uint8],
    lut: npt.NDArray[np.int8],
    num_subspaces: int,
) -> npt.NDArray[np.int32]: ...

def golay_leech_preset_info(preset: GolayLeechPreset) -> dict[str, Any]: ...
def golay_num_blocks24(dims: int) -> int: ...
def golay_padded_blocks24(dims: int, preset: GolayLeechPreset) -> int: ...
def golay_primary_weight_sum(preset: GolayLeechPreset) -> int: ...
def golay_stage2_weight_sum(preset: GolayLeechPreset) -> int: ...
def twogolay_block_norm_sq(m1: int, m2: int) -> int: ...
def threegolay_block_norm_sq(m1: int, m2: int, m3: int) -> int: ...
def fourgolay_block_norm_sq(m1: int, m2: int, m3: int, m4: int) -> int: ...
def encode_golay_leech_batch(
    vectors: npt.NDArray[np.float32],
    mean_vec: npt.NDArray[np.float32],
    rotator: Rotator,
    preset: GolayLeechPreset = ...,
    preserve_m1_exact: bool = ...,
) -> dict[str, Any]: ...
def build_golay_sextet_lut(
    q_rot: npt.NDArray[np.float32],
    n_blk24_pad: int,
    q_max: int = ...,
) -> dict[str, Any]: ...
def build_leech_shape3_lut(
    q_rot: npt.NDArray[np.float32],
    n_blk24_pad: int,
) -> dict[str, Any]: ...
def score_golay_leech_blocks(
    preset: GolayLeechPreset,
    num_vectors: int,
    n_blk24_pad: int,
    codes_stripe: npt.NDArray[np.uint8],
    codes_stripe_m2: npt.NDArray[np.uint8],
    sex_lut: npt.NDArray[np.uint8],
    spk_lut: npt.NDArray[np.uint8],
    scales: npt.NDArray[np.float32],
    c_est_raw: npt.NDArray[np.float32],
    delta: float,
    lo_total: float,
    bias_scale: float = ...,
    query_bias: float = ...,
    codes_stripe_m3: npt.NDArray[np.uint8] | None = ...,
    codes_stripe_m4: npt.NDArray[np.uint8] | None = ...,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]: ...
def score_golay_leech_blocks_scalar(
    preset: GolayLeechPreset,
    num_vectors: int,
    n_blk24_pad: int,
    codes_stripe: npt.NDArray[np.uint8],
    codes_stripe_m2: npt.NDArray[np.uint8],
    sex_lut: npt.NDArray[np.uint8],
    spk_lut: npt.NDArray[np.uint8],
    scales: npt.NDArray[np.float32],
    c_est_raw: npt.NDArray[np.float32],
    delta: float,
    lo_total: float,
    bias_scale: float = ...,
    query_bias: float = ...,
    codes_stripe_m3: npt.NDArray[np.uint8] | None = ...,
    codes_stripe_m4: npt.NDArray[np.uint8] | None = ...,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]: ...
def score_progressive_2xgolay_stage2(
    cand_indices: npt.NDArray[np.int32],
    cand_raw_a1: npt.NDArray[np.int32],
    codes_row_m2: npt.NDArray[np.uint8],
    sex_lut: npt.NDArray[np.uint8],
    scales_s2: npt.NDArray[np.float32],
    c_est_raw_s2: npt.NDArray[np.float32],
    n_blk24_pad: int,
    delta: float,
    lo_total: float,
    alpha: float,
) -> npt.NDArray[np.float32]: ...
def score_progressive_golay_stage2(
    preset: GolayLeechPreset,
    cand_indices: npt.NDArray[np.int32],
    cand_raw_a1: npt.NDArray[np.int32],
    codes_row_extra: npt.NDArray[np.uint8],
    sex_lut: npt.NDArray[np.uint8],
    scales_s2: npt.NDArray[np.float32],
    c_est_raw_s2: npt.NDArray[np.float32],
    n_blk24_pad: int,
    delta: float,
    lo_total: float,
    alpha: float,
) -> npt.NDArray[np.float32]: ...
