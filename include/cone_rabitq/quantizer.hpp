#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "cone_rabitq/core.hpp"
#include "cone_rabitq/rotator.hpp"
#include "cone_rabitq/spherescan_codebooks.hpp"
#include "cone_rabitq/spherical_wilson.hpp"

namespace cone_rabitq {

/// Metadata & packed code produced for one residual vector r = x - mu under 1-bit RaBitQ.
struct Encoded1Bit {
    std::vector<std::uint8_t> nibbles; ///< Length = padded_dims / 4, each entry in [0..15].
    float scale1 = 0.0f;               ///< ||r|| / (sqrt(D_eff) * c_1) = ||r||^2 / ||r'||_1.
    float bias = 0.0f;                 ///< <x, mu> for alpha* cone-axis projection.
    float res_norm = 0.0f;             ///< ||x - mu||.
    float x_norm_sq = 0.0f;            ///< ||x||^2 (for unnormalized L2 reconstruction).
    float alignment_c1 = 0.0f;         ///< c_1 = <o_bar_1, o>.
    float tan1 = 100.0f;               ///< tan(theta_1) = sqrt(1 - c_1^2) / c_1.
};

/// Metadata & packed codes for Progressive 1+1 Bipolar Plane-1 RaBitQ (2-bit Lloyd-Max).
struct Encoded1Plus1 {
    Encoded1Bit plane0;
    std::vector<std::uint8_t> plane1_packed; ///< Row-major, 2 groups/byte (length = num_groups / 2).
    float scale2 = 0.0f;                     ///< ||r||^2 / <q_2, r'>.
    float alignment_c2 = 0.0f;               ///< c_2 = <o_bar_2, o>.
    float tan2 = 100.0f;                     ///< tan(theta_2) = sqrt(1 - c_2^2) / c_2.
};

/// Metadata & B-bit unsigned codes produced by Extended RaBitQ Algorithm 1 (1 <= B <= 8).
struct EncodedExtendedB {
    std::vector<std::uint8_t> codes; ///< Length = padded_dims, each entry in [0, 2^B - 1].
    std::uint8_t bits = 1;
    float scale_b = 0.0f;            ///< ||r||^2 / <v_signed, r'> where v_signed = 2*u - (2^B - 1).
    float bias = 0.0f;               ///< <x, mu>.
    float res_norm = 0.0f;           ///< ||x - mu||.
    float x_norm_sq = 0.0f;          ///< ||x||^2.
    float alignment_cb = 0.0f;       ///< c_B = <o_bar_B, o>.
    float tan_b = 100.0f;            ///< tan(theta_B) = sqrt(1 - c_B^2) / c_B.
};

/// Compute centered residual r = x - mu alongside ||x||^2 and b = <x, mu>.
inline void compute_residual(
    std::span<const float> x,
    std::span<const float> mean_vec,
    std::vector<float>& out_res,
    double& out_x_norm_sq,
    double& out_bias) {
    const std::size_t d = x.size();
    out_res.resize(d);
    double x_sq = 0.0;
    double b = 0.0;
    const bool has_mean = mean_vec.size() >= d;
    for (std::size_t i = 0; i < d; ++i) {
        const double xv = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
        const double mv = (has_mean && std::isfinite(mean_vec[i]))
                              ? static_cast<double>(mean_vec[i])
                              : 0.0;
        x_sq += xv * xv;
        b += xv * mv;
        out_res[i] = static_cast<float>(xv - mv);
    }
    out_x_norm_sq = x_sq;
    out_bias = b;
}

/// Encode a single data vector x (centered around optional mean_vec) into 1-bit RaBitQ.
[[nodiscard]] inline Encoded1Bit encode_1bit(
    std::span<const float> x,
    std::span<const float> mean_vec,
    const Rotator& rotator) {
    if (x.size() < rotator.dims()) {
        throw std::invalid_argument("Input vector shorter than rotator.dims().");
    }
    std::vector<float> res;
    double x_sq = 0.0;
    double bias = 0.0;
    compute_residual(x.subspan(0, rotator.dims()), mean_vec, res, x_sq, bias);

    const std::size_t d_eff = rotator.padded_dims();
    const std::size_t num_groups = d_eff / kGroupDims;

    Encoded1Bit out{};
    out.nibbles.assign(num_groups, 0);
    out.bias = static_cast<float>(bias);
    out.x_norm_sq = static_cast<float>(x_sq);

    const double res_sq = norm_sq_f64(res);
    if (!(res_sq > 0.0) || !std::isfinite(res_sq)) {
        out.scale1 = 0.0f;
        out.res_norm = 0.0f;
        out.alignment_c1 = 0.0f;
        out.tan1 = 100.0f;
        return out;
    }

    const double res_norm = std::sqrt(res_sq);
    out.res_norm = static_cast<float>(res_norm);

    std::vector<double> rot(d_eff);
    rotator.rotate_f64(res, rot);

    double l1_norm = 0.0;
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t base = g << 2;
        const double r0 = rot[base];
        const double r1 = rot[base + 1];
        const double r2 = rot[base + 2];
        const double r3 = rot[base + 3];
        l1_norm += std::abs(r0) + std::abs(r1) + std::abs(r2) + std::abs(r3);
        const std::uint8_t nib = static_cast<std::uint8_t>(
            (r0 >= 0.0 ? 1u : 0u) |
            (r1 >= 0.0 ? 2u : 0u) |
            (r2 >= 0.0 ? 4u : 0u) |
            (r3 >= 0.0 ? 8u : 0u));
        out.nibbles[g] = nib;
    }

    const double sqrt_d = std::sqrt(static_cast<double>(d_eff));
    const double c1 = l1_norm / (sqrt_d * res_norm);
    out.alignment_c1 = static_cast<float>(std::min(1.0, c1));
    out.scale1 = c1 > 0.0 ? static_cast<float>(res_norm / (sqrt_d * c1)) : 0.0f;
    out.tan1 = static_cast<float>(compute_tan_from_alignment(c1));
    return out;
}

/// Encode a single data vector into Progressive 1+1 Bipolar Plane-1 RaBitQ (2-bit Lloyd-Max).
/// Matches Hippo's RaBitQ768Matrix bitPlane2 encoding bit-for-bit at D = 768.
[[nodiscard]] inline Encoded1Plus1 encode_1plus1(
    std::span<const float> x,
    std::span<const float> mean_vec,
    const Rotator& rotator) {
    if (x.size() < rotator.dims()) {
        throw std::invalid_argument("Input vector shorter than rotator.dims().");
    }
    std::vector<float> res;
    double x_sq = 0.0;
    double bias = 0.0;
    compute_residual(x.subspan(0, rotator.dims()), mean_vec, res, x_sq, bias);

    const std::size_t d_eff = rotator.padded_dims();
    const std::size_t num_groups = d_eff / kGroupDims;
    if (num_groups % 2 != 0) {
        throw std::invalid_argument("encode_1plus1 requires padded_dims to be a multiple of 8.");
    }
    const std::size_t plane1_bytes = num_groups / 2;

    Encoded1Plus1 out{};
    out.plane0.nibbles.assign(num_groups, 0);
    out.plane0.bias = static_cast<float>(bias);
    out.plane0.x_norm_sq = static_cast<float>(x_sq);
    out.plane1_packed.assign(plane1_bytes, 0);

    const double res_sq = norm_sq_f64(res);
    if (!(res_sq > 0.0) || !std::isfinite(res_sq)) {
        return out;
    }

    const double res_norm = std::sqrt(res_sq);
    out.plane0.res_norm = static_cast<float>(res_norm);

    std::vector<double> rot(d_eff);
    rotator.rotate_f64(res, rot);

    const double sqrt_d = std::sqrt(static_cast<double>(d_eff));
    const double tau_vec = (kPlane1TauZ / sqrt_d) * res_norm;

    double l1_norm = 0.0;
    double l1_hi_norm = 0.0;
    std::size_t hi_count = 0;

    for (std::size_t p = 0; p < plane1_bytes; ++p) {
        std::uint8_t nib1_lo = 0;
        std::uint8_t nib1_hi = 0;
        for (std::size_t sub = 0; sub < 2; ++sub) {
            const std::size_t g = (p << 1) + sub;
            const std::size_t base = g << 2;
            const double r0 = rot[base];
            const double r1 = rot[base + 1];
            const double r2 = rot[base + 2];
            const double r3 = rot[base + 3];
            const double a0 = std::abs(r0);
            const double a1 = std::abs(r1);
            const double a2 = std::abs(r2);
            const double a3 = std::abs(r3);
            l1_norm += a0 + a1 + a2 + a3;

            const std::uint8_t s0 = r0 >= 0.0 ? 1u : 0u;
            const std::uint8_t s1 = r1 >= 0.0 ? 1u : 0u;
            const std::uint8_t s2 = r2 >= 0.0 ? 1u : 0u;
            const std::uint8_t s3 = r3 >= 0.0 ? 1u : 0u;
            out.plane0.nibbles[g] =
                static_cast<std::uint8_t>(s0 | (s1 << 1) | (s2 << 2) | (s3 << 3));

            const bool h0 = a0 >= tau_vec;
            const bool h1 = a1 >= tau_vec;
            const bool h2 = a2 >= tau_vec;
            const bool h3 = a3 >= tau_vec;
            if (h0) { l1_hi_norm += a0; ++hi_count; }
            if (h1) { l1_hi_norm += a1; ++hi_count; }
            if (h2) { l1_hi_norm += a2; ++hi_count; }
            if (h3) { l1_hi_norm += a3; ++hi_count; }

            const std::uint8_t nib1 = static_cast<std::uint8_t>(
                (h0 ? s0 : (s0 ^ 1u)) |
                ((h1 ? s1 : (s1 ^ 1u)) << 1) |
                ((h2 ? s2 : (s2 ^ 1u)) << 2) |
                ((h3 ? s3 : (s3 ^ 1u)) << 3));
            if (sub == 0) nib1_lo = nib1;
            else nib1_hi = nib1;
        }
        out.plane1_packed[p] = static_cast<std::uint8_t>(nib1_lo | (nib1_hi << 4));
    }

    const double c1 = l1_norm / (sqrt_d * res_norm);
    out.plane0.alignment_c1 = static_cast<float>(std::min(1.0, c1));
    out.plane0.scale1 = c1 > 0.0 ? static_cast<float>(res_norm / (sqrt_d * c1)) : 0.0f;
    out.plane0.tan1 = static_cast<float>(compute_tan_from_alignment(c1));

    const double q2_dot_r = l1_norm + 2.0 * l1_hi_norm;
    const double q2_norm =
        std::sqrt(static_cast<double>(d_eff) + 8.0 * static_cast<double>(hi_count));
    const double c2 = q2_dot_r > 0.0 ? std::min(1.0, q2_dot_r / (q2_norm * res_norm)) : 0.0;
    out.alignment_c2 = static_cast<float>(c2);
    out.scale2 = q2_dot_r > 0.0 ? static_cast<float>((res_norm * res_norm) / q2_dot_r) : 0.0f;
    out.tan2 = static_cast<float>(compute_tan_from_alignment(c2));
    return out;
}

/// Encode a single data vector using B-bit Extended RaBitQ (Gao et al., SIGMOD 2025, Algorithm 1)
/// for any B in [1, 8]. Finds the exact optimal uniform-grid codebook vector maximizing
/// <y / ||y||, r'> over critical rescaling transitions in O(2^{B-1} * D log D).
[[nodiscard]] inline EncodedExtendedB encode_extended_b(
    std::span<const float> x,
    std::span<const float> mean_vec,
    const Rotator& rotator,
    std::uint8_t bits) {
    if (bits < 1 || bits > 8) {
        throw std::invalid_argument("Extended RaBitQ bits B must be in [1, 8].");
    }
    if (x.size() < rotator.dims()) {
        throw std::invalid_argument("Input vector shorter than rotator.dims().");
    }

    std::vector<float> res;
    double x_sq = 0.0;
    double bias = 0.0;
    compute_residual(x.subspan(0, rotator.dims()), mean_vec, res, x_sq, bias);

    const std::size_t d_eff = rotator.padded_dims();
    EncodedExtendedB out{};
    out.bits = bits;
    out.codes.assign(d_eff, 0);
    out.bias = static_cast<float>(bias);
    out.x_norm_sq = static_cast<float>(x_sq);

    const double res_sq = norm_sq_f64(res);
    if (!(res_sq > 0.0) || !std::isfinite(res_sq)) {
        return out;
    }

    const double res_norm = std::sqrt(res_sq);
    out.res_norm = static_cast<float>(res_norm);

    std::vector<double> rot(d_eff);
    rotator.rotate_f64(res, rot);

    // Positive-orthant half-grid odd levels v_d = 2 * k_d + 1 in {1, 3, ..., 2^B - 1}.
    const std::uint32_t half_levels = 1u << (bits - 1);
    const std::uint32_t max_k = half_levels - 1u;

    std::vector<double> abs_o(d_eff);
    double dot_v_o = 0.0;
    double norm_sq_v = static_cast<double>(d_eff); // All start at v_d = 1.
    for (std::size_t d = 0; d < d_eff; ++d) {
        const double ao = std::abs(rot[d]) / res_norm;
        abs_o[d] = ao;
        dot_v_o += ao;
    }

    double best_cos = dot_v_o / std::sqrt(norm_sq_v);
    std::size_t best_step = 0;

    // Record sequence of dimension increments to reconstruct exact optimal levels in O(1) extra space.
    std::vector<std::uint32_t> step_dims;
    if (max_k > 0) {
        struct Event {
            double t;
            std::uint32_t dim;
            std::uint32_t next_k;
            bool operator>(const Event& other) const noexcept { return t > other.t; }
        };
        std::priority_queue<Event, std::vector<Event>, std::greater<Event>> pq;
        for (std::size_t d = 0; d < d_eff; ++d) {
            if (abs_o[d] > 1e-15) {
                pq.push(Event{1.0 / abs_o[d], static_cast<std::uint32_t>(d), 1u});
            }
        }

        std::vector<std::uint32_t> cur_k(d_eff, 0u);
        step_dims.reserve(d_eff * max_k);
        while (!pq.empty()) {
            const Event ev = pq.top();
            pq.pop();
            const std::uint32_t d = ev.dim;
            const std::uint32_t prev_v = 2u * cur_k[d] + 1u;
            cur_k[d] = ev.next_k;
            dot_v_o += 2.0 * abs_o[d];
            norm_sq_v += 4.0 * static_cast<double>(prev_v + 1u);
            step_dims.push_back(d);

            const double cand_cos = dot_v_o / std::sqrt(norm_sq_v);
            if (cand_cos > best_cos) {
                best_cos = cand_cos;
                best_step = step_dims.size();
            }
            if (ev.next_k < max_k) {
                pq.push(Event{
                    static_cast<double>(ev.next_k + 1u) / abs_o[d],
                    d,
                    ev.next_k + 1u,
                });
            }
        }
    }

    // Replay winning prefix of transitions to recover exact optimal integer codes.
    std::vector<std::uint32_t> opt_k(d_eff, 0u);
    for (std::size_t s = 0; s < best_step; ++s) {
        opt_k[step_dims[s]] += 1u;
    }

    double v_dot_r = 0.0;
    double v_norm_sq = 0.0;
    for (std::size_t d = 0; d < d_eff; ++d) {
        const std::uint32_t k = opt_k[d];
        const double v_mag = static_cast<double>(2u * k + 1u);
        v_norm_sq += v_mag * v_mag;
        if (rot[d] >= 0.0) {
            out.codes[d] = static_cast<std::uint8_t>(half_levels + k);
            v_dot_r += v_mag * rot[d];
        } else {
            out.codes[d] = static_cast<std::uint8_t>((half_levels - 1u) - k);
            v_dot_r -= v_mag * rot[d];
        }
    }

    const double c_b =
        v_dot_r > 0.0 ? std::min(1.0, v_dot_r / (std::sqrt(v_norm_sq) * res_norm)) : 0.0;
    out.alignment_cb = static_cast<float>(c_b);
    out.scale_b = v_dot_r > 0.0 ? static_cast<float>((res_norm * res_norm) / v_dot_r) : 0.0f;
    out.tan_b = static_cast<float>(compute_tan_from_alignment(c_b));
    return out;
}

/// Exact unbiased residual dot-product estimate <r_i, q_proj> for B-bit Extended RaBitQ
/// given pre-rotated query `q_rot` (length padded_dims) and optional precomputed sum(q_rot).
[[nodiscard]] inline double score_extended_b_residual(
    const EncodedExtendedB& enc,
    std::span<const double> q_rot) noexcept {
    const std::size_t d_eff = enc.codes.size();
    if (d_eff == 0 || q_rot.size() < d_eff || enc.scale_b == 0.0f) return 0.0;

    const double shift = static_cast<double>((1u << enc.bits) - 1u);
    double u_dot_q = 0.0;
    double sum_q = 0.0;
    for (std::size_t d = 0; d < d_eff; ++d) {
        const double q = q_rot[d];
        u_dot_q += static_cast<double>(enc.codes[d]) * q;
        sum_q += q;
    }
    const double v_dot_q = 2.0 * u_dot_q - shift * sum_q;
    return static_cast<double>(enc.scale_b) * v_dot_q;
}

/// Metadata & packed 1-byte/subspace codes produced by SphereScan antipodal quantization
/// (e.g., SphereScan-16D at 0.500 bpd or SphereScan-8D-Lloyd/Remez at 1.000 bpd).
struct EncodedSphereScan {
    std::vector<std::uint8_t> codes; ///< Length = ceil(padded_dims / block_dims); bits [6:0] = line id, bit 7 = sign.
    std::size_t block_dims = 8;      ///< Subspace dimension d (8 or 16).
    float scale = 0.0f;              ///< Unbiased rescaling factor ||r||^2 / sum_g |<c_{k_g}, r'_g>|.
    float bias = 0.0f;               ///< <x, mu> for alpha* cone-axis projection.
    float c_est_raw = 0.0f;          ///< Optional precomputed scale * <q_bar_raw, mu'> for zero-LUT-rebuild alpha*.
    float res_norm = 0.0f;           ///< ||x - mu||.
    float x_norm_sq = 0.0f;          ///< ||x||^2.
    float alignment_c = 0.0f;        ///< c_s = <o_bar, o> in [0, 1].
    float tan_theta = 100.0f;        ///< tan(theta_s) = sqrt(1 - c_s^2) / c_s (plugs into Theorem 1 Wilson bound).
};

/// Encode an ALREADY-ROTATED residual vector `r_rot` (length `d_eff`) into SphereScan codes.
/// Supports optional pre-rotated centroid `mu_rot` (for Theorem 2 zero-LUT-rebuild factored alpha*).
[[nodiscard]] inline EncodedSphereScan encode_spherescan_rotated(
    std::span<const float> r_rot,
    double x_norm_sq,
    double bias,
    double res_norm,
    const SphereScanCodebookView& cb,
    std::span<const float> mu_rot = {}) {
    if (cb.block_dims == 0 || cb.num_lines == 0 || cb.num_lines > 128u || cb.lines_soa == nullptr) {
        throw std::invalid_argument("Invalid SphereScanCodebookView.");
    }
    const std::size_t d_eff = r_rot.size();
    const std::size_t L = (d_eff == 0u) ? 0u : ((d_eff - 1u) / cb.block_dims + 1u);
    EncodedSphereScan out{};
    out.codes.assign(L, 0u);
    out.block_dims = cb.block_dims;
    out.bias = static_cast<float>(bias);
    out.x_norm_sq = static_cast<float>(x_norm_sq);
    out.res_norm = static_cast<float>(res_norm);
    if (!(res_norm > 0.0) || !std::isfinite(res_norm) || L == 0) {
        return out;
    }

    const bool has_mu_rot = mu_rot.size() >= d_eff;
    alignas(64) float dots[128];
    constexpr std::size_t kStackPadDims = 64u;
    alignas(64) float pad_stack[kStackPadDims];
    std::vector<float> pad_heap;
    double sum_abs_dot = 0.0;
    double qbar_dot_mu = 0.0;

    for (std::size_t g = 0; g < L; ++g) {
        const std::size_t off = g * cb.block_dims;
        const float* rg = nullptr;
        if (cb.block_dims <= d_eff - off) {
            rg = r_rot.data() + off;
        } else {
            const std::size_t rem = d_eff - off;
            float* pad_ptr = pad_stack;
            if (cb.block_dims > kStackPadDims) {
                pad_heap.resize(cb.block_dims);
                pad_ptr = pad_heap.data();
            }
            std::fill_n(pad_ptr, cb.block_dims, 0.0f);
            std::copy_n(r_rot.data() + off, rem, pad_ptr);
            rg = pad_ptr;
        }

        float scale_dot = 1.0f;
        if (cb.use_kerdock_nr16_fwht && cb.block_dims == 16u && cb.num_lines == 128u) {
            detail::kerdock_nr16_dots_x4(rg, dots);
            scale_dot = 0.25f;
        } else {
            detail::spherescan_subspace_dots(rg, cb, dots);
        }

        std::size_t best_k = 0;
        float best_abs = -1.0f;
        std::uint8_t best_sgn = 0u;
        for (std::size_t k = 0; k < cb.num_lines; ++k) {
            const float dv = dots[k];
            const float ad = std::abs(dv);
            if (ad > best_abs) {
                best_abs = ad;
                best_k = k;
                best_sgn = (dv < 0.0f) ? 1u : 0u;
            }
        }
        out.codes[g] = static_cast<std::uint8_t>((best_sgn << 7) | (best_k & 0x7Fu));
        sum_abs_dot += static_cast<double>(best_abs) * static_cast<double>(scale_dot);

        if (has_mu_rot) {
            double c_dot_m = 0.0;
            const std::size_t lim = std::min(cb.block_dims, d_eff - off);
            for (std::size_t c = 0; c < lim; ++c) {
                c_dot_m += static_cast<double>(cb.lines_soa[c * cb.num_lines + best_k]) *
                           static_cast<double>(mu_rot[off + c]);
            }
            qbar_dot_mu += (best_sgn ? -c_dot_m : c_dot_m);
        }
    }

    const double sqrt_L = std::sqrt(static_cast<double>(L));
    const double c_s = sum_abs_dot > 0.0 ? std::min(1.0, sum_abs_dot / (sqrt_L * res_norm)) : 0.0;
    const double sc = sum_abs_dot > 0.0 ? ((res_norm * res_norm) / sum_abs_dot) : 0.0;
    out.alignment_c = static_cast<float>(c_s);
    out.scale = static_cast<float>(sc);
    out.c_est_raw = static_cast<float>(sc * qbar_dot_mu);
    out.tan_theta = static_cast<float>(compute_tan_from_alignment(c_s));
    return out;
}

/// Encode a single data vector `x` (centered around optional `mean_vec`) into SphereScan codes
/// using any `Cone-RaBitQ` orthogonal `Rotator` and `SphereScanCodebookView` (or preset).
[[nodiscard]] inline EncodedSphereScan encode_spherescan(
    std::span<const float> x,
    std::span<const float> mean_vec,
    const Rotator& rotator,
    const SphereScanCodebookView& cb,
    std::span<const float> mu_rot = {}) {
    if (x.size() < rotator.dims()) {
        throw std::invalid_argument("Input vector shorter than rotator.dims().");
    }
    std::vector<float> res;
    double x_sq = 0.0;
    double bias = 0.0;
    compute_residual(x.subspan(0, rotator.dims()), mean_vec, res, x_sq, bias);
    const double res_sq = norm_sq_f64(res);
    const double res_norm = (res_sq > 0.0 && std::isfinite(res_sq)) ? std::sqrt(res_sq) : 0.0;
    std::vector<float> r_rot(rotator.padded_dims(), 0.0f);
    if (res_norm > 0.0) {
        rotator.rotate_f32(res, r_rot);
    }
    return encode_spherescan_rotated(r_rot, x_sq, bias, res_norm, cb, mu_rot);
}

[[nodiscard]] inline EncodedSphereScan encode_spherescan(
    std::span<const float> x,
    std::span<const float> mean_vec,
    const Rotator& rotator,
    SphereScanPreset preset,
    std::span<const float> mu_rot = {}) {
    return encode_spherescan(x, mean_vec, rotator, get_spherescan_codebook(preset), mu_rot);
}

} // namespace cone_rabitq
