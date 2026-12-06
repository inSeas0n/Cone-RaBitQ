#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "cone_rabitq/core.hpp"

namespace cone_rabitq {

/// Result of Theorem 2 cone-axis orthogonal projection:
///   alpha* = <q, mu> / ||mu||^2,   q_proj = q - alpha* * mu  (q_proj perp mu).
struct AlphaStarMeta {
    double alpha_star = 0.0;
    double query_bias = 0.0; ///< <q, mu> - alpha* * ||mu||^2 (0 when ||mu||^2 > 1e-12).
    double q_norm = 0.0;
    double q_perp_norm = 0.0;
    double mu_norm_sq = 0.0;
    double q_dot_mu = 0.0;
};

/// Owning variant of AlphaStarMeta carrying the projected query buffer.
struct AlphaStarProjection {
    std::vector<float> q_proj;
    AlphaStarMeta meta;
};

/// Zero-allocation cone-axis orthogonal projection writing into out_proj.
/// Works identically for normalized Cosine, general IP/MIPS, and unnormalized L2 queries.
[[nodiscard]] inline AlphaStarMeta compute_alpha_star_projection_into(
    std::span<const float> query,
    std::span<const float> mean_vec,
    std::span<float> out_proj) noexcept {
    const std::size_t d_len =
        std::min({query.size(), mean_vec.size(), out_proj.size()});
    double dot_q_mu = 0.0;
    double mu_norm_sq = 0.0;
    double q_norm_sq = 0.0;
    for (std::size_t d = 0; d < d_len; ++d) {
        const double q = std::isfinite(query[d]) ? static_cast<double>(query[d]) : 0.0;
        const double m = std::isfinite(mean_vec[d]) ? static_cast<double>(mean_vec[d]) : 0.0;
        dot_q_mu += q * m;
        mu_norm_sq += m * m;
        q_norm_sq += q * q;
    }

    AlphaStarMeta meta{};
    meta.q_norm = std::sqrt(q_norm_sq);
    meta.mu_norm_sq = mu_norm_sq;
    meta.q_dot_mu = dot_q_mu;

    if (!(mu_norm_sq > 1e-12) || !std::isfinite(dot_q_mu) || !std::isfinite(mu_norm_sq)) {
        for (std::size_t d = 0; d < d_len; ++d) {
            out_proj[d] = std::isfinite(query[d]) ? query[d] : 0.0f;
        }
        meta.alpha_star = 0.0;
        meta.query_bias = std::isfinite(dot_q_mu) ? dot_q_mu : 0.0;
        meta.q_perp_norm = meta.q_norm;
        return meta;
    }

    const double alpha_star = dot_q_mu / mu_norm_sq;
    double q_perp_sq = 0.0;
    for (std::size_t d = 0; d < d_len; ++d) {
        const double q = std::isfinite(query[d]) ? static_cast<double>(query[d]) : 0.0;
        const double m = std::isfinite(mean_vec[d]) ? static_cast<double>(mean_vec[d]) : 0.0;
        const float qp = static_cast<float>(q - alpha_star * m);
        out_proj[d] = qp;
        const double qpd = static_cast<double>(qp);
        q_perp_sq += qpd * qpd;
    }

    meta.alpha_star = alpha_star;
    meta.query_bias = dot_q_mu - alpha_star * mu_norm_sq;
    meta.q_perp_norm = std::sqrt(q_perp_sq);
    return meta;
}

/// Owning convenience overload of compute_alpha_star_projection_into.
[[nodiscard]] inline AlphaStarProjection compute_alpha_star_projection(
    std::span<const float> query,
    std::span<const float> mean_vec) {
    const std::size_t d_len = query.size() < mean_vec.size() ? query.size() : mean_vec.size();
    AlphaStarProjection res{};
    res.q_proj.resize(d_len);
    res.meta = compute_alpha_star_projection_into(query, mean_vec, res.q_proj);
    return res;
}

/// Reconstruct exact/estimated inner product <x, q> from residual inner product <x - mu, q_proj>.
[[nodiscard]] inline double reconstruct_inner_product(
    double res_dot_q_proj,
    double alpha_star,
    double bias_x_mu,
    double query_bias = 0.0) noexcept {
    return res_dot_q_proj + alpha_star * bias_x_mu + query_bias;
}

/// Reconstruct exact/estimated squared L2 distance ||x - q||^2 from residual inner product.
[[nodiscard]] inline double reconstruct_l2_sq(
    double x_norm_sq,
    double q_norm_sq,
    double res_dot_q_proj,
    double alpha_star,
    double bias_x_mu,
    double query_bias = 0.0) noexcept {
    const double ip = reconstruct_inner_product(res_dot_q_proj, alpha_star, bias_x_mu, query_bias);
    const double d2 = x_norm_sq + q_norm_sq - 2.0 * ip;
    return d2 > 0.0 ? d2 : 0.0;
}

/// Zero-LUT-rebuild shared-query factored beta_i for multi-cluster IVF search:
///   beta_i = <x_i, c_k> - s_i * <o_bar_i, c_k>
/// Allows a SINGLE query LUT on rotated q (shared across all nprobe clusters) to realize
/// the exact alpha* orthogonal-projection estimator:
///   est_ip(alpha*) = (s_i * <o_bar_i, q>) + alpha* * beta_i + query_bias
/// with 0 per-cluster LUT rebuilds and 0 extra bytes on Cosine/IP (replaces f_add).
[[nodiscard]] inline double factored_alpha_star_beta(
    double bias_x_mu,
    double quantized_res_dot_mu) noexcept {
    return bias_x_mu - quantized_res_dot_mu;
}

/// Recover the exact alpha*-projected residual inner-product estimate <r_i, q - alpha* * c_k>
/// from a shared-query FastScan score s_i * <o_bar_i, q> and precomputed s_i * <o_bar_i, c_k>.
[[nodiscard]] inline double factored_residual_dot_q_perp(
    double quantized_res_dot_q,
    double alpha_star,
    double quantized_res_dot_mu) noexcept {
    return quantized_res_dot_q - alpha_star * quantized_res_dot_mu;
}

/// Reconstruct inner product <x, q> using a shared-query LUT score + precomputed beta_i.
[[nodiscard]] inline double reconstruct_factored_ip(
    double quantized_res_dot_q,
    double alpha_star,
    double beta_i,
    double query_bias = 0.0) noexcept {
    return quantized_res_dot_q + alpha_star * beta_i + query_bias;
}

/// Reconstruct squared L2 distance ||x - q||^2 using a shared-query LUT score + precomputed beta_i.
[[nodiscard]] inline double reconstruct_factored_l2_sq(
    double x_norm_sq,
    double q_norm_sq,
    double quantized_res_dot_q,
    double alpha_star,
    double beta_i,
    double query_bias = 0.0) noexcept {
    const double ip = reconstruct_factored_ip(quantized_res_dot_q, alpha_star, beta_i, query_bias);
    const double d2 = x_norm_sq + q_norm_sq - 2.0 * ip;
    return d2 > 0.0 ? d2 : 0.0;
}

/// Theorem 2 phase transition predicate: returns true iff standard IVF double-sided
/// centering (alpha = 1) strictly degrades residual variance relative to single-sided (alpha = 0),
/// i.e. ||q - mu||^2 > ||q||^2  <=>  2 * <q, mu> < ||mu||^2.
[[nodiscard]] inline bool ivf_double_sided_degrades(
    double q_dot_mu,
    double mu_norm_sq) noexcept {
    return (2.0 * q_dot_mu) < mu_norm_sq;
}

/// Theorem 3 exact Pythagorean sub-cone variance reduction:
///   Delta B_cones = sum_j w_j * ||mu_j - mu_parent||^2.
/// `sub_means_flat` has shape [num_subcones, dims] in row-major order.
[[nodiscard]] inline double pythagorean_split_gain(
    std::span<const double> weights,
    std::span<const float> sub_means_flat,
    std::span<const float> parent_mean,
    std::size_t dims) noexcept {
    if (dims == 0 || parent_mean.size() < dims) return 0.0;
    const std::size_t k = weights.size();
    if (k == 0 || sub_means_flat.size() < k * dims) return 0.0;

    double w_sum = 0.0;
    for (double w : weights) {
        if (std::isfinite(w) && w > 0.0) w_sum += w;
    }
    if (!(w_sum > 0.0)) return 0.0;

    double gain = 0.0;
    for (std::size_t j = 0; j < k; ++j) {
        const double w = weights[j];
        if (!std::isfinite(w) || !(w > 0.0)) continue;
        const auto sub_span = sub_means_flat.subspan(j * dims, dims);
        gain += (w / w_sum) * l2_sq_f64(sub_span, parent_mean.subspan(0, dims));
    }
    return gain;
}

} // namespace cone_rabitq
