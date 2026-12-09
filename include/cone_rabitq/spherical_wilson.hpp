#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "cone_rabitq/core.hpp"

namespace cone_rabitq {

/// Two-sided Spherical-Wilson confidence interval [lower, upper] subseteq [-1, 1].
struct WilsonInterval {
    double lower = -1.0;
    double upper = 1.0;
};

/// Compute one-sided spherical coordinate quantile u_delta on S^{D-2} such that
///   P(U > u_delta) = delta,
/// where sqrt(D - 2) * U / sqrt(1 - U^2) ~ Student-t_{D-2}.
/// Uses exact locked lookup constants for (768, 1e-3) / (768, 1e-4) and Acklam
/// rational inverse-normal + Cornish-Fisher t-expansion for general (dims, delta).
[[nodiscard]] inline double compute_spherical_quantile_u(
    std::size_t dims,
    double delta = kWilsonDeltaDefault) noexcept {
    const std::size_t d = dims < 4 ? 4 : dims;
    if (!std::isfinite(delta) || delta <= 0.0 || delta >= 0.5) {
        return kWilsonU768_1e3;
    }
    if (d == 768) {
        if (std::abs(delta - 1e-3) <= 1e-9) return kWilsonU768_1e3;
        if (std::abs(delta - 1e-4) <= 1e-10) return kWilsonU768_1e4;
    }

    // Acklam rational approximation to Phi^{-1}(1 - delta) (< 1.15e-9 error).
    double z = 0.0;
    if (delta < 0.02425) {
        const double q = std::sqrt(-2.0 * std::log(delta));
        constexpr double c1 = -7.784894002430293e-3;
        constexpr double c2 = -3.223964580411365e-1;
        constexpr double c3 = -2.400758277161838;
        constexpr double c4 = -2.549732539343734;
        constexpr double c5 = 4.374664141464968;
        constexpr double c6 = 2.938163982698783;
        constexpr double d1 = 7.784695709041462e-3;
        constexpr double d2 = 3.224671290700398e-1;
        constexpr double d3 = 2.445134137142996;
        constexpr double d4 = 3.754408661907416;
        z = -((((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
              ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0));
    } else {
        const double r = 0.5 - delta;
        const double r2 = r * r;
        constexpr double a1 = -3.969683028665376e1;
        constexpr double a2 = 2.209460984245205e2;
        constexpr double a3 = -2.759285104469687e2;
        constexpr double a4 = 1.38357751867269e2;
        constexpr double a5 = -3.066479806614716e1;
        constexpr double a6 = 2.506628277459239;
        constexpr double b1 = -5.447609879822406e1;
        constexpr double b2 = 1.615858368580409e2;
        constexpr double b3 = -1.556989798598866e2;
        constexpr double b4 = 6.680131188771972e1;
        constexpr double b5 = -1.328068155288572e1;
        z = ((((((a1 * r2 + a2) * r2 + a3) * r2 + a4) * r2 + a5) * r2 + a6) * r) /
            (((((b1 * r2 + b2) * r2 + b3) * r2 + b4) * r2 + b5) * r2 + 1.0);
    }

    const double df = static_cast<double>(d - 2);
    const double z2 = z * z;
    const double z3 = z2 * z;
    const double z5 = z3 * z2;
    const double t_crit =
        z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df);
    return t_crit / std::sqrt(df + t_crit * t_crit);
}

/// Compute exact tangent tan(theta_B) = sqrt(1 - c_B^2) / c_B for any unit-codebook alignment c_B.
[[nodiscard]] inline double compute_tan_from_alignment(double alignment_c) noexcept {
    if (!std::isfinite(alignment_c) || alignment_c <= 1e-6) return 100.0;
    if (alignment_c >= 1.0) return 0.0;
    return std::sqrt(std::max(0.0, 1.0 - alignment_c * alignment_c)) / alignment_c;
}

/// Zero-byte recovery of 1-bit spherical tangent tan(theta_1) from stored residual norm
/// ||r|| and 1-bit scale1 = ||r|| / (sqrt(D) * c_1).
[[nodiscard]] inline double compute_rabitq_1bit_tan(
    double res_norm,
    double scale1,
    std::size_t dims) noexcept {
    if (!(res_norm > 0.0) || !(scale1 > 0.0) || dims == 0) return 100.0;
    const double c1 = res_norm / (std::sqrt(static_cast<double>(dims)) * scale1);
    return compute_tan_from_alignment(c1);
}

/// Zero-byte recovery of residual norm ||x - mu|| on unit-normalized vectors (||x|| = 1)
/// from stored bias b = <x, mu> and cone squared norm ||mu||^2.
[[nodiscard]] inline double recover_unit_residual_norm(
    double bias_x_mu,
    double mu_norm_sq) noexcept {
    const double r_sq = 1.0 - 2.0 * bias_x_mu + mu_norm_sq;
    return r_sq > 0.0 ? std::sqrt(r_sq) : 0.0;
}

/// Exact Self-Normalized Spherical-Wilson two-sided confidence interval [s_-, s_+]
/// for true cosine rho in [-1, 1] given unbiased estimate rho_hat and half-width
/// w = tan(theta_B) * u_delta > 0.
[[nodiscard]] inline WilsonInterval spherical_wilson_interval(
    double rho_hat,
    double w) noexcept {
    if (!std::isfinite(rho_hat)) {
        return {-1.0, 1.0};
    }
    if (!std::isfinite(w) || w <= 0.0) {
        const double c = std::clamp(rho_hat, -1.0, 1.0);
        return {c, c};
    }
    const double one_plus_w2 = 1.0 + w * w;
    const double disc = one_plus_w2 - rho_hat * rho_hat;
    if (disc <= 0.0) {
        if (rho_hat > 0.0) {
            return {1.0 / std::sqrt(one_plus_w2), 1.0};
        }
        return {-1.0, -1.0 / std::sqrt(one_plus_w2)};
    }
    const double rad = w * std::sqrt(disc);
    const double lo = (rho_hat <= -1.0)
                          ? -1.0
                          : std::clamp((rho_hat - rad) / one_plus_w2, -1.0, 1.0);
    const double hi = (rho_hat >= 1.0)
                          ? 1.0
                          : std::clamp((rho_hat + rad) / one_plus_w2, -1.0, 1.0);
    return {lo, hi};
}

/// Exact monotone one-sided Spherical-Wilson upper confidence bound s_+^{1-sided}(rho_hat, w):
///   = 1.0                                                    if rho_hat >= 1.0
///   = -1 / sqrt(1 + w^2)                                     if rho_hat <= -sqrt(1 + w^2)
///   = (rho_hat + w * sqrt(1 + w^2 - rho_hat^2)) / (1 + w^2)  otherwise.
/// Clamping rho_hat >= 1.0 -> 1.0 avoids the wrong quadratic branch downturn on (1, sqrt(1+w^2)].
[[nodiscard]] inline double spherical_wilson_upper_bound(
    double rho_hat,
    double w) noexcept {
    if (!std::isfinite(rho_hat) || !std::isfinite(w) || w <= 0.0) {
        return std::isfinite(rho_hat) ? std::clamp(rho_hat, -1.0, 1.0) : 1.0;
    }
    if (rho_hat >= 1.0) return 1.0;
    const double one_plus_w2 = 1.0 + w * w;
    const double disc = one_plus_w2 - rho_hat * rho_hat;
    if (disc <= 0.0) {
        return rho_hat > 0.0 ? 1.0 : -1.0 / std::sqrt(one_plus_w2);
    }
    const double ub = (rho_hat + w * std::sqrt(disc)) / one_plus_w2;
    return std::clamp(ub, -1.0, 1.0);
}

/// Corollary 1: Monotone propagation of additive FastScan LUT perturbation |s_lut - s_hat| <= eta_lut
/// into a sound one-sided Spherical-Wilson upper bound.
[[nodiscard]] inline double spherical_wilson_upper_bound_with_lut_error(
    double rho_hat_lut,
    double w,
    double eta_lut) noexcept {
    const double safe_eta = (std::isfinite(eta_lut) && eta_lut > 0.0) ? eta_lut : 0.0;
    return spherical_wilson_upper_bound(rho_hat_lut + safe_eta, w);
}

/// Metric-aware inner-product / cosine upper bound combining cone-axis projection bias term
/// and Spherical-Wilson residual cosine upper bound.
[[nodiscard]] inline double inner_product_upper_bound(
    double est_res_dot_q_perp,
    double res_norm,
    double q_perp_norm,
    double tan_theta,
    double u_delta,
    double bias_term,
    double eta_lut_rho = 0.0) noexcept {
    const double denom = res_norm * q_perp_norm;
    if (!(denom > 1e-12) || !std::isfinite(est_res_dot_q_perp)) {
        return bias_term;
    }
    const double rho_hat = est_res_dot_q_perp / denom;
    const double w = tan_theta * u_delta;
    const double rho_ub = spherical_wilson_upper_bound_with_lut_error(rho_hat, w, eta_lut_rho);
    return denom * rho_ub + bias_term;
}

/// Metric-aware squared L2 distance LOWER bound for exact-reranking pruning:
///   ||x - q||^2 = ||x||^2 + ||q||^2 - 2 * <x, q> >= ||x||^2 + ||q||^2 - 2 * UB(<x, q>).
[[nodiscard]] inline double l2_sq_lower_bound(
    double x_norm_sq,
    double q_norm_sq,
    double alpha_star,
    double bias_x_mu,
    double query_bias,
    double est_res_dot_q_perp,
    double res_norm,
    double q_perp_norm,
    double tan_theta,
    double u_delta,
    double eta_lut_rho = 0.0) noexcept {
    const double bias_term = alpha_star * bias_x_mu + query_bias;
    const double ip_ub = inner_product_upper_bound(
        est_res_dot_q_perp, res_norm, q_perp_norm, tan_theta, u_delta, bias_term, eta_lut_rho);
    const double lb = x_norm_sq + q_norm_sq - 2.0 * ip_ub;
    return lb > 0.0 ? lb : 0.0;
}

} // namespace cone_rabitq
