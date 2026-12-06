#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include "cone_rabitq/core.hpp"

namespace cone_rabitq {

enum class RotatorKind : std::uint8_t {
    Haar = 0,      ///< Exact Haar-random orthogonal matrix P in O(D) via Mezzadri QR.
    PaddedFht = 1, ///< Arbitrary-D padded power-of-2 3-round Rademacher FWHT.
    Wht3Mix3 = 2,  ///< Zero-padding WHT3 + 3x3 Householder Mix3 for D = 3 * 2^k.
};

namespace detail {

inline void fwht_pow2_inplace(double* buf, std::size_t n) noexcept {
    for (std::size_t h = 1; h < n; h <<= 1) {
        const std::size_t step = h << 1;
        for (std::size_t i = 0; i < n; i += step) {
            for (std::size_t j = 0; j < h; ++j) {
                const double u = buf[i + j];
                const double v = buf[i + j + h];
                buf[i + j] = u + v;
                buf[i + j + h] = u - v;
            }
        }
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(n));
    for (std::size_t i = 0; i < n; ++i) {
        buf[i] *= inv_sqrt;
    }
}

inline void mix3_inplace(double* buf, std::size_t block) noexcept {
    constexpr double kTwoThirds = 2.0 / 3.0;
    for (std::size_t j = 0; j < block; ++j) {
        const double a = buf[j];
        const double b = buf[j + block];
        const double c = buf[j + 2 * block];
        const double s = kTwoThirds * (a + b + c);
        buf[j] = s - a;
        buf[j + block] = s - b;
        buf[j + 2 * block] = s - c;
    }
}

/// Deterministic splitmix64 PRNG for reproducible Haar matrix generation.
class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

    [[nodiscard]] constexpr std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    [[nodiscard]] double next_uniform_open01() noexcept {
        // 53-bit precision uniform in (0, 1).
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return u <= 1e-16 ? 1e-16 : u;
    }

    [[nodiscard]] double next_normal() noexcept {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double u1 = next_uniform_open01();
        const double u2 = next_uniform_open01();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * std::numbers::pi * u2;
        spare_ = r * std::sin(theta);
        has_spare_ = true;
        return r * std::cos(theta);
    }

private:
    std::uint64_t state_;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

} // namespace detail

/// Pluggable orthogonal rotator supporting:
///   1. Haar O(D) (Mezzadri 2007 Householder QR with positive R diagonal),
///   2. PaddedFht (arbitrary D padded to next power of 2, >= 4),
///   3. Wht3Mix3 (zero-padding 3 * 2^k, bit-exact with Hippo at D = 768).
class Rotator {
public:
    Rotator(
        std::size_t dims,
        RotatorKind kind = RotatorKind::PaddedFht,
        std::uint32_t seed = kDefaultRotSeed)
        : dims_(dims), kind_(kind), seed_(seed) {
        if (dims_ == 0) {
            throw std::invalid_argument("Rotator dims must be > 0.");
        }
        if (kind_ == RotatorKind::Wht3Mix3) {
            if (!is_wht3_mix3_dim(dims_)) {
                throw std::invalid_argument(
                    "Wht3Mix3 requires dims = 3 * 2^k (e.g. 384, 768, 1536, 3072).");
            }
            padded_dims_ = dims_;
            signs_ = splitmix32_rademacher_signs(3 * padded_dims_, seed_);
        } else if (kind_ == RotatorKind::PaddedFht) {
            padded_dims_ = next_power_of_two(dims_ < 4 ? 4 : dims_);
            signs_ = splitmix32_rademacher_signs(3 * padded_dims_, seed_);
        } else {
            // Haar O(D): preserve exact D when D is already multiple of 4, else pad to multiple of 4
            // so FastScan 4-dim nibble groups stay aligned while keeping exact O(D_pad) orthogonality.
            padded_dims_ = pad_to_multiple_of_4(dims_);
            build_haar_matrix(padded_dims_, seed_);
        }
    }

    [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
    [[nodiscard]] std::size_t padded_dims() const noexcept { return padded_dims_; }
    [[nodiscard]] RotatorKind kind() const noexcept { return kind_; }
    [[nodiscard]] std::uint32_t seed() const noexcept { return seed_; }

    /// Rotate input vector (length >= dims_) into Float64 output buffer (length >= padded_dims_).
    void rotate_f64(std::span<const float> in_vec, std::span<double> out_vec) const {
        if (in_vec.size() < dims_ || out_vec.size() < padded_dims_) {
            throw std::invalid_argument("Rotator buffer size mismatch.");
        }
        if (kind_ == RotatorKind::Wht3Mix3) {
            rotate_wht3_mix3_impl(in_vec, out_vec);
        } else if (kind_ == RotatorKind::PaddedFht) {
            rotate_padded_fht_impl(in_vec, out_vec);
        } else {
            rotate_haar_impl(in_vec, out_vec);
        }
    }

    /// Rotate input vector into Float32 output buffer (length >= padded_dims_).
    void rotate_f32(std::span<const float> in_vec, std::span<float> out_vec) const {
        if (out_vec.size() < padded_dims_) {
            throw std::invalid_argument("Rotator float32 output buffer too small.");
        }
        std::vector<double> tmp(padded_dims_);
        rotate_f64(in_vec, tmp);
        for (std::size_t i = 0; i < padded_dims_; ++i) {
            out_vec[i] = static_cast<float>(tmp[i]);
        }
    }

    /// Owning convenience wrapper returning rotated Float32 vector of length padded_dims().
    [[nodiscard]] std::vector<float> rotate(std::span<const float> in_vec) const {
        std::vector<float> out(padded_dims_);
        rotate_f32(in_vec, out);
        return out;
    }

    /// Owning convenience wrapper returning rotated Float64 vector of length padded_dims().
    [[nodiscard]] std::vector<double> rotate_double(std::span<const float> in_vec) const {
        std::vector<double> out(padded_dims_);
        rotate_f64(in_vec, out);
        return out;
    }

    /// Access Haar matrix (row-major padded_dims x padded_dims; empty for fast transforms).
    [[nodiscard]] std::span<const double> haar_matrix() const noexcept { return haar_mat_; }

private:
    void rotate_wht3_mix3_impl(
        std::span<const float> in_vec,
        std::span<double> out_vec) const noexcept {
        const std::size_t n = padded_dims_;
        const std::size_t blk = n / 3;

        // Round 1: H_blk^3(D_1 * x)
        for (std::size_t i = 0; i < n; ++i) {
            const float raw = in_vec[i];
            const double v = std::isfinite(raw) ? static_cast<double>(raw) : 0.0;
            out_vec[i] = v * signs_[i];
        }
        detail::fwht_pow2_inplace(out_vec.data(), blk);
        detail::fwht_pow2_inplace(out_vec.data() + blk, blk);
        detail::fwht_pow2_inplace(out_vec.data() + 2 * blk, blk);

        // Round 2: M_3(H_blk^3(D_2 * x))
        for (std::size_t i = 0; i < n; ++i) {
            out_vec[i] *= signs_[n + i];
        }
        detail::fwht_pow2_inplace(out_vec.data(), blk);
        detail::fwht_pow2_inplace(out_vec.data() + blk, blk);
        detail::fwht_pow2_inplace(out_vec.data() + 2 * blk, blk);
        detail::mix3_inplace(out_vec.data(), blk);

        // Round 3: M_3(H_blk^3(D_3 * x))
        const std::size_t s3 = 2 * n;
        for (std::size_t i = 0; i < n; ++i) {
            out_vec[i] *= signs_[s3 + i];
        }
        detail::fwht_pow2_inplace(out_vec.data(), blk);
        detail::fwht_pow2_inplace(out_vec.data() + blk, blk);
        detail::fwht_pow2_inplace(out_vec.data() + 2 * blk, blk);
        detail::mix3_inplace(out_vec.data(), blk);
    }

    void rotate_padded_fht_impl(
        std::span<const float> in_vec,
        std::span<double> out_vec) const noexcept {
        const std::size_t n = padded_dims_;
        for (std::size_t i = 0; i < dims_; ++i) {
            const float raw = in_vec[i];
            const double v = std::isfinite(raw) ? static_cast<double>(raw) : 0.0;
            out_vec[i] = v * signs_[i];
        }
        for (std::size_t i = dims_; i < n; ++i) {
            out_vec[i] = 0.0;
        }
        detail::fwht_pow2_inplace(out_vec.data(), n);

        for (std::size_t r = 1; r < 3; ++r) {
            const std::size_t off = r * n;
            for (std::size_t i = 0; i < n; ++i) {
                out_vec[i] *= signs_[off + i];
            }
            detail::fwht_pow2_inplace(out_vec.data(), n);
        }
    }

    void rotate_haar_impl(
        std::span<const float> in_vec,
        std::span<double> out_vec) const noexcept {
        const std::size_t n = padded_dims_;
        for (std::size_t row = 0; row < n; ++row) {
            const double* rptr = haar_mat_.data() + row * n;
            double acc = 0.0;
            for (std::size_t col = 0; col < dims_; ++col) {
                const float raw = in_vec[col];
                const double v = std::isfinite(raw) ? static_cast<double>(raw) : 0.0;
                acc += rptr[col] * v;
            }
            out_vec[row] = acc;
        }
    }

    /// Generate exact Haar-distributed orthogonal matrix Q in O(n) via Householder QR
    /// with positive-diagonal R sign correction (Mezzadri 2007).
    void build_haar_matrix(std::size_t n, std::uint32_t seed) {
        detail::SplitMix64 rng(static_cast<std::uint64_t>(seed) ^ 0x6a09e667f3bcc909ull);
        // Column-major A (n x n) for cache-friendly Householder reflectors.
        std::vector<double> a(n * n);
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                a[j * n + i] = rng.next_normal();
            }
        }

        // Accumulate Q in row-major order starting from I_n (apply reflectors from right).
        // Actually track reflectors (v_k, beta_k) and diag_sign_k, then accumulate Q backwards.
        std::vector<std::vector<double>> vs(n);
        std::vector<double> betas(n, 0.0);
        std::vector<double> diag_signs(n, 1.0);

        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t m = n - k;
            std::vector<double> x(m);
            double norm_sq = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                x[i] = a[k * n + (k + i)];
                norm_sq += x[i] * x[i];
            }
            const double norm_x = std::sqrt(norm_sq);
            if (!(norm_x > 1e-15)) {
                vs[k].assign(m, 0.0);
                betas[k] = 0.0;
                diag_signs[k] = 1.0;
                continue;
            }
            const double alpha = (x[0] >= 0.0) ? -norm_x : norm_x;
            diag_signs[k] = (alpha >= 0.0) ? 1.0 : -1.0;

            std::vector<double> v = x;
            v[0] -= alpha;
            double v_norm_sq = 0.0;
            for (double vi : v) v_norm_sq += vi * vi;
            const double beta = (v_norm_sq > 1e-30) ? (2.0 / v_norm_sq) : 0.0;

            // Apply H_k = I - beta * v * v^T to remaining columns k..n-1.
            for (std::size_t j = k; j < n; ++j) {
                double dot = 0.0;
                for (std::size_t i = 0; i < m; ++i) {
                    dot += v[i] * a[j * n + (k + i)];
                }
                const double factor = beta * dot;
                for (std::size_t i = 0; i < m; ++i) {
                    a[j * n + (k + i)] -= factor * v[i];
                }
            }
            vs[k] = std::move(v);
            betas[k] = beta;
        }

        // Reconstruct Q = H_0 H_1 ... H_{n-1} * diag(diag_signs), stored row-major.
        // Store Q^T (so rotate computes Q^T * x = P^{-1} * x); note Q^T has identical Haar law!
        std::vector<double> q(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            q[i * n + i] = diag_signs[i];
        }
        for (std::size_t rev = n; rev-- > 0;) {
            const std::size_t k = rev;
            const double beta = betas[k];
            if (beta == 0.0) continue;
            const auto& v = vs[k];
            const std::size_t m = n - k;
            // Apply H_k from the left to rows k..n-1 across columns k..n-1.
            for (std::size_t col = k; col < n; ++col) {
                double dot = 0.0;
                for (std::size_t i = 0; i < m; ++i) {
                    dot += v[i] * q[(k + i) * n + col];
                }
                const double factor = beta * dot;
                for (std::size_t i = 0; i < m; ++i) {
                    q[(k + i) * n + col] -= factor * v[i];
                }
            }
        }
        haar_mat_ = std::move(q);
    }

    std::size_t dims_ = 0;
    std::size_t padded_dims_ = 0;
    RotatorKind kind_ = RotatorKind::PaddedFht;
    std::uint32_t seed_ = kDefaultRotSeed;
    std::vector<double> signs_;
    std::vector<double> haar_mat_;
};

} // namespace cone_rabitq
