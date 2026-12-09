#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace cone_rabitq {

/// Supported similarity / distance metrics.
enum class Metric : std::uint8_t {
    Cosine = 0,       ///< Unit-normalized cosine similarity <x, q> in [-1, 1].
    InnerProduct = 1, ///< General (possibly unnormalized) inner product <x, q>.
    L2 = 2,           ///< General (possibly unnormalized) squared Euclidean distance ||x - q||^2.
};

/// Locked deterministic rotation seed ("RBQ1") matching Hippo runtime parity.
inline constexpr std::uint32_t kDefaultRotSeed = 0x52425131u;

/// FastScan block geometry: 32 vectors per block, 4 dimensions per LUT nibble.
inline constexpr std::size_t kBlockSize = 32;
inline constexpr std::size_t kGroupDims = 4;

/// Exact 2-bit Gaussian Lloyd-Max threshold z-score (yields bipolar {-3, -1, +1, +3}).
inline constexpr double kPlane1TauZ = 0.98159883;

/// Exact one-sided spherical quantiles u_delta on S^{D-2} at D = 768.
inline constexpr double kWilsonDeltaDefault = 1e-3;
inline constexpr double kWilsonU768_1e3 = 0.11134427;
inline constexpr double kWilsonU768_1e4 = 0.13381842;

/// Check whether n is a non-zero power of two.
[[nodiscard]] constexpr bool is_power_of_two(std::size_t n) noexcept {
    return n > 0 && (n & (n - 1)) == 0;
}

/// Smallest power of two >= n (returns 1 for n == 0; saturates at max representable power of two).
[[nodiscard]] constexpr std::size_t next_power_of_two(std::size_t n) noexcept {
    if (n <= 1) return 1;
    constexpr std::size_t kMaxPow2 =
        std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 1);
    if (n >= kMaxPow2) return kMaxPow2;
    std::size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

/// Round n up to the next multiple of 4 (minimum 4 for FastScan compatibility).
[[nodiscard]] constexpr std::size_t pad_to_multiple_of_4(std::size_t n) noexcept {
    if (n == 0) return 0;
    return ((n + 3) / 4) * 4;
}

/// Check whether dims = 3 * 2^k with k >= 1 (e.g. 384, 768, 1536, 3072).
[[nodiscard]] constexpr bool is_wht3_mix3_dim(std::size_t dims) noexcept {
    return dims >= 6 && (dims % 3 == 0) && is_power_of_two(dims / 3);
}

/// Factorization plan for zero-padding Kronecker-Hadamard / GF(9)-Conference transforms:
///   D = 12^k12 * 20^k20 * 10^k10 * pow2,  where pow2 = 2^m and D >= 4, D % 4 == 0.
/// When k10 == 0, every entry of the single-round orthogonal matrix has exact magnitude 1/sqrt(D),
/// hitting the theoretical coherence lower bound with zero block-mixing spectral leak (lambda_2 = 0).
struct KroneckerHadamardPlan {
    std::size_t k12 = 0;               ///< 52-add (+4 exact *0.5 shifts) Half-Skew-Williamson H_12 factors (norm^2 = 3).
    std::size_t k20 = 0;               ///< 142-op (124 adds/subs + 18 muls-by-3) Paley-II GF(9) H_20 factors (norm^2 = 20).
    std::size_t k10 = 0;               ///< 51-op (42 adds/subs + 9 muls-by-3) GF(9) C_10 conference factors (norm^2 = 9).
    std::size_t pow2 = 1;              ///< Innermost power-of-2 FWHT block length L = 2^m.
    bool valid = false;                ///< True iff dims factors cleanly with zero padding.
    bool exact_flat_hadamard = false;  ///< True iff valid && k10 == 0 (exact +-1/sqrt(D) entries).
};

/// Factorize dims into (H_12)^k12 x (H_20)^k20 x (C_10)^k10 x H_{2^m}, maximizing exact
/// flat Hadamard factors (H_20 preferred over C_10).
[[nodiscard]] constexpr KroneckerHadamardPlan factorize_kronecker_hadamard(
    std::size_t dims) noexcept {
    KroneckerHadamardPlan plan{};
    if (dims < 4 || (dims % 4 != 0)) {
        return plan;
    }
    std::size_t rem = dims;
    std::size_t a = 0;
    std::size_t b = 0;
    std::size_t c = 0;
    while ((rem & 1u) == 0) {
        rem >>= 1;
        ++a;
    }
    while (rem % 3u == 0) {
        rem /= 3u;
        ++b;
    }
    while (rem % 5u == 0) {
        rem /= 5u;
        ++c;
    }
    if (rem != 1u || a < 2u * b) {
        return plan;
    }
    const std::size_t a_rem = a - 2u * b;
    if (a_rem < c) {
        return plan;
    }
    const std::size_t k20 = (c < (a_rem - c)) ? c : (a_rem - c);
    const std::size_t k10 = c - k20;
    const std::size_t m = a_rem - 2u * k20 - k10;

    plan.k12 = b;
    plan.k20 = k20;
    plan.k10 = k10;
    plan.pow2 = std::size_t{1} << m;
    plan.valid = true;
    plan.exact_flat_hadamard = (k10 == 0);
    return plan;
}

/// Check whether dims supports zero-padding Kronecker-Hadamard / Conference rotation
/// (e.g. 200, 384, 512, 640, 768, 960, 1024, 1152, 1280, 1536, 2048, 2560, 3072, 4096).
[[nodiscard]] constexpr bool is_kronecker_hadamard_dim(std::size_t dims) noexcept {
    return factorize_kronecker_hadamard(dims).valid;
}

/// Check whether dims admits an exact flat +-1/sqrt(D) Kronecker-Hadamard matrix
/// (e.g. 384, 640, 768, 960, 1152, 1280, 1536, 2560, 3072, and all powers of 2 >= 4).
[[nodiscard]] constexpr bool is_exact_flat_hadamard_dim(std::size_t dims) noexcept {
    return factorize_kronecker_hadamard(dims).exact_flat_hadamard;
}

/// Smallest Kronecker-Hadamard dimension >= max(4, dims) (zero padding when already valid
/// and (dims <= 12 || dims % 8 == 0); guarantees multiple-of-8 alignment for all dims > 12
/// for 1+1 Plane-1 compatibility; saturates safely at max representable power of two).
[[nodiscard]] constexpr std::size_t next_kronecker_hadamard_dim(std::size_t dims) noexcept {
    if (dims <= 4u) return 4u;
    if (is_kronecker_hadamard_dim(dims) && (dims <= 12u || (dims % 8u == 0u))) return dims;
    constexpr std::size_t kMaxPow2 =
        std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 1);
    if (dims >= kMaxPow2) return kMaxPow2;
    const std::size_t step = (dims > 12u) ? 8u : 4u;
    std::size_t cand = ((dims + step - 1u) / step) * step;
    while (!is_kronecker_hadamard_dim(cand)) {
        cand += step;
    }
    return cand;
}

/// Exact Float64 dot product over float32 spans.
[[nodiscard]] inline double dot_f64(
    std::span<const float> a,
    std::span<const float> b) noexcept {
    const std::size_t n = a.size() < b.size() ? a.size() : b.size();
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double va = std::isfinite(a[i]) ? static_cast<double>(a[i]) : 0.0;
        const double vb = std::isfinite(b[i]) ? static_cast<double>(b[i]) : 0.0;
        acc += va * vb;
    }
    return acc;
}

/// Exact Float64 squared L2 norm over a float32 span.
[[nodiscard]] inline double norm_sq_f64(std::span<const float> v) noexcept {
    double acc = 0.0;
    for (float raw : v) {
        const double x = std::isfinite(raw) ? static_cast<double>(raw) : 0.0;
        acc += x * x;
    }
    return acc;
}

/// Exact Float64 squared L2 distance ||a - b||^2 over float32 spans.
[[nodiscard]] inline double l2_sq_f64(
    std::span<const float> a,
    std::span<const float> b) noexcept {
    const std::size_t n = a.size() < b.size() ? a.size() : b.size();
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double va = std::isfinite(a[i]) ? static_cast<double>(a[i]) : 0.0;
        const double vb = std::isfinite(b[i]) ? static_cast<double>(b[i]) : 0.0;
        const double d = va - vb;
        acc += d * d;
    }
    return acc;
}

/// Deterministic splitmix32 Rademacher sign generator {-1.0, +1.0}.
/// Matches JS/Python bit-for-bit across all platforms.
[[nodiscard]] inline std::vector<double> splitmix32_rademacher_signs(
    std::size_t count,
    std::uint32_t seed = kDefaultRotSeed) {
    std::vector<double> signs(count);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < count; ++i) {
        s = static_cast<std::uint32_t>(s + 0x9e3779b9u);
        std::uint32_t z = s;
        z = static_cast<std::uint32_t>((z ^ (z >> 16)) * 0x85ebca6bu);
        z = static_cast<std::uint32_t>((z ^ (z >> 13)) * 0xc2b2ae35u);
        z = static_cast<std::uint32_t>(z ^ (z >> 16));
        signs[i] = (z & 1u) ? 1.0 : -1.0;
    }
    return signs;
}

} // namespace cone_rabitq
