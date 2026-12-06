#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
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

/// Smallest power of two >= n (returns 1 for n == 0).
[[nodiscard]] constexpr std::size_t next_power_of_two(std::size_t n) noexcept {
    if (n <= 1) return 1;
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
