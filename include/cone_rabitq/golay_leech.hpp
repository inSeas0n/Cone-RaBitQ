#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "cone_rabitq/cone_axis.hpp"
#include "cone_rabitq/core.hpp"
#include "cone_rabitq/rotator.hpp"
#include "cone_rabitq/spherical_wilson.hpp"

#if (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && \
     defined(__GFNI__)) || \
    (defined(_MSC_VER) && defined(__AVX512F__) && defined(__AVX512BW__))
#define CONE_RABITQ_HAS_AVX512_GFNI_VBMI 1
#else
#define CONE_RABITQ_HAS_AVX512_GFNI_VBMI 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE2)
#define CONE_RABITQ_HAS_ARM_SVE2_SME2 1
#else
#define CONE_RABITQ_HAS_ARM_SVE2_SME2 0
#endif

// Enforce zero FMA contraction across MSVC, GCC, and Clang so scalar and SIMD
// float32/float64 epilogues stay 0.0-ULP bit-exact across platforms.
#if defined(__clang__)
#pragma float_control(precise, on, push)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

namespace cone_rabitq {

/// Striped block width for AVX-512+GFNI+VBMI Golay/Leech FastScan (64 vectors / ZMM stripe).
inline constexpr std::size_t kGolayBlockSize = 64;

/// Supported algebraic Golay / Leech 24D sub-1-bit to 2-bit quantization presets.
enum class GolayLeechPreset : std::uint8_t {
    GolayG8_033b = 0,          ///< 0.333 b/d: [24, 8, 8] d_perp=4 subcode (1 B/24D, ||c||^2 = 24).
    GolayG24_050b = 1,         ///< 0.500 b/d: Systematic G24 = [I_12 | P] (1.5 B/24D, ||c||^2 = 24).
    LeechShape3_075b = 2,      ///< 0.750 b/d: Minimal Leech Shape-3 (2.25 B/24D, ||v||^2 = 32).
    TwoGolay_100b = 3,         ///< 1.000 b/d: Shaped 3*c(m1)+2*c(m2) (3 B/24D, 5-value norm lattice).
    ProgressiveTwoGolay = 4,   ///< Split-slab 0.50b Stage-1 m1 -> 1.00b Stage-2 m2 (ONE 8 KiB LUT).
    ThreeGolay_150b = 5,       ///< 1.500 b/d: Shaped 4*c(m1)+3*c(m2)+2*c(m3) (4.5 B/24D, W=9, odd coords).
    FourGolay_200b = 6,        ///< 2.000 b/d: Shaped 8*c(m1)+6*c(m2)+4*c(m3)+3*c(m4) (6 B/24D, W=21, odd coords).
    ProgressiveThreeGolay = 7, ///< Split-slab 0.50b Stage-1 m1 -> 1.50b Stage-2 (m2,m3) (ONE 8 KiB LUT).
    ProgressiveFourGolay = 8,  ///< Split-slab 0.50b Stage-1 m1 -> 2.00b Stage-2 (m2,m3,m4) (ONE 8 KiB LUT).
};

/// Fixed global integer layer weights (odd sums => every coordinate odd & non-zero => ||v||^2 >= 24).
inline constexpr std::array<std::int32_t, 2> kTwoGolayWeights = {3, 2};
inline constexpr std::int32_t kTwoGolayWeightSum = 5;
inline constexpr std::array<std::int32_t, 3> kThreeGolayWeights = {4, 3, 2};
inline constexpr std::int32_t kThreeGolayWeightSum = 9;
inline constexpr std::array<std::int32_t, 4> kFourGolayWeights = {8, 6, 4, 3};
inline constexpr std::int32_t kFourGolayWeightSum = 21;

struct GolayLeechPresetInfo {
    GolayLeechPreset preset = GolayLeechPreset::GolayG24_050b;
    std::string_view name = "Golay-G24-0.50b";
    double bits_per_dim = 0.5;
    std::size_t block_dims = 24;
    std::uint32_t const_block_norm_sq = 24; ///< 0 if variable (multi-layer Golay lattice).
};

[[nodiscard]] constexpr GolayLeechPresetInfo golay_leech_preset_info(
    GolayLeechPreset preset) noexcept {
    switch (preset) {
        case GolayLeechPreset::GolayG8_033b:
            return {preset, "GFNI-Golay-[24,8,8]-0.333b", 1.0 / 3.0, 24u, 24u};
        case GolayLeechPreset::GolayG24_050b:
            return {preset, "GFNI-Golay-G24-0.500b", 0.5, 24u, 24u};
        case GolayLeechPreset::LeechShape3_075b:
            return {preset, "GFNI-Leech-Shape3-0.750b", 0.75, 24u, 32u};
        case GolayLeechPreset::TwoGolay_100b:
            return {preset, "GFNI-2xGolay-1.000b", 1.0, 24u, 0u};
        case GolayLeechPreset::ProgressiveTwoGolay:
            return {preset, "GFNI-Progressive-2xGolay-0.50b->1.00b", 1.0, 24u, 0u};
        case GolayLeechPreset::ThreeGolay_150b:
            return {preset, "GFNI-3xGolay-1.500b", 1.5, 24u, 0u};
        case GolayLeechPreset::FourGolay_200b:
            return {preset, "GFNI-4xGolay-2.000b", 2.0, 24u, 0u};
        case GolayLeechPreset::ProgressiveThreeGolay:
            return {preset, "GFNI-Progressive-3xGolay-0.50b->1.50b", 1.5, 24u, 0u};
        case GolayLeechPreset::ProgressiveFourGolay:
            return {preset, "GFNI-Progressive-4xGolay-0.50b->2.00b", 2.0, 24u, 0u};
    }
    return {GolayLeechPreset::GolayG24_050b, "GFNI-Golay-G24-0.500b", 0.5, 24u, 24u};
}

[[nodiscard]] constexpr bool is_progressive_golay_preset(GolayLeechPreset preset) noexcept {
    return preset == GolayLeechPreset::ProgressiveTwoGolay ||
           preset == GolayLeechPreset::ProgressiveThreeGolay ||
           preset == GolayLeechPreset::ProgressiveFourGolay;
}

[[nodiscard]] constexpr std::size_t golay_num_layers(GolayLeechPreset preset) noexcept {
    switch (preset) {
        case GolayLeechPreset::TwoGolay_100b:
        case GolayLeechPreset::ProgressiveTwoGolay:
            return 2u;
        case GolayLeechPreset::ThreeGolay_150b:
        case GolayLeechPreset::ProgressiveThreeGolay:
            return 3u;
        case GolayLeechPreset::FourGolay_200b:
        case GolayLeechPreset::ProgressiveFourGolay:
            return 4u;
        default:
            return 1u;
    }
}

[[nodiscard]] constexpr std::int32_t golay_primary_weight_sum(GolayLeechPreset preset) noexcept {
    switch (preset) {
        case GolayLeechPreset::TwoGolay_100b:
            return kTwoGolayWeightSum;
        case GolayLeechPreset::ThreeGolay_150b:
            return kThreeGolayWeightSum;
        case GolayLeechPreset::FourGolay_200b:
            return kFourGolayWeightSum;
        default:
            return 1;
    }
}

[[nodiscard]] constexpr std::int32_t golay_stage2_weight_sum(GolayLeechPreset preset) noexcept {
    switch (preset) {
        case GolayLeechPreset::TwoGolay_100b:
        case GolayLeechPreset::ProgressiveTwoGolay:
            return kTwoGolayWeightSum;
        case GolayLeechPreset::ThreeGolay_150b:
        case GolayLeechPreset::ProgressiveThreeGolay:
            return kThreeGolayWeightSum;
        case GolayLeechPreset::FourGolay_200b:
        case GolayLeechPreset::ProgressiveFourGolay:
            return kFourGolayWeightSum;
        default:
            return 1;
    }
}

[[nodiscard]] constexpr std::string_view active_golay_simd_backend() noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    return "avx512_gfni_vbmi";
#elif CONE_RABITQ_HAS_ARM_SVE2_SME2
    return "arm_sve2_sme2";
#else
    return "scalar";
#endif
}

/// Number of active 24D blocks required to cover `dims` coordinates.
[[nodiscard]] constexpr std::size_t golay_num_blocks24(std::size_t dims) noexcept {
    return (dims + 23u) / 24u;
}

/// Padded 24D block count required by a given preset's packing granularity:
///   - G8: multiple of 1
///   - G24 / 2xGolay / Progressive: multiple of 2 (2 x 12-bit blocks = 3 bytes)
///   - LeechShape3: multiple of 4 (4 x 6-bit spikes = 3 bytes, 2 G24 pairs = 6 bytes)
[[nodiscard]] constexpr std::size_t golay_padded_blocks24(
    std::size_t dims,
    GolayLeechPreset preset) noexcept {
    const std::size_t m = golay_num_blocks24(dims);
    if (m == 0) return 0;
    switch (preset) {
        case GolayLeechPreset::GolayG8_033b:
            return m;
        case GolayLeechPreset::GolayG24_050b:
        case GolayLeechPreset::TwoGolay_100b:
        case GolayLeechPreset::ProgressiveTwoGolay:
        case GolayLeechPreset::ThreeGolay_150b:
        case GolayLeechPreset::FourGolay_200b:
        case GolayLeechPreset::ProgressiveThreeGolay:
        case GolayLeechPreset::ProgressiveFourGolay:
            return ((m + 1u) / 2u) * 2u;
        case GolayLeechPreset::LeechShape3_075b:
            return ((m + 3u) / 4u) * 4u;
    }
    return ((m + 1u) / 2u) * 2u;
}

/// Bytes per vector in primary code slab (per 24D padded layout).
[[nodiscard]] constexpr std::size_t golay_primary_bytes_per_vec(
    std::size_t n_blk24_pad,
    GolayLeechPreset preset) noexcept {
    switch (preset) {
        case GolayLeechPreset::GolayG8_033b:
            return n_blk24_pad;
        case GolayLeechPreset::GolayG24_050b:
        case GolayLeechPreset::TwoGolay_100b:
        case GolayLeechPreset::ProgressiveTwoGolay:
        case GolayLeechPreset::ThreeGolay_150b:
        case GolayLeechPreset::FourGolay_200b:
        case GolayLeechPreset::ProgressiveThreeGolay:
        case GolayLeechPreset::ProgressiveFourGolay:
            return (n_blk24_pad / 2u) * 3u;
        case GolayLeechPreset::LeechShape3_075b:
            return (n_blk24_pad / 2u) * 3u + (n_blk24_pad / 4u) * 3u;
    }
    return (n_blk24_pad / 2u) * 3u;
}

namespace detail {

// Z3-UNSAT / Lean-4 verified algebraic constants for [24, 8, 8] (d_perp = 4) and
// systematic extended binary Golay code G24 = [I_12 | P] (Curtis MOG permutation).
inline constexpr std::uint32_t kG8SysRows[8] = {
    0xBBF801u, 0x7DD902u, 0x8A5A04u, 0x891708u,
    0x615510u, 0x5FBC20u, 0x0BB240u, 0x0FC880u,
};

alignas(64) inline constexpr std::uint64_t kGfniG8Sextet[4] = {
    0x0102040810200000ULL,
    0x40801A4C38A70000ULL,
    0x7F6197E3FBE50000ULL,
    0xA2EF2313320D0000ULL,
};

inline constexpr std::uint32_t kG24SysRows[12] = {
    0x45F001u, 0x1E7002u, 0xD2B004u, 0x793008u,
    0x379010u, 0x6AD020u, 0xAD5040u, 0x9DA080u,
    0xA6E100u, 0xCB6200u, 0xF1C400u, 0xFE0800u,
};

inline constexpr std::uint8_t kG24Pivots[12] = {
    0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16,
};
inline constexpr std::uint8_t kG24NonPivots[12] = {
    7, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23,
};

alignas(64) inline constexpr std::uint64_t kGfniG24SextetLo[4] = {
    0x0102040810200000ULL,
    0x4080000000000000ULL,
    0x7F8F63B5D9360000ULL,
    0xD3EA9E782DC40000ULL,
};
alignas(64) inline constexpr std::uint64_t kGfniG24SextetHiA[4] = {
    0x0000000000000000ULL,
    0x0000010204080000ULL,
    0x00030705060B0000ULL,
    0x090A0C0D0E0F0000ULL,
};
alignas(64) inline constexpr std::uint64_t kGfniG24SextetHiB[4] = {
    0x0000000000000000ULL,
    0x0000102040800000ULL,
    0x0030705060B00000ULL,
    0x90A0C0D0E0F00000ULL,
};

alignas(64) inline constexpr std::uint8_t kH6Words[64][6] = {
    {0, 0, 0, 0, 0, 0}, {0, 0, 1, 2, 2, 1}, {0, 0, 2, 3, 3, 2}, {0, 0, 3, 1, 1, 3},
    {1, 3, 0, 0, 1, 3}, {1, 3, 1, 2, 3, 2}, {1, 3, 2, 3, 2, 1}, {1, 3, 3, 1, 0, 0},
    {2, 1, 0, 0, 2, 1}, {2, 1, 1, 2, 0, 0}, {2, 1, 2, 3, 1, 3}, {2, 1, 3, 1, 3, 2},
    {3, 2, 0, 0, 3, 2}, {3, 2, 1, 2, 1, 3}, {3, 2, 2, 3, 0, 0}, {3, 2, 3, 1, 2, 1},
    {0, 1, 0, 2, 1, 2}, {0, 1, 1, 0, 3, 3}, {0, 1, 2, 1, 2, 0}, {0, 1, 3, 3, 0, 1},
    {1, 2, 0, 2, 0, 1}, {1, 2, 1, 0, 2, 0}, {1, 2, 2, 1, 3, 3}, {1, 2, 3, 3, 1, 2},
    {2, 0, 0, 2, 3, 3}, {2, 0, 1, 0, 1, 2}, {2, 0, 2, 1, 0, 1}, {2, 0, 3, 3, 2, 0},
    {3, 3, 0, 2, 2, 0}, {3, 3, 1, 0, 0, 1}, {3, 3, 2, 1, 1, 2}, {3, 3, 3, 3, 3, 3},
    {0, 2, 0, 3, 2, 3}, {0, 2, 1, 1, 0, 2}, {0, 2, 2, 0, 1, 1}, {0, 2, 3, 2, 3, 0},
    {1, 1, 0, 3, 3, 0}, {1, 1, 1, 1, 1, 1}, {1, 1, 2, 0, 0, 2}, {1, 1, 3, 2, 2, 3},
    {2, 3, 0, 3, 0, 2}, {2, 3, 1, 1, 2, 3}, {2, 3, 2, 0, 3, 0}, {2, 3, 3, 2, 1, 1},
    {3, 0, 0, 3, 1, 1}, {3, 0, 1, 1, 3, 0}, {3, 0, 2, 0, 2, 3}, {3, 0, 3, 2, 0, 2},
    {0, 3, 0, 1, 3, 1}, {0, 3, 1, 3, 1, 0}, {0, 3, 2, 2, 0, 3}, {0, 3, 3, 0, 2, 2},
    {1, 0, 0, 1, 2, 2}, {1, 0, 1, 3, 0, 3}, {1, 0, 2, 2, 1, 0}, {1, 0, 3, 0, 3, 1},
    {2, 2, 0, 1, 1, 0}, {2, 2, 1, 3, 3, 1}, {2, 2, 2, 2, 2, 2}, {2, 2, 3, 0, 0, 3},
    {3, 1, 0, 1, 0, 3}, {3, 1, 1, 3, 2, 2}, {3, 1, 2, 2, 3, 1}, {3, 1, 3, 0, 1, 0},
};

alignas(64) inline constexpr std::uint8_t kMogColMasks[2][8] = {
    {0, 15, 12, 3, 10, 5, 6, 9},
    {14, 1, 2, 13, 4, 11, 8, 7},
};

[[nodiscard]] inline std::uint32_t popcount24(std::uint32_t x) noexcept {
    x &= 0xFFFFFFu;
    std::uint32_t c = 0;
    while (x) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

} // namespace detail

/// Thread-safe singleton lookup tables generated in <0.1 ms from the 12-word Golay basis
/// (zero static float codebook bloat).
struct GolayTables {
    alignas(64) std::array<std::uint32_t, 256> g8_bits{};
    alignas(64) std::array<std::array<float, 24>, 256> g8_pm{};
    alignas(64) std::array<std::uint32_t, 4096> g24_bits{};
    alignas(64) std::array<std::uint16_t, 4096> g24_par{};
    alignas(64) std::array<std::uint8_t, 4096> g24_wt{};

    GolayTables() noexcept {
        for (std::size_t m = 0; m < 256u; ++m) {
            std::uint32_t cw = 0;
            for (std::size_t r = 0; r < 8u; ++r) {
                if ((m >> r) & 1u) cw ^= detail::kG8SysRows[r];
            }
            g8_bits[m] = cw;
            for (std::size_t j = 0; j < 24u; ++j) {
                g8_pm[m][j] = ((cw >> j) & 1u) ? -1.0f : 1.0f;
            }
        }
        for (std::size_t m = 0; m < 4096u; ++m) {
            std::uint32_t cw = 0;
            for (std::size_t r = 0; r < 12u; ++r) {
                if ((m >> r) & 1u) cw ^= detail::kG24SysRows[r];
            }
            g24_bits[m] = cw;
            g24_par[m] = static_cast<std::uint16_t>((cw >> 12u) & 0xFFFu);
            g24_wt[m] = static_cast<std::uint8_t>(detail::popcount24(cw));
        }
    }
};

[[nodiscard]] inline const GolayTables& golay_tables() noexcept {
    static const GolayTables kTables{};
    return kTables;
}

/// Exact integer squared norm of 2xGolay block codeword `3*c(m1) + 2*c(m2)`.
/// Always lies in the 5-value lattice {24, 216, 312, 408, 600}.
[[nodiscard]] inline std::uint32_t twogolay_block_norm_sq(
    std::uint16_t m1,
    std::uint16_t m2) noexcept {
    const auto& tb = golay_tables();
    const std::uint32_t wt = tb.g24_wt[(m1 ^ m2) & 0xFFFu];
    // ||3*c1 + 2*c2||^2 = 9*24 + 4*24 + 12*(24 - 2*wt) = 600 - 24*wt
    return 600u - 24u * wt;
}

/// Exact integer squared norm of 3xGolay block codeword `4*c(m1) + 3*c(m2) + 2*c(m3)`.
/// Every coordinate is odd in {+-1, +-3, +-5, +-9}, so norm_sq is always in [24, 1944].
[[nodiscard]] inline std::uint32_t threegolay_block_norm_sq(
    std::uint16_t m1,
    std::uint16_t m2,
    std::uint16_t m3) noexcept {
    const auto& tb = golay_tables();
    const std::uint32_t d12 = tb.g24_wt[(m1 ^ m2) & 0xFFFu];
    const std::uint32_t d13 = tb.g24_wt[(m1 ^ m3) & 0xFFFu];
    const std::uint32_t d23 = tb.g24_wt[(m2 ^ m3) & 0xFFFu];
    // (16+9+4)*24 + (24+16+12)*24 - 2*(24*d12 + 16*d13 + 12*d23) = 1944 - 48*d12 - 32*d13 - 24*d23
    return 1944u - 48u * d12 - 32u * d13 - 24u * d23;
}

/// Exact integer squared norm of 4xGolay block codeword `8*c(m1) + 6*c(m2) + 4*c(m3) + 3*c(m4)`.
/// Every coordinate is odd in {+-1, +-3, ..., +-21}, so norm_sq is always in [24, 10584].
[[nodiscard]] inline std::uint32_t fourgolay_block_norm_sq(
    std::uint16_t m1,
    std::uint16_t m2,
    std::uint16_t m3,
    std::uint16_t m4) noexcept {
    const auto& tb = golay_tables();
    const std::uint32_t d12 = tb.g24_wt[(m1 ^ m2) & 0xFFFu];
    const std::uint32_t d13 = tb.g24_wt[(m1 ^ m3) & 0xFFFu];
    const std::uint32_t d14 = tb.g24_wt[(m1 ^ m4) & 0xFFFu];
    const std::uint32_t d23 = tb.g24_wt[(m2 ^ m3) & 0xFFFu];
    const std::uint32_t d24 = tb.g24_wt[(m2 ^ m4) & 0xFFFu];
    const std::uint32_t d34 = tb.g24_wt[(m3 ^ m4) & 0xFFFu];
    return 10584u - 192u * d12 - 128u * d13 - 96u * d14 - 96u * d23 - 72u * d24 - 48u * d34;
}

// ============================================================================
// 1. Exact Algebraic 24D Block Encoders (Zero Random Codebook Tables)
// ============================================================================

/// Exact argmax_{m in 0..255} <x, c_8(m)> in the d_perp = 4 Golay [24, 8, 8] subcode.
[[nodiscard]] inline std::uint8_t encode_g8_block(const float x[24]) noexcept {
    const auto& tb = golay_tables();
    float best = -1e30f;
    std::uint8_t best_m = 0;
    for (std::size_t m = 0; m < 256u; ++m) {
        const auto& c = tb.g8_pm[m];
        float d = 0.0f;
        for (std::size_t j = 0; j < 24u; ++j) {
            d += x[j] * c[j];
        }
        if (d > best) {
            best = d;
            best_m = static_cast<std::uint8_t>(m);
        }
    }
    return best_m;
}

/// Exact O(128 * 6) argmax_{m in 0..4095} <x_sys, c_G24(m)> via Curtis MOG Hexacode H6.
[[nodiscard]] inline std::uint16_t encode_g24_sys_block(
    const float x_sys[24],
    float* out_dot = nullptr) noexcept {
    float xm[24];
    for (int k = 0; k < 12; ++k) {
        xm[detail::kG24Pivots[k]] = x_sys[k];
        xm[detail::kG24NonPivots[k]] = x_sys[12 + k];
    }

    float best_score = -1e30f;
    int best_p = 0;
    int best_wi = 0;
    std::uint8_t best_tb[6] = {};

    for (int p = 0; p < 2; ++p) {
        float val[6][4][2];
        for (int c = 0; c < 6; ++c) {
            const float x0 = xm[4 * c + 0];
            const float x1 = xm[4 * c + 1];
            const float x2 = xm[4 * c + 2];
            const float x3 = xm[4 * c + 3];
            for (int s = 0; s < 4; ++s) {
                for (int tb = 0; tb < 2; ++tb) {
                    const std::uint8_t m = detail::kMogColMasks[p][s * 2 + tb];
                    val[c][s][tb] = ((m & 1u) ? -x0 : x0) + ((m & 2u) ? -x1 : x1) +
                                    ((m & 4u) ? -x2 : x2) + ((m & 8u) ? -x3 : x3);
                }
            }
        }
        for (int wi = 0; wi < 64; ++wi) {
            float sum = 0.0f;
            int par = 0;
            float min_pen = 1e30f;
            int min_c = 0;
            std::uint8_t tbs[6];
            for (int c = 0; c < 6; ++c) {
                const int s = detail::kH6Words[wi][c];
                const float v0 = val[c][s][0];
                const float v1 = val[c][s][1];
                if (v1 > v0) {
                    sum += v1;
                    tbs[c] = 1;
                    par ^= 1;
                    const float pen = v1 - v0;
                    if (pen < min_pen) {
                        min_pen = pen;
                        min_c = c;
                    }
                } else {
                    sum += v0;
                    tbs[c] = 0;
                    const float pen = v0 - v1;
                    if (pen < min_pen) {
                        min_pen = pen;
                        min_c = c;
                    }
                }
            }
            if (par != p) {
                sum -= min_pen;
                tbs[min_c] ^= 1u;
            }
            if (sum > best_score) {
                best_score = sum;
                best_p = p;
                best_wi = wi;
                std::memcpy(best_tb, tbs, 6);
            }
        }
    }

    std::uint32_t cw_mog = 0;
    for (int c = 0; c < 6; ++c) {
        const int s = detail::kH6Words[best_wi][c];
        cw_mog |= static_cast<std::uint32_t>(
                      detail::kMogColMasks[best_p][s * 2 + best_tb[c]])
                  << (4 * c);
    }
    std::uint16_t m_sys = 0;
    for (int k = 0; k < 12; ++k) {
        m_sys |= static_cast<std::uint16_t>(((cw_mog >> detail::kG24Pivots[k]) & 1u) << k);
    }
    if (out_dot) *out_dot = best_score;
    return m_sys;
}

/// Leech Shape-3 encoder: v = c(m) - 4*c(m)_k*e_k (||v||^2 = 32, 98,304 minimal Leech vectors).
/// Returns {m_sys (12b), k_signed (6b: coord k in [0..23] | (sign_bit << 5))}.
[[nodiscard]] inline std::pair<std::uint16_t, std::uint8_t> encode_leech_shape3_block(
    const float x_sys[24]) noexcept {
    int topk[6] = {0, 1, 2, 3, 4, 5};
    float topv[6] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    for (int i = 0; i < 24; ++i) {
        const float ax = std::fabs(x_sys[i]);
        for (int t = 0; t < 6; ++t) {
            if (ax > topv[t]) {
                for (int s = 5; s > t; --s) {
                    topv[s] = topv[s - 1];
                    topk[s] = topk[s - 1];
                }
                topv[t] = ax;
                topk[t] = i;
                break;
            }
        }
    }

    float best_sc = -1e30f;
    std::uint16_t best_m = 0;
    int best_k = 0;
    float xmod[24];
    std::memcpy(xmod, x_sys, sizeof(xmod));
    for (int t = 0; t < 6; ++t) {
        const int k = topk[t];
        const float orig = xmod[k];
        xmod[k] = -3.0f * orig;
        float sc = 0.0f;
        const std::uint16_t m = encode_g24_sys_block(xmod, &sc);
        xmod[k] = orig;
        if (sc > best_sc) {
            best_sc = sc;
            best_m = m;
            best_k = k;
        }
    }
    const std::uint32_t cw = golay_tables().g24_bits[best_m];
    const std::uint8_t sbit = static_cast<std::uint8_t>((cw >> best_k) & 1u);
    return {best_m, static_cast<std::uint8_t>(best_k | (sbit << 5))};
}

/// Shaped 2xGolay encoder: exact integer codeword v = 3*c(m1) + 2*c(m2).
/// Optimal `alpha_block` for active dimension `dims` and residual norm `res_norm` is
///   alpha_block = sqrt(78 * (dims / 24)) / (0.826 * res_norm).
/// When `preserve_m1_exact = true`, keeps m1 fixed at exact Stage-1 G24 optimum.
[[nodiscard]] inline std::pair<std::uint16_t, std::uint16_t> encode_2xgolay_block(
    const float x_sys[24],
    float alpha_block,
    bool preserve_m1_exact = false) noexcept {
    const auto& tb = golay_tables();
    std::uint16_t m1 = encode_g24_sys_block(x_sys);
    std::uint16_t m2 = 0;
    float r[24];

    const int n_iters = preserve_m1_exact ? 0 : 2;
    for (int it = 0; it < n_iters; ++it) {
        const std::uint32_t cw1 = tb.g24_bits[m1];
        for (int j = 0; j < 24; ++j) {
            const float c1 = ((cw1 >> j) & 1u) ? -1.0f : 1.0f;
            r[j] = 2.0f * alpha_block * x_sys[j] - 3.0f * c1;
        }
        m2 = encode_g24_sys_block(r);
        const std::uint32_t cw2 = tb.g24_bits[m2];
        for (int j = 0; j < 24; ++j) {
            const float c2 = ((cw2 >> j) & 1u) ? -1.0f : 1.0f;
            r[j] = alpha_block * x_sys[j] - c2;
        }
        m1 = encode_g24_sys_block(r);
    }

    const std::uint32_t cw1 = tb.g24_bits[m1];
    for (int j = 0; j < 24; ++j) {
        const float c1 = ((cw1 >> j) & 1u) ? -1.0f : 1.0f;
        r[j] = 2.0f * alpha_block * x_sys[j] - 3.0f * c1;
    }
    m2 = encode_g24_sys_block(r);
    return {m1, m2};
}

/// Optimal analytic Lagrangian scale `alpha_block` for `encode_2xgolay_block`.
[[nodiscard]] inline float optimal_2xgolay_alpha(
    std::size_t active_dims,
    double res_norm) noexcept {
    if (!(res_norm > 1e-12) || active_dims == 0) return 1.0f;
    const double n_blk_eff = static_cast<double>(active_dims) / 24.0;
    const double alpha = std::sqrt(78.0 * n_blk_eff) / (0.826 * res_norm);
    return static_cast<float>(alpha);
}

/// Optimal analytic scale `alpha_block` for `encode_3xgolay_block` (weights 4, 3, 2).
[[nodiscard]] inline float optimal_3xgolay_alpha(
    std::size_t active_dims,
    double res_norm) noexcept {
    if (!(res_norm > 1e-12) || active_dims == 0) return 1.0f;
    return static_cast<float>((4.0 * std::sqrt(static_cast<double>(active_dims))) /
                              (0.674 * res_norm));
}

/// Optimal analytic scale `alpha_block` for `encode_4xgolay_block` (weights 8, 6, 4, 3).
[[nodiscard]] inline float optimal_4xgolay_alpha(
    std::size_t active_dims,
    double res_norm) noexcept {
    if (!(res_norm > 1e-12) || active_dims == 0) return 1.0f;
    return static_cast<float>((0.90 * 8.0 * std::sqrt(static_cast<double>(active_dims))) /
                              (0.674 * res_norm));
}

/// Shaped 3xGolay (1.5 bpd) encoder: exact integer codeword v = 4*c(m1) + 3*c(m2) + 2*c(m3).
/// Greedy matching pursuit + 1 coordinate-descent pass (fixing m1 when `preserve_m1_exact = true`).
[[nodiscard]] inline std::array<std::uint16_t, 3> encode_3xgolay_block(
    const float x_sys[24],
    float alpha_block,
    bool preserve_m1_exact = false) noexcept {
    const auto& tb = golay_tables();
    float ax[24];
    float r[24];
    for (int j = 0; j < 24; ++j) {
        ax[j] = alpha_block * x_sys[j];
        r[j] = ax[j];
    }

    std::array<std::uint16_t, 3> ms{};
    ms[0] = encode_g24_sys_block(r);
    const std::uint32_t cw1_0 = tb.g24_bits[ms[0]];
    for (int j = 0; j < 24; ++j) {
        r[j] -= 4.0f * (((cw1_0 >> j) & 1u) ? -1.0f : 1.0f);
    }
    ms[1] = encode_g24_sys_block(r);
    const std::uint32_t cw2_0 = tb.g24_bits[ms[1]];
    for (int j = 0; j < 24; ++j) {
        r[j] -= 3.0f * (((cw2_0 >> j) & 1u) ? -1.0f : 1.0f);
    }
    ms[2] = encode_g24_sys_block(r);

    // 1 coordinate-descent refinement pass (zero accuracy drop when m1 is kept exact!)
    const int start_l = preserve_m1_exact ? 1 : 0;
    for (int l = start_l; l < 3; ++l) {
        const std::uint32_t c0 = tb.g24_bits[ms[0]];
        const std::uint32_t c1 = tb.g24_bits[ms[1]];
        const std::uint32_t c2 = tb.g24_bits[ms[2]];
        for (int j = 0; j < 24; ++j) {
            float v = ax[j];
            if (l != 0) v -= 4.0f * (((c0 >> j) & 1u) ? -1.0f : 1.0f);
            if (l != 1) v -= 3.0f * (((c1 >> j) & 1u) ? -1.0f : 1.0f);
            if (l != 2) v -= 2.0f * (((c2 >> j) & 1u) ? -1.0f : 1.0f);
            r[j] = v;
        }
        ms[static_cast<std::size_t>(l)] = encode_g24_sys_block(r);
    }
    return ms;
}

/// Shaped 4xGolay (2.0 bpd) encoder: exact integer codeword v = 8*c(m1) + 6*c(m2) + 4*c(m3) + 3*c(m4).
/// Greedy matching pursuit + 1 coordinate-descent pass (fixing m1 when `preserve_m1_exact = true`).
[[nodiscard]] inline std::array<std::uint16_t, 4> encode_4xgolay_block(
    const float x_sys[24],
    float alpha_block,
    bool preserve_m1_exact = false) noexcept {
    const auto& tb = golay_tables();
    float ax[24];
    float r[24];
    for (int j = 0; j < 24; ++j) {
        ax[j] = alpha_block * x_sys[j];
        r[j] = ax[j];
    }

    std::array<std::uint16_t, 4> ms{};
    ms[0] = encode_g24_sys_block(r);
    const std::uint32_t cw1_0 = tb.g24_bits[ms[0]];
    for (int j = 0; j < 24; ++j) {
        r[j] -= 8.0f * (((cw1_0 >> j) & 1u) ? -1.0f : 1.0f);
    }
    ms[1] = encode_g24_sys_block(r);
    const std::uint32_t cw2_0 = tb.g24_bits[ms[1]];
    for (int j = 0; j < 24; ++j) {
        r[j] -= 6.0f * (((cw2_0 >> j) & 1u) ? -1.0f : 1.0f);
    }
    ms[2] = encode_g24_sys_block(r);
    const std::uint32_t cw3_0 = tb.g24_bits[ms[2]];
    for (int j = 0; j < 24; ++j) {
        r[j] -= 4.0f * (((cw3_0 >> j) & 1u) ? -1.0f : 1.0f);
    }
    ms[3] = encode_g24_sys_block(r);

    const int start_l = preserve_m1_exact ? 1 : 0;
    for (int l = start_l; l < 4; ++l) {
        const std::uint32_t c0 = tb.g24_bits[ms[0]];
        const std::uint32_t c1 = tb.g24_bits[ms[1]];
        const std::uint32_t c2 = tb.g24_bits[ms[2]];
        const std::uint32_t c3 = tb.g24_bits[ms[3]];
        for (int j = 0; j < 24; ++j) {
            float v = ax[j];
            if (l != 0) v -= 8.0f * (((c0 >> j) & 1u) ? -1.0f : 1.0f);
            if (l != 1) v -= 6.0f * (((c1 >> j) & 1u) ? -1.0f : 1.0f);
            if (l != 2) v -= 4.0f * (((c2 >> j) & 1u) ? -1.0f : 1.0f);
            if (l != 3) v -= 3.0f * (((c3 >> j) & 1u) ? -1.0f : 1.0f);
            r[j] = v;
        }
        ms[static_cast<std::size_t>(l)] = encode_g24_sys_block(r);
    }
    return ms;
}

// ============================================================================
// 2. Query LUT Builders with Exact Deterministic Corollary-1 Error Bounds
// ============================================================================

struct GolaySextetLutMeta {
    float delta = 0.0f;
    float lo_total = 0.0f;
    float eta_lut_max = 0.0f; ///< Exact worst-case |<c(cw), q> - (lo_total + delta*sum)|.
    std::size_t n_blk24_pad = 0;
    std::uint8_t q_max = 63;
    bool is_zero = true;
};

struct LeechShape3LutMeta {
    float delta = 0.0f;
    float lo_total = 0.0f;    ///< lo_sex + lo_spk
    float eta_lut_max = 0.0f; ///< Exact worst-case |<v, q> - (lo_total + delta*(a_sex + 3*a_spk))|.
    float eta_sex = 0.0f;
    float eta_spk = 0.0f;
    std::size_t n_blk24_pad = 0;
    std::uint8_t q_max = 63;
    bool is_zero = true;
};

/// Build full 8-bit unsigned sextet LUT (`[4 * n_blk24_pad][64]`, default `q_max = 255`)
/// for any +-1 Golay codec (`G8_033b`, `G24_050b`, `TwoGolay_100b`, and BOTH stages of
/// `ProgressiveTwoGolay`). Uses a zero-heap-allocation 7-add AVX-512 butterfly (~1.5 us at D=1536)
/// and exact deterministic Corollary-1 error bound `eta_lut_max = 0.5 * delta * n_active_sex`.
[[nodiscard]] inline GolaySextetLutMeta build_golay_sextet_lut(
    std::span<const float> q_rot,
    std::size_t n_blk24_pad,
    std::span<std::uint8_t> out_lut,
    std::uint8_t q_max = 255) {
    const std::size_t n_sex = n_blk24_pad * 4u;
    if (out_lut.size() < n_sex * 64u) {
        throw std::invalid_argument("build_golay_sextet_lut: output buffer too small");
    }
    if (q_max == 0) {
        throw std::invalid_argument("build_golay_sextet_lut: q_max must be in [1, 255]");
    }

    GolaySextetLutMeta meta{};
    meta.n_blk24_pad = n_blk24_pad;
    meta.q_max = q_max;
    if (n_sex == 0) {
        meta.is_zero = true;
        return meta;
    }

    const std::size_t q_len = q_rot.size();

    // Pass 1 (zero heap alloc): exact sextet span = 2 * sum_{j=0..5} |q[6s+j]|.
    double max_span = 0.0;
    std::size_t active_sex = 0;
    for (std::size_t s = 0; s < n_sex; ++s) {
        const std::size_t base = s * 6u;
        double l1 = 0.0;
        for (std::size_t j = 0; j < 6u; ++j) {
            if (base + j < q_len && std::isfinite(q_rot[base + j])) {
                l1 += std::fabs(static_cast<double>(q_rot[base + j]));
            }
        }
        if (l1 > 0.0) {
            ++active_sex;
            const double span = 2.0 * l1;
            if (span > max_span) max_span = span;
        }
    }

    if (!(max_span > 1e-12)) {
        std::fill_n(out_lut.data(), n_sex * 64u, std::uint8_t{0});
        meta.is_zero = true;
        return meta;
    }

    const double delta_d = max_span / static_cast<double>(q_max);
    const float inv_df = static_cast<float>(1.0 / delta_d);
    double lo_total_d = 0.0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_qmax = _mm512_set1_epi32(static_cast<int>(q_max));
#endif

    for (std::size_t s = 0; s < n_sex; ++s) {
        float qs[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const std::size_t base = s * 6u;
        double l1 = 0.0;
        for (std::size_t j = 0; j < 6u; ++j) {
            if (base + j < q_len && std::isfinite(q_rot[base + j])) {
                qs[j] = q_rot[base + j];
                l1 += std::fabs(static_cast<double>(qs[j]));
            }
        }
        std::uint8_t* dst = out_lut.data() + s * 64u;
        if (!(l1 > 0.0)) {
            std::fill_n(dst, 64u, std::uint8_t{0});
            continue;
        }
        lo_total_d -= l1;
        const float b0 = static_cast<float>(
            (static_cast<double>(qs[0]) + qs[1] + qs[2] + qs[3] + qs[4] + qs[5] + l1) *
            static_cast<double>(inv_df));
        const float f0 = -2.0f * qs[0] * inv_df;
        const float f1 = -2.0f * qs[1] * inv_df;
        const float f2 = -2.0f * qs[2] * inv_df;
        const float f3 = -2.0f * qs[3] * inv_df;
        const float f4 = -2.0f * qs[4] * inv_df;
        const float f5 = -2.0f * qs[5] * inv_df;

#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512 vb0 = _mm512_set1_ps(b0);
        __m512 r0 = _mm512_mask_add_ps(vb0, 0xAAAAu, vb0, _mm512_set1_ps(f0));
        r0 = _mm512_mask_add_ps(r0, 0xCCCCu, r0, _mm512_set1_ps(f1));
        r0 = _mm512_mask_add_ps(r0, 0xF0F0u, r0, _mm512_set1_ps(f2));
        r0 = _mm512_mask_add_ps(r0, 0xFF00u, r0, _mm512_set1_ps(f3));
        const __m512 vf4 = _mm512_set1_ps(f4);
        const __m512 vf5 = _mm512_set1_ps(f5);
        const __m512 r1 = _mm512_add_ps(r0, vf4);
        const __m512 r2 = _mm512_add_ps(r0, vf5);
        const __m512 r3 = _mm512_add_ps(r1, vf5);
        const __m512i i0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r0), v_zero), v_qmax);
        const __m512i i1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r1), v_zero), v_qmax);
        const __m512i i2 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r2), v_zero), v_qmax);
        const __m512i i3 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r3), v_zero), v_qmax);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm512_cvtepi32_epi8(i0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm512_cvtepi32_epi8(i1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm512_cvtepi32_epi8(i2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48), _mm512_cvtepi32_epi8(i3));
#else
        float row[64];
        row[0] = b0;
        const float fs[6] = {f0, f1, f2, f3, f4, f5};
        for (int bit = 0; bit < 6; ++bit) {
            const int step = 1 << bit;
            const float sub = fs[bit];
            for (int k = 0; k < step; ++k) {
                row[k + step] = row[k] + sub;
            }
        }
        for (int idx = 0; idx < 64; ++idx) {
            const long qv = std::lrintf(row[idx]);
            dst[idx] = static_cast<std::uint8_t>(
                std::clamp<long>(qv, 0L, static_cast<long>(q_max)));
        }
#endif
    }

    meta.delta = static_cast<float>(delta_d);
    meta.lo_total = static_cast<float>(lo_total_d);
    // Deterministic Corollary-1 worst-case bound: <= 0.5 * delta per active sextet (+ FP32 guard).
    meta.eta_lut_max = static_cast<float>(
        0.5 * delta_d * static_cast<double>(active_sex) * (1.0 + 1e-4) + 1e-5 * max_span);
    meta.is_zero = false;
    return meta;
}

/// Build full 8-bit dual-scale sextet (`4*n_blk24_pad x 64`, q_max=255) + spike (`n_blk24_pad x 64`,
/// q_max=255, 3x step) LUT for `GFNI-Leech-Shape3` with exact deterministic Corollary-1 error.
[[nodiscard]] inline LeechShape3LutMeta build_leech_shape3_lut(
    std::span<const float> q_rot,
    std::size_t n_blk24_pad,
    std::span<std::uint8_t> out_sex_lut,
    std::span<std::uint8_t> out_spk_lut) {
    const std::size_t n_sex = n_blk24_pad * 4u;
    if (out_sex_lut.size() < n_sex * 64u || out_spk_lut.size() < n_blk24_pad * 64u) {
        throw std::invalid_argument("build_leech_shape3_lut: output buffer too small");
    }

    LeechShape3LutMeta meta{};
    meta.n_blk24_pad = n_blk24_pad;
    meta.q_max = 255;
    if (n_blk24_pad == 0) {
        meta.is_zero = true;
        return meta;
    }

    const std::size_t q_len = q_rot.size();
    double max_span_s = 0.0;
    double max_span_k = 0.0;
    std::size_t active_sex = 0;
    std::size_t active_blk = 0;

    for (std::size_t s = 0; s < n_sex; ++s) {
        const std::size_t base = s * 6u;
        double l1 = 0.0;
        for (std::size_t j = 0; j < 6u; ++j) {
            if (base + j < q_len && std::isfinite(q_rot[base + j])) {
                l1 += std::fabs(static_cast<double>(q_rot[base + j]));
            }
        }
        if (l1 > 0.0) {
            ++active_sex;
            if (2.0 * l1 > max_span_s) max_span_s = 2.0 * l1;
        }
    }

    for (std::size_t b = 0; b < n_blk24_pad; ++b) {
        const std::size_t base = b * 24u;
        double linf = 0.0;
        for (std::size_t k = 0; k < 24u; ++k) {
            if (base + k < q_len && std::isfinite(q_rot[base + k])) {
                const double a = std::fabs(static_cast<double>(q_rot[base + k]));
                if (a > linf) linf = a;
            }
        }
        if (linf > 0.0) {
            ++active_blk;
            if (8.0 * linf > max_span_k) max_span_k = 8.0 * linf;
        }
    }

    const double delta_d = std::max(max_span_s / 255.0, max_span_k / (3.0 * 255.0));
    if (!(delta_d > 1e-12)) {
        std::fill_n(out_sex_lut.data(), n_sex * 64u, std::uint8_t{0});
        std::fill_n(out_spk_lut.data(), n_blk24_pad * 64u, std::uint8_t{0});
        meta.is_zero = true;
        return meta;
    }

    const float inv_dsf = static_cast<float>(1.0 / delta_d);
    const float inv_dkf = static_cast<float>(1.0 / (3.0 * delta_d));
    double lo_total_d = 0.0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_qmax = _mm512_set1_epi32(255);
#endif

    for (std::size_t s = 0; s < n_sex; ++s) {
        float qs[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const std::size_t base = s * 6u;
        double l1 = 0.0;
        for (std::size_t j = 0; j < 6u; ++j) {
            if (base + j < q_len && std::isfinite(q_rot[base + j])) {
                qs[j] = q_rot[base + j];
                l1 += std::fabs(static_cast<double>(qs[j]));
            }
        }
        std::uint8_t* dst = out_sex_lut.data() + s * 64u;
        if (!(l1 > 0.0)) {
            std::fill_n(dst, 64u, std::uint8_t{0});
            continue;
        }
        lo_total_d -= l1;
        const float b0 = static_cast<float>(
            (static_cast<double>(qs[0]) + qs[1] + qs[2] + qs[3] + qs[4] + qs[5] + l1) *
            static_cast<double>(inv_dsf));
        const float f0 = -2.0f * qs[0] * inv_dsf;
        const float f1 = -2.0f * qs[1] * inv_dsf;
        const float f2 = -2.0f * qs[2] * inv_dsf;
        const float f3 = -2.0f * qs[3] * inv_dsf;
        const float f4 = -2.0f * qs[4] * inv_dsf;
        const float f5 = -2.0f * qs[5] * inv_dsf;

#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512 vb0 = _mm512_set1_ps(b0);
        __m512 r0 = _mm512_mask_add_ps(vb0, 0xAAAAu, vb0, _mm512_set1_ps(f0));
        r0 = _mm512_mask_add_ps(r0, 0xCCCCu, r0, _mm512_set1_ps(f1));
        r0 = _mm512_mask_add_ps(r0, 0xF0F0u, r0, _mm512_set1_ps(f2));
        r0 = _mm512_mask_add_ps(r0, 0xFF00u, r0, _mm512_set1_ps(f3));
        const __m512 vf4 = _mm512_set1_ps(f4);
        const __m512 vf5 = _mm512_set1_ps(f5);
        const __m512 r1 = _mm512_add_ps(r0, vf4);
        const __m512 r2 = _mm512_add_ps(r0, vf5);
        const __m512 r3 = _mm512_add_ps(r1, vf5);
        const __m512i i0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r0), v_zero), v_qmax);
        const __m512i i1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r1), v_zero), v_qmax);
        const __m512i i2 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r2), v_zero), v_qmax);
        const __m512i i3 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(r3), v_zero), v_qmax);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm512_cvtepi32_epi8(i0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm512_cvtepi32_epi8(i1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm512_cvtepi32_epi8(i2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48), _mm512_cvtepi32_epi8(i3));
#else
        float row[64];
        row[0] = b0;
        const float fs[6] = {f0, f1, f2, f3, f4, f5};
        for (int bit = 0; bit < 6; ++bit) {
            const int step = 1 << bit;
            const float sub = fs[bit];
            for (int k = 0; k < step; ++k) {
                row[k + step] = row[k] + sub;
            }
        }
        for (int idx = 0; idx < 64; ++idx) {
            const long qv = std::lrintf(row[idx]);
            dst[idx] = static_cast<std::uint8_t>(std::clamp<long>(qv, 0L, 255L));
        }
#endif
    }

    for (std::size_t b = 0; b < n_blk24_pad; ++b) {
        const std::size_t base = b * 24u;
        double linf = 0.0;
        float qb[24] = {};
        for (std::size_t k = 0; k < 24u; ++k) {
            if (base + k < q_len && std::isfinite(q_rot[base + k])) {
                qb[k] = q_rot[base + k];
                const double a = std::fabs(static_cast<double>(qb[k]));
                if (a > linf) linf = a;
            }
        }
        std::uint8_t* dst = out_spk_lut.data() + b * 64u;
        std::fill_n(dst, 64u, std::uint8_t{0});
        if (!(linf > 0.0)) continue;
        const float mn_f = static_cast<float>(-4.0 * linf);
        lo_total_d += -4.0 * linf;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        const __m512 v_inv = _mm512_set1_ps(inv_dkf);
        const __m512 v_mn = _mm512_set1_ps(mn_f);
        const __m512 v_m4 = _mm512_set1_ps(-4.0f);
        const __m512 v_p4 = _mm512_set1_ps(+4.0f);
        const __m512 q_lo = _mm512_loadu_ps(qb);
        const __m512 f0_lo = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_m4, q_lo), v_mn), v_inv);
        const __m512 f1_lo = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_p4, q_lo), v_mn), v_inv);
        const __m512i i0_lo = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(f0_lo), v_zero), v_qmax);
        const __m512i i1_lo = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(f1_lo), v_zero), v_qmax);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm512_cvtepi32_epi8(i0_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm512_cvtepi32_epi8(i1_lo));
        alignas(64) float qb_hi[16] = {
            qb[16], qb[17], qb[18], qb[19], qb[20], qb[21], qb[22], qb[23],
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        const __m512 q_hi = _mm512_load_ps(qb_hi);
        const __m512 f0_hi = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_m4, q_hi), v_mn), v_inv);
        const __m512 f1_hi = _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(v_p4, q_hi), v_mn), v_inv);
        const __m512i i0_hi = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(f0_hi), v_zero), v_qmax);
        const __m512i i1_hi = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(f1_hi), v_zero), v_qmax);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + 16), _mm512_cvtepi32_epi8(i0_hi));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + 48), _mm512_cvtepi32_epi8(i1_hi));
#else
        for (int k = 0; k < 24; ++k) {
            const long q0 = std::lrintf((-4.0f * qb[k] - mn_f) * inv_dkf);
            const long q1 = std::lrintf((+4.0f * qb[k] - mn_f) * inv_dkf);
            dst[k] = static_cast<std::uint8_t>(std::clamp<long>(q0, 0L, 255L));
            dst[32 + k] = static_cast<std::uint8_t>(std::clamp<long>(q1, 0L, 255L));
        }
#endif
    }

    const double eta_sex_d = 0.5 * delta_d * static_cast<double>(active_sex);
    const double eta_spk_d = 1.5 * delta_d * static_cast<double>(active_blk);
    meta.delta = static_cast<float>(delta_d);
    meta.lo_total = static_cast<float>(lo_total_d);
    meta.eta_sex = static_cast<float>(eta_sex_d);
    meta.eta_spk = static_cast<float>(eta_spk_d);
    meta.eta_lut_max = static_cast<float>(
        (eta_sex_d + eta_spk_d) * (1.0 + 1e-4) + 1e-5 * (max_span_s + max_span_k));
    meta.is_zero = false;
    return meta;
}

// ============================================================================
// 3. Striped Packing Helpers (64 Vectors / ZMM Stripe) + Compact Row Packing
// ============================================================================

/// Pack 1 vector's `G8_033b` bytes (`m_b` per 24D block) into 64-vector stripe.
inline void pack_g8_into_stripe64(
    std::span<const std::uint8_t> block_codes,
    std::size_t vec_index,
    std::size_t n_blk24,
    std::span<std::uint8_t> stripes) noexcept {
    const std::size_t grp = vec_index >> 6;
    const std::size_t lane = vec_index & 63u;
    const std::size_t stride = n_blk24 * 64u;
    for (std::size_t b = 0; b < n_blk24; ++b) {
        stripes[grp * stride + b * 64u + lane] = block_codes[b];
    }
}

/// Pack 1 vector's `G24` 12-bit messages (`n_blk24_pad` even) into 64-vector 3B/pair stripe.
inline void pack_g24_into_stripe64(
    std::span<const std::uint16_t> block_msgs,
    std::size_t vec_index,
    std::size_t n_blk24_pad,
    std::span<std::uint8_t> stripes) noexcept {
    const std::size_t n_pairs = n_blk24_pad / 2u;
    const std::size_t grp = vec_index >> 6;
    const std::size_t lane = vec_index & 63u;
    const std::size_t stride = n_pairs * 3u * 64u;
    std::uint8_t* base = stripes.data() + grp * stride;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint16_t ma = block_msgs[2u * p] & 0xFFFu;
        const std::uint16_t mb = block_msgs[2u * p + 1u] & 0xFFFu;
        base[(3u * p + 0u) * 64u + lane] = static_cast<std::uint8_t>(ma & 0xFFu);
        base[(3u * p + 1u) * 64u + lane] = static_cast<std::uint8_t>(mb & 0xFFu);
        base[(3u * p + 2u) * 64u + lane] =
            static_cast<std::uint8_t>(((mb >> 8u) << 4u) | (ma >> 8u));
    }
}

/// Pack 1 vector's `G24` 12-bit messages into compact row-major layout (`3 * (n_blk24_pad/2)` B).
/// Ideal for Progressive Stage-2 survivor refinement (1-1.5 cache lines!) and HNSW `1xRow`.
inline void pack_g24_row(
    std::span<const std::uint16_t> block_msgs,
    std::size_t n_blk24_pad,
    std::span<std::uint8_t> out_row) noexcept {
    const std::size_t n_pairs = n_blk24_pad / 2u;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint16_t ma = block_msgs[2u * p] & 0xFFFu;
        const std::uint16_t mb = block_msgs[2u * p + 1u] & 0xFFFu;
        out_row[3u * p + 0u] = static_cast<std::uint8_t>(ma & 0xFFu);
        out_row[3u * p + 1u] = static_cast<std::uint8_t>(mb & 0xFFu);
        out_row[3u * p + 2u] =
            static_cast<std::uint8_t>(((mb >> 8u) << 4u) | (ma >> 8u));
    }
}

/// Pack 1 vector's `LeechShape3` (`m_sys` + 6-bit `k_signed`, `n_blk24_pad` multiple of 4)
/// into 64-vector stripe: `[3*n_pairs*64 Golay bytes][3*n_quads*64 packed 6b spike bytes]`.
inline void pack_leech_shape3_into_stripe64(
    std::span<const std::uint16_t> block_msgs,
    std::span<const std::uint8_t> block_spikes,
    std::size_t vec_index,
    std::size_t n_blk24_pad,
    std::span<std::uint8_t> stripes) noexcept {
    const std::size_t n_pairs = n_blk24_pad / 2u;
    const std::size_t n_quads = n_blk24_pad / 4u;
    const std::size_t golay_bytes = n_pairs * 3u * 64u;
    const std::size_t spk_bytes = n_quads * 3u * 64u;
    const std::size_t grp = vec_index >> 6;
    const std::size_t lane = vec_index & 63u;
    std::uint8_t* g_base = stripes.data() + grp * (golay_bytes + spk_bytes);
    std::uint8_t* k_base = g_base + golay_bytes;

    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint16_t ma = block_msgs[2u * p] & 0xFFFu;
        const std::uint16_t mb = block_msgs[2u * p + 1u] & 0xFFFu;
        g_base[(3u * p + 0u) * 64u + lane] = static_cast<std::uint8_t>(ma & 0xFFu);
        g_base[(3u * p + 1u) * 64u + lane] = static_cast<std::uint8_t>(mb & 0xFFu);
        g_base[(3u * p + 2u) * 64u + lane] =
            static_cast<std::uint8_t>(((mb >> 8u) << 4u) | (ma >> 8u));
    }
    for (std::size_t q = 0; q < n_quads; ++q) {
        const std::uint8_t k0 = block_spikes[4u * q + 0u] & 0x3Fu;
        const std::uint8_t k1 = block_spikes[4u * q + 1u] & 0x3Fu;
        const std::uint8_t k2 = block_spikes[4u * q + 2u] & 0x3Fu;
        const std::uint8_t k3 = block_spikes[4u * q + 3u] & 0x3Fu;
        k_base[(3u * q + 0u) * 64u + lane] =
            static_cast<std::uint8_t>(k0 | ((k1 & 0x03u) << 6u));
        k_base[(3u * q + 1u) * 64u + lane] =
            static_cast<std::uint8_t>((k1 >> 2u) | ((k2 & 0x0Fu) << 4u));
        k_base[(3u * q + 2u) * 64u + lane] =
            static_cast<std::uint8_t>((k2 >> 4u) | (k3 << 2u));
    }
}

/// Pack 1 vector's `LeechShape3` into compact row-major layout (`[3*n_pairs Golay][3*n_quads spikes]`).
inline void pack_leech_shape3_row(
    std::span<const std::uint16_t> block_msgs,
    std::span<const std::uint8_t> block_spikes,
    std::size_t n_blk24_pad,
    std::span<std::uint8_t> out_row) noexcept {
    const std::size_t n_pairs = n_blk24_pad / 2u;
    const std::size_t n_quads = n_blk24_pad / 4u;
    pack_g24_row(block_msgs, n_blk24_pad, out_row.subspan(0, n_pairs * 3u));
    std::uint8_t* k_dst = out_row.data() + n_pairs * 3u;
    for (std::size_t q = 0; q < n_quads; ++q) {
        const std::uint8_t k0 = block_spikes[4u * q + 0u] & 0x3Fu;
        const std::uint8_t k1 = block_spikes[4u * q + 1u] & 0x3Fu;
        const std::uint8_t k2 = block_spikes[4u * q + 2u] & 0x3Fu;
        const std::uint8_t k3 = block_spikes[4u * q + 3u] & 0x3Fu;
        k_dst[3u * q + 0u] = static_cast<std::uint8_t>(k0 | ((k1 & 0x03u) << 6u));
        k_dst[3u * q + 1u] = static_cast<std::uint8_t>((k1 >> 2u) | ((k2 & 0x0Fu) << 4u));
        k_dst[3u * q + 2u] = static_cast<std::uint8_t>((k2 >> 4u) | (k3 << 2u));
    }
}

// ============================================================================
// 4. Bit-Exact Single-Vector Row Scorers (Progressive Stage-2 & HNSW 1xRow)
// ============================================================================

[[nodiscard]] inline std::int32_t score_g8_row_raw(
    const std::uint8_t* row_codes,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    const __m512i vA1 = _mm512_set1_epi64(static_cast<long long>(detail::kGfniG8Sextet[1]));
    const __m512i vA2 = _mm512_set1_epi64(static_cast<long long>(detail::kGfniG8Sextet[2]));
    const __m512i vA3 = _mm512_set1_epi64(static_cast<long long>(detail::kGfniG8Sextet[3]));
    const __m512i v3F = _mm512_set1_epi8(63);
    std::int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    alignas(64) std::uint8_t m_buf[64] = {};
    alignas(64) std::uint8_t s0[64], s1[64], s2[64], s3[64];
    for (std::size_t b0 = 0; b0 < n_blk24; b0 += 64u) {
        const std::size_t chunk = std::min<std::size_t>(64u, n_blk24 - b0);
        __m512i vm;
        if (chunk == 64u) {
            vm = _mm512_loadu_si512(row_codes + b0);
        } else {
            std::copy_n(row_codes + b0, chunk, m_buf);
            vm = _mm512_load_si512(m_buf);
        }
        _mm512_store_si512(s0, _mm512_and_si512(vm, v3F));
        _mm512_store_si512(s1, _mm512_and_si512(_mm512_gf2p8affine_epi64_epi8(vm, vA1, 0), v3F));
        _mm512_store_si512(s2, _mm512_and_si512(_mm512_gf2p8affine_epi64_epi8(vm, vA2, 0), v3F));
        _mm512_store_si512(s3, _mm512_and_si512(_mm512_gf2p8affine_epi64_epi8(vm, vA3, 0), v3F));
        for (std::size_t b = 0; b < chunk; ++b) {
            const std::uint8_t* lb = sex_lut + (4u * (b0 + b)) * 64u;
            acc0 += lb[0u + s0[b]];
            acc1 += lb[64u + s1[b]];
            acc2 += lb[128u + s2[b]];
            acc3 += lb[192u + s3[b]];
        }
    }
    return (acc0 + acc1) + (acc2 + acc3);
#else
    const auto& tb = golay_tables();
    std::int32_t acc = 0;
    for (std::size_t b = 0; b < n_blk24; ++b) {
        const std::uint32_t cw = tb.g8_bits[row_codes[b]];
        const std::uint8_t* lb = sex_lut + (4u * b) * 64u;
        acc += lb[0u + (cw & 63u)] + lb[64u + ((cw >> 6u) & 63u)] +
               lb[128u + ((cw >> 12u) & 63u)] + lb[192u + ((cw >> 18u) & 63u)];
    }
    return acc;
#endif
}

[[nodiscard]] inline std::int32_t score_g24_row_raw(
    const std::uint8_t* row_codes,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad) noexcept {
    // Zero-stack-array, 4-way unrolled L1-resident table lookup (avoids store-to-load stalls
    // from scalar-to-ZMM stack bouncing and is ~4x faster per survivor than bouncing via ZMM).
    const auto& tb = golay_tables();
    const std::size_t n_pairs = n_blk24_pad / 2u;
    std::int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint8_t z0 = row_codes[3u * p + 0u];
        const std::uint8_t z1 = row_codes[3u * p + 1u];
        const std::uint8_t z2 = row_codes[3u * p + 2u];
        const std::uint32_t cwa = tb.g24_bits[static_cast<std::size_t>(z0) |
                                              (static_cast<std::size_t>(z2 & 0x0Fu) << 8u)];
        const std::uint32_t cwb = tb.g24_bits[static_cast<std::size_t>(z1) |
                                              (static_cast<std::size_t>(z2 >> 4u) << 8u)];
        const std::uint8_t* la = sex_lut + (8u * p) * 64u;
        const std::uint8_t* lb = la + 256u;
        acc0 += la[0u + (cwa & 63u)] + lb[0u + (cwb & 63u)];
        acc1 += la[64u + ((cwa >> 6u) & 63u)] + lb[64u + ((cwb >> 6u) & 63u)];
        acc2 += la[128u + ((cwa >> 12u) & 63u)] + lb[128u + ((cwb >> 12u) & 63u)];
        acc3 += la[192u + ((cwa >> 18u) & 63u)] + lb[192u + ((cwb >> 18u) & 63u)];
    }
    return (acc0 + acc1) + (acc2 + acc3);
}

/// Fused single-pass row scorer for 2 extra layers `[m2 || m3]` (`3*a2 + 2*a3`) touching each
/// `sex_lut` cache line ONCE per pair.
[[nodiscard]] inline std::int32_t score_g24_row2_weighted_raw(
    const std::uint8_t* row_m2,
    const std::uint8_t* row_m3,
    std::int32_t w2,
    std::int32_t w3,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad) noexcept {
    const auto& tb = golay_tables();
    const std::size_t n_pairs = n_blk24_pad / 2u;
    std::int32_t a2 = 0, a3 = 0;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint8_t* la = sex_lut + (8u * p) * 64u;
        const std::uint8_t* lb = la + 256u;

        const std::uint8_t u0 = row_m2[3u * p + 0u], u1 = row_m2[3u * p + 1u], u2 = row_m2[3u * p + 2u];
        const std::uint32_t c2a = tb.g24_bits[static_cast<std::size_t>(u0) | (static_cast<std::size_t>(u2 & 0x0Fu) << 8u)];
        const std::uint32_t c2b = tb.g24_bits[static_cast<std::size_t>(u1) | (static_cast<std::size_t>(u2 >> 4u) << 8u)];
        a2 += la[0u + (c2a & 63u)] + la[64u + ((c2a >> 6u) & 63u)] +
              la[128u + ((c2a >> 12u) & 63u)] + la[192u + ((c2a >> 18u) & 63u)] +
              lb[0u + (c2b & 63u)] + lb[64u + ((c2b >> 6u) & 63u)] +
              lb[128u + ((c2b >> 12u) & 63u)] + lb[192u + ((c2b >> 18u) & 63u)];

        const std::uint8_t v0 = row_m3[3u * p + 0u], v1 = row_m3[3u * p + 1u], v2 = row_m3[3u * p + 2u];
        const std::uint32_t c3a = tb.g24_bits[static_cast<std::size_t>(v0) | (static_cast<std::size_t>(v2 & 0x0Fu) << 8u)];
        const std::uint32_t c3b = tb.g24_bits[static_cast<std::size_t>(v1) | (static_cast<std::size_t>(v2 >> 4u) << 8u)];
        a3 += la[0u + (c3a & 63u)] + la[64u + ((c3a >> 6u) & 63u)] +
              la[128u + ((c3a >> 12u) & 63u)] + la[192u + ((c3a >> 18u) & 63u)] +
              lb[0u + (c3b & 63u)] + lb[64u + ((c3b >> 6u) & 63u)] +
              lb[128u + ((c3b >> 12u) & 63u)] + lb[192u + ((c3b >> 18u) & 63u)];
    }
    return w2 * a2 + w3 * a3;
}

/// Fused single-pass row scorer for 3 extra layers `[m2 || m3 || m4]` (`6*a2 + 4*a3 + 3*a4`)
/// touching each `sex_lut` cache line ONCE per pair.
[[nodiscard]] inline std::int32_t score_g24_row3_weighted_raw(
    const std::uint8_t* row_m2,
    const std::uint8_t* row_m3,
    const std::uint8_t* row_m4,
    std::int32_t w2,
    std::int32_t w3,
    std::int32_t w4,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad) noexcept {
    const auto& tb = golay_tables();
    const std::size_t n_pairs = n_blk24_pad / 2u;
    std::int32_t a2 = 0, a3 = 0, a4 = 0;
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint8_t* la = sex_lut + (8u * p) * 64u;
        const std::uint8_t* lb = la + 256u;

        const std::uint8_t u0 = row_m2[3u * p + 0u], u1 = row_m2[3u * p + 1u], u2 = row_m2[3u * p + 2u];
        const std::uint32_t c2a = tb.g24_bits[static_cast<std::size_t>(u0) | (static_cast<std::size_t>(u2 & 0x0Fu) << 8u)];
        const std::uint32_t c2b = tb.g24_bits[static_cast<std::size_t>(u1) | (static_cast<std::size_t>(u2 >> 4u) << 8u)];
        a2 += la[0u + (c2a & 63u)] + la[64u + ((c2a >> 6u) & 63u)] +
              la[128u + ((c2a >> 12u) & 63u)] + la[192u + ((c2a >> 18u) & 63u)] +
              lb[0u + (c2b & 63u)] + lb[64u + ((c2b >> 6u) & 63u)] +
              lb[128u + ((c2b >> 12u) & 63u)] + lb[192u + ((c2b >> 18u) & 63u)];

        const std::uint8_t v0 = row_m3[3u * p + 0u], v1 = row_m3[3u * p + 1u], v2 = row_m3[3u * p + 2u];
        const std::uint32_t c3a = tb.g24_bits[static_cast<std::size_t>(v0) | (static_cast<std::size_t>(v2 & 0x0Fu) << 8u)];
        const std::uint32_t c3b = tb.g24_bits[static_cast<std::size_t>(v1) | (static_cast<std::size_t>(v2 >> 4u) << 8u)];
        a3 += la[0u + (c3a & 63u)] + la[64u + ((c3a >> 6u) & 63u)] +
              la[128u + ((c3a >> 12u) & 63u)] + la[192u + ((c3a >> 18u) & 63u)] +
              lb[0u + (c3b & 63u)] + lb[64u + ((c3b >> 6u) & 63u)] +
              lb[128u + ((c3b >> 12u) & 63u)] + lb[192u + ((c3b >> 18u) & 63u)];

        const std::uint8_t w0 = row_m4[3u * p + 0u], w1 = row_m4[3u * p + 1u], w2b = row_m4[3u * p + 2u];
        const std::uint32_t c4a = tb.g24_bits[static_cast<std::size_t>(w0) | (static_cast<std::size_t>(w2b & 0x0Fu) << 8u)];
        const std::uint32_t c4b = tb.g24_bits[static_cast<std::size_t>(w1) | (static_cast<std::size_t>(w2b >> 4u) << 8u)];
        a4 += la[0u + (c4a & 63u)] + la[64u + ((c4a >> 6u) & 63u)] +
              la[128u + ((c4a >> 12u) & 63u)] + la[192u + ((c4a >> 18u) & 63u)] +
              lb[0u + (c4b & 63u)] + lb[64u + ((c4b >> 6u) & 63u)] +
              lb[128u + ((c4b >> 12u) & 63u)] + lb[192u + ((c4b >> 18u) & 63u)];
    }
    return w2 * a2 + w3 * a3 + w4 * a4;
}

[[nodiscard]] inline std::int32_t score_leech_shape3_row_raw(
    const std::uint8_t* row_codes,
    const std::uint8_t* sex_lut,
    const std::uint8_t* spk_lut,
    std::size_t n_blk24_pad) noexcept {
    const std::size_t n_pairs = n_blk24_pad / 2u;
    const std::size_t n_quads = n_blk24_pad / 4u;
    const std::int32_t acc_sex = score_g24_row_raw(row_codes, sex_lut, n_blk24_pad);
    const std::uint8_t* k_ptr = row_codes + n_pairs * 3u;
    std::int32_t acc_spk = 0;
    for (std::size_t q = 0; q < n_quads; ++q) {
        const std::uint8_t kb0 = k_ptr[3u * q + 0u];
        const std::uint8_t kb1 = k_ptr[3u * q + 1u];
        const std::uint8_t kb2 = k_ptr[3u * q + 2u];
        const std::uint8_t k0 = kb0 & 0x3Fu;
        const std::uint8_t k1 = static_cast<std::uint8_t>(((kb0 >> 6u) | (kb1 << 2u)) & 0x3Fu);
        const std::uint8_t k2 = static_cast<std::uint8_t>(((kb1 >> 4u) | (kb2 << 4u)) & 0x3Fu);
        const std::uint8_t k3 = static_cast<std::uint8_t>((kb2 >> 2u) & 0x3Fu);
        const std::uint8_t* sk = spk_lut + (4u * q) * 64u;
        acc_spk += sk[0u + k0] + sk[64u + k1] + sk[128u + k2] + sk[192u + k3];
    }
    return acc_sex + 3 * acc_spk;
}

[[nodiscard]] inline std::int32_t score_2xgolay_row_raw(
    const std::uint8_t* row_m1,
    const std::uint8_t* row_m2,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad) noexcept {
    const std::int32_t a1 = score_g24_row_raw(row_m1, sex_lut, n_blk24_pad);
    const std::int32_t a2 = score_g24_row_raw(row_m2, sex_lut, n_blk24_pad);
    return 3 * a1 + 2 * a2;
}

[[nodiscard]] inline std::int32_t score_3xgolay_row_raw(
    const std::uint8_t* row_m1,
    const std::uint8_t* row_m2,
    const std::uint8_t* row_m3,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad) noexcept {
    const std::int32_t a1 = score_g24_row_raw(row_m1, sex_lut, n_blk24_pad);
    const std::int32_t a2 = score_g24_row_raw(row_m2, sex_lut, n_blk24_pad);
    const std::int32_t a3 = score_g24_row_raw(row_m3, sex_lut, n_blk24_pad);
    return 4 * a1 + 3 * a2 + 2 * a3;
}

[[nodiscard]] inline std::int32_t score_4xgolay_row_raw(
    const std::uint8_t* row_m1,
    const std::uint8_t* row_m2,
    const std::uint8_t* row_m3,
    const std::uint8_t* row_m4,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad) noexcept {
    const std::int32_t a1 = score_g24_row_raw(row_m1, sex_lut, n_blk24_pad);
    const std::int32_t a2 = score_g24_row_raw(row_m2, sex_lut, n_blk24_pad);
    const std::int32_t a3 = score_g24_row_raw(row_m3, sex_lut, n_blk24_pad);
    const std::int32_t a4 = score_g24_row_raw(row_m4, sex_lut, n_blk24_pad);
    return 8 * a1 + 6 * a2 + 4 * a3 + 3 * a4;
}

// ============================================================================
// 5. 64-Vector Striped FastScan Kernels (Bit-Exact Scalar + AVX-512+GFNI+VBMI)
// ============================================================================

inline void score_g8_block64_raw_scalar(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24,
    std::int32_t out64[64]) noexcept {
    const auto& tb = golay_tables();
    std::fill_n(out64, 64u, std::int32_t{0});
    for (std::size_t b = 0; b < n_blk24; ++b) {
        const std::uint8_t* c = stripe + b * 64u;
        const std::uint8_t* lb = sex_lut + (4u * b) * 64u;
        for (std::size_t v = 0; v < 64u; ++v) {
            const std::uint32_t cw = tb.g8_bits[c[v]];
            out64[v] += lb[0u + (cw & 63u)] + lb[64u + ((cw >> 6u) & 63u)] +
                        lb[128u + ((cw >> 12u) & 63u)] + lb[192u + ((cw >> 18u) & 63u)];
        }
    }
}

inline void score_g24_block64_raw_scalar(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
    const auto& tb = golay_tables();
    const std::size_t n_pairs = n_blk24_pad / 2u;
    std::fill_n(out64, 64u, std::int32_t{0});
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::uint8_t* z0 = stripe + (3u * p + 0u) * 64u;
        const std::uint8_t* z1 = stripe + (3u * p + 1u) * 64u;
        const std::uint8_t* z2 = stripe + (3u * p + 2u) * 64u;
        const std::uint8_t* la = sex_lut + (8u * p) * 64u;
        const std::uint8_t* lb = la + 256u;
        for (std::size_t v = 0; v < 64u; ++v) {
            const std::uint16_t ma =
                static_cast<std::uint16_t>(z0[v] | (static_cast<std::uint16_t>(z2[v] & 0x0Fu) << 8u));
            const std::uint16_t mb =
                static_cast<std::uint16_t>(z1[v] | (static_cast<std::uint16_t>(z2[v] >> 4u) << 8u));
            const std::uint32_t cwa = tb.g24_bits[ma];
            const std::uint32_t cwb = tb.g24_bits[mb];
            out64[v] += la[0u + (cwa & 63u)] + la[64u + ((cwa >> 6u) & 63u)] +
                        la[128u + ((cwa >> 12u) & 63u)] + la[192u + ((cwa >> 18u) & 63u)] +
                        lb[0u + (cwb & 63u)] + lb[64u + ((cwb >> 6u) & 63u)] +
                        lb[128u + ((cwb >> 12u) & 63u)] + lb[192u + ((cwb >> 18u) & 63u)];
        }
    }
}

inline void score_leech_shape3_block64_raw_scalar(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    const std::uint8_t* spk_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
    const std::size_t n_pairs = n_blk24_pad / 2u;
    const std::size_t n_quads = n_blk24_pad / 4u;
    score_g24_block64_raw_scalar(stripe, sex_lut, n_blk24_pad, out64);
    const std::uint8_t* k_base = stripe + n_pairs * 3u * 64u;
    std::int32_t spk64[64] = {};
    for (std::size_t q = 0; q < n_quads; ++q) {
        const std::uint8_t* kb0 = k_base + (3u * q + 0u) * 64u;
        const std::uint8_t* kb1 = k_base + (3u * q + 1u) * 64u;
        const std::uint8_t* kb2 = k_base + (3u * q + 2u) * 64u;
        const std::uint8_t* sk = spk_lut + (4u * q) * 64u;
        for (std::size_t v = 0; v < 64u; ++v) {
            const std::uint8_t k0 = kb0[v] & 0x3Fu;
            const std::uint8_t k1 =
                static_cast<std::uint8_t>(((kb0[v] >> 6u) | (kb1[v] << 2u)) & 0x3Fu);
            const std::uint8_t k2 =
                static_cast<std::uint8_t>(((kb1[v] >> 4u) | (kb2[v] << 4u)) & 0x3Fu);
            const std::uint8_t k3 = static_cast<std::uint8_t>((kb2[v] >> 2u) & 0x3Fu);
            spk64[v] += sk[0u + k0] + sk[64u + k1] + sk[128u + k2] + sk[192u + k3];
        }
    }
    for (std::size_t v = 0; v < 64u; ++v) {
        out64[v] += 3 * spk64[v];
    }
}

inline void score_2xgolay_block64_raw_scalar(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
    std::int32_t a1[64];
    std::int32_t a2[64];
    score_g24_block64_raw_scalar(stripe_m1, sex_lut, n_blk24_pad, a1);
    score_g24_block64_raw_scalar(stripe_m2, sex_lut, n_blk24_pad, a2);
    for (std::size_t v = 0; v < 64u; ++v) {
        out64[v] = 3 * a1[v] + 2 * a2[v];
    }
}

inline void score_3xgolay_block64_raw_scalar(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* stripe_m3,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
    std::int32_t a1[64];
    std::int32_t a2[64];
    std::int32_t a3[64];
    score_g24_block64_raw_scalar(stripe_m1, sex_lut, n_blk24_pad, a1);
    score_g24_block64_raw_scalar(stripe_m2, sex_lut, n_blk24_pad, a2);
    score_g24_block64_raw_scalar(stripe_m3, sex_lut, n_blk24_pad, a3);
    for (std::size_t v = 0; v < 64u; ++v) {
        out64[v] = 4 * a1[v] + 3 * a2[v] + 2 * a3[v];
    }
}

inline void score_4xgolay_block64_raw_scalar(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* stripe_m3,
    const std::uint8_t* stripe_m4,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
    std::int32_t a1[64];
    std::int32_t a2[64];
    std::int32_t a3[64];
    std::int32_t a4[64];
    score_g24_block64_raw_scalar(stripe_m1, sex_lut, n_blk24_pad, a1);
    score_g24_block64_raw_scalar(stripe_m2, sex_lut, n_blk24_pad, a2);
    score_g24_block64_raw_scalar(stripe_m3, sex_lut, n_blk24_pad, a3);
    score_g24_block64_raw_scalar(stripe_m4, sex_lut, n_blk24_pad, a4);
    for (std::size_t v = 0; v < 64u; ++v) {
        out64[v] = 8 * a1[v] + 6 * a2[v] + 4 * a3[v] + 3 * a4[v];
    }
}

#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
namespace detail {

inline void widen4_u8_to_u16_avx512(
    __m512i v0,
    __m512i v1,
    __m512i v2,
    __m512i v3,
    __m512i v00FF,
    __m512i& acc_e,
    __m512i& acc_o) noexcept {
    const __m512i e01 = _mm512_add_epi16(_mm512_and_si512(v0, v00FF), _mm512_and_si512(v1, v00FF));
    const __m512i e23 = _mm512_add_epi16(_mm512_and_si512(v2, v00FF), _mm512_and_si512(v3, v00FF));
    const __m512i o01 = _mm512_add_epi16(_mm512_srli_epi16(v0, 8), _mm512_srli_epi16(v1, 8));
    const __m512i o23 = _mm512_add_epi16(_mm512_srli_epi16(v2, 8), _mm512_srli_epi16(v3, 8));
    acc_e = _mm512_add_epi16(acc_e, _mm512_add_epi16(e01, e23));
    acc_o = _mm512_add_epi16(acc_o, _mm512_add_epi16(o01, o23));
}

/// Accumulate interleaved even/odd `uint16_t` accumulators (64 lanes) into 4 sequential
/// `int32_t` ZMM registers (`sum0=[0..15], sum1=[16..31], sum2=[32..47], sum3=[48..63]`).
inline void flush_even_odd_u16_to_4xi32_avx512(
    __m512i acc_e,
    __m512i acc_o,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i lo = _mm512_unpacklo_epi16(acc_e, acc_o);
    const __m512i hi = _mm512_unpackhi_epi16(acc_e, acc_o);
    const __m512i r0 =
        _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi);
    const __m512i r1 =
        _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi);
    sum0 = _mm512_add_epi32(sum0, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(r0)));
    sum1 = _mm512_add_epi32(sum1, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(r0, 1)));
    sum2 = _mm512_add_epi32(sum2, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(r1)));
    sum3 = _mm512_add_epi32(sum3, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(r1, 1)));
}

/// Zero-overflow AVX-512+GFNI+VBMI `G8_033b` 64-vector stripe -> 4 x `int32` ZMM registers.
/// Full 8-bit LUT `[0..255]` safe for arbitrary D (flushes u16 -> i32 every 64 blocks = 1536D).
inline void score_g8_block64_raw_zmm_avx512(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i vA1 = _mm512_set1_epi64(static_cast<long long>(kGfniG8Sextet[1]));
    const __m512i vA2 = _mm512_set1_epi64(static_cast<long long>(kGfniG8Sextet[2]));
    const __m512i vA3 = _mm512_set1_epi64(static_cast<long long>(kGfniG8Sextet[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    sum0 = _mm512_setzero_si512();
    sum1 = _mm512_setzero_si512();
    sum2 = _mm512_setzero_si512();
    sum3 = _mm512_setzero_si512();
    for (std::size_t b0 = 0; b0 < n_blk24; b0 += 64u) {
        const std::size_t b_end = std::min(n_blk24, b0 + 64u);
        __m512i acc_e = _mm512_setzero_si512();
        __m512i acc_o = _mm512_setzero_si512();
        for (std::size_t b = b0; b < b_end; ++b) {
            const __m512i m = _mm512_loadu_si512(stripe + b * 64u);
            const __m512i s1 = _mm512_gf2p8affine_epi64_epi8(m, vA1, 0);
            const __m512i s2 = _mm512_gf2p8affine_epi64_epi8(m, vA2, 0);
            const __m512i s3 = _mm512_gf2p8affine_epi64_epi8(m, vA3, 0);
            const std::uint8_t* lb = sex_lut + (4u * b) * 64u;
            const __m512i v0 = _mm512_permutexvar_epi8(m, _mm512_loadu_si512(lb + 0u));
            const __m512i v1 = _mm512_permutexvar_epi8(s1, _mm512_loadu_si512(lb + 64u));
            const __m512i v2 = _mm512_permutexvar_epi8(s2, _mm512_loadu_si512(lb + 128u));
            const __m512i v3 = _mm512_permutexvar_epi8(s3, _mm512_loadu_si512(lb + 192u));
            widen4_u8_to_u16_avx512(v0, v1, v2, v3, v00FF, acc_e, acc_o);
        }
        flush_even_odd_u16_to_4xi32_avx512(acc_e, acc_o, sum0, sum1, sum2, sum3);
    }
}

/// Zero-overflow AVX-512+GFNI+VBMI `G24_050b` 64-vector stripe -> 4 x `int32` ZMM registers.
/// Full 8-bit LUT `[0..255]` safe for arbitrary D (flushes u16 -> i32 every 32 pairs = 1536D).
inline void score_g24_block64_raw_zmm_avx512(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i vL1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[1]));
    const __m512i vL2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[2]));
    const __m512i vL3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    const std::size_t n_pairs = n_blk24_pad / 2u;
    sum0 = _mm512_setzero_si512();
    sum1 = _mm512_setzero_si512();
    sum2 = _mm512_setzero_si512();
    sum3 = _mm512_setzero_si512();
    for (std::size_t p0 = 0; p0 < n_pairs; p0 += 32u) {
        const std::size_t p_end = std::min(n_pairs, p0 + 32u);
        __m512i acc_e = _mm512_setzero_si512();
        __m512i acc_o = _mm512_setzero_si512();
        for (std::size_t pair = p0; pair < p_end; ++pair) {
            const std::uint8_t* p = stripe + pair * 3u * 64u;
            const __m512i z0 = _mm512_loadu_si512(p + 0u);
            const __m512i z1 = _mm512_loadu_si512(p + 64u);
            const __m512i z2 = _mm512_loadu_si512(p + 128u);

            const std::uint8_t* la = sex_lut + (8u * pair) * 64u;
            const std::uint8_t* lb = la + 256u;

            const __m512i sa1 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(z0, vL1, 0),
                _mm512_gf2p8affine_epi64_epi8(z2, vHA1, 0));
            const __m512i sa2 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(z0, vL2, 0),
                _mm512_gf2p8affine_epi64_epi8(z2, vHA2, 0));
            const __m512i sa3 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(z0, vL3, 0),
                _mm512_gf2p8affine_epi64_epi8(z2, vHA3, 0));
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(z0, _mm512_loadu_si512(la + 0u)),
                _mm512_permutexvar_epi8(sa1, _mm512_loadu_si512(la + 64u)),
                _mm512_permutexvar_epi8(sa2, _mm512_loadu_si512(la + 128u)),
                _mm512_permutexvar_epi8(sa3, _mm512_loadu_si512(la + 192u)),
                v00FF, acc_e, acc_o);

            const __m512i sb1 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(z1, vL1, 0),
                _mm512_gf2p8affine_epi64_epi8(z2, vHB1, 0));
            const __m512i sb2 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(z1, vL2, 0),
                _mm512_gf2p8affine_epi64_epi8(z2, vHB2, 0));
            const __m512i sb3 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(z1, vL3, 0),
                _mm512_gf2p8affine_epi64_epi8(z2, vHB3, 0));
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(z1, _mm512_loadu_si512(lb + 0u)),
                _mm512_permutexvar_epi8(sb1, _mm512_loadu_si512(lb + 64u)),
                _mm512_permutexvar_epi8(sb2, _mm512_loadu_si512(lb + 128u)),
                _mm512_permutexvar_epi8(sb3, _mm512_loadu_si512(lb + 192u)),
                v00FF, acc_e, acc_o);
        }
        flush_even_odd_u16_to_4xi32_avx512(acc_e, acc_o, sum0, sum1, sum2, sum3);
    }
}

/// Zero-overflow AVX-512+GFNI+VBMI `LeechShape3_075b` 64-vector stripe -> 4 x `int32` ZMMs.
/// Full 8-bit `[0..255]` LUTs for both sextets and spikes (flushes every 16 quads = 1536D).
inline void score_leech_shape3_block64_raw_zmm_avx512(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    const std::uint8_t* spk_lut,
    std::size_t n_blk24_pad,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i vL1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[1]));
    const __m512i vL2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[2]));
    const __m512i vL3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);
    const __m512i v03 = _mm512_set1_epi8(0x03);
    const __m512i v0F = _mm512_set1_epi8(0x0F);

    const std::size_t n_pairs = n_blk24_pad / 2u;
    const std::size_t n_quads = n_blk24_pad / 4u;
    const std::uint8_t* g_ptr = stripe;
    const std::uint8_t* k_ptr = stripe + n_pairs * 3u * 64u;

    __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
    __m512i s2 = _mm512_setzero_si512(), s3 = _mm512_setzero_si512();
    __m512i k0 = _mm512_setzero_si512(), k1 = _mm512_setzero_si512();
    __m512i k2 = _mm512_setzero_si512(), k3 = _mm512_setzero_si512();

    for (std::size_t q0 = 0; q0 < n_quads; q0 += 16u) {
        const std::size_t q_end = std::min(n_quads, q0 + 16u);
        __m512i acc_e = _mm512_setzero_si512(), acc_o = _mm512_setzero_si512();
        __m512i spk_e = _mm512_setzero_si512(), spk_o = _mm512_setzero_si512();
        for (std::size_t q = q0; q < q_end; ++q) {
            const __m512i kb0 = _mm512_loadu_si512(k_ptr + (3u * q + 0u) * 64u);
            const __m512i kb1 = _mm512_loadu_si512(k_ptr + (3u * q + 1u) * 64u);
            const __m512i kb2 = _mm512_loadu_si512(k_ptr + (3u * q + 2u) * 64u);
            const __m512i lk0 = kb0;
            const __m512i lk1 = _mm512_ternarylogic_epi32(
                _mm512_srli_epi16(kb0, 6), _mm512_slli_epi16(kb1, 2), v03, 0xE4);
            const __m512i lk2 = _mm512_ternarylogic_epi32(
                _mm512_srli_epi16(kb1, 4), _mm512_slli_epi16(kb2, 4), v0F, 0xE4);
            const __m512i lk3 = _mm512_srli_epi16(kb2, 2);

            const std::uint8_t* sk = spk_lut + (4u * q) * 64u;
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(lk0, _mm512_loadu_si512(sk + 0u)),
                _mm512_permutexvar_epi8(lk1, _mm512_loadu_si512(sk + 64u)),
                _mm512_permutexvar_epi8(lk2, _mm512_loadu_si512(sk + 128u)),
                _mm512_permutexvar_epi8(lk3, _mm512_loadu_si512(sk + 192u)),
                v00FF, spk_e, spk_o);

            for (std::size_t sub = 0; sub < 2u; ++sub) {
                const std::size_t pair = 2u * q + sub;
                const std::uint8_t* p = g_ptr + pair * 3u * 64u;
                const __m512i z0 = _mm512_loadu_si512(p + 0u);
                const __m512i z1 = _mm512_loadu_si512(p + 64u);
                const __m512i z2 = _mm512_loadu_si512(p + 128u);
                const std::uint8_t* la = sex_lut + (8u * pair) * 64u;
                const std::uint8_t* lb = la + 256u;

                const __m512i sa1 = _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8(z0, vL1, 0),
                    _mm512_gf2p8affine_epi64_epi8(z2, vHA1, 0));
                const __m512i sa2 = _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8(z0, vL2, 0),
                    _mm512_gf2p8affine_epi64_epi8(z2, vHA2, 0));
                const __m512i sa3 = _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8(z0, vL3, 0),
                    _mm512_gf2p8affine_epi64_epi8(z2, vHA3, 0));
                widen4_u8_to_u16_avx512(
                    _mm512_permutexvar_epi8(z0, _mm512_loadu_si512(la + 0u)),
                    _mm512_permutexvar_epi8(sa1, _mm512_loadu_si512(la + 64u)),
                    _mm512_permutexvar_epi8(sa2, _mm512_loadu_si512(la + 128u)),
                    _mm512_permutexvar_epi8(sa3, _mm512_loadu_si512(la + 192u)),
                    v00FF, acc_e, acc_o);

                const __m512i sb1 = _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8(z1, vL1, 0),
                    _mm512_gf2p8affine_epi64_epi8(z2, vHB1, 0));
                const __m512i sb2 = _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8(z1, vL2, 0),
                    _mm512_gf2p8affine_epi64_epi8(z2, vHB2, 0));
                const __m512i sb3 = _mm512_xor_si512(
                    _mm512_gf2p8affine_epi64_epi8(z1, vL3, 0),
                    _mm512_gf2p8affine_epi64_epi8(z2, vHB3, 0));
                widen4_u8_to_u16_avx512(
                    _mm512_permutexvar_epi8(z1, _mm512_loadu_si512(lb + 0u)),
                    _mm512_permutexvar_epi8(sb1, _mm512_loadu_si512(lb + 64u)),
                    _mm512_permutexvar_epi8(sb2, _mm512_loadu_si512(lb + 128u)),
                    _mm512_permutexvar_epi8(sb3, _mm512_loadu_si512(lb + 192u)),
                    v00FF, acc_e, acc_o);
            }
        }
        flush_even_odd_u16_to_4xi32_avx512(acc_e, acc_o, s0, s1, s2, s3);
        flush_even_odd_u16_to_4xi32_avx512(spk_e, spk_o, k0, k1, k2, k3);
    }

    sum0 = _mm512_add_epi32(s0, _mm512_add_epi32(k0, _mm512_slli_epi32(k0, 1)));
    sum1 = _mm512_add_epi32(s1, _mm512_add_epi32(k1, _mm512_slli_epi32(k1, 1)));
    sum2 = _mm512_add_epi32(s2, _mm512_add_epi32(k2, _mm512_slli_epi32(k2, 1)));
    sum3 = _mm512_add_epi32(s3, _mm512_add_epi32(k3, _mm512_slli_epi32(k3, 1)));
}

/// Zero-overflow fused AVX-512+GFNI+VBMI `TwoGolay_100b` 64-vector stripe -> 4 x `int32` ZMMs.
/// Full 8-bit `[0..255]` LUT loaded ONCE and reused across BOTH `m1` and `m2` (flushes every 32 pairs).
inline void score_2xgolay_block64_raw_zmm_avx512(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i vL1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[1]));
    const __m512i vL2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[2]));
    const __m512i vL3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    const std::size_t n_pairs = n_blk24_pad / 2u;
    __m512i x0 = _mm512_setzero_si512(), x1 = _mm512_setzero_si512();
    __m512i x2 = _mm512_setzero_si512(), x3 = _mm512_setzero_si512();
    __m512i y0 = _mm512_setzero_si512(), y1 = _mm512_setzero_si512();
    __m512i y2 = _mm512_setzero_si512(), y3 = _mm512_setzero_si512();

    for (std::size_t p0 = 0; p0 < n_pairs; p0 += 32u) {
        const std::size_t p_end = std::min(n_pairs, p0 + 32u);
        __m512i a1_e = _mm512_setzero_si512(), a1_o = _mm512_setzero_si512();
        __m512i a2_e = _mm512_setzero_si512(), a2_o = _mm512_setzero_si512();
        for (std::size_t pair = p0; pair < p_end; ++pair) {
            const std::uint8_t* p1 = stripe_m1 + pair * 3u * 64u;
            const std::uint8_t* p2 = stripe_m2 + pair * 3u * 64u;
            const __m512i u0 = _mm512_loadu_si512(p1 + 0u);
            const __m512i u1 = _mm512_loadu_si512(p1 + 64u);
            const __m512i u2 = _mm512_loadu_si512(p1 + 128u);
            const __m512i w0 = _mm512_loadu_si512(p2 + 0u);
            const __m512i w1 = _mm512_loadu_si512(p2 + 64u);
            const __m512i w2 = _mm512_loadu_si512(p2 + 128u);

            const std::uint8_t* la = sex_lut + (8u * pair) * 64u;
            const std::uint8_t* lb = la + 256u;

            const __m512i ta0 = _mm512_loadu_si512(la + 0u);
            const __m512i ta1 = _mm512_loadu_si512(la + 64u);
            const __m512i ta2 = _mm512_loadu_si512(la + 128u);
            const __m512i ta3 = _mm512_loadu_si512(la + 192u);

            const __m512i s1a1 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(u0, vL1, 0),
                _mm512_gf2p8affine_epi64_epi8(u2, vHA1, 0));
            const __m512i s1a2 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(u0, vL2, 0),
                _mm512_gf2p8affine_epi64_epi8(u2, vHA2, 0));
            const __m512i s1a3 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(u0, vL3, 0),
                _mm512_gf2p8affine_epi64_epi8(u2, vHA3, 0));
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(u0, ta0), _mm512_permutexvar_epi8(s1a1, ta1),
                _mm512_permutexvar_epi8(s1a2, ta2), _mm512_permutexvar_epi8(s1a3, ta3),
                v00FF, a1_e, a1_o);

            const __m512i s2a1 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(w0, vL1, 0),
                _mm512_gf2p8affine_epi64_epi8(w2, vHA1, 0));
            const __m512i s2a2 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(w0, vL2, 0),
                _mm512_gf2p8affine_epi64_epi8(w2, vHA2, 0));
            const __m512i s2a3 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(w0, vL3, 0),
                _mm512_gf2p8affine_epi64_epi8(w2, vHA3, 0));
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(w0, ta0), _mm512_permutexvar_epi8(s2a1, ta1),
                _mm512_permutexvar_epi8(s2a2, ta2), _mm512_permutexvar_epi8(s2a3, ta3),
                v00FF, a2_e, a2_o);

            const __m512i tb0 = _mm512_loadu_si512(lb + 0u);
            const __m512i tb1 = _mm512_loadu_si512(lb + 64u);
            const __m512i tb2 = _mm512_loadu_si512(lb + 128u);
            const __m512i tb3 = _mm512_loadu_si512(lb + 192u);

            const __m512i s1b1 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(u1, vL1, 0),
                _mm512_gf2p8affine_epi64_epi8(u2, vHB1, 0));
            const __m512i s1b2 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(u1, vL2, 0),
                _mm512_gf2p8affine_epi64_epi8(u2, vHB2, 0));
            const __m512i s1b3 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(u1, vL3, 0),
                _mm512_gf2p8affine_epi64_epi8(u2, vHB3, 0));
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(u1, tb0), _mm512_permutexvar_epi8(s1b1, tb1),
                _mm512_permutexvar_epi8(s1b2, tb2), _mm512_permutexvar_epi8(s1b3, tb3),
                v00FF, a1_e, a1_o);

            const __m512i s2b1 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(w1, vL1, 0),
                _mm512_gf2p8affine_epi64_epi8(w2, vHB1, 0));
            const __m512i s2b2 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(w1, vL2, 0),
                _mm512_gf2p8affine_epi64_epi8(w2, vHB2, 0));
            const __m512i s2b3 = _mm512_xor_si512(
                _mm512_gf2p8affine_epi64_epi8(w1, vL3, 0),
                _mm512_gf2p8affine_epi64_epi8(w2, vHB3, 0));
            widen4_u8_to_u16_avx512(
                _mm512_permutexvar_epi8(w1, tb0), _mm512_permutexvar_epi8(s2b1, tb1),
                _mm512_permutexvar_epi8(s2b2, tb2), _mm512_permutexvar_epi8(s2b3, tb3),
                v00FF, a2_e, a2_o);
        }
        flush_even_odd_u16_to_4xi32_avx512(a1_e, a1_o, x0, x1, x2, x3);
        flush_even_odd_u16_to_4xi32_avx512(a2_e, a2_o, y0, y1, y2, y3);
    }

    sum0 = _mm512_add_epi32(_mm512_add_epi32(x0, _mm512_slli_epi32(x0, 1)), _mm512_slli_epi32(y0, 1));
    sum1 = _mm512_add_epi32(_mm512_add_epi32(x1, _mm512_slli_epi32(x1, 1)), _mm512_slli_epi32(y1, 1));
    sum2 = _mm512_add_epi32(_mm512_add_epi32(x2, _mm512_slli_epi32(x2, 1)), _mm512_slli_epi32(y2, 1));
    sum3 = _mm512_add_epi32(_mm512_add_epi32(x3, _mm512_slli_epi32(x3, 1)), _mm512_slli_epi32(y3, 1));
}

/// Helper: expand one G24 half-block (`z_lo`, `z_hi`) against preloaded LUT registers `t0..t3`.
inline void accum_g24_half_avx512(
    __m512i z_lo,
    __m512i z_hi,
    __m512i vL1,
    __m512i vL2,
    __m512i vL3,
    __m512i vH1,
    __m512i vH2,
    __m512i vH3,
    __m512i t0,
    __m512i t1,
    __m512i t2,
    __m512i t3,
    __m512i v00FF,
    __m512i& acc_e,
    __m512i& acc_o) noexcept {
    const __m512i s1 = _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8(z_lo, vL1, 0),
        _mm512_gf2p8affine_epi64_epi8(z_hi, vH1, 0));
    const __m512i s2 = _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8(z_lo, vL2, 0),
        _mm512_gf2p8affine_epi64_epi8(z_hi, vH2, 0));
    const __m512i s3 = _mm512_xor_si512(
        _mm512_gf2p8affine_epi64_epi8(z_lo, vL3, 0),
        _mm512_gf2p8affine_epi64_epi8(z_hi, vH3, 0));
    widen4_u8_to_u16_avx512(
        _mm512_permutexvar_epi8(z_lo, t0), _mm512_permutexvar_epi8(s1, t1),
        _mm512_permutexvar_epi8(s2, t2), _mm512_permutexvar_epi8(s3, t3),
        v00FF, acc_e, acc_o);
}

/// Zero-spill weighted 2-layer AVX-512+GFNI+VBMI pair pass: computes `w1*a1 + w2*a2`
/// keeping strictly <= 24 ZMMs live inside the inner loop (0 stack spills on AVX-512!).
inline void score_2xgolay_weighted_raw_zmm_avx512(
    const std::uint8_t* stripe_a,
    const std::uint8_t* stripe_b,
    std::int32_t w_a,
    std::int32_t w_b,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i vL1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[1]));
    const __m512i vL2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[2]));
    const __m512i vL3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetLo[3]));
    const __m512i vHA1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[1]));
    const __m512i vHA2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[2]));
    const __m512i vHA3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiA[3]));
    const __m512i vHB1 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[1]));
    const __m512i vHB2 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[2]));
    const __m512i vHB3 = _mm512_set1_epi64(static_cast<long long>(kGfniG24SextetHiB[3]));
    const __m512i v00FF = _mm512_set1_epi16(0x00FF);

    const std::size_t n_pairs = n_blk24_pad / 2u;
    __m512i x0 = _mm512_setzero_si512(), x1 = _mm512_setzero_si512();
    __m512i x2 = _mm512_setzero_si512(), x3 = _mm512_setzero_si512();
    __m512i y0 = _mm512_setzero_si512(), y1 = _mm512_setzero_si512();
    __m512i y2 = _mm512_setzero_si512(), y3 = _mm512_setzero_si512();

    for (std::size_t p0 = 0; p0 < n_pairs; p0 += 32u) {
        const std::size_t p_end = std::min(n_pairs, p0 + 32u);
        __m512i a1_e = _mm512_setzero_si512(), a1_o = _mm512_setzero_si512();
        __m512i a2_e = _mm512_setzero_si512(), a2_o = _mm512_setzero_si512();
        for (std::size_t pair = p0; pair < p_end; ++pair) {
            const std::uint8_t* p1 = stripe_a + pair * 3u * 64u;
            const std::uint8_t* p2 = stripe_b + pair * 3u * 64u;
            const __m512i u0 = _mm512_loadu_si512(p1 + 0u);
            const __m512i u1 = _mm512_loadu_si512(p1 + 64u);
            const __m512i u2 = _mm512_loadu_si512(p1 + 128u);
            const __m512i w0 = _mm512_loadu_si512(p2 + 0u);
            const __m512i w1 = _mm512_loadu_si512(p2 + 64u);
            const __m512i w2 = _mm512_loadu_si512(p2 + 128u);

            const std::uint8_t* la = sex_lut + (8u * pair) * 64u;
            const std::uint8_t* lb = la + 256u;

            const __m512i ta0 = _mm512_loadu_si512(la + 0u);
            const __m512i ta1 = _mm512_loadu_si512(la + 64u);
            const __m512i ta2 = _mm512_loadu_si512(la + 128u);
            const __m512i ta3 = _mm512_loadu_si512(la + 192u);
            accum_g24_half_avx512(u0, u2, vL1, vL2, vL3, vHA1, vHA2, vHA3, ta0, ta1, ta2, ta3, v00FF, a1_e, a1_o);
            accum_g24_half_avx512(w0, w2, vL1, vL2, vL3, vHA1, vHA2, vHA3, ta0, ta1, ta2, ta3, v00FF, a2_e, a2_o);

            const __m512i tb0 = _mm512_loadu_si512(lb + 0u);
            const __m512i tb1 = _mm512_loadu_si512(lb + 64u);
            const __m512i tb2 = _mm512_loadu_si512(lb + 128u);
            const __m512i tb3 = _mm512_loadu_si512(lb + 192u);
            accum_g24_half_avx512(u1, u2, vL1, vL2, vL3, vHB1, vHB2, vHB3, tb0, tb1, tb2, tb3, v00FF, a1_e, a1_o);
            accum_g24_half_avx512(w1, w2, vL1, vL2, vL3, vHB1, vHB2, vHB3, tb0, tb1, tb2, tb3, v00FF, a2_e, a2_o);
        }
        flush_even_odd_u16_to_4xi32_avx512(a1_e, a1_o, x0, x1, x2, x3);
        flush_even_odd_u16_to_4xi32_avx512(a2_e, a2_o, y0, y1, y2, y3);
    }

    const __m512i vwa = _mm512_set1_epi32(w_a);
    const __m512i vwb = _mm512_set1_epi32(w_b);
    sum0 = _mm512_add_epi32(_mm512_mullo_epi32(x0, vwa), _mm512_mullo_epi32(y0, vwb));
    sum1 = _mm512_add_epi32(_mm512_mullo_epi32(x1, vwa), _mm512_mullo_epi32(y1, vwb));
    sum2 = _mm512_add_epi32(_mm512_mullo_epi32(x2, vwa), _mm512_mullo_epi32(y2, vwb));
    sum3 = _mm512_add_epi32(_mm512_mullo_epi32(x3, vwa), _mm512_mullo_epi32(y3, vwb));
}

/// Zero-spill AVX-512+GFNI+VBMI `ThreeGolay_150b` (4*a1 + 3*a2 + 2*a3) -> 4 x `int32` ZMMs.
/// Decomposes into 2 zero-spill L1D-hot passes (`4*a1 + 3*a2` then `+ 2*a3`) keeping <= 24 ZMMs live!
inline void score_3xgolay_block64_raw_zmm_avx512(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* stripe_m3,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    __m512i p0, p1, p2, p3;
    score_2xgolay_weighted_raw_zmm_avx512(stripe_m1, stripe_m2, 4, 3, sex_lut, n_blk24_pad, sum0, sum1, sum2, sum3);
    score_g24_block64_raw_zmm_avx512(stripe_m3, sex_lut, n_blk24_pad, p0, p1, p2, p3);
    sum0 = _mm512_add_epi32(sum0, _mm512_slli_epi32(p0, 1));
    sum1 = _mm512_add_epi32(sum1, _mm512_slli_epi32(p1, 1));
    sum2 = _mm512_add_epi32(sum2, _mm512_slli_epi32(p2, 1));
    sum3 = _mm512_add_epi32(sum3, _mm512_slli_epi32(p3, 1));
}

/// Zero-spill AVX-512+GFNI+VBMI `FourGolay_200b` (8*a1 + 6*a2 + 4*a3 + 3*a4) -> 4 x `int32` ZMMs.
/// Decomposes into 2 zero-spill L1D-hot passes (`8*a1 + 6*a2` then `+ 4*a3 + 3*a4`) keeping <= 24 ZMMs live!
inline void score_4xgolay_block64_raw_zmm_avx512(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* stripe_m3,
    const std::uint8_t* stripe_m4,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    __m512i q0, q1, q2, q3;
    score_2xgolay_weighted_raw_zmm_avx512(stripe_m1, stripe_m2, 8, 6, sex_lut, n_blk24_pad, sum0, sum1, sum2, sum3);
    score_2xgolay_weighted_raw_zmm_avx512(stripe_m3, stripe_m4, 4, 3, sex_lut, n_blk24_pad, q0, q1, q2, q3);
    sum0 = _mm512_add_epi32(sum0, q0);
    sum1 = _mm512_add_epi32(sum1, q1);
    sum2 = _mm512_add_epi32(sum2, q2);
    sum3 = _mm512_add_epi32(sum3, q3);
}

} // namespace detail
#endif

/// Dispatching 64-vector raw integer scorers (0-bit difference between SIMD and scalar!).
inline void score_g8_block64_raw(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24,
    std::int32_t out64[64]) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    __m512i s0, s1, s2, s3;
    detail::score_g8_block64_raw_zmm_avx512(stripe, sex_lut, n_blk24, s0, s1, s2, s3);
    _mm512_storeu_si512(out64 + 0, s0);
    _mm512_storeu_si512(out64 + 16, s1);
    _mm512_storeu_si512(out64 + 32, s2);
    _mm512_storeu_si512(out64 + 48, s3);
#else
    score_g8_block64_raw_scalar(stripe, sex_lut, n_blk24, out64);
#endif
}

inline void score_g24_block64_raw(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    __m512i s0, s1, s2, s3;
    detail::score_g24_block64_raw_zmm_avx512(stripe, sex_lut, n_blk24_pad, s0, s1, s2, s3);
    _mm512_storeu_si512(out64 + 0, s0);
    _mm512_storeu_si512(out64 + 16, s1);
    _mm512_storeu_si512(out64 + 32, s2);
    _mm512_storeu_si512(out64 + 48, s3);
#else
    score_g24_block64_raw_scalar(stripe, sex_lut, n_blk24_pad, out64);
#endif
}

inline void score_leech_shape3_block64_raw(
    const std::uint8_t* stripe,
    const std::uint8_t* sex_lut,
    const std::uint8_t* spk_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    __m512i s0, s1, s2, s3;
    detail::score_leech_shape3_block64_raw_zmm_avx512(
        stripe, sex_lut, spk_lut, n_blk24_pad, s0, s1, s2, s3);
    _mm512_storeu_si512(out64 + 0, s0);
    _mm512_storeu_si512(out64 + 16, s1);
    _mm512_storeu_si512(out64 + 32, s2);
    _mm512_storeu_si512(out64 + 48, s3);
#else
    score_leech_shape3_block64_raw_scalar(stripe, sex_lut, spk_lut, n_blk24_pad, out64);
#endif
}

inline void score_2xgolay_block64_raw(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    __m512i s0, s1, s2, s3;
    detail::score_2xgolay_block64_raw_zmm_avx512(
        stripe_m1, stripe_m2, sex_lut, n_blk24_pad, s0, s1, s2, s3);
    _mm512_storeu_si512(out64 + 0, s0);
    _mm512_storeu_si512(out64 + 16, s1);
    _mm512_storeu_si512(out64 + 32, s2);
    _mm512_storeu_si512(out64 + 48, s3);
#else
    score_2xgolay_block64_raw_scalar(stripe_m1, stripe_m2, sex_lut, n_blk24_pad, out64);
#endif
}

inline void score_3xgolay_block64_raw(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* stripe_m3,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    __m512i s0, s1, s2, s3;
    detail::score_3xgolay_block64_raw_zmm_avx512(
        stripe_m1, stripe_m2, stripe_m3, sex_lut, n_blk24_pad, s0, s1, s2, s3);
    _mm512_storeu_si512(out64 + 0, s0);
    _mm512_storeu_si512(out64 + 16, s1);
    _mm512_storeu_si512(out64 + 32, s2);
    _mm512_storeu_si512(out64 + 48, s3);
#else
    score_3xgolay_block64_raw_scalar(stripe_m1, stripe_m2, stripe_m3, sex_lut, n_blk24_pad, out64);
#endif
}

inline void score_4xgolay_block64_raw(
    const std::uint8_t* stripe_m1,
    const std::uint8_t* stripe_m2,
    const std::uint8_t* stripe_m3,
    const std::uint8_t* stripe_m4,
    const std::uint8_t* sex_lut,
    std::size_t n_blk24_pad,
    std::int32_t out64[64]) noexcept {
#if CONE_RABITQ_HAS_AVX512_GFNI_VBMI
    __m512i s0, s1, s2, s3;
    detail::score_4xgolay_block64_raw_zmm_avx512(
        stripe_m1, stripe_m2, stripe_m3, stripe_m4, sex_lut, n_blk24_pad, s0, s1, s2, s3);
    _mm512_storeu_si512(out64 + 0, s0);
    _mm512_storeu_si512(out64 + 16, s1);
    _mm512_storeu_si512(out64 + 32, s2);
    _mm512_storeu_si512(out64 + 48, s3);
#else
    score_4xgolay_block64_raw_scalar(
        stripe_m1, stripe_m2, stripe_m3, stripe_m4, sex_lut, n_blk24_pad, out64);
#endif
}

// ============================================================================
// 6. High-Level Cone-RaBitQ Batch Encoder & Scorer (Theorem 1 + Theorem 2)
// ============================================================================

struct GolayLeechEncodedBatch {
    GolayLeechPreset preset = GolayLeechPreset::GolayG24_050b;
    std::size_t num_vectors = 0;
    std::size_t dims = 0;
    std::size_t rotated_dims = 0;
    std::size_t n_blk24 = 0;
    std::size_t n_blk24_pad = 0;
    std::size_t num_blocks = 0;

    /// Primary striped 64-vector codes (G8, G24, LeechShape3, or m1 for k-xGolay/Progressive).
    std::vector<std::uint8_t> codes_stripe;
    /// Secondary striped 64-vector codes (`m2` for `TwoGolay_100b`, `ThreeGolay_150b`, `FourGolay_200b`).
    std::vector<std::uint8_t> codes_stripe_m2;
    /// Tertiary striped 64-vector codes (`m3` for `ThreeGolay_150b`, `FourGolay_200b`).
    std::vector<std::uint8_t> codes_stripe_m3;
    /// Quaternary striped 64-vector codes (`m4` for `FourGolay_200b`).
    std::vector<std::uint8_t> codes_stripe_m4;
    /// Compact contiguous row-major refinement codes for Progressive presets:
    ///   - `ProgressiveTwoGolay`:   `[m2]`          (`1 * 3*(n_blk24_pad/2)` B/vec)
    ///   - `ProgressiveThreeGolay`: `[m2 || m3]`    (`2 * 3*(n_blk24_pad/2)` B/vec)
    ///   - `ProgressiveFourGolay`:  `[m2 || m3 || m4]` (`3 * 3*(n_blk24_pad/2)` B/vec)
    std::vector<std::uint8_t> codes_row_m2;

    /// Primary estimator metadata (padded to `num_blocks * 64` for branchless SIMD loads).
    std::vector<float> scales;       ///< Unbiased scale s = ||r||^2 / <r_rot, o_bar>.
    std::vector<float> c_est_raw;    ///< Precomputed s * <o_bar, c_rot> for factored alpha*.
    std::vector<float> bias_x_mu;    ///< Exact <x, mu>.
    std::vector<float> x_norm_sq;    ///< Exact ||x||^2.
    std::vector<float> res_norm;     ///< Exact ||x - mu||.
    std::vector<float> alignment_c;  ///< Exact cosine <r_rot/||r||, o_bar/||o_bar||>.
    std::vector<float> tan_theta;    ///< Exact tan(theta) = sqrt(1 - c^2) / c.

    /// Stage-2 metadata populated for `ProgressiveTwoGolay` (where primary holds Stage-1 m1!).
    std::vector<float> scales_s2;
    std::vector<float> c_est_raw_s2;
    std::vector<float> alignment_c_s2;
    std::vector<float> tan_theta_s2;
};

/// Encode a batch of `num_vectors` vectors around `mean_vec` using `rotator` + `preset`,
/// computing exact Theorem-2 factored cone metadata (`bias_x_mu`, `c_est_raw`) and exact
/// Theorem-1 Spherical-Wilson alignment/tangents (`alignment_c`, `tan_theta`).
[[nodiscard]] inline GolayLeechEncodedBatch encode_golay_leech_batch(
    std::span<const float> vectors,
    std::size_t num_vectors,
    std::span<const float> mean_vec,
    const Rotator& rotator,
    GolayLeechPreset preset = GolayLeechPreset::GolayG24_050b,
    bool preserve_m1_exact = false) {
    const std::size_t dims = rotator.dims();
    const std::size_t rot_dims = rotator.padded_dims();
    if (mean_vec.size() < dims) {
        throw std::invalid_argument("encode_golay_leech_batch: mean_vec shorter than dims");
    }
    if (vectors.size() < num_vectors * dims) {
        throw std::invalid_argument("encode_golay_leech_batch: vectors buffer too small");
    }

    GolayLeechEncodedBatch out{};
    out.preset = preset;
    out.num_vectors = num_vectors;
    out.dims = dims;
    out.rotated_dims = rot_dims;
    out.n_blk24 = golay_num_blocks24(rot_dims);
    out.n_blk24_pad = golay_padded_blocks24(rot_dims, preset);
    out.num_blocks = (num_vectors + kGolayBlockSize - 1u) / kGolayBlockSize;
    const std::size_t pad_n = out.num_blocks * kGolayBlockSize;
    const std::size_t n_pairs = out.n_blk24_pad / 2u;

    const std::size_t primary_bpv = golay_primary_bytes_per_vec(out.n_blk24_pad, preset);
    const std::size_t layer_row_bytes = n_pairs * 3u;
    const std::size_t layer_stripe_bytes = out.num_blocks * layer_row_bytes * kGolayBlockSize;
    out.codes_stripe.assign(out.num_blocks * primary_bpv * kGolayBlockSize, std::uint8_t{0});
    if (preset == GolayLeechPreset::TwoGolay_100b) {
        out.codes_stripe_m2.assign(layer_stripe_bytes, std::uint8_t{0});
    } else if (preset == GolayLeechPreset::ThreeGolay_150b) {
        out.codes_stripe_m2.assign(layer_stripe_bytes, std::uint8_t{0});
        out.codes_stripe_m3.assign(layer_stripe_bytes, std::uint8_t{0});
    } else if (preset == GolayLeechPreset::FourGolay_200b) {
        out.codes_stripe_m2.assign(layer_stripe_bytes, std::uint8_t{0});
        out.codes_stripe_m3.assign(layer_stripe_bytes, std::uint8_t{0});
        out.codes_stripe_m4.assign(layer_stripe_bytes, std::uint8_t{0});
    } else if (is_progressive_golay_preset(preset)) {
        const std::size_t extra_layers = golay_num_layers(preset) - 1u;
        out.codes_row_m2.assign(num_vectors * extra_layers * layer_row_bytes, std::uint8_t{0});
    }

    out.scales.assign(pad_n, 0.0f);
    out.c_est_raw.assign(pad_n, 0.0f);
    out.bias_x_mu.assign(pad_n, 0.0f);
    out.x_norm_sq.assign(pad_n, 0.0f);
    out.res_norm.assign(pad_n, 0.0f);
    out.alignment_c.assign(pad_n, 0.0f);
    out.tan_theta.assign(pad_n, 100.0f);

    if (is_progressive_golay_preset(preset)) {
        out.scales_s2.assign(pad_n, 0.0f);
        out.c_est_raw_s2.assign(pad_n, 0.0f);
        out.alignment_c_s2.assign(pad_n, 0.0f);
        out.tan_theta_s2.assign(pad_n, 100.0f);
    }

    const auto& tb = golay_tables();

    // Rotate mean_vec once and zero-pad to 24 * n_blk24_pad.
    const std::size_t d24_pad = out.n_blk24_pad * 24u;
    std::vector<float> mu_rot_raw(rot_dims, 0.0f);
    rotator.rotate_f32(mean_vec.subspan(0, dims), mu_rot_raw);
    std::vector<float> mu_rot(d24_pad, 0.0f);
    std::copy_n(mu_rot_raw.data(), rot_dims, mu_rot.data());

    std::vector<float> res_raw(dims, 0.0f);
    std::vector<float> r_rot_raw(rot_dims, 0.0f);
    std::vector<float> r_rot(d24_pad, 0.0f);

    std::vector<std::uint8_t> g8_buf(out.n_blk24_pad, 0);
    std::vector<std::uint16_t> m1_buf(out.n_blk24_pad, 0);
    std::vector<std::uint16_t> m2_buf(out.n_blk24_pad, 0);
    std::vector<std::uint16_t> m3_buf(out.n_blk24_pad, 0);
    std::vector<std::uint16_t> m4_buf(out.n_blk24_pad, 0);
    std::vector<std::uint8_t> spk_buf(out.n_blk24_pad, 0);

    for (std::size_t i = 0; i < num_vectors; ++i) {
        const float* x = vectors.data() + i * dims;
        double x_nsq = 0.0;
        double x_dot_mu = 0.0;
        double r_nsq = 0.0;
        for (std::size_t d = 0; d < dims; ++d) {
            const double xd = std::isfinite(x[d]) ? static_cast<double>(x[d]) : 0.0;
            const double md = std::isfinite(mean_vec[d]) ? static_cast<double>(mean_vec[d]) : 0.0;
            const double rd = xd - md;
            res_raw[d] = static_cast<float>(rd);
            x_nsq += xd * xd;
            x_dot_mu += xd * md;
            r_nsq += rd * rd;
        }
        const double r_norm = std::sqrt(r_nsq);
        out.bias_x_mu[i] = static_cast<float>(x_dot_mu);
        out.x_norm_sq[i] = static_cast<float>(x_nsq);
        out.res_norm[i] = static_cast<float>(r_norm);

        if (!(r_norm > 1e-12)) {
            out.scales[i] = 0.0f;
            out.c_est_raw[i] = 0.0f;
            out.alignment_c[i] = 1.0f;
            out.tan_theta[i] = 0.0f;
            if (is_progressive_golay_preset(preset)) {
                out.scales_s2[i] = 0.0f;
                out.c_est_raw_s2[i] = 0.0f;
                out.alignment_c_s2[i] = 1.0f;
                out.tan_theta_s2[i] = 0.0f;
            }
            continue;
        }

        rotator.rotate_f32(res_raw, r_rot_raw);
        std::fill(r_rot.begin(), r_rot.end(), 0.0f);
        std::copy_n(r_rot_raw.data(), rot_dims, r_rot.data());

        if (preset == GolayLeechPreset::GolayG8_033b) {
            double dot_ro = 0.0;
            double dot_mo = 0.0;
            for (std::size_t b = 0; b < out.n_blk24; ++b) {
                const float* rb = r_rot.data() + 24u * b;
                const float* mb = mu_rot.data() + 24u * b;
                const std::uint8_t m = encode_g8_block(rb);
                g8_buf[b] = m;
                const std::uint32_t cw = tb.g8_bits[m];
                for (std::size_t j = 0; j < 24u; ++j) {
                    const double sgn = ((cw >> j) & 1u) ? -1.0 : 1.0;
                    dot_ro += static_cast<double>(rb[j]) * sgn;
                    dot_mo += static_cast<double>(mb[j]) * sgn;
                }
            }
            pack_g8_into_stripe64(g8_buf, i, out.n_blk24_pad, out.codes_stripe);
            const double o_norm = std::sqrt(static_cast<double>(24u * out.n_blk24));
            const double c_align = (dot_ro > 1e-12) ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0) : 1e-6;
            const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
            out.scales[i] = static_cast<float>(sc);
            out.c_est_raw[i] = static_cast<float>(sc * dot_mo);
            out.alignment_c[i] = static_cast<float>(c_align);
            out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c_align));
        } else if (preset == GolayLeechPreset::GolayG24_050b) {
            std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
            double dot_ro = 0.0;
            double dot_mo = 0.0;
            for (std::size_t b = 0; b < out.n_blk24; ++b) {
                const float* rb = r_rot.data() + 24u * b;
                const float* mb = mu_rot.data() + 24u * b;
                const std::uint16_t m = encode_g24_sys_block(rb);
                m1_buf[b] = m;
                const std::uint32_t cw = tb.g24_bits[m];
                for (std::size_t j = 0; j < 24u; ++j) {
                    const double sgn = ((cw >> j) & 1u) ? -1.0 : 1.0;
                    dot_ro += static_cast<double>(rb[j]) * sgn;
                    dot_mo += static_cast<double>(mb[j]) * sgn;
                }
            }
            pack_g24_into_stripe64(m1_buf, i, out.n_blk24_pad, out.codes_stripe);
            const double o_norm = std::sqrt(static_cast<double>(24u * out.n_blk24));
            const double c_align = (dot_ro > 1e-12) ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0) : 1e-6;
            const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
            out.scales[i] = static_cast<float>(sc);
            out.c_est_raw[i] = static_cast<float>(sc * dot_mo);
            out.alignment_c[i] = static_cast<float>(c_align);
            out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c_align));
        } else if (preset == GolayLeechPreset::LeechShape3_075b) {
            std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
            std::fill(spk_buf.begin(), spk_buf.end(), std::uint8_t{0});
            double dot_ro = 0.0;
            double dot_mo = 0.0;
            for (std::size_t b = 0; b < out.n_blk24; ++b) {
                const float* rb = r_rot.data() + 24u * b;
                const float* mb = mu_rot.data() + 24u * b;
                const auto [m, ks] = encode_leech_shape3_block(rb);
                m1_buf[b] = m;
                spk_buf[b] = ks;
                const std::uint32_t cw = tb.g24_bits[m];
                const int k_idx = ks & 31;
                for (int j = 0; j < 24; ++j) {
                    const double sgn = ((cw >> j) & 1u) ? -1.0 : 1.0;
                    const double vj = (j == k_idx) ? (-3.0 * sgn) : sgn;
                    dot_ro += static_cast<double>(rb[j]) * vj;
                    dot_mo += static_cast<double>(mb[j]) * vj;
                }
            }
            pack_leech_shape3_into_stripe64(m1_buf, spk_buf, i, out.n_blk24_pad, out.codes_stripe);
            const double o_norm = std::sqrt(static_cast<double>(32u * out.n_blk24));
            const double c_align = (dot_ro > 1e-12) ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0) : 1e-6;
            const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
            out.scales[i] = static_cast<float>(sc);
            out.c_est_raw[i] = static_cast<float>(sc * dot_mo);
            out.alignment_c[i] = static_cast<float>(c_align);
            out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c_align));
        } else if (preset == GolayLeechPreset::TwoGolay_100b ||
                   preset == GolayLeechPreset::ProgressiveTwoGolay) {
            // TwoGolay_100b OR ProgressiveTwoGolay (exact integer codeword 3*c(m1) + 2*c(m2))
            std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
            std::fill(m2_buf.begin(), m2_buf.end(), std::uint16_t{0});
            const float alpha_blk = optimal_2xgolay_alpha(rot_dims, r_norm);
            double dot_r1 = 0.0;
            double dot_m1 = 0.0;
            double dot_r12 = 0.0;
            double dot_m12 = 0.0;
            std::uint64_t norm12_sq = 0;
            for (std::size_t b = 0; b < out.n_blk24; ++b) {
                const float* rb = r_rot.data() + 24u * b;
                const float* mb = mu_rot.data() + 24u * b;
                const auto [m1, m2] = encode_2xgolay_block(rb, alpha_blk, preserve_m1_exact);
                m1_buf[b] = m1;
                m2_buf[b] = m2;
                const std::uint32_t cw1 = tb.g24_bits[m1];
                const std::uint32_t cw2 = tb.g24_bits[m2];
                norm12_sq += twogolay_block_norm_sq(m1, m2);
                for (std::size_t j = 0; j < 24u; ++j) {
                    const double c1 = ((cw1 >> j) & 1u) ? -1.0 : 1.0;
                    const double c2 = ((cw2 >> j) & 1u) ? -1.0 : 1.0;
                    const double v12 = 3.0 * c1 + 2.0 * c2;
                    dot_r1 += static_cast<double>(rb[j]) * c1;
                    dot_m1 += static_cast<double>(mb[j]) * c1;
                    dot_r12 += static_cast<double>(rb[j]) * v12;
                    dot_m12 += static_cast<double>(mb[j]) * v12;
                }
            }
            pack_g24_into_stripe64(m1_buf, i, out.n_blk24_pad, out.codes_stripe);
            const double o12_norm = std::sqrt(static_cast<double>(norm12_sq));
            const double c12 = (dot_r12 > 1e-12 && o12_norm > 0.0)
                                   ? std::clamp(dot_r12 / (r_norm * o12_norm), 1e-6, 1.0)
                                   : 1e-6;
            const double sc12 = (dot_r12 > 1e-12) ? (r_nsq / dot_r12) : 0.0;

            if (preset == GolayLeechPreset::TwoGolay_100b) {
                pack_g24_into_stripe64(m2_buf, i, out.n_blk24_pad, out.codes_stripe_m2);
                out.scales[i] = static_cast<float>(sc12);
                out.c_est_raw[i] = static_cast<float>(sc12 * dot_m12);
                out.alignment_c[i] = static_cast<float>(c12);
                out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c12));
            } else {
                pack_g24_row(
                    m2_buf, out.n_blk24_pad,
                    std::span<std::uint8_t>(out.codes_row_m2.data() + i * layer_row_bytes, layer_row_bytes));
                const double o1_norm = std::sqrt(static_cast<double>(24u * out.n_blk24));
                const double c1 = (dot_r1 > 1e-12)
                                      ? std::clamp(dot_r1 / (r_norm * o1_norm), 1e-6, 1.0)
                                      : 1e-6;
                const double sc1 = (dot_r1 > 1e-12) ? (r_nsq / dot_r1) : 0.0;
                out.scales[i] = static_cast<float>(sc1);
                out.c_est_raw[i] = static_cast<float>(sc1 * dot_m1);
                out.alignment_c[i] = static_cast<float>(c1);
                out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c1));

                out.scales_s2[i] = static_cast<float>(sc12);
                out.c_est_raw_s2[i] = static_cast<float>(sc12 * dot_m12);
                out.alignment_c_s2[i] = static_cast<float>(c12);
                out.tan_theta_s2[i] = static_cast<float>(compute_tan_from_alignment(c12));
            }
        } else if (preset == GolayLeechPreset::ThreeGolay_150b ||
                   preset == GolayLeechPreset::ProgressiveThreeGolay) {
            // ThreeGolay_150b OR ProgressiveThreeGolay: v3 = 4*c(m1) + 3*c(m2) + 2*c(m3)
            std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
            std::fill(m2_buf.begin(), m2_buf.end(), std::uint16_t{0});
            std::fill(m3_buf.begin(), m3_buf.end(), std::uint16_t{0});
            const float alpha_blk = optimal_3xgolay_alpha(rot_dims, r_norm);
            double dot_r1 = 0.0, dot_m1 = 0.0;
            double dot_r3 = 0.0, dot_m3 = 0.0;
            std::uint64_t norm3_sq = 0;
            for (std::size_t b = 0; b < out.n_blk24; ++b) {
                const float* rb = r_rot.data() + 24u * b;
                const float* mb = mu_rot.data() + 24u * b;
                const auto ms = encode_3xgolay_block(rb, alpha_blk, preserve_m1_exact);
                m1_buf[b] = ms[0];
                m2_buf[b] = ms[1];
                m3_buf[b] = ms[2];
                const std::uint32_t cw1 = tb.g24_bits[ms[0]];
                const std::uint32_t cw2 = tb.g24_bits[ms[1]];
                const std::uint32_t cw3 = tb.g24_bits[ms[2]];
                norm3_sq += threegolay_block_norm_sq(ms[0], ms[1], ms[2]);
                for (std::size_t j = 0; j < 24u; ++j) {
                    const double c1 = ((cw1 >> j) & 1u) ? -1.0 : 1.0;
                    const double c2 = ((cw2 >> j) & 1u) ? -1.0 : 1.0;
                    const double c3 = ((cw3 >> j) & 1u) ? -1.0 : 1.0;
                    const double v3 = 4.0 * c1 + 3.0 * c2 + 2.0 * c3;
                    dot_r1 += static_cast<double>(rb[j]) * c1;
                    dot_m1 += static_cast<double>(mb[j]) * c1;
                    dot_r3 += static_cast<double>(rb[j]) * v3;
                    dot_m3 += static_cast<double>(mb[j]) * v3;
                }
            }
            pack_g24_into_stripe64(m1_buf, i, out.n_blk24_pad, out.codes_stripe);
            const double o3_norm = std::sqrt(static_cast<double>(norm3_sq));
            const double c3_al = (dot_r3 > 1e-12 && o3_norm > 0.0)
                                     ? std::clamp(dot_r3 / (r_norm * o3_norm), 1e-6, 1.0)
                                     : 1e-6;
            const double sc3 = (dot_r3 > 1e-12) ? (r_nsq / dot_r3) : 0.0;

            if (preset == GolayLeechPreset::ThreeGolay_150b) {
                pack_g24_into_stripe64(m2_buf, i, out.n_blk24_pad, out.codes_stripe_m2);
                pack_g24_into_stripe64(m3_buf, i, out.n_blk24_pad, out.codes_stripe_m3);
                out.scales[i] = static_cast<float>(sc3);
                out.c_est_raw[i] = static_cast<float>(sc3 * dot_m3);
                out.alignment_c[i] = static_cast<float>(c3_al);
                out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c3_al));
            } else {
                std::uint8_t* dst = out.codes_row_m2.data() + i * 2u * layer_row_bytes;
                pack_g24_row(m2_buf, out.n_blk24_pad, std::span<std::uint8_t>(dst, layer_row_bytes));
                pack_g24_row(m3_buf, out.n_blk24_pad, std::span<std::uint8_t>(dst + layer_row_bytes, layer_row_bytes));
                const double o1_norm = std::sqrt(static_cast<double>(24u * out.n_blk24));
                const double c1_al = (dot_r1 > 1e-12)
                                         ? std::clamp(dot_r1 / (r_norm * o1_norm), 1e-6, 1.0)
                                         : 1e-6;
                const double sc1 = (dot_r1 > 1e-12) ? (r_nsq / dot_r1) : 0.0;
                out.scales[i] = static_cast<float>(sc1);
                out.c_est_raw[i] = static_cast<float>(sc1 * dot_m1);
                out.alignment_c[i] = static_cast<float>(c1_al);
                out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c1_al));

                out.scales_s2[i] = static_cast<float>(sc3);
                out.c_est_raw_s2[i] = static_cast<float>(sc3 * dot_m3);
                out.alignment_c_s2[i] = static_cast<float>(c3_al);
                out.tan_theta_s2[i] = static_cast<float>(compute_tan_from_alignment(c3_al));
            }
        } else {
            // FourGolay_200b OR ProgressiveFourGolay: v4 = 8*c(m1) + 6*c(m2) + 4*c(m3) + 3*c(m4)
            std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
            std::fill(m2_buf.begin(), m2_buf.end(), std::uint16_t{0});
            std::fill(m3_buf.begin(), m3_buf.end(), std::uint16_t{0});
            std::fill(m4_buf.begin(), m4_buf.end(), std::uint16_t{0});
            const float alpha_blk = optimal_4xgolay_alpha(rot_dims, r_norm);
            double dot_r1 = 0.0, dot_m1 = 0.0;
            double dot_r4 = 0.0, dot_m4 = 0.0;
            std::uint64_t norm4_sq = 0;
            for (std::size_t b = 0; b < out.n_blk24; ++b) {
                const float* rb = r_rot.data() + 24u * b;
                const float* mb = mu_rot.data() + 24u * b;
                const auto ms = encode_4xgolay_block(rb, alpha_blk, preserve_m1_exact);
                m1_buf[b] = ms[0];
                m2_buf[b] = ms[1];
                m3_buf[b] = ms[2];
                m4_buf[b] = ms[3];
                const std::uint32_t cw1 = tb.g24_bits[ms[0]];
                const std::uint32_t cw2 = tb.g24_bits[ms[1]];
                const std::uint32_t cw3 = tb.g24_bits[ms[2]];
                const std::uint32_t cw4 = tb.g24_bits[ms[3]];
                norm4_sq += fourgolay_block_norm_sq(ms[0], ms[1], ms[2], ms[3]);
                for (std::size_t j = 0; j < 24u; ++j) {
                    const double c1 = ((cw1 >> j) & 1u) ? -1.0 : 1.0;
                    const double c2 = ((cw2 >> j) & 1u) ? -1.0 : 1.0;
                    const double c3 = ((cw3 >> j) & 1u) ? -1.0 : 1.0;
                    const double c4 = ((cw4 >> j) & 1u) ? -1.0 : 1.0;
                    const double v4 = 8.0 * c1 + 6.0 * c2 + 4.0 * c3 + 3.0 * c4;
                    dot_r1 += static_cast<double>(rb[j]) * c1;
                    dot_m1 += static_cast<double>(mb[j]) * c1;
                    dot_r4 += static_cast<double>(rb[j]) * v4;
                    dot_m4 += static_cast<double>(mb[j]) * v4;
                }
            }
            pack_g24_into_stripe64(m1_buf, i, out.n_blk24_pad, out.codes_stripe);
            const double o4_norm = std::sqrt(static_cast<double>(norm4_sq));
            const double c4_al = (dot_r4 > 1e-12 && o4_norm > 0.0)
                                     ? std::clamp(dot_r4 / (r_norm * o4_norm), 1e-6, 1.0)
                                     : 1e-6;
            const double sc4 = (dot_r4 > 1e-12) ? (r_nsq / dot_r4) : 0.0;

            if (preset == GolayLeechPreset::FourGolay_200b) {
                pack_g24_into_stripe64(m2_buf, i, out.n_blk24_pad, out.codes_stripe_m2);
                pack_g24_into_stripe64(m3_buf, i, out.n_blk24_pad, out.codes_stripe_m3);
                pack_g24_into_stripe64(m4_buf, i, out.n_blk24_pad, out.codes_stripe_m4);
                out.scales[i] = static_cast<float>(sc4);
                out.c_est_raw[i] = static_cast<float>(sc4 * dot_m4);
                out.alignment_c[i] = static_cast<float>(c4_al);
                out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c4_al));
            } else {
                std::uint8_t* dst = out.codes_row_m2.data() + i * 3u * layer_row_bytes;
                pack_g24_row(m2_buf, out.n_blk24_pad, std::span<std::uint8_t>(dst, layer_row_bytes));
                pack_g24_row(m3_buf, out.n_blk24_pad, std::span<std::uint8_t>(dst + layer_row_bytes, layer_row_bytes));
                pack_g24_row(m4_buf, out.n_blk24_pad, std::span<std::uint8_t>(dst + 2u * layer_row_bytes, layer_row_bytes));
                const double o1_norm = std::sqrt(static_cast<double>(24u * out.n_blk24));
                const double c1_al = (dot_r1 > 1e-12)
                                         ? std::clamp(dot_r1 / (r_norm * o1_norm), 1e-6, 1.0)
                                         : 1e-6;
                const double sc1 = (dot_r1 > 1e-12) ? (r_nsq / dot_r1) : 0.0;
                out.scales[i] = static_cast<float>(sc1);
                out.c_est_raw[i] = static_cast<float>(sc1 * dot_m1);
                out.alignment_c[i] = static_cast<float>(c1_al);
                out.tan_theta[i] = static_cast<float>(compute_tan_from_alignment(c1_al));

                out.scales_s2[i] = static_cast<float>(sc4);
                out.c_est_raw_s2[i] = static_cast<float>(sc4 * dot_m4);
                out.alignment_c_s2[i] = static_cast<float>(c4_al);
                out.tan_theta_s2[i] = static_cast<float>(compute_tan_from_alignment(c4_al));
            }
        }
    }

    return out;
}

/// Score all vectors in a `GolayLeechEncodedBatch` (primary slab; for `ProgressiveTwoGolay`,
/// returns Stage-1 `0.50b` estimates and raw `a1` sums if `out_raw_int != nullptr`).
inline void score_golay_leech_batch(
    const GolayLeechEncodedBatch& batch,
    std::span<const std::uint8_t> sex_lut,
    std::span<const std::uint8_t> spk_lut,
    float delta,
    float lo_total,
    float bias_scale,
    float query_bias,
    std::span<float> out_scores,
    std::span<std::int32_t> out_raw_int = {},
    bool force_scalar = false) {
    const std::size_t n = batch.num_vectors;
    if (out_scores.size() < n) {
        throw std::invalid_argument("score_golay_leech_batch: out_scores too small");
    }
    const std::size_t bpv = golay_primary_bytes_per_vec(batch.n_blk24_pad, batch.preset);
    const std::size_t m2_bpv = (batch.n_blk24_pad / 2u) * 3u;
    const double lo_eff =
        static_cast<double>(golay_primary_weight_sum(batch.preset)) * static_cast<double>(lo_total);

    alignas(64) std::int32_t raw64[64];
    for (std::size_t blk = 0; blk < batch.num_blocks; ++blk) {
        const std::uint8_t* p1 = batch.codes_stripe.data() + blk * bpv * kGolayBlockSize;
        if (batch.preset == GolayLeechPreset::GolayG8_033b) {
            if (force_scalar) {
                score_g8_block64_raw_scalar(p1, sex_lut.data(), batch.n_blk24_pad, raw64);
            } else {
                score_g8_block64_raw(p1, sex_lut.data(), batch.n_blk24_pad, raw64);
            }
        } else if (batch.preset == GolayLeechPreset::GolayG24_050b ||
                   is_progressive_golay_preset(batch.preset)) {
            if (force_scalar) {
                score_g24_block64_raw_scalar(p1, sex_lut.data(), batch.n_blk24_pad, raw64);
            } else {
                score_g24_block64_raw(p1, sex_lut.data(), batch.n_blk24_pad, raw64);
            }
        } else if (batch.preset == GolayLeechPreset::LeechShape3_075b) {
            if (force_scalar) {
                score_leech_shape3_block64_raw_scalar(
                    p1, sex_lut.data(), spk_lut.data(), batch.n_blk24_pad, raw64);
            } else {
                score_leech_shape3_block64_raw(
                    p1, sex_lut.data(), spk_lut.data(), batch.n_blk24_pad, raw64);
            }
        } else if (batch.preset == GolayLeechPreset::TwoGolay_100b) {
            const std::uint8_t* p2 =
                batch.codes_stripe_m2.data() + blk * m2_bpv * kGolayBlockSize;
            if (force_scalar) {
                score_2xgolay_block64_raw_scalar(
                    p1, p2, sex_lut.data(), batch.n_blk24_pad, raw64);
            } else {
                score_2xgolay_block64_raw(p1, p2, sex_lut.data(), batch.n_blk24_pad, raw64);
            }
        } else if (batch.preset == GolayLeechPreset::ThreeGolay_150b) {
            const std::size_t off = blk * m2_bpv * kGolayBlockSize;
            const std::uint8_t* p2 = batch.codes_stripe_m2.data() + off;
            const std::uint8_t* p3 = batch.codes_stripe_m3.data() + off;
            if (force_scalar) {
                score_3xgolay_block64_raw_scalar(
                    p1, p2, p3, sex_lut.data(), batch.n_blk24_pad, raw64);
            } else {
                score_3xgolay_block64_raw(p1, p2, p3, sex_lut.data(), batch.n_blk24_pad, raw64);
            }
        } else {
            const std::size_t off = blk * m2_bpv * kGolayBlockSize;
            const std::uint8_t* p2 = batch.codes_stripe_m2.data() + off;
            const std::uint8_t* p3 = batch.codes_stripe_m3.data() + off;
            const std::uint8_t* p4 = batch.codes_stripe_m4.data() + off;
            if (force_scalar) {
                score_4xgolay_block64_raw_scalar(
                    p1, p2, p3, p4, sex_lut.data(), batch.n_blk24_pad, raw64);
            } else {
                score_4xgolay_block64_raw(
                    p1, p2, p3, p4, sex_lut.data(), batch.n_blk24_pad, raw64);
            }
        }

        const std::size_t base = blk * kGolayBlockSize;
        const std::size_t lim = std::min(kGolayBlockSize, n - base);
        for (std::size_t l = 0; l < lim; ++l) {
            const std::size_t idx = base + l;
            if (!out_raw_int.empty()) out_raw_int[idx] = raw64[l];
            const double inner = static_cast<double>(delta) * static_cast<double>(raw64[l]) +
                                 static_cast<double>(lo_eff);
            out_scores[idx] = static_cast<float>(
                static_cast<double>(batch.scales[idx]) * inner +
                static_cast<double>(bias_scale) * static_cast<double>(batch.c_est_raw[idx]) +
                static_cast<double>(query_bias));
        }
    }
}

/// Progressive Stage-2 refinement for a single Stage-1 survivor `idx`:
/// reuses the EXACT SAME `sex_lut` and `raw_a1` from Stage 1, reads only `3*(n_blk24_pad/2)` B
/// of `codes_row_m2[idx]`, and returns the refined Stage-2 residual dot estimate
/// `s12 * (5 * lo_total + delta * (3*a1 + 2*a2)) - alpha * c12_est_raw`.
[[nodiscard]] inline double score_progressive_2xgolay_stage2_candidate(
    const GolayLeechEncodedBatch& batch,
    std::size_t idx,
    std::int32_t raw_a1,
    std::span<const std::uint8_t> sex_lut,
    double delta,
    double lo_total,
    double alpha) noexcept {
    const std::size_t row_bytes = (batch.n_blk24_pad / 2u) * 3u;
    const std::uint8_t* row_m2 = batch.codes_row_m2.data() + idx * row_bytes;
    const std::int32_t raw_a2 = score_g24_row_raw(row_m2, sex_lut.data(), batch.n_blk24_pad);
    const std::int32_t raw_a12 = 3 * raw_a1 + 2 * raw_a2;
    const double delta_d = static_cast<double>(static_cast<float>(delta));
    const double lo_eff = 5.0 * static_cast<double>(static_cast<float>(lo_total));
    const double bias_d = static_cast<double>(static_cast<float>(-alpha));
    const double inner12 = delta_d * static_cast<double>(raw_a12) + lo_eff;
    return static_cast<double>(batch.scales_s2[idx]) * inner12 +
           bias_d * static_cast<double>(batch.c_est_raw_s2[idx]);
}

/// Progressive Stage-2 refinement for `ProgressiveThreeGolay` (`0.50b -> 1.50b`):
/// reuses `sex_lut` and `raw_a1`, reads contiguous `[m2 || m3]` (`2 * row_bytes`),
/// and computes `s3 * (9 * lo_total + delta * (4*a1 + 3*a2 + 2*a3)) - alpha * c3_est_raw`.
[[nodiscard]] inline double score_progressive_3xgolay_stage2_candidate(
    const GolayLeechEncodedBatch& batch,
    std::size_t idx,
    std::int32_t raw_a1,
    std::span<const std::uint8_t> sex_lut,
    double delta,
    double lo_total,
    double alpha) noexcept {
    const std::size_t row_bytes = (batch.n_blk24_pad / 2u) * 3u;
    const std::uint8_t* row_extra = batch.codes_row_m2.data() + idx * 2u * row_bytes;
    const std::int32_t raw_23 = score_g24_row2_weighted_raw(
        row_extra, row_extra + row_bytes, 3, 2, sex_lut.data(), batch.n_blk24_pad);
    const std::int32_t raw_a123 = 4 * raw_a1 + raw_23;
    const double delta_d = static_cast<double>(static_cast<float>(delta));
    const double lo_eff = 9.0 * static_cast<double>(static_cast<float>(lo_total));
    const double bias_d = static_cast<double>(static_cast<float>(-alpha));
    const double inner = delta_d * static_cast<double>(raw_a123) + lo_eff;
    return static_cast<double>(batch.scales_s2[idx]) * inner +
           bias_d * static_cast<double>(batch.c_est_raw_s2[idx]);
}

/// Progressive Stage-2 refinement for `ProgressiveFourGolay` (`0.50b -> 2.00b`):
/// reuses `sex_lut` and `raw_a1`, reads contiguous `[m2 || m3 || m4]` (`3 * row_bytes`),
/// and computes `s4 * (21 * lo_total + delta * (8*a1 + 6*a2 + 4*a3 + 3*a4)) - alpha * c4_est_raw`.
[[nodiscard]] inline double score_progressive_4xgolay_stage2_candidate(
    const GolayLeechEncodedBatch& batch,
    std::size_t idx,
    std::int32_t raw_a1,
    std::span<const std::uint8_t> sex_lut,
    double delta,
    double lo_total,
    double alpha) noexcept {
    const std::size_t row_bytes = (batch.n_blk24_pad / 2u) * 3u;
    const std::uint8_t* row_extra = batch.codes_row_m2.data() + idx * 3u * row_bytes;
    const std::int32_t raw_234 = score_g24_row3_weighted_raw(
        row_extra, row_extra + row_bytes, row_extra + 2u * row_bytes,
        6, 4, 3, sex_lut.data(), batch.n_blk24_pad);
    const std::int32_t raw_a1234 = 8 * raw_a1 + raw_234;
    const double delta_d = static_cast<double>(static_cast<float>(delta));
    const double lo_eff = 21.0 * static_cast<double>(static_cast<float>(lo_total));
    const double bias_d = static_cast<double>(static_cast<float>(-alpha));
    const double inner = delta_d * static_cast<double>(raw_a1234) + lo_eff;
    return static_cast<double>(batch.scales_s2[idx]) * inner +
           bias_d * static_cast<double>(batch.c_est_raw_s2[idx]);
}

/// Generic Progressive Stage-2 dispatcher (`ProgressiveTwoGolay`, `ProgressiveThreeGolay`,
/// `ProgressiveFourGolay`) returning exact `float` matching `score_golay_leech_batch`.
[[nodiscard]] inline double score_progressive_golay_stage2_candidate(
    const GolayLeechEncodedBatch& batch,
    std::size_t idx,
    std::int32_t raw_a1,
    std::span<const std::uint8_t> sex_lut,
    double delta,
    double lo_total,
    double alpha) noexcept {
    if (batch.preset == GolayLeechPreset::ProgressiveThreeGolay) {
        return score_progressive_3xgolay_stage2_candidate(
            batch, idx, raw_a1, sex_lut, delta, lo_total, alpha);
    }
    if (batch.preset == GolayLeechPreset::ProgressiveFourGolay) {
        return score_progressive_4xgolay_stage2_candidate(
            batch, idx, raw_a1, sex_lut, delta, lo_total, alpha);
    }
    return score_progressive_2xgolay_stage2_candidate(
        batch, idx, raw_a1, sex_lut, delta, lo_total, alpha);
}

} // namespace cone_rabitq

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
