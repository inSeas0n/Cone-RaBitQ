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
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "cone_rabitq/core.hpp"
#include "cone_rabitq/spherescan_codebooks.hpp"

#if (defined(__AVX512VBMI__) && defined(__AVX512VL__)) || \
    (defined(_MSC_VER) && defined(__AVX512F__) && defined(__AVX512BW__))
#define CONE_RABITQ_HAS_AVX512_VBMI 1
#else
#define CONE_RABITQ_HAS_AVX512_VBMI 0
#endif

// Enforce zero FMA contraction across MSVC, GCC, and Clang so FastScan & SphereScan
// float32 epilogues remain 0.0-ULP bit-exact with scalar/WASM even without -ffp-contract=off.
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

/// Metadata returned when building an L1-resident 6-bit nibble lookup table (`LUT6`).
struct Lut6Meta {
    float delta = 0.0f;
    float lo_total = 0.0f;    ///< num_groups * (-hi)
    float eta_lut_max = 0.0f; ///< Worst-case deterministic LUT quantization error <= 0.5 * delta * num_groups.
    bool is_zero = true;
};

/// Report highest compiled SIMD backend for FastScan scoring.
[[nodiscard]] constexpr std::string_view active_simd_backend() noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

/// Pack a single vector's 4-dim nibbles into the 32-vector interleaved FastScan block layout.
/// `blocks` layout: num_blocks * num_groups * 16 bytes.
/// Inside block `blk`, group `g`, lane `l in [0..15]`:
///   low nibble  = vector `blk*32 + l`
///   high nibble = vector `blk*32 + 16 + l`.
inline void pack_nibbles_into_block(
    std::span<const std::uint8_t> nibbles,
    std::size_t vec_index,
    std::size_t num_groups,
    std::span<std::uint8_t> blocks) {
    const std::size_t blk = vec_index >> 5;
    const std::size_t in_blk = vec_index & 31u;
    const std::size_t lane = in_blk & 15u;
    const bool is_high = in_blk >= 16u;
    const std::size_t block_bytes = num_groups * 16u;
    const std::size_t block_base = blk * block_bytes;

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t idx = block_base + (g << 4) + lane;
        const std::uint8_t nib = nibbles[g] & 0x0Fu;
        if (is_high) {
            blocks[idx] = static_cast<std::uint8_t>((blocks[idx] & 0x0Fu) | (nib << 4));
        } else {
            blocks[idx] = static_cast<std::uint8_t>((blocks[idx] & 0xF0u) | nib);
        }
    }
}

/// Build symmetric 6-bit LUT6 (`[0..63]`, 16 bytes/group) from a rotated Float64 query vector.
/// Matches Hippo's `buildRaBitQLut6Into` bit-for-bit across all dimensions (D multiple of 4).
[[nodiscard]] inline Lut6Meta build_lut6(
    std::span<const double> q_rot,
    std::span<std::uint8_t> lut_out) {
    if (q_rot.size() % kGroupDims != 0) {
        throw std::invalid_argument("build_lut6 requires q_rot length to be a multiple of 4.");
    }
    const std::size_t num_groups = q_rot.size() / kGroupDims;
    if (lut_out.size() < num_groups * 16u) {
        throw std::invalid_argument("LUT6 output buffer too small.");
    }

    double hi = 0.0;
    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t b = g << 2;
        const double g_max =
            (std::abs(q_rot[b]) + std::abs(q_rot[b + 1])) +
            (std::abs(q_rot[b + 2]) + std::abs(q_rot[b + 3]));
        if (g_max > hi) hi = g_max;
    }

    if (!std::isfinite(hi) || hi <= 1e-30) {
        std::fill_n(lut_out.begin(), num_groups * 16u, std::uint8_t{0});
        return Lut6Meta{0.0f, 0.0f, 0.0f, true};
    }

    const double lo = -hi;
    const double delta = (hi - lo) / 63.0;
    const double inv_delta = 1.0 / delta;

    // Match JS Math.round(x) = floor(x + 0.5) for non-negative x in [0, 63].
    auto round_u8_63 = [](double v) noexcept -> std::uint8_t {
        const double r = std::floor(v + 0.5);
        if (r <= 0.0) return 0u;
        if (r >= 63.0) return 63u;
        return static_cast<std::uint8_t>(r);
    };

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t qb = g << 2;
        const double a = q_rot[qb];
        const double b = q_rot[qb + 1];
        const double c = q_rot[qb + 2];
        const double d = q_rot[qb + 3];
        const double ab0 = -a - b;
        const double ab1 = a - b;
        const double ab2 = -a + b;
        const double ab3 = a + b;
        const double cd0 = -c - d - lo;
        const double cd1 = c - d - lo;
        const double cd2 = -c + d - lo;
        const double cd3 = c + d - lo;

        const std::size_t lb = g << 4;
        lut_out[lb + 0] = round_u8_63((ab0 + cd0) * inv_delta);
        lut_out[lb + 1] = round_u8_63((ab1 + cd0) * inv_delta);
        lut_out[lb + 2] = round_u8_63((ab2 + cd0) * inv_delta);
        lut_out[lb + 3] = round_u8_63((ab3 + cd0) * inv_delta);
        lut_out[lb + 4] = round_u8_63((ab0 + cd1) * inv_delta);
        lut_out[lb + 5] = round_u8_63((ab1 + cd1) * inv_delta);
        lut_out[lb + 6] = round_u8_63((ab2 + cd1) * inv_delta);
        lut_out[lb + 7] = round_u8_63((ab3 + cd1) * inv_delta);
        lut_out[lb + 8] = round_u8_63((ab0 + cd2) * inv_delta);
        lut_out[lb + 9] = round_u8_63((ab1 + cd2) * inv_delta);
        lut_out[lb + 10] = round_u8_63((ab2 + cd2) * inv_delta);
        lut_out[lb + 11] = round_u8_63((ab3 + cd2) * inv_delta);
        lut_out[lb + 12] = round_u8_63((ab0 + cd3) * inv_delta);
        lut_out[lb + 13] = round_u8_63((ab1 + cd3) * inv_delta);
        lut_out[lb + 14] = round_u8_63((ab2 + cd3) * inv_delta);
        lut_out[lb + 15] = round_u8_63((ab3 + cd3) * inv_delta);
    }

    return Lut6Meta{
        static_cast<float>(delta),
        static_cast<float>(static_cast<double>(num_groups) * lo),
        static_cast<float>(0.5 * delta * static_cast<double>(num_groups)),
        false,
    };
}

/// Exact IEEE-754 float32 scalar reference for 32-vector block LUT6 FastScan.
/// Overflow-free for arbitrary dimensions via uint32 accumulation.
inline void score_blocks_scalar(
    std::size_t num_blocks,
    std::size_t num_groups,
    const std::uint8_t* blocks,
    const std::uint8_t* lut,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float lo_total,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
    const std::size_t block_bytes = num_groups * 16u;
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        const std::uint8_t* b_ptr = blocks + blk * block_bytes;
        const std::size_t vec_base = blk * kBlockSize;
        for (std::size_t lane = 0; lane < 16u; ++lane) {
            std::uint32_t sum_lo = 0;
            std::uint32_t sum_hi = 0;
            for (std::size_t g = 0; g < num_groups; ++g) {
                const std::uint8_t packed = b_ptr[(g << 4) + lane];
                const std::size_t l_base = g << 4;
                sum_lo += lut[l_base + (packed & 0x0Fu)];
                sum_hi += lut[l_base + (packed >> 4)];
            }
            const std::size_t lo_idx = vec_base + lane;
            const std::size_t hi_idx = vec_base + 16u + lane;
            const float inner_lo = (delta * static_cast<float>(sum_lo)) + lo_total;
            const float inner_hi = (delta * static_cast<float>(sum_hi)) + lo_total;
            const float doc_bias_lo = bias_scale * biases[lo_idx];
            const float doc_bias_hi = bias_scale * biases[hi_idx];
            out[lo_idx] = ((scales[lo_idx] * inner_lo) + doc_bias_lo) + query_bias;
            out[hi_idx] = ((scales[hi_idx] * inner_hi) + doc_bias_hi) + query_bias;
        }
    }
}

#if defined(__AVX2__)
/// AVX2 FastScan LUT6 kernel using unsigned u16 widening (overflow-free up to D = 4096,
/// i.e., num_groups <= 1024 -> max sum = 1024 * 63 = 64,512 <= 65,535).
/// Exact IEEE-754 float32 epilogue matches `score_blocks_scalar` bit-for-bit (`max_abs_err == 0.0`).
inline void score_blocks_avx2(
    std::size_t num_blocks,
    std::size_t num_groups,
    const std::uint8_t* blocks,
    const std::uint8_t* lut,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float lo_total,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
    // Unsigned u16 fits up to 1024 groups (D = 4096, max sum = 64,512 <= 65,535).
    if (num_groups > 1024u) {
        score_blocks_scalar(
            num_blocks, num_groups, blocks, lut, scales, biases, out,
            delta, lo_total, query_bias, bias_scale);
        return;
    }

    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
    const __m256i mask_0f_256 = _mm256_set1_epi8(0x0F);
    const __m256 v_delta = _mm256_set1_ps(delta);
    const __m256 v_lo_total = _mm256_set1_ps(lo_total);
    const __m256 v_qbias = _mm256_set1_ps(query_bias);
    const __m256 v_bscale = _mm256_set1_ps(bias_scale);
    const std::size_t block_bytes = num_groups * 16u;

    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        const std::uint8_t* b_ptr = blocks + blk * block_bytes;
        const std::size_t vec_base = blk * kBlockSize;

        // 256-bit unsigned u16 accumulators:
        // acc_lo holds u16 sums for lanes [0..15] (16 lanes x u16 = 256 bits)
        // acc_hi holds u16 sums for lanes [16..31] (16 lanes x u16 = 256 bits)
        __m256i acc_lo = _mm256_setzero_si256();
        __m256i acc_hi = _mm256_setzero_si256();

        std::size_t g = 0;
        // Super-groups of 4 groups: 2 groups per 256-bit load, 4*63=252 <= 255 in u8!
        for (; g + 3u < num_groups; g += 4u) {
            const __m256i c01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + (g << 4)));
            const __m256i l01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + (g << 4)));
            const __m256i c23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_ptr + ((g + 2u) << 4)));
            const __m256i l23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + ((g + 2u) << 4)));

            const __m256i lo_01 = _mm256_shuffle_epi8(l01, _mm256_and_si256(c01, mask_0f_256));
            const __m256i lo_23 = _mm256_shuffle_epi8(l23, _mm256_and_si256(c23, mask_0f_256));
            const __m256i lo_pair = _mm256_add_epi8(lo_01, lo_23); // <= 126 per byte

            const __m256i hi_01 = _mm256_shuffle_epi8(
                l01, _mm256_and_si256(_mm256_srli_epi16(c01, 4), mask_0f_256));
            const __m256i hi_23 = _mm256_shuffle_epi8(
                l23, _mm256_and_si256(_mm256_srli_epi16(c23, 4), mask_0f_256));
            const __m256i hi_pair = _mm256_add_epi8(hi_01, hi_23); // <= 126 per byte

            // Sum low 128-bit lane (g, g+2) and high 128-bit lane (g+1, g+3) in u8 (<= 252), then widen u8->u16.
            const __m128i lo_sum8 = _mm_add_epi8(
                _mm256_castsi256_si128(lo_pair), _mm256_extracti128_si256(lo_pair, 1));
            const __m128i hi_sum8 = _mm_add_epi8(
                _mm256_castsi256_si128(hi_pair), _mm256_extracti128_si256(hi_pair, 1));

            acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(lo_sum8));
            acc_hi = _mm256_add_epi16(acc_hi, _mm256_cvtepu8_epi16(hi_sum8));
        }

        // Handle remaining 0..3 tail groups.
        for (; g < num_groups; ++g) {
            const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_ptr + (g << 4)));
            const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + (g << 4)));
            const __m128i lo_g = _mm_shuffle_epi8(l, _mm_and_si128(c, mask_0f_128));
            const __m128i hi_g = _mm_shuffle_epi8(
                l, _mm_and_si128(_mm_srli_epi16(c, 4), mask_0f_128));
            acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(lo_g));
            acc_hi = _mm256_add_epi16(acc_hi, _mm256_cvtepu8_epi16(hi_g));
        }

        // Epilogue: 4 x 8 float32 scores using unsigned u16 -> u32 -> f32 and non-FMA IEEE-754 ops.
        auto epilogue8 = [&](__m128i u16_8, std::size_t off) noexcept {
            const __m256i i32_8 = _mm256_cvtepu16_epi32(u16_8);
            const __m256 f_sum = _mm256_cvtepi32_ps(i32_8);
            const __m256 inner = _mm256_add_ps(_mm256_mul_ps(v_delta, f_sum), v_lo_total);
            const __m256 s = _mm256_loadu_ps(scales + vec_base + off);
            const __m256 b = _mm256_loadu_ps(biases + vec_base + off);
            const __m256 scaled = _mm256_mul_ps(s, inner);
            const __m256 doc_b = _mm256_mul_ps(v_bscale, b);
            const __m256 res = _mm256_add_ps(_mm256_add_ps(scaled, doc_b), v_qbias);
            _mm256_storeu_ps(out + vec_base + off, res);
        };

        epilogue8(_mm256_castsi256_si128(acc_lo), 0u);
        epilogue8(_mm256_extracti128_si256(acc_lo, 1), 8u);
        epilogue8(_mm256_castsi256_si128(acc_hi), 16u);
        epilogue8(_mm256_extracti128_si256(acc_hi, 1), 24u);
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
namespace detail {

/// Compute unsigned u16 FastScan LUT6 sums for a single 32-vector block in registers
/// (`acc_lo` = lanes 0..15, `acc_hi` = lanes 16..31). Requires `num_groups <= 1024`.
inline void score_block32_lut6_raw_avx512(
    const std::uint8_t* __restrict b_ptr,
    const std::uint8_t* __restrict lut,
    std::size_t num_groups,
    __m256i& acc_lo,
    __m256i& acc_hi) noexcept {
    const __m512i mask_0f_512 = _mm512_set1_epi8(0x0F);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
    acc_lo = _mm256_setzero_si256();
    acc_hi = _mm256_setzero_si256();

    std::size_t g = 0;
    for (; g + 3u < num_groups; g += 4u) {
        const __m512i c = _mm512_loadu_si512(b_ptr + (g << 4));
        const __m512i l = _mm512_loadu_si512(lut + (g << 4));

        const __m512i lo_4 = _mm512_shuffle_epi8(l, _mm512_and_si512(c, mask_0f_512));
        const __m512i hi_4 = _mm512_shuffle_epi8(
            l, _mm512_and_si512(_mm512_srli_epi16(c, 4), mask_0f_512));

        // Reduce 4 x 128-bit lanes into one 128-bit u8 vector (4 * 63 = 252 <= 255).
        const __m256i lo_2 = _mm256_add_epi8(
            _mm512_castsi512_si256(lo_4), _mm512_extracti64x4_epi64(lo_4, 1));
        const __m128i lo_sum8 = _mm_add_epi8(
            _mm256_castsi256_si128(lo_2), _mm256_extracti128_si256(lo_2, 1));

        const __m256i hi_2 = _mm256_add_epi8(
            _mm512_castsi512_si256(hi_4), _mm512_extracti64x4_epi64(hi_4, 1));
        const __m128i hi_sum8 = _mm_add_epi8(
            _mm256_castsi256_si128(hi_2), _mm256_extracti128_si256(hi_2, 1));

        acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(lo_sum8));
        acc_hi = _mm256_add_epi16(acc_hi, _mm256_cvtepu8_epi16(hi_sum8));
    }

    for (; g < num_groups; ++g) {
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_ptr + (g << 4)));
        const __m128i l = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + (g << 4)));
        const __m128i lo_g = _mm_shuffle_epi8(l, _mm_and_si128(c, mask_0f_128));
        const __m128i hi_g = _mm_shuffle_epi8(
            l, _mm_and_si128(_mm_srli_epi16(c, 4), mask_0f_128));
        acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(lo_g));
        acc_hi = _mm256_add_epi16(acc_hi, _mm256_cvtepu8_epi16(hi_g));
    }
}

} // namespace detail

/// AVX-512 FastScan LUT6 kernel: processes 4 groups per ZMM load (`_mm512_shuffle_epi8`),
/// widens into unsigned u16 accumulators (overflow-free up to D = 4096), and computes exact
/// IEEE-754 float32 epilogue (`max_abs_err == 0.0` vs. scalar reference).
inline void score_blocks_avx512(
    std::size_t num_blocks,
    std::size_t num_groups,
    const std::uint8_t* blocks,
    const std::uint8_t* lut,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float lo_total,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
    if (num_groups > 1024u) {
        score_blocks_scalar(
            num_blocks, num_groups, blocks, lut, scales, biases, out,
            delta, lo_total, query_bias, bias_scale);
        return;
    }

    const __m512 v_delta = _mm512_set1_ps(delta);
    const __m512 v_lo_total = _mm512_set1_ps(lo_total);
    const __m512 v_qbias = _mm512_set1_ps(query_bias);
    const __m512 v_bscale = _mm512_set1_ps(bias_scale);
    const std::size_t block_bytes = num_groups * 16u;

    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        const std::uint8_t* b_ptr = blocks + blk * block_bytes;
        if (blk + 1u < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(b_ptr + block_bytes), _MM_HINT_T0);
        }
        const std::size_t vec_base = blk * kBlockSize;

        __m256i acc_lo;
        __m256i acc_hi;
        detail::score_block32_lut6_raw_avx512(b_ptr, lut, num_groups, acc_lo, acc_hi);

        // Epilogue: 2 x 16 float32 scores using unsigned u16 -> u32 -> f32 and non-FMA IEEE-754 ops.
        auto epilogue16 = [&](__m256i u16_16, std::size_t off) noexcept {
            const __m512i i32_16 = _mm512_cvtepu16_epi32(u16_16);
            const __m512 f_sum = _mm512_cvtepi32_ps(i32_16);
            const __m512 inner = _mm512_add_ps(_mm512_mul_ps(v_delta, f_sum), v_lo_total);
            const __m512 s = _mm512_loadu_ps(scales + vec_base + off);
            const __m512 b = _mm512_loadu_ps(biases + vec_base + off);
            const __m512 scaled = _mm512_mul_ps(s, inner);
            const __m512 doc_b = _mm512_mul_ps(v_bscale, b);
            const __m512 res = _mm512_add_ps(_mm512_add_ps(scaled, doc_b), v_qbias);
            _mm512_storeu_ps(out + vec_base + off, res);
        };

        epilogue16(acc_lo, 0u);
        epilogue16(acc_hi, 16u);
    }
}
#endif

/// Dispatch LUT6 FastScan to the highest compiled SIMD backend (`AVX-512` -> `AVX2` -> `scalar`).
inline void score_blocks(
    std::size_t num_blocks,
    std::size_t num_groups,
    const std::uint8_t* blocks,
    const std::uint8_t* lut,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float lo_total,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    score_blocks_avx512(
        num_blocks, num_groups, blocks, lut, scales, biases, out,
        delta, lo_total, query_bias, bias_scale);
#elif defined(__AVX2__)
    score_blocks_avx2(
        num_blocks, num_groups, blocks, lut, scales, biases, out,
        delta, lo_total, query_bias, bias_scale);
#else
    score_blocks_scalar(
        num_blocks, num_groups, blocks, lut, scales, biases, out,
        delta, lo_total, query_bias, bias_scale);
#endif
}

/// Progressive 1+1 Plane-1 candidate refinement reusing the ALREADY-BUILT L1 `lut` buffer
/// and Stage-1 scores `cand_s1`. Matches Hippo's `scorePlane1CandidatesScalar` bit-for-bit.
inline void score_plane1_candidates(
    std::size_t cand_count,
    const std::int32_t* cand_indices,
    const float* cand_s1,
    std::size_t num_groups,
    const std::uint8_t* plane1,
    const std::uint8_t* lut,
    const float* scales1,
    const float* scales2,
    const float* biases,
    float* out,
    float delta,
    float lo_total,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
    const std::size_t row_bytes = num_groups / 2u;
    for (std::size_t c = 0; c < cand_count; ++c) {
        const std::int32_t idx = cand_indices[c];
        const float s1 = scales1[idx];
        const float s2 = scales2[idx];
        const float doc_bias = bias_scale * biases[idx];
        if (s1 == 0.0f || s2 == 0.0f) {
            out[c] = doc_bias + query_bias;
            continue;
        }
        const std::uint8_t* p_ptr = plane1 + static_cast<std::size_t>(idx) * row_bytes;
        std::uint32_t sum1 = 0;
        for (std::size_t p = 0; p < row_bytes; ++p) {
            const std::uint8_t byte = p_ptr[p];
            const std::size_t l_base = p << 5; // (2 * p) * 16
            sum1 += lut[l_base + (byte & 0x0Fu)] + lut[l_base + 16u + (byte >> 4)];
        }
        const float inner1 = (delta * static_cast<float>(sum1)) + lo_total;
        const float inner0 = ((cand_s1[c] - query_bias) - doc_bias) / s1;
        const float inner2 = (2.0f * inner0) + inner1;
        out[c] = ((s2 * inner2) + doc_bias) + query_bias;
    }
}

// ============================================================================
// SphereScan Zero-Decomposition-Loss Antipodal FastScan (64-vector blocks)
//   - 0.500 bpd (16D, 128 antipodal lines = 256 codewords, 1 byte / 16D block)
//   - 1.000 bpd (8D,  128 antipodal lines = 256 codewords, 1 byte / 8D block)
//   - AVX-512 VBMI: ONE VPERMI2B (bits [6:0]) + bit-7 mask_sub_epi8!
//   - Signed7Bit ([-63, +63], 127 levels = 2x LUT6) pairs 2 subspaces in int8
//     before int16 widening (33% fewer SIMD ops, overflow-free up to any D!).
// ============================================================================

/// SphereScan FastScan block geometry: 64 vectors per block (exact 64B cache line per subspace)
/// and 32 vectors per block (exact 1:1 fit for M0=32 HNSW neighbor lists).
inline constexpr std::size_t kSphereScanBlockSize = 64;
inline constexpr std::size_t kSphereScanBlockSize32 = 32;

/// Symmetric signed LUT quantization level bound for SphereScan.
enum class SphereScanLutPrecision : std::uint8_t {
    /// Symmetric [-63, +63] (127 levels = 2x finer than LUT6): enables pairwise int8 pre-summation
    /// before int16 widening ([-126, +126] fits in int8 with zero overflow!).
    Signed7Bit = 63,
    /// Full symmetric [-127, +127] (255 levels): highest LUT precision, chunk-flushed to int32 every 256 groups.
    Signed8Bit = 127,
};

/// Metadata returned when building a symmetric signed int8 SphereScan LUT (`[num_subspaces * 128]` bytes).
struct SphereScanLutMeta {
    float delta = 0.0f;           ///< Scale factor: dot_approx = delta * sum_g sgn_g * lut[g][line_g].
    float eta_lut_max = 0.0f;     ///< Deterministic worst-case LUT error <= 0.5 * delta * num_subspaces.
    std::size_t num_subspaces = 0;
    std::size_t num_lines = 128;
    std::uint8_t max_q = 63;
    bool is_zero = true;
};

/// Pack a single vector's SphereScan 1-byte codes into 64-vector cache-line-aligned FastScan blocks.
/// `blocks` layout: `num_blocks * num_subspaces * 64` bytes; inside block `blk`, subspace `g`,
/// byte `lane in [0..63]` holds vector `blk * 64 + lane`.
inline void pack_spherescan_codes_into_block64(
    std::span<const std::uint8_t> codes,
    std::size_t vec_index,
    std::size_t num_subspaces,
    std::span<std::uint8_t> blocks) {
    if (codes.size() < num_subspaces) {
        throw std::invalid_argument("SphereScan code span shorter than num_subspaces.");
    }
    const std::size_t blk = vec_index >> 6;
    const std::size_t lane = vec_index & 63u;
    const std::size_t block_bytes = num_subspaces * kSphereScanBlockSize;
    const std::size_t base = blk * block_bytes;
    if (base + block_bytes > blocks.size()) {
        throw std::invalid_argument("SphereScan blocks buffer too small.");
    }
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        blocks[base + (g << 6) + lane] = codes[g];
    }
}

/// Pack a single vector's SphereScan 1-byte codes into 32-vector FastScan blocks
/// (exact 1:1 fit for M0=32 HNSW neighbor lists; layout `num_blocks * num_subspaces * 32` bytes).
inline void pack_spherescan_codes_into_block32(
    std::span<const std::uint8_t> codes,
    std::size_t vec_index,
    std::size_t num_subspaces,
    std::span<std::uint8_t> blocks) {
    if (codes.size() < num_subspaces) {
        throw std::invalid_argument("SphereScan code span shorter than num_subspaces.");
    }
    const std::size_t blk = vec_index >> 5;
    const std::size_t lane = vec_index & 31u;
    const std::size_t block_bytes = num_subspaces * kSphereScanBlockSize32;
    const std::size_t base = blk * block_bytes;
    if (base + block_bytes > blocks.size()) {
        throw std::invalid_argument("SphereScan block32 buffer too small.");
    }
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        blocks[base + (g << 5) + lane] = codes[g];
    }
}

namespace detail {

/// Per-thread reusable 64-byte-aligned float scratch buffer for `build_spherescan_lut`,
/// eliminating per-query `malloc`/`memset`/`free` at all dimensions (`D = 768..65536`).
inline float* tls_spherescan_raw_buf(std::size_t count) {
    thread_local std::vector<float> storage;
    const std::size_t need = count + 16u;
    if (storage.size() < need) {
        storage.resize(need);
    }
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(storage.data());
    const std::uintptr_t aligned = (addr + 63u) & ~std::uintptr_t{63u};
    return reinterpret_cast<float*>(aligned);
}

} // namespace detail

/// Build symmetric signed int8 SphereScan LUT (`[num_subspaces * 128]` bytes) from a rotated query.
/// Zero per-query heap allocation across ALL dimensions (4 KiB stack fast path + 64B-aligned TLS
/// workspace above), zero-multiply 8-coset Kerdock FWHT16 when `cb.use_kerdock_nr16_fwht` is true,
/// in-register `max_abs` fusion, and fully vectorized AVX-512 / AVX2 quantization.
[[nodiscard]] inline SphereScanLutMeta build_spherescan_lut(
    std::span<const float> q_rot,
    const SphereScanCodebookView& cb,
    std::span<std::int8_t> lut_out,
    SphereScanLutPrecision precision = SphereScanLutPrecision::Signed7Bit) {
    if (cb.block_dims == 0 || cb.num_lines == 0 || cb.num_lines > 128u || cb.lines_soa == nullptr) {
        throw std::invalid_argument("Invalid SphereScanCodebookView.");
    }
    const std::size_t d_eff = q_rot.size();
    const std::size_t L = (d_eff == 0u) ? 0u : ((d_eff - 1u) / cb.block_dims + 1u);
    if (lut_out.size() < L * 128u) {
        throw std::invalid_argument("SphereScan LUT output buffer too small (need num_subspaces * 128).");
    }
    const std::uint8_t max_q = static_cast<std::uint8_t>(precision);
    if (L == 0) {
        return SphereScanLutMeta{0.0f, 0.0f, 0u, cb.num_lines, max_q, true};
    }

    const bool fast_nr16 =
        cb.use_kerdock_nr16_fwht && cb.block_dims == 16u && cb.num_lines == 128u;
    const double raw_scale = fast_nr16 ? 0.25 : 1.0;

    constexpr std::size_t kStackRawCap = 1024u;
    alignas(64) float raw_stack[kStackRawCap];
    const std::size_t total_raw = L * cb.num_lines;
    float* raw = (total_raw <= kStackRawCap) ? raw_stack : detail::tls_spherescan_raw_buf(total_raw);

    constexpr std::size_t kStackPadDims = 64u;
    alignas(64) float pad_stack[kStackPadDims];
    std::vector<float> pad_heap;
    float max_abs = 0.0f;

#if defined(__AVX512F__)
    __m512 v_max_abs = _mm512_setzero_ps();
    const __m512i v_abs_mask_i = _mm512_set1_epi32(0x7FFFFFFF);
#elif defined(__AVX2__)
    __m256 v_max_abs = _mm256_setzero_ps();
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
#endif

    {
        std::size_t g = 0;
#if defined(__AVX512F__)
        if (fast_nr16) {
            for (; g + 1u < L && (g + 2u) * 16u <= d_eff; g += 2u) {
                float* dst_a = raw + g * 128u;
                float* dst_b = raw + (g + 1u) * 128u;
                detail::kerdock_nr16_dots_x4_2x_maxabs(
                    q_rot.data() + g * 16u, q_rot.data() + (g + 1u) * 16u, dst_a, dst_b,
                    v_max_abs, v_abs_mask_i);
            }
        }
#endif
        for (; g < L; ++g) {
            const std::size_t off = g * cb.block_dims;
            const float* qg = nullptr;
            if (cb.block_dims <= d_eff - off) {
                qg = q_rot.data() + off;
            } else {
                const std::size_t rem = d_eff - off;
                float* pad_ptr = pad_stack;
                if (cb.block_dims > kStackPadDims) {
                    pad_heap.resize(cb.block_dims);
                    pad_ptr = pad_heap.data();
                }
                std::fill_n(pad_ptr, cb.block_dims, 0.0f);
                std::copy_n(q_rot.data() + off, rem, pad_ptr);
                qg = pad_ptr;
            }
            float* dst_raw = raw + g * cb.num_lines;
            if (fast_nr16) {
                detail::kerdock_nr16_dots_x4(qg, dst_raw);
#if defined(__AVX512F__)
                for (std::size_t k = 0; k < 128u; k += 16u) {
                    const __m512i raw_i = _mm512_castps_si512(_mm512_loadu_ps(dst_raw + k));
                    const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(raw_i, v_abs_mask_i));
                    v_max_abs = _mm512_max_ps(v_max_abs, av);
                }
#elif defined(__AVX2__)
                for (std::size_t k = 0; k < 128u; k += 8u) {
                    const __m256 av = _mm256_and_ps(_mm256_loadu_ps(dst_raw + k), v_abs_mask);
                    v_max_abs = _mm256_max_ps(v_max_abs, av);
                }
#else
                for (std::size_t k = 0; k < 128u; ++k) {
                    const float ad = std::abs(dst_raw[k]);
                    if (ad > max_abs) max_abs = ad;
                }
#endif
            } else {
#if defined(__AVX512F__)
                if (cb.num_lines == 128u) {
                    detail::spherescan_subspace_dots_128_avx512_maxabs(
                        qg, cb, dst_raw, v_max_abs, v_abs_mask_i);
                } else {
                    detail::spherescan_subspace_dots_any_avx512_maxabs(
                        qg, cb, dst_raw, v_max_abs, v_abs_mask_i);
                }
#elif defined(__AVX2__)
                detail::spherescan_subspace_dots(qg, cb, dst_raw);
                if (cb.num_lines == 128u) {
                    for (std::size_t k = 0; k < 128u; k += 8u) {
                        const __m256 av = _mm256_and_ps(_mm256_loadu_ps(dst_raw + k), v_abs_mask);
                        v_max_abs = _mm256_max_ps(v_max_abs, av);
                    }
                } else {
                    for (std::size_t k = 0; k < cb.num_lines; ++k) {
                        const float ad = std::abs(dst_raw[k]);
                        if (ad > max_abs) max_abs = ad;
                    }
                }
#else
                detail::spherescan_subspace_dots(qg, cb, dst_raw);
                for (std::size_t k = 0; k < cb.num_lines; ++k) {
                    const float ad = std::abs(dst_raw[k]);
                    if (ad > max_abs) max_abs = ad;
                }
#endif
            }
        }
    }

#if defined(__AVX512F__)
    max_abs = _mm512_reduce_max_ps(v_max_abs);
#elif defined(__AVX2__)
    if (cb.num_lines == 128u) {
        alignas(32) float tmp_m[8];
        _mm256_store_ps(tmp_m, v_max_abs);
        for (int i = 0; i < 8; ++i) {
            if (tmp_m[i] > max_abs) max_abs = tmp_m[i];
        }
    }
#endif

    if (!std::isfinite(max_abs) || max_abs <= 1e-30f) {
        std::memset(lut_out.data(), 0, L * 128u);
        return SphereScanLutMeta{0.0f, 0.0f, L, cb.num_lines, max_q, true};
    }

    const double max_q_d = static_cast<double>(max_q);
    const double true_max_abs = static_cast<double>(max_abs) * raw_scale;
    const double delta = true_max_abs / max_q_d;
    const float inv_raw_f = static_cast<float>(max_q_d / static_cast<double>(max_abs));
    const int max_q_i = static_cast<int>(max_q);

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (cb.num_lines == 128u) {
        const __m512 v_inv = _mm512_set1_ps(inv_raw_f);
        const __m512i v_lo = _mm512_set1_epi32(-max_q_i);
        const __m512i v_hi = _mm512_set1_epi32(max_q_i);
        for (std::size_t g = 0; g < L; ++g) {
            std::int8_t* dst = lut_out.data() + (g << 7);
            const float* src = raw + (g << 7);
            for (std::size_t k = 0; k < 128u; k += 16u) {
                const __m512 scaled = _mm512_mul_ps(_mm512_loadu_ps(src + k), v_inv);
                __m512i qi = _mm512_cvtps_epi32(scaled);
                qi = _mm512_min_epi32(v_hi, _mm512_max_epi32(v_lo, qi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k), _mm512_cvtepi32_epi8(qi));
            }
        }
    } else {
        const __m512 v_inv = _mm512_set1_ps(inv_raw_f);
        const __m512i v_lo = _mm512_set1_epi32(-max_q_i);
        const __m512i v_hi = _mm512_set1_epi32(max_q_i);
        const __m128i v_zero128 = _mm_setzero_si128();
        const std::size_t K = cb.num_lines;
        const std::size_t n_full = K >> 4;
        const std::size_t rem = K & 15u;
        const __mmask16 tail_m = static_cast<__mmask16>((1u << rem) - 1u);
        for (std::size_t g = 0; g < L; ++g) {
            std::int8_t* dst = lut_out.data() + (g << 7);
            const float* src = raw + g * K;
            for (std::size_t j = 0; j < n_full; ++j) {
                const __m512 scaled = _mm512_mul_ps(_mm512_loadu_ps(src + (j << 4)), v_inv);
                __m512i qi = _mm512_cvtps_epi32(scaled);
                qi = _mm512_min_epi32(v_hi, _mm512_max_epi32(v_lo, qi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (j << 4)), _mm512_cvtepi32_epi8(qi));
            }
            std::size_t zero_start = n_full << 4;
            if (rem) {
                const __m512 scaled = _mm512_mul_ps(_mm512_maskz_loadu_ps(tail_m, src + zero_start), v_inv);
                __m512i qi = _mm512_cvtps_epi32(scaled);
                qi = _mm512_min_epi32(v_hi, _mm512_max_epi32(v_lo, qi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + zero_start), _mm512_maskz_cvtepi32_epi8(tail_m, qi));
                zero_start += 16u;
            }
            for (std::size_t z = zero_start; z < 128u; z += 16u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + z), v_zero128);
            }
        }
    }
#else
#if defined(__AVX2__)
    if (cb.num_lines == 128u) {
        const __m256 v_inv = _mm256_set1_ps(inv_raw_f);
        const __m256i v_lo = _mm256_set1_epi32(-max_q_i);
        const __m256i v_hi = _mm256_set1_epi32(max_q_i);
        for (std::size_t g = 0; g < L; ++g) {
            std::int8_t* dst = lut_out.data() + (g << 7);
            const float* src = raw + (g << 7);
            for (std::size_t k = 0; k < 128u; k += 8u) {
                const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(src + k), v_inv);
                __m256i qi = _mm256_cvtps_epi32(scaled);
                qi = _mm256_min_epi32(v_hi, _mm256_max_epi32(v_lo, qi));
                // Pack 8 int32 -> 8 int8
                const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                const __m128i p8 = _mm_packs_epi16(p16, p16);
                std::int64_t packed = _mm_cvtsi128_si64(p8);
                std::memcpy(dst + k, &packed, 8u);
            }
        }
    } else
#endif
    {
        std::memset(lut_out.data(), 0, L * 128u);
        for (std::size_t g = 0; g < L; ++g) {
            std::int8_t* dst = lut_out.data() + (g << 7);
            const float* src = raw + g * cb.num_lines;
            for (std::size_t k = 0; k < cb.num_lines; ++k) {
                const int qi = static_cast<int>(std::lrintf(src[k] * inv_raw_f));
                dst[k] = static_cast<std::int8_t>(std::clamp(qi, -max_q_i, max_q_i));
            }
        }
    }
#endif

    return SphereScanLutMeta{
        static_cast<float>(delta),
        static_cast<float>(0.5 * delta * static_cast<double>(L)),
        L,
        cb.num_lines,
        max_q,
        false,
    };
}

/// Convenience overload accepting a Float64 rotated query span.
[[nodiscard]] inline SphereScanLutMeta build_spherescan_lut(
    std::span<const double> q_rot,
    const SphereScanCodebookView& cb,
    std::span<std::int8_t> lut_out,
    SphereScanLutPrecision precision = SphereScanLutPrecision::Signed7Bit) {
    std::vector<float> qf(q_rot.size());
    for (std::size_t i = 0; i < q_rot.size(); ++i) {
        qf[i] = static_cast<float>(q_rot[i]);
    }
    return build_spherescan_lut(std::span<const float>(qf), cb, lut_out, precision);
}

/// Convenience overload accepting a built-in `SphereScanPreset`.
[[nodiscard]] inline SphereScanLutMeta build_spherescan_lut(
    std::span<const float> q_rot,
    SphereScanPreset preset,
    std::span<std::int8_t> lut_out,
    SphereScanLutPrecision precision = SphereScanLutPrecision::Signed7Bit) {
    return build_spherescan_lut(q_rot, get_spherescan_codebook(preset), lut_out, precision);
}

/// Exact integer scalar reference for a single 64-vector SphereScan block (`int32_t out64[64]`).
/// Overflow-free for arbitrary dimensions.
inline void score_spherescan_block64_raw_scalar(
    const std::uint8_t* block_codes,
    const std::int8_t* lut128,
    std::size_t num_subspaces,
    std::int32_t out64[64]) noexcept {
    std::memset(out64, 0, 64u * sizeof(std::int32_t));
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        const std::uint8_t* cg = block_codes + (g << 6);
        const std::int8_t* lg = lut128 + (g << 7);
        for (std::size_t v = 0; v < 64u; ++v) {
            const std::uint8_t code = cg[v];
            const std::int32_t val = static_cast<std::int32_t>(lg[code & 0x7Fu]);
            out64[v] += (code & 0x80u) ? -val : val;
        }
    }
}

#if CONE_RABITQ_HAS_AVX512_VBMI
namespace detail {

/// Core AVX-512 VBMI (`VPERMI2B` / `VPERMB`) 64-vector SphereScan integer accumulator returning
/// 4x16 int32 sums directly in ZMM registers (`sum0..sum3`) with zero stack store/reload.
inline void score_spherescan_block64_raw_zmm_avx512(
    const std::uint8_t* __restrict block_codes,
    const std::int8_t* __restrict lut128,
    std::size_t num_subspaces,
    std::size_t num_lines,
    std::uint8_t max_q,
    __m512i& sum0,
    __m512i& sum1,
    __m512i& sum2,
    __m512i& sum3) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const bool use_vpermb = (num_lines <= 64u);
    const bool pair_i8 = (max_q <= 63u);
    const std::size_t chunk_cap = pair_i8 ? 512u : 256u;

    sum0 = zero; // lanes  0..15 (int32 x 16)
    sum1 = zero; // lanes 16..31
    sum2 = zero; // lanes 32..47
    sum3 = zero; // lanes 48..63

    auto flush_i16_to_i32 = [&](__m512i acc_lo, __m512i acc_hi) noexcept {
        sum0 = _mm512_add_epi32(sum0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc_lo)));
        sum1 = _mm512_add_epi32(sum1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc_lo, 1)));
        sum2 = _mm512_add_epi32(sum2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc_hi)));
        sum3 = _mm512_add_epi32(sum3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc_hi, 1)));
    };

    for (std::size_t g_base = 0; g_base < num_subspaces; g_base += chunk_cap) {
        const std::size_t g_end = std::min(num_subspaces, g_base + chunk_cap);
        __m512i acc_lo = zero;
        __m512i acc_hi = zero;
        std::size_t g = g_base;

        if (pair_i8) {
            if (!use_vpermb) {
                for (; g + 1u < g_end; g += 2u) {
                    const __m512i c0 = _mm512_loadu_si512(block_codes + (g << 6));
                    const __m512i l0_lo = _mm512_loadu_si512(lut128 + (g << 7));
                    const __m512i l0_hi = _mm512_loadu_si512(lut128 + (g << 7) + 64u);
                    __m512i v0 = _mm512_permutex2var_epi8(l0_lo, c0, l0_hi);
                    v0 = _mm512_mask_sub_epi8(v0, _mm512_movepi8_mask(c0), zero, v0);

                    const __m512i c1 = _mm512_loadu_si512(block_codes + ((g + 1u) << 6));
                    const __m512i l1_lo = _mm512_loadu_si512(lut128 + ((g + 1u) << 7));
                    const __m512i l1_hi = _mm512_loadu_si512(lut128 + ((g + 1u) << 7) + 64u);
                    __m512i v1 = _mm512_permutex2var_epi8(l1_lo, c1, l1_hi);
                    v1 = _mm512_mask_sub_epi8(v1, _mm512_movepi8_mask(c1), zero, v1);

                    // Exact in signed int8: [-63, +63] + [-63, +63] = [-126, +126].
                    const __m512i v01 = _mm512_add_epi8(v0, v1);
                    acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v01)));
                    acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v01, 1)));
                }
            } else {
                for (; g + 1u < g_end; g += 2u) {
                    const __m512i c0 = _mm512_loadu_si512(block_codes + (g << 6));
                    const __m512i l0 = _mm512_loadu_si512(lut128 + (g << 7));
                    __m512i v0 = _mm512_permutexvar_epi8(c0, l0);
                    v0 = _mm512_mask_sub_epi8(v0, _mm512_movepi8_mask(c0), zero, v0);

                    const __m512i c1 = _mm512_loadu_si512(block_codes + ((g + 1u) << 6));
                    const __m512i l1 = _mm512_loadu_si512(lut128 + ((g + 1u) << 7));
                    __m512i v1 = _mm512_permutexvar_epi8(c1, l1);
                    v1 = _mm512_mask_sub_epi8(v1, _mm512_movepi8_mask(c1), zero, v1);

                    const __m512i v01 = _mm512_add_epi8(v0, v1);
                    acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v01)));
                    acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v01, 1)));
                }
            }
        }

        // Remaining single subspaces (all subspaces when Signed8Bit, or odd tail when Signed7Bit).
        for (; g < g_end; ++g) {
            const __m512i c = _mm512_loadu_si512(block_codes + (g << 6));
            __m512i v;
            if (!use_vpermb) {
                const __m512i l_lo = _mm512_loadu_si512(lut128 + (g << 7));
                const __m512i l_hi = _mm512_loadu_si512(lut128 + (g << 7) + 64u);
                v = _mm512_permutex2var_epi8(l_lo, c, l_hi);
            } else {
                const __m512i l_lo = _mm512_loadu_si512(lut128 + (g << 7));
                v = _mm512_permutexvar_epi8(c, l_lo);
            }
            v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v);
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1)));
        }

        flush_i16_to_i32(acc_lo, acc_hi);
    }
}

} // namespace detail

/// Native AVX-512 VBMI (`VPERMI2B` / `VPERMB`) + sign-bit conditional negation kernel
/// for a single 64-vector SphereScan block (`int32_t out64[64]`).
/// - Bit-exact parity with `score_spherescan_block64_raw_scalar` (`max_abs_err == 0`) for ALL D!
/// - When `max_q <= 63` (Signed7Bit), pairs 2 subspaces in int8 before int16 widening (33% fewer ops)
///   and flushes int16 -> int32 every 512 subspaces (single flat loop up to D = 4096@8D / 8192@16D!).
/// - When `max_q > 63` (Signed8Bit), flushes int16 -> int32 every 256 subspaces (overflow-free for all D).
inline void score_spherescan_block64_raw_avx512(
    const std::uint8_t* __restrict block_codes,
    const std::int8_t* __restrict lut128,
    std::size_t num_subspaces,
    std::int32_t* __restrict out64,
    std::size_t num_lines = 128u,
    std::uint8_t max_q = 63u) noexcept {
    __m512i sum0, sum1, sum2, sum3;
    detail::score_spherescan_block64_raw_zmm_avx512(
        block_codes, lut128, num_subspaces, num_lines, max_q, sum0, sum1, sum2, sum3);
    _mm512_storeu_si512(out64 + 0u, sum0);
    _mm512_storeu_si512(out64 + 16u, sum1);
    _mm512_storeu_si512(out64 + 32u, sum2);
    _mm512_storeu_si512(out64 + 48u, sum3);
}
#endif

/// Exact integer scalar reference for a 32-vector SphereScan block (`int32_t out32[32]`).
inline void score_spherescan_block32_raw_scalar(
    const std::uint8_t* block_codes,
    const std::int8_t* lut128,
    std::size_t num_subspaces,
    std::int32_t out32[32]) noexcept {
    std::memset(out32, 0, 32u * sizeof(std::int32_t));
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        const std::uint8_t* cg = block_codes + (g << 5);
        const std::int8_t* lg = lut128 + (g << 7);
        for (std::size_t v = 0; v < 32u; ++v) {
            const std::uint8_t code = cg[v];
            const std::int32_t val = static_cast<std::int32_t>(lg[code & 0x7Fu]);
            out32[v] += (code & 0x80u) ? -val : val;
        }
    }
}

#if CONE_RABITQ_HAS_AVX512_VBMI
/// Native AVX-512 VBMI kernel for a 32-vector SphereScan block (`L * 32` bytes, exact M0=32 HNSW fit!).
/// Uses ONE 512-bit int16 accumulator (`acc`) for all 32 vectors and pairwise int8 summation (Signed7Bit),
/// halving HNSW neighbor-block DRAM bandwidth and widening instructions vs block64!
inline void score_spherescan_block32_raw_avx512(
    const std::uint8_t* __restrict block_codes,
    const std::int8_t* __restrict lut128,
    std::size_t num_subspaces,
    std::int32_t* __restrict out32,
    std::size_t num_lines = 128u,
    std::uint8_t max_q = 63u) noexcept {
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i zero256 = _mm256_setzero_si256();
    const bool use_vpermb = (num_lines <= 64u);
    const bool pair_i8 = (max_q <= 63u);
    const std::size_t chunk_cap = pair_i8 ? 512u : 256u;

    __m512i sum0 = zero512; // lanes  0..15 (int32 x 16)
    __m512i sum1 = zero512; // lanes 16..31 (int32 x 16)

    for (std::size_t g_base = 0; g_base < num_subspaces; g_base += chunk_cap) {
        const std::size_t g_end = std::min(num_subspaces, g_base + chunk_cap);
        __m512i acc = zero512; // 32 x int16
        std::size_t g = g_base;

        if (pair_i8 && !use_vpermb) {
            for (; g + 1u < g_end; g += 2u) {
                // Load BOTH 32B subspaces (g and g+1) in one 64B cache-line load!
                const __m512i c01 = _mm512_loadu_si512(block_codes + (g << 5));
                const __m512i c0 = _mm512_castsi256_si512(_mm512_castsi512_si256(c01));
                const __m512i c1 = _mm512_castsi256_si512(_mm512_extracti64x4_epi64(c01, 1));

                const __m512i l0_lo = _mm512_loadu_si512(lut128 + (g << 7));
                const __m512i l0_hi = _mm512_loadu_si512(lut128 + (g << 7) + 64u);
                const __m256i v0_raw = _mm512_castsi512_si256(_mm512_permutex2var_epi8(l0_lo, c0, l0_hi));
                const __mmask32 neg0 = _mm256_movepi8_mask(_mm512_castsi512_si256(c01));
                const __m256i v0 = _mm256_mask_sub_epi8(v0_raw, neg0, zero256, v0_raw);

                const __m512i l1_lo = _mm512_loadu_si512(lut128 + ((g + 1u) << 7));
                const __m512i l1_hi = _mm512_loadu_si512(lut128 + ((g + 1u) << 7) + 64u);
                const __m256i v1_raw = _mm512_castsi512_si256(_mm512_permutex2var_epi8(l1_lo, c1, l1_hi));
                const __mmask32 neg1 = _mm256_movepi8_mask(_mm512_extracti64x4_epi64(c01, 1));
                const __m256i v1 = _mm256_mask_sub_epi8(v1_raw, neg1, zero256, v1_raw);

                const __m256i v01 = _mm256_add_epi8(v0, v1); // exact in [-126, +126]
                acc = _mm512_add_epi16(acc, _mm512_cvtepi8_epi16(v01));
            }
        } else if (pair_i8 && use_vpermb) {
            for (; g + 1u < g_end; g += 2u) {
                const __m512i c01 = _mm512_loadu_si512(block_codes + (g << 5));
                const __m512i c0 = _mm512_castsi256_si512(_mm512_castsi512_si256(c01));
                const __m512i c1 = _mm512_castsi256_si512(_mm512_extracti64x4_epi64(c01, 1));

                const __m512i l0 = _mm512_loadu_si512(lut128 + (g << 7));
                const __m256i v0_raw = _mm512_castsi512_si256(_mm512_permutexvar_epi8(c0, l0));
                const __mmask32 neg0 = _mm256_movepi8_mask(_mm512_castsi512_si256(c01));
                const __m256i v0 = _mm256_mask_sub_epi8(v0_raw, neg0, zero256, v0_raw);

                const __m512i l1 = _mm512_loadu_si512(lut128 + ((g + 1u) << 7));
                const __m256i v1_raw = _mm512_castsi512_si256(_mm512_permutexvar_epi8(c1, l1));
                const __mmask32 neg1 = _mm256_movepi8_mask(_mm512_extracti64x4_epi64(c01, 1));
                const __m256i v1 = _mm256_mask_sub_epi8(v1_raw, neg1, zero256, v1_raw);

                const __m256i v01 = _mm256_add_epi8(v0, v1);
                acc = _mm512_add_epi16(acc, _mm512_cvtepi8_epi16(v01));
            }
        }

        for (; g < g_end; ++g) {
            const __m256i c256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block_codes + (g << 5)));
            const __m512i c = _mm512_castsi256_si512(c256);
            __m256i v_raw;
            if (!use_vpermb) {
                const __m512i l_lo = _mm512_loadu_si512(lut128 + (g << 7));
                const __m512i l_hi = _mm512_loadu_si512(lut128 + (g << 7) + 64u);
                v_raw = _mm512_castsi512_si256(_mm512_permutex2var_epi8(l_lo, c, l_hi));
            } else {
                const __m512i l_lo = _mm512_loadu_si512(lut128 + (g << 7));
                v_raw = _mm512_castsi512_si256(_mm512_permutexvar_epi8(c, l_lo));
            }
            const __mmask32 neg = _mm256_movepi8_mask(c256);
            const __m256i v = _mm256_mask_sub_epi8(v_raw, neg, zero256, v_raw);
            acc = _mm512_add_epi16(acc, _mm512_cvtepi8_epi16(v));
        }

        sum0 = _mm512_add_epi32(sum0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc)));
        sum1 = _mm512_add_epi32(sum1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc, 1)));
    }

    _mm512_storeu_si512(out32 + 0u, sum0);
    _mm512_storeu_si512(out32 + 16u, sum1);
}
#endif

/// Dispatch single 32-vector SphereScan raw integer scorer (`AVX-512 VBMI` -> `scalar`).
inline void score_spherescan_block32_raw(
    const std::uint8_t* block_codes,
    const std::int8_t* lut128,
    std::size_t num_subspaces,
    std::int32_t out32[32],
    std::size_t num_lines = 128u,
    std::uint8_t max_q = 63u) noexcept {
#if CONE_RABITQ_HAS_AVX512_VBMI
    score_spherescan_block32_raw_avx512(
        block_codes, lut128, num_subspaces, out32, num_lines, max_q);
#else
    (void)num_lines;
    (void)max_q;
    score_spherescan_block32_raw_scalar(block_codes, lut128, num_subspaces, out32);
#endif
}

/// Dispatch single 64-vector SphereScan raw integer scorer (`AVX-512 VBMI` -> `scalar`).
inline void score_spherescan_block64_raw(
    const std::uint8_t* block_codes,
    const std::int8_t* lut128,
    std::size_t num_subspaces,
    std::int32_t out64[64],
    std::size_t num_lines = 128u,
    std::uint8_t max_q = 63u) noexcept {
#if CONE_RABITQ_HAS_AVX512_VBMI
    score_spherescan_block64_raw_avx512(
        block_codes, lut128, num_subspaces, out64, num_lines, max_q);
#else
    (void)num_lines;
    (void)max_q;
    score_spherescan_block64_raw_scalar(block_codes, lut128, num_subspaces, out64);
#endif
}

/// Exact IEEE-754 float32 scalar reference for 64-vector SphereScan blocks.
inline void score_spherescan_blocks_scalar(
    std::size_t num_blocks,
    std::size_t num_subspaces,
    const std::uint8_t* blocks,
    const std::int8_t* lut128,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
    const std::size_t block_bytes = num_subspaces * kSphereScanBlockSize;
    std::int32_t sums[64];
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        score_spherescan_block64_raw_scalar(
            blocks + blk * block_bytes, lut128, num_subspaces, sums);
        const std::size_t vec_base = blk * kSphereScanBlockSize;
        for (std::size_t v = 0; v < 64u; ++v) {
            const std::size_t idx = vec_base + v;
            const float inner = delta * static_cast<float>(sums[v]);
            const float doc_bias = bias_scale * biases[idx];
            out[idx] = ((scales[idx] * inner) + doc_bias) + query_bias;
        }
    }
}

#if defined(__AVX2__)
/// AVX2 SphereScan block scorer with vectorized non-FMA IEEE-754 float32 epilogue
/// (`max_abs_err == 0.0f` vs. scalar reference).
inline void score_spherescan_blocks_avx2(
    std::size_t num_blocks,
    std::size_t num_subspaces,
    const std::uint8_t* blocks,
    const std::int8_t* lut128,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float query_bias = 0.0f,
    float bias_scale = 1.0f) noexcept {
    const std::size_t block_bytes = num_subspaces * kSphereScanBlockSize;
    const __m256 v_delta = _mm256_set1_ps(delta);
    const __m256 v_qbias = _mm256_set1_ps(query_bias);
    const __m256 v_bscale = _mm256_set1_ps(bias_scale);
    alignas(32) std::int32_t sums[64];

    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        score_spherescan_block64_raw_scalar(
            blocks + blk * block_bytes, lut128, num_subspaces, sums);
        const std::size_t vec_base = blk * kSphereScanBlockSize;
        for (std::size_t off = 0; off < 64u; off += 8u) {
            const __m256i i32_8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sums + off));
            const __m256 inner = _mm256_mul_ps(v_delta, _mm256_cvtepi32_ps(i32_8));
            const __m256 s = _mm256_loadu_ps(scales + vec_base + off);
            const __m256 b = _mm256_loadu_ps(biases + vec_base + off);
            const __m256 res = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(s, inner), _mm256_mul_ps(v_bscale, b)), v_qbias);
            _mm256_storeu_ps(out + vec_base + off, res);
        }
    }
}
#endif

#if CONE_RABITQ_HAS_AVX512_VBMI
/// AVX-512 VBMI SphereScan block scorer with fused in-register non-FMA IEEE-754 float32 epilogue
/// (zero stack store/reload of `sums[64]`, `max_abs_err == 0.0f` vs. scalar reference across all D).
inline void score_spherescan_blocks_avx512(
    std::size_t num_blocks,
    std::size_t num_subspaces,
    const std::uint8_t* blocks,
    const std::int8_t* lut128,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float query_bias = 0.0f,
    float bias_scale = 1.0f,
    std::size_t num_lines = 128u,
    std::uint8_t max_q = 63u) noexcept {
    const std::size_t block_bytes = num_subspaces * kSphereScanBlockSize;
    const __m512 v_delta = _mm512_set1_ps(delta);
    const __m512 v_qbias = _mm512_set1_ps(query_bias);
    const __m512 v_bscale = _mm512_set1_ps(bias_scale);

    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        const std::uint8_t* b_ptr = blocks + blk * block_bytes;
        if (blk + 1u < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(b_ptr + block_bytes), _MM_HINT_T0);
        }
        __m512i sum0, sum1, sum2, sum3;
        detail::score_spherescan_block64_raw_zmm_avx512(
            b_ptr, lut128, num_subspaces, num_lines, max_q, sum0, sum1, sum2, sum3);
        const std::size_t vec_base = blk * kSphereScanBlockSize;
        auto epilogue16 = [&](__m512i i32_16, std::size_t off) noexcept {
            const __m512 inner = _mm512_mul_ps(v_delta, _mm512_cvtepi32_ps(i32_16));
            const __m512 s = _mm512_loadu_ps(scales + vec_base + off);
            const __m512 b = _mm512_loadu_ps(biases + vec_base + off);
            const __m512 res = _mm512_add_ps(
                _mm512_add_ps(_mm512_mul_ps(s, inner), _mm512_mul_ps(v_bscale, b)), v_qbias);
            _mm512_storeu_ps(out + vec_base + off, res);
        };
        epilogue16(sum0, 0u);
        epilogue16(sum1, 16u);
        epilogue16(sum2, 32u);
        epilogue16(sum3, 48u);
    }
}
#endif

/// Expand a `[num_subspaces * 128]` SphereScan LUT into a sign-baked `[num_subspaces * 256]` LUT
/// (`[0..127] = +lut128`, `[128..255] = -lut128`) for branchless single-vector row scoring (HNSW 1xRow).
inline void expand_spherescan_lut256(
    const std::int8_t* __restrict lut128,
    std::size_t num_subspaces,
    std::int8_t* __restrict lut256) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512();
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        const std::int8_t* src = lut128 + (g << 7);
        std::int8_t* dst = lut256 + (g << 8);
        const __m512i lo = _mm512_loadu_si512(src);
        const __m512i hi = _mm512_loadu_si512(src + 64u);
        _mm512_storeu_si512(dst, lo);
        _mm512_storeu_si512(dst + 64u, hi);
        _mm512_storeu_si512(dst + 128u, _mm512_sub_epi8(zero, lo));
        _mm512_storeu_si512(dst + 192u, _mm512_sub_epi8(zero, hi));
    }
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        const std::int8_t* src = lut128 + (g << 7);
        std::int8_t* dst = lut256 + (g << 8);
        for (std::size_t k = 0; k < 128u; k += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 128u + k), _mm256_sub_epi8(zero, v));
        }
    }
#else
    for (std::size_t g = 0; g < num_subspaces; ++g) {
        const std::int8_t* src = lut128 + (g << 7);
        std::int8_t* dst = lut256 + (g << 8);
        for (std::size_t k = 0; k < 128u; ++k) {
            dst[k] = src[k];
            dst[128u + k] = static_cast<std::int8_t>(-src[k]);
        }
    }
#endif
}

/// Branchless 4-way unrolled single-vector SphereScan scorer using a sign-baked `lut256` table
/// (eliminates all per-subspace `& 0x7F`, `& 0x80`, and conditional sign-flip instructions).
/// Bit-exact with `score_spherescan_block64_raw_scalar` (exact integer sum).
[[nodiscard]] inline std::int32_t score_spherescan_row_lut256(
    const std::uint8_t* __restrict row_codes,
    const std::int8_t* __restrict lut256,
    std::size_t num_subspaces) noexcept {
    std::int32_t s0 = 0;
    std::int32_t s1 = 0;
    std::int32_t s2 = 0;
    std::int32_t s3 = 0;
    std::size_t g = 0;
    for (; g + 3u < num_subspaces; g += 4u) {
        const std::int8_t* lg = lut256 + (g << 8);
        s0 += static_cast<std::int32_t>(lg[row_codes[g]]);
        s1 += static_cast<std::int32_t>(lg[256u + row_codes[g + 1u]]);
        s2 += static_cast<std::int32_t>(lg[512u + row_codes[g + 2u]]);
        s3 += static_cast<std::int32_t>(lg[768u + row_codes[g + 3u]]);
    }
    std::int32_t sum = (s0 + s1) + (s2 + s3);
    for (; g < num_subspaces; ++g) {
        sum += static_cast<std::int32_t>(lut256[(g << 8) + row_codes[g]]);
    }
    return sum;
}

/// Dispatch 64-vector SphereScan block scoring (`AVX-512 VBMI` -> `AVX2` -> `scalar`).
inline void score_spherescan_blocks(
    std::size_t num_blocks,
    std::size_t num_subspaces,
    const std::uint8_t* blocks,
    const std::int8_t* lut128,
    const float* scales,
    const float* biases,
    float* out,
    float delta,
    float query_bias = 0.0f,
    float bias_scale = 1.0f,
    std::size_t num_lines = 128u,
    std::uint8_t max_q = 63u) noexcept {
#if CONE_RABITQ_HAS_AVX512_VBMI
    score_spherescan_blocks_avx512(
        num_blocks, num_subspaces, blocks, lut128, scales, biases, out,
        delta, query_bias, bias_scale, num_lines, max_q);
#elif defined(__AVX2__)
    (void)num_lines;
    (void)max_q;
    score_spherescan_blocks_avx2(
        num_blocks, num_subspaces, blocks, lut128, scales, biases, out,
        delta, query_bias, bias_scale);
#else
    (void)num_lines;
    (void)max_q;
    score_spherescan_blocks_scalar(
        num_blocks, num_subspaces, blocks, lut128, scales, biases, out,
        delta, query_bias, bias_scale);
#endif
}

} // namespace cone_rabitq

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
