#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "cone_rabitq/core.hpp"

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

    const __m512i mask_0f_512 = _mm512_set1_epi8(0x0F);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
    const __m512 v_delta = _mm512_set1_ps(delta);
    const __m512 v_lo_total = _mm512_set1_ps(lo_total);
    const __m512 v_qbias = _mm512_set1_ps(query_bias);
    const __m512 v_bscale = _mm512_set1_ps(bias_scale);
    const std::size_t block_bytes = num_groups * 16u;

    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
        const std::uint8_t* b_ptr = blocks + blk * block_bytes;
        const std::size_t vec_base = blk * kBlockSize;

        __m256i acc_lo = _mm256_setzero_si256();
        __m256i acc_hi = _mm256_setzero_si256();

        std::size_t g = 0;
        for (; g + 3u < num_groups; g += 4u) {
            // One 512-bit load fetches 4 consecutive groups (64 bytes).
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

} // namespace cone_rabitq
