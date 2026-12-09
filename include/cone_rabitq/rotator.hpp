#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <immintrin.h>
#define CONE_RABITQ_HAS_SSE2 1
#else
#define CONE_RABITQ_HAS_SSE2 0
#endif

#include "cone_rabitq/core.hpp"

// Enforce zero FMA contraction across MSVC, GCC, and Clang even for standalone header-only
// consumers compiling with -O3 -mavx2 -mfma / -mavx512f -mfma without -ffp-contract=off.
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

enum class RotatorKind : std::uint8_t {
    Haar = 0,              ///< Exact Haar-random orthogonal matrix P in O(D) via Mezzadri QR.
    PaddedFht = 1,         ///< Arbitrary-D padded power-of-2 3-round Rademacher FWHT.
    Wht3Mix3 = 2,          ///< Zero-padding WHT3 + 3x3 Householder Mix3 for D = 3 * 2^k.
    KroneckerHadamard = 3, ///< SIMD-native Kronecker-Hadamard (52-add HSW H_12, 142-op Paley-II GF(9) H_20, 51-op C_10, H_{2^m}).
};

namespace detail {

// ---------------------------------------------------------------------------
// Bit-Exact IEEE-754 SIMD Float64 Traits (No FMA contraction -> 0.0 ULP parity
// across AVX-512, AVX2, SSE2, C++20 scalar, Python nanobind, and JS Float64).
// ---------------------------------------------------------------------------

template <std::size_t Width>
struct SimdF64;

template <>
struct SimdF64<1> {
    using Reg = double;
    static constexpr std::size_t kWidth = 1;
    static inline Reg load(const double* p) noexcept { return *p; }
    static inline void store(double* p, Reg v) noexcept { *p = v; }
    static inline Reg set1(double x) noexcept { return x; }
    static inline Reg add(Reg a, Reg b) noexcept { return a + b; }
    static inline Reg sub(Reg a, Reg b) noexcept { return a - b; }
    static inline Reg mul(Reg a, Reg b) noexcept { return a * b; }
};

#if CONE_RABITQ_HAS_SSE2
template <>
struct SimdF64<2> {
    using Reg = __m128d;
    static constexpr std::size_t kWidth = 2;
    static inline Reg load(const double* p) noexcept { return _mm_loadu_pd(p); }
    static inline void store(double* p, Reg v) noexcept { _mm_storeu_pd(p, v); }
    static inline Reg set1(double x) noexcept { return _mm_set1_pd(x); }
    static inline Reg add(Reg a, Reg b) noexcept { return _mm_add_pd(a, b); }
    static inline Reg sub(Reg a, Reg b) noexcept { return _mm_sub_pd(a, b); }
    static inline Reg mul(Reg a, Reg b) noexcept { return _mm_mul_pd(a, b); }
};
#endif

#if defined(__AVX2__)
template <>
struct SimdF64<4> {
    using Reg = __m256d;
    static constexpr std::size_t kWidth = 4;
    static inline Reg load(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static inline void store(double* p, Reg v) noexcept { _mm256_storeu_pd(p, v); }
    static inline Reg set1(double x) noexcept { return _mm256_set1_pd(x); }
    static inline Reg add(Reg a, Reg b) noexcept { return _mm256_add_pd(a, b); }
    static inline Reg sub(Reg a, Reg b) noexcept { return _mm256_sub_pd(a, b); }
    static inline Reg mul(Reg a, Reg b) noexcept { return _mm256_mul_pd(a, b); }
};
#endif

#if defined(__AVX512F__)
template <>
struct SimdF64<8> {
    using Reg = __m512d;
    static constexpr std::size_t kWidth = 8;
    static inline Reg load(const double* p) noexcept { return _mm512_loadu_pd(p); }
    static inline void store(double* p, Reg v) noexcept { _mm512_storeu_pd(p, v); }
    static inline Reg set1(double x) noexcept { return _mm512_set1_pd(x); }
    static inline Reg add(Reg a, Reg b) noexcept { return _mm512_add_pd(a, b); }
    static inline Reg sub(Reg a, Reg b) noexcept { return _mm512_sub_pd(a, b); }
    static inline Reg mul(Reg a, Reg b) noexcept { return _mm512_mul_pd(a, b); }
};
#endif

/// Bit-exact SIMD float32 -> float64 load + NaN/Inf sanitization (to +0.0) + Rademacher sign flip
/// + zero padding. Matches scalar `(std::isfinite(x) ? double(x) : 0.0) * sign` bit-for-bit on
/// every 32-bit IEEE-754 pattern (including -0.0f, subnormals, +-Inf, qNaN/sNaN).
inline void load_sanitize_mul_f32_to_f64(
    const float* in,
    const double* signs,
    double* out,
    std::size_t dims,
    std::size_t padded_dims) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__) && (defined(__AVX512VL__) || defined(_MSC_VER))
    const __m256i exp_mask256 = _mm256_set1_epi32(0x7F800000);
    const __m512d zero512 = _mm512_setzero_pd();
    for (; i + 8u <= dims; i += 8u) {
        const __m256 vf = _mm256_loadu_ps(in + i);
        const __m256i masked = _mm256_and_si256(_mm256_castps_si256(vf), exp_mask256);
        const __mmask8 finite_m = _mm256_cmpneq_epi32_mask(masked, exp_mask256);
        const __m512d vd = _mm512_mask_cvtps_pd(zero512, finite_m, vf);
        const __m512d vs = _mm512_loadu_pd(signs + i);
        _mm512_storeu_pd(out + i, _mm512_mul_pd(vd, vs));
    }
#endif
#if defined(__AVX2__)
    const __m128i exp_mask128 = _mm_set1_epi32(0x7F800000);
    for (; i + 4u <= dims; i += 4u) {
        const __m128 vf = _mm_loadu_ps(in + i);
        const __m128i masked = _mm_and_si128(_mm_castps_si128(vf), exp_mask128);
        const __m128i nonfinite = _mm_cmpeq_epi32(masked, exp_mask128);
        const __m128 vf_clean = _mm_andnot_ps(_mm_castsi128_ps(nonfinite), vf);
        const __m256d vd = _mm256_cvtps_pd(vf_clean);
        const __m256d vs = _mm256_loadu_pd(signs + i);
        _mm256_storeu_pd(out + i, _mm256_mul_pd(vd, vs));
    }
#endif
#if CONE_RABITQ_HAS_SSE2
    const __m128i exp_mask_sse = _mm_set1_epi32(0x7F800000);
    for (; i + 2u <= dims; i += 2u) {
        const __m128i raw64 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + i));
        const __m128i masked = _mm_and_si128(raw64, exp_mask_sse);
        const __m128i nonfinite = _mm_cmpeq_epi32(masked, exp_mask_sse);
        const __m128 vf_clean = _mm_andnot_ps(_mm_castsi128_ps(nonfinite), _mm_castsi128_ps(raw64));
        const __m128d vd = _mm_cvtps_pd(vf_clean);
        const __m128d vs = _mm_loadu_pd(signs + i);
        _mm_storeu_pd(out + i, _mm_mul_pd(vd, vs));
    }
#endif
    for (; i < dims; ++i) {
        const float raw = in[i];
        const double v = std::isfinite(raw) ? static_cast<double>(raw) : 0.0;
        out[i] = v * signs[i];
    }
    if (padded_dims > dims) {
        std::memset(out + dims, 0, (padded_dims - dims) * sizeof(double));
    }
}

/// Bit-exact SIMD elementwise multiply: buf[i] *= factor[i].
inline void mul_vec_inplace(double* buf, const double* factor, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 8u <= n; i += 8u) {
        _mm512_storeu_pd(buf + i, _mm512_mul_pd(_mm512_loadu_pd(buf + i), _mm512_loadu_pd(factor + i)));
    }
#endif
#if defined(__AVX2__)
    for (; i + 4u <= n; i += 4u) {
        _mm256_storeu_pd(buf + i, _mm256_mul_pd(_mm256_loadu_pd(buf + i), _mm256_loadu_pd(factor + i)));
    }
#endif
#if CONE_RABITQ_HAS_SSE2
    for (; i + 2u <= n; i += 2u) {
        _mm_storeu_pd(buf + i, _mm_mul_pd(_mm_loadu_pd(buf + i), _mm_loadu_pd(factor + i)));
    }
#endif
    for (; i < n; ++i) {
        buf[i] *= factor[i];
    }
}

/// Bit-exact SIMD scalar scale: buf[i] *= scale.
inline void scale_vec_inplace(double* buf, double scale, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    const __m512d vs = _mm512_set1_pd(scale);
    for (; i + 8u <= n; i += 8u) {
        _mm512_storeu_pd(buf + i, _mm512_mul_pd(_mm512_loadu_pd(buf + i), vs));
    }
#endif
#if defined(__AVX2__)
    const __m256d vs256 = _mm256_set1_pd(scale);
    for (; i + 4u <= n; i += 4u) {
        _mm256_storeu_pd(buf + i, _mm256_mul_pd(_mm256_loadu_pd(buf + i), vs256));
    }
#endif
#if CONE_RABITQ_HAS_SSE2
    const __m128d vs128 = _mm_set1_pd(scale);
    for (; i + 2u <= n; i += 2u) {
        _mm_storeu_pd(buf + i, _mm_mul_pd(_mm_loadu_pd(buf + i), vs128));
    }
#endif
    for (; i < n; ++i) {
        buf[i] *= scale;
    }
}

// ---------------------------------------------------------------------------
// Fused In-Register Bit-Exact FWHT Kernels (AVX-512 / AVX2 / SSE2 / Scalar)
// ---------------------------------------------------------------------------

#if defined(__AVX512F__)
/// Fused stages h = 1, 2, 4 on TWO independent 8-element blocks (16 doubles) in AVX-512 ZMMs.
/// Exact bit-for-bit scalar pairing order, 14 instructions total.
inline void fwht8_pair_avx512(__m512d& v0, __m512d& v1) noexcept {
    const __m512d even = _mm512_unpacklo_pd(v0, v1);
    const __m512d odd = _mm512_unpackhi_pd(v0, v1);
    const __m512d s1 = _mm512_add_pd(even, odd);
    const __m512d d1 = _mm512_sub_pd(even, odd);
    const __m512d r0 = _mm512_unpacklo_pd(s1, d1);
    const __m512d r1 = _mm512_unpackhi_pd(s1, d1);

    const __m512d lo2 = _mm512_shuffle_f64x2(r0, r1, 0x88);
    const __m512d hi2 = _mm512_shuffle_f64x2(r0, r1, 0xDD);
    const __m512d s2 = _mm512_add_pd(lo2, hi2);
    const __m512d d2 = _mm512_sub_pd(lo2, hi2);

    const __m512d lo4 = _mm512_shuffle_f64x2(s2, d2, 0x88);
    const __m512d hi4 = _mm512_shuffle_f64x2(s2, d2, 0xDD);
    const __m512d s4 = _mm512_add_pd(lo4, hi4);
    const __m512d d4 = _mm512_sub_pd(lo4, hi4);

    v0 = _mm512_shuffle_f64x2(s4, d4, 0x88);
    v1 = _mm512_shuffle_f64x2(s4, d4, 0xDD);
}

inline void bf_avx512(__m512d& a, __m512d& b) noexcept {
    const __m512d s = _mm512_add_pd(a, b);
    const __m512d d = _mm512_sub_pd(a, b);
    a = s;
    b = d;
}
#endif

#if defined(__AVX2__)
/// Fused stages h = 1, 2, 4 on one 8-element block in two AVX2 YMM registers (bit-exact).
inline void fwht8_avx2(__m256d& v0, __m256d& v1) noexcept {
    const __m256d even = _mm256_unpacklo_pd(v0, v1);
    const __m256d odd = _mm256_unpackhi_pd(v0, v1);
    const __m256d s1 = _mm256_add_pd(even, odd);
    const __m256d d1 = _mm256_sub_pd(even, odd);
    const __m256d r0 = _mm256_unpacklo_pd(s1, d1);
    const __m256d r1 = _mm256_unpackhi_pd(s1, d1);

    const __m256d lo01 = _mm256_permute2f128_pd(r0, r1, 0x20);
    const __m256d hi23 = _mm256_permute2f128_pd(r0, r1, 0x31);
    const __m256d s2 = _mm256_add_pd(lo01, hi23);
    const __m256d d2 = _mm256_sub_pd(lo01, hi23);
    const __m256d c0 = _mm256_permute2f128_pd(s2, d2, 0x20);
    const __m256d c1 = _mm256_permute2f128_pd(s2, d2, 0x31);

    v0 = _mm256_add_pd(c0, c1);
    v1 = _mm256_sub_pd(c0, c1);
}
#endif

/// Bit-exact SIMD-accelerated unnormalized radix-2 FWHT (norm^2 = n), with optional fused
/// pre-multiply by `opt_signs` on load and optional fused post-scale by `opt_scale` on store.
inline void fwht_pow2_unnorm_inplace(
    double* buf,
    std::size_t n,
    const double* opt_signs = nullptr,
    double opt_scale = 1.0,
    bool do_scale = false) noexcept {
    if (n == 0u) return;
    if (n == 1u) {
        if (opt_signs) buf[0] *= opt_signs[0];
        if (do_scale) buf[0] *= opt_scale;
        return;
    }
    if (n == 2u) {
        double u = buf[0];
        double v = buf[1];
        if (opt_signs) {
            u *= opt_signs[0];
            v *= opt_signs[1];
        }
        double y0 = u + v;
        double y1 = u - v;
        if (do_scale) {
            y0 *= opt_scale;
            y1 *= opt_scale;
        }
        buf[0] = y0;
        buf[1] = y1;
        return;
    }
    if (n == 4u) {
        double x0 = buf[0];
        double x1 = buf[1];
        double x2 = buf[2];
        double x3 = buf[3];
        if (opt_signs) {
            x0 *= opt_signs[0];
            x1 *= opt_signs[1];
            x2 *= opt_signs[2];
            x3 *= opt_signs[3];
        }
        const double a0 = x0 + x1;
        const double a1 = x0 - x1;
        const double b0 = x2 + x3;
        const double b1 = x2 - x3;
        double y0 = a0 + b0;
        double y1 = a1 + b1;
        double y2 = a0 - b0;
        double y3 = a1 - b1;
        if (do_scale) {
            y0 *= opt_scale;
            y1 *= opt_scale;
            y2 *= opt_scale;
            y3 *= opt_scale;
        }
        buf[0] = y0;
        buf[1] = y1;
        buf[2] = y2;
        buf[3] = y3;
        return;
    }

#if defined(__AVX512F__)
    if (n == 16u) {
        __m512d r0 = _mm512_loadu_pd(buf);
        __m512d r1 = _mm512_loadu_pd(buf + 8u);
        if (opt_signs) {
            r0 = _mm512_mul_pd(r0, _mm512_loadu_pd(opt_signs));
            r1 = _mm512_mul_pd(r1, _mm512_loadu_pd(opt_signs + 8u));
        }
        fwht8_pair_avx512(r0, r1);
        bf_avx512(r0, r1);
        if (do_scale) {
            const __m512d vs = _mm512_set1_pd(opt_scale);
            r0 = _mm512_mul_pd(r0, vs);
            r1 = _mm512_mul_pd(r1, vs);
        }
        _mm512_storeu_pd(buf, r0);
        _mm512_storeu_pd(buf + 8u, r1);
        return;
    }
    if (n == 32u) {
        __m512d r0 = _mm512_loadu_pd(buf + 0u);
        __m512d r1 = _mm512_loadu_pd(buf + 8u);
        __m512d r2 = _mm512_loadu_pd(buf + 16u);
        __m512d r3 = _mm512_loadu_pd(buf + 24u);
        if (opt_signs) {
            r0 = _mm512_mul_pd(r0, _mm512_loadu_pd(opt_signs + 0u));
            r1 = _mm512_mul_pd(r1, _mm512_loadu_pd(opt_signs + 8u));
            r2 = _mm512_mul_pd(r2, _mm512_loadu_pd(opt_signs + 16u));
            r3 = _mm512_mul_pd(r3, _mm512_loadu_pd(opt_signs + 24u));
        }
        fwht8_pair_avx512(r0, r1);
        fwht8_pair_avx512(r2, r3);
        bf_avx512(r0, r1);
        bf_avx512(r2, r3);
        bf_avx512(r0, r2);
        bf_avx512(r1, r3);
        if (do_scale) {
            const __m512d vs = _mm512_set1_pd(opt_scale);
            r0 = _mm512_mul_pd(r0, vs);
            r1 = _mm512_mul_pd(r1, vs);
            r2 = _mm512_mul_pd(r2, vs);
            r3 = _mm512_mul_pd(r3, vs);
        }
        _mm512_storeu_pd(buf + 0u, r0);
        _mm512_storeu_pd(buf + 8u, r1);
        _mm512_storeu_pd(buf + 16u, r2);
        _mm512_storeu_pd(buf + 24u, r3);
        return;
    }
    if (n >= 64u) {
        const __m512d vs = _mm512_set1_pd(opt_scale);
        const bool scale_in_tile = (n == 64u && do_scale);
        for (std::size_t i = 0; i < n; i += 64u) {
            double* p = buf + i;
            __m512d r0 = _mm512_loadu_pd(p + 0u);
            __m512d r1 = _mm512_loadu_pd(p + 8u);
            __m512d r2 = _mm512_loadu_pd(p + 16u);
            __m512d r3 = _mm512_loadu_pd(p + 24u);
            __m512d r4 = _mm512_loadu_pd(p + 32u);
            __m512d r5 = _mm512_loadu_pd(p + 40u);
            __m512d r6 = _mm512_loadu_pd(p + 48u);
            __m512d r7 = _mm512_loadu_pd(p + 56u);
            if (opt_signs) {
                const double* sp = opt_signs + i;
                r0 = _mm512_mul_pd(r0, _mm512_loadu_pd(sp + 0u));
                r1 = _mm512_mul_pd(r1, _mm512_loadu_pd(sp + 8u));
                r2 = _mm512_mul_pd(r2, _mm512_loadu_pd(sp + 16u));
                r3 = _mm512_mul_pd(r3, _mm512_loadu_pd(sp + 24u));
                r4 = _mm512_mul_pd(r4, _mm512_loadu_pd(sp + 32u));
                r5 = _mm512_mul_pd(r5, _mm512_loadu_pd(sp + 40u));
                r6 = _mm512_mul_pd(r6, _mm512_loadu_pd(sp + 48u));
                r7 = _mm512_mul_pd(r7, _mm512_loadu_pd(sp + 56u));
            }
            // Stages h = 1, 2, 4, 8, 16, 32 fused in 8 ZMM registers (1 load + 1 store!).
            fwht8_pair_avx512(r0, r1);
            fwht8_pair_avx512(r2, r3);
            fwht8_pair_avx512(r4, r5);
            fwht8_pair_avx512(r6, r7);
            bf_avx512(r0, r1);
            bf_avx512(r2, r3);
            bf_avx512(r4, r5);
            bf_avx512(r6, r7);
            bf_avx512(r0, r2);
            bf_avx512(r1, r3);
            bf_avx512(r4, r6);
            bf_avx512(r5, r7);
            bf_avx512(r0, r4);
            bf_avx512(r1, r5);
            bf_avx512(r2, r6);
            bf_avx512(r3, r7);
            if (scale_in_tile) {
                r0 = _mm512_mul_pd(r0, vs);
                r1 = _mm512_mul_pd(r1, vs);
                r2 = _mm512_mul_pd(r2, vs);
                r3 = _mm512_mul_pd(r3, vs);
                r4 = _mm512_mul_pd(r4, vs);
                r5 = _mm512_mul_pd(r5, vs);
                r6 = _mm512_mul_pd(r6, vs);
                r7 = _mm512_mul_pd(r7, vs);
            }
            _mm512_storeu_pd(p + 0u, r0);
            _mm512_storeu_pd(p + 8u, r1);
            _mm512_storeu_pd(p + 16u, r2);
            _mm512_storeu_pd(p + 24u, r3);
            _mm512_storeu_pd(p + 32u, r4);
            _mm512_storeu_pd(p + 40u, r5);
            _mm512_storeu_pd(p + 48u, r6);
            _mm512_storeu_pd(p + 56u, r7);
        }
        if (n == 64u) return;

        for (std::size_t h = 64u; h < n; h <<= 1) {
            const std::size_t step = h << 1;
            const bool last_scale = (step == n && do_scale);
            for (std::size_t i = 0; i < n; i += step) {
                double* p_lo = buf + i;
                double* p_hi = buf + i + h;
                if (last_scale) {
                    for (std::size_t j = 0; j < h; j += 8u) {
                        const __m512d u = _mm512_loadu_pd(p_lo + j);
                        const __m512d v = _mm512_loadu_pd(p_hi + j);
                        _mm512_storeu_pd(p_lo + j, _mm512_mul_pd(_mm512_add_pd(u, v), vs));
                        _mm512_storeu_pd(p_hi + j, _mm512_mul_pd(_mm512_sub_pd(u, v), vs));
                    }
                } else {
                    for (std::size_t j = 0; j < h; j += 8u) {
                        const __m512d u = _mm512_loadu_pd(p_lo + j);
                        const __m512d v = _mm512_loadu_pd(p_hi + j);
                        _mm512_storeu_pd(p_lo + j, _mm512_add_pd(u, v));
                        _mm512_storeu_pd(p_hi + j, _mm512_sub_pd(u, v));
                    }
                }
            }
        }
        return;
    }
#endif

    std::size_t h_start = 1u;
#if defined(__AVX2__)
    const __m256d vs256 = _mm256_set1_pd(opt_scale);
    const bool scale_in_8 = (n == 8u && do_scale);
    for (std::size_t i = 0; i < n; i += 8u) {
        __m256d v0 = _mm256_loadu_pd(buf + i);
        __m256d v1 = _mm256_loadu_pd(buf + i + 4u);
        if (opt_signs) {
            v0 = _mm256_mul_pd(v0, _mm256_loadu_pd(opt_signs + i));
            v1 = _mm256_mul_pd(v1, _mm256_loadu_pd(opt_signs + i + 4u));
        }
        fwht8_avx2(v0, v1);
        if (scale_in_8) {
            v0 = _mm256_mul_pd(v0, vs256);
            v1 = _mm256_mul_pd(v1, vs256);
        }
        _mm256_storeu_pd(buf + i, v0);
        _mm256_storeu_pd(buf + i + 4u, v1);
    }
    if (n == 8u) return;
    h_start = 8u;
#else
    if (opt_signs) {
        mul_vec_inplace(buf, opt_signs, n);
    }
#endif

    for (std::size_t h = h_start; h < n; h <<= 1) {
        const std::size_t step = h << 1;
        const bool last_scale = (step == n && do_scale);
        for (std::size_t i = 0; i < n; i += step) {
            double* p_lo = buf + i;
            double* p_hi = buf + i + h;
            std::size_t j = 0;
#if defined(__AVX2__)
            if (last_scale) {
                for (; j + 4u <= h; j += 4u) {
                    const __m256d u = _mm256_loadu_pd(p_lo + j);
                    const __m256d v = _mm256_loadu_pd(p_hi + j);
                    _mm256_storeu_pd(p_lo + j, _mm256_mul_pd(_mm256_add_pd(u, v), vs256));
                    _mm256_storeu_pd(p_hi + j, _mm256_mul_pd(_mm256_sub_pd(u, v), vs256));
                }
            } else {
                for (; j + 4u <= h; j += 4u) {
                    const __m256d u = _mm256_loadu_pd(p_lo + j);
                    const __m256d v = _mm256_loadu_pd(p_hi + j);
                    _mm256_storeu_pd(p_lo + j, _mm256_add_pd(u, v));
                    _mm256_storeu_pd(p_hi + j, _mm256_sub_pd(u, v));
                }
            }
#elif CONE_RABITQ_HAS_SSE2
            const __m128d vs128 = _mm_set1_pd(opt_scale);
            if (last_scale) {
                for (; j + 2u <= h; j += 2u) {
                    const __m128d u = _mm_loadu_pd(p_lo + j);
                    const __m128d v = _mm_loadu_pd(p_hi + j);
                    _mm_storeu_pd(p_lo + j, _mm_mul_pd(_mm_add_pd(u, v), vs128));
                    _mm_storeu_pd(p_hi + j, _mm_mul_pd(_mm_sub_pd(u, v), vs128));
                }
            } else {
                for (; j + 2u <= h; j += 2u) {
                    const __m128d u = _mm_loadu_pd(p_lo + j);
                    const __m128d v = _mm_loadu_pd(p_hi + j);
                    _mm_storeu_pd(p_lo + j, _mm_add_pd(u, v));
                    _mm_storeu_pd(p_hi + j, _mm_sub_pd(u, v));
                }
            }
#endif
            if (last_scale) {
                for (; j < h; ++j) {
                    const double u = p_lo[j];
                    const double v = p_hi[j];
                    p_lo[j] = (u + v) * opt_scale;
                    p_hi[j] = (u - v) * opt_scale;
                }
            } else {
                for (; j < h; ++j) {
                    const double u = p_lo[j];
                    const double v = p_hi[j];
                    p_lo[j] = u + v;
                    p_hi[j] = u - v;
                }
            }
        }
    }
}

/// Vectorized batch-contiguous FWHT across `total / pow2` adjacent blocks of size `pow2`,
/// accelerating pow2 = 2, 4, 8 (e.g. D = 960 = H_20 x H_12 x H_4, D = 1152 = H_12 x H_12 x H_8)
/// at full 512-bit AVX-512 / 256-bit AVX2 width with 0.0-ULP bit-exactness.
inline void fwht_blocks_unnorm_inplace(
    double* buf,
    std::size_t total,
    std::size_t pow2,
    const double* opt_signs = nullptr,
    double opt_scale = 1.0,
    bool do_scale = false) noexcept {
    if (pow2 <= 1u) {
        if (opt_signs) mul_vec_inplace(buf, opt_signs, total);
        if (do_scale) scale_vec_inplace(buf, opt_scale, total);
        return;
    }
    if (pow2 == 2u) {
        std::size_t i = 0;
#if defined(__AVX512F__)
        const __m512d vs = _mm512_set1_pd(opt_scale);
        for (; i + 16u <= total; i += 16u) {
            __m512d v0 = _mm512_loadu_pd(buf + i);
            __m512d v1 = _mm512_loadu_pd(buf + i + 8u);
            if (opt_signs) {
                v0 = _mm512_mul_pd(v0, _mm512_loadu_pd(opt_signs + i));
                v1 = _mm512_mul_pd(v1, _mm512_loadu_pd(opt_signs + i + 8u));
            }
            const __m512d even = _mm512_unpacklo_pd(v0, v1);
            const __m512d odd = _mm512_unpackhi_pd(v0, v1);
            const __m512d s1 = _mm512_add_pd(even, odd);
            const __m512d d1 = _mm512_sub_pd(even, odd);
            __m512d r0 = _mm512_unpacklo_pd(s1, d1);
            __m512d r1 = _mm512_unpackhi_pd(s1, d1);
            if (do_scale) {
                r0 = _mm512_mul_pd(r0, vs);
                r1 = _mm512_mul_pd(r1, vs);
            }
            _mm512_storeu_pd(buf + i, r0);
            _mm512_storeu_pd(buf + i + 8u, r1);
        }
#endif
#if defined(__AVX2__)
        const __m256d vs256 = _mm256_set1_pd(opt_scale);
        for (; i + 8u <= total; i += 8u) {
            __m256d v0 = _mm256_loadu_pd(buf + i);
            __m256d v1 = _mm256_loadu_pd(buf + i + 4u);
            if (opt_signs) {
                v0 = _mm256_mul_pd(v0, _mm256_loadu_pd(opt_signs + i));
                v1 = _mm256_mul_pd(v1, _mm256_loadu_pd(opt_signs + i + 4u));
            }
            const __m256d even = _mm256_unpacklo_pd(v0, v1);
            const __m256d odd = _mm256_unpackhi_pd(v0, v1);
            const __m256d s1 = _mm256_add_pd(even, odd);
            const __m256d d1 = _mm256_sub_pd(even, odd);
            __m256d r0 = _mm256_unpacklo_pd(s1, d1);
            __m256d r1 = _mm256_unpackhi_pd(s1, d1);
            if (do_scale) {
                r0 = _mm256_mul_pd(r0, vs256);
                r1 = _mm256_mul_pd(r1, vs256);
            }
            _mm256_storeu_pd(buf + i, r0);
            _mm256_storeu_pd(buf + i + 4u, r1);
        }
#endif
        for (; i < total; i += 2u) {
            fwht_pow2_unnorm_inplace(buf + i, 2u, opt_signs ? opt_signs + i : nullptr, opt_scale, do_scale);
        }
        return;
    }
    if (pow2 == 4u) {
        std::size_t i = 0;
#if defined(__AVX512F__)
        const __m512d vs = _mm512_set1_pd(opt_scale);
        for (; i + 16u <= total; i += 16u) {
            __m512d v0 = _mm512_loadu_pd(buf + i);
            __m512d v1 = _mm512_loadu_pd(buf + i + 8u);
            if (opt_signs) {
                v0 = _mm512_mul_pd(v0, _mm512_loadu_pd(opt_signs + i));
                v1 = _mm512_mul_pd(v1, _mm512_loadu_pd(opt_signs + i + 8u));
            }
            const __m512d even = _mm512_unpacklo_pd(v0, v1);
            const __m512d odd = _mm512_unpackhi_pd(v0, v1);
            const __m512d s1 = _mm512_add_pd(even, odd);
            const __m512d d1 = _mm512_sub_pd(even, odd);
            const __m512d r0 = _mm512_unpacklo_pd(s1, d1);
            const __m512d r1 = _mm512_unpackhi_pd(s1, d1);

            const __m512d lo2 = _mm512_shuffle_f64x2(r0, r1, 0x88);
            const __m512d hi2 = _mm512_shuffle_f64x2(r0, r1, 0xDD);
            const __m512d s2 = _mm512_add_pd(lo2, hi2);
            const __m512d d2 = _mm512_sub_pd(lo2, hi2);

            const __m512d t0 = _mm512_shuffle_f64x2(s2, d2, 0x44);
            const __m512d t1 = _mm512_shuffle_f64x2(s2, d2, 0xEE);
            __m512d out0 = _mm512_shuffle_f64x2(t0, t0, 0xD8);
            __m512d out1 = _mm512_shuffle_f64x2(t1, t1, 0xD8);
            if (do_scale) {
                out0 = _mm512_mul_pd(out0, vs);
                out1 = _mm512_mul_pd(out1, vs);
            }
            _mm512_storeu_pd(buf + i, out0);
            _mm512_storeu_pd(buf + i + 8u, out1);
        }
#endif
#if defined(__AVX2__)
        const __m256d vs256 = _mm256_set1_pd(opt_scale);
        for (; i + 8u <= total; i += 8u) {
            __m256d v0 = _mm256_loadu_pd(buf + i);
            __m256d v1 = _mm256_loadu_pd(buf + i + 4u);
            if (opt_signs) {
                v0 = _mm256_mul_pd(v0, _mm256_loadu_pd(opt_signs + i));
                v1 = _mm256_mul_pd(v1, _mm256_loadu_pd(opt_signs + i + 4u));
            }
            const __m256d even = _mm256_unpacklo_pd(v0, v1);
            const __m256d odd = _mm256_unpackhi_pd(v0, v1);
            const __m256d s1 = _mm256_add_pd(even, odd);
            const __m256d d1 = _mm256_sub_pd(even, odd);
            const __m256d r0 = _mm256_unpacklo_pd(s1, d1);
            const __m256d r1 = _mm256_unpackhi_pd(s1, d1);

            const __m256d lo01 = _mm256_permute2f128_pd(r0, r1, 0x20);
            const __m256d hi23 = _mm256_permute2f128_pd(r0, r1, 0x31);
            const __m256d s2 = _mm256_add_pd(lo01, hi23);
            const __m256d d2 = _mm256_sub_pd(lo01, hi23);
            __m256d out0 = _mm256_permute2f128_pd(s2, d2, 0x20);
            __m256d out1 = _mm256_permute2f128_pd(s2, d2, 0x31);
            if (do_scale) {
                out0 = _mm256_mul_pd(out0, vs256);
                out1 = _mm256_mul_pd(out1, vs256);
            }
            _mm256_storeu_pd(buf + i, out0);
            _mm256_storeu_pd(buf + i + 4u, out1);
        }
#endif
        for (; i < total; i += 4u) {
            fwht_pow2_unnorm_inplace(buf + i, 4u, opt_signs ? opt_signs + i : nullptr, opt_scale, do_scale);
        }
        return;
    }
    if (pow2 == 8u) {
        std::size_t i = 0;
#if defined(__AVX512F__)
        const __m512d vs = _mm512_set1_pd(opt_scale);
        for (; i + 16u <= total; i += 16u) {
            __m512d v0 = _mm512_loadu_pd(buf + i);
            __m512d v1 = _mm512_loadu_pd(buf + i + 8u);
            if (opt_signs) {
                v0 = _mm512_mul_pd(v0, _mm512_loadu_pd(opt_signs + i));
                v1 = _mm512_mul_pd(v1, _mm512_loadu_pd(opt_signs + i + 8u));
            }
            fwht8_pair_avx512(v0, v1);
            if (do_scale) {
                v0 = _mm512_mul_pd(v0, vs);
                v1 = _mm512_mul_pd(v1, vs);
            }
            _mm512_storeu_pd(buf + i, v0);
            _mm512_storeu_pd(buf + i + 8u, v1);
        }
#endif
        for (; i < total; i += 8u) {
            fwht_pow2_unnorm_inplace(buf + i, 8u, opt_signs ? opt_signs + i : nullptr, opt_scale, do_scale);
        }
        return;
    }
    for (std::size_t b = 0; b < total; b += pow2) {
        fwht_pow2_unnorm_inplace(buf + b, pow2, opt_signs ? opt_signs + b : nullptr, opt_scale, do_scale);
    }
}

// ---------------------------------------------------------------------------
// 52-Add (+4 exact *0.5 shifts) Half-Skew-Williamson H_12 Butterfly
// ---------------------------------------------------------------------------

template <std::size_t W>
inline void apply_h12_hsw_regs(
    const typename SimdF64<W>::Reg (&x)[12],
    typename SimdF64<W>::Reg (&y)[12]) noexcept {
    using S = SimdF64<W>;
    using R = typename S::Reg;

    const R sx0 = S::add(S::add(x[0], x[4]), x[8]);
    const R sx1 = S::add(S::add(x[1], x[5]), x[9]);
    const R sx2 = S::add(S::add(x[2], x[6]), x[10]);
    const R sx3 = S::add(S::add(x[3], x[7]), x[11]);

    const R a0 = S::add(sx0, sx1);
    const R a1 = S::sub(sx0, sx1);
    const R b0 = S::add(sx2, sx3);
    const R b1 = S::sub(sx2, sx3);

    const R half = S::set1(0.5);
    const R neg_half = S::set1(-0.5);
    const R h0 = S::mul(half, S::add(a0, b0));
    const R h1 = S::mul(neg_half, S::add(a1, b1));
    const R h2 = S::mul(half, S::sub(b1, a1));
    const R h3 = S::mul(half, S::sub(b0, a0));

    // Block 0: y_0 = h - S_4 * (x0, x1, x2, x3)
    y[0] = S::sub(h0, S::add(S::add(x[1], x[2]), x[3]));
    y[1] = S::add(h1, S::sub(S::add(x[0], x[2]), x[3]));
    y[2] = S::add(h2, S::add(S::sub(x[0], x[1]), x[3]));
    y[3] = S::add(h3, S::sub(S::add(x[0], x[1]), x[2]));

    // Block 1: y_1 = h - S_4 * (x4, x5, x6, x7)
    y[4] = S::sub(h0, S::add(S::add(x[5], x[6]), x[7]));
    y[5] = S::add(h1, S::sub(S::add(x[4], x[6]), x[7]));
    y[6] = S::add(h2, S::add(S::sub(x[4], x[5]), x[7]));
    y[7] = S::add(h3, S::sub(S::add(x[4], x[5]), x[6]));

    // Block 2: y_2 = h - S_4 * (x8, x9, x10, x11)
    y[8] = S::sub(h0, S::add(S::add(x[9], x[10]), x[11]));
    y[9] = S::add(h1, S::sub(S::add(x[8], x[10]), x[11]));
    y[10] = S::add(h2, S::add(S::sub(x[8], x[9]), x[11]));
    y[11] = S::add(h3, S::sub(S::add(x[8], x[9]), x[10]));
}

template <std::size_t W>
inline void apply_h12_hsw_slice(
    double* base,
    std::size_t stride,
    std::size_t j,
    double scale = 1.0,
    bool do_scale = false) noexcept {
    using S = SimdF64<W>;
    using R = typename S::Reg;
    R x[12];
    R y[12];
    for (std::size_t k = 0; k < 12u; ++k) {
        x[k] = S::load(base + k * stride + j);
    }
    apply_h12_hsw_regs<W>(x, y);
    if (do_scale) {
        const R vs = S::set1(scale);
        for (std::size_t k = 0; k < 12u; ++k) {
            S::store(base + k * stride + j, S::mul(y[k], vs));
        }
    } else {
        for (std::size_t k = 0; k < 12u; ++k) {
            S::store(base + k * stride + j, y[k]);
        }
    }
}

inline void apply_h12_hsw_strided(
    double* buf,
    std::size_t total,
    std::size_t stride,
    double scale = 1.0,
    bool do_scale = false) noexcept {
    const std::size_t chunk = 12u * stride;
    std::size_t base = 0;

#if defined(__AVX512F__)
    if (stride == 4u) {
        // Pair 2 chunks of stride 4 (48 doubles each) into full 512-bit ZMM registers (e.g. D = 960).
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 2u * chunk <= total; base += 2u * chunk) {
            double* p0 = buf + base;
            double* p1 = buf + base + chunk;
            __m512d x[12];
            __m512d y[12];
            for (std::size_t k = 0; k < 12u; ++k) {
                const __m256d lo = _mm256_loadu_pd(p0 + k * 4u);
                const __m256d hi = _mm256_loadu_pd(p1 + k * 4u);
                x[k] = _mm512_insertf64x4(_mm512_castpd256_pd512(lo), hi, 1);
            }
            apply_h12_hsw_regs<8>(x, y);
            for (std::size_t k = 0; k < 12u; ++k) {
                const __m512d outv = do_scale ? _mm512_mul_pd(y[k], vs) : y[k];
                _mm256_storeu_pd(p0 + k * 4u, _mm512_castpd512_pd256(outv));
                _mm256_storeu_pd(p1 + k * 4u, _mm512_extractf64x4_pd(outv, 1));
            }
        }
    } else if (stride == 1u) {
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 8u * 12u <= total; base += 8u * 12u) {
            double* p = buf + base;
            __m512d x[12];
            __m512d y[12];
            for (std::size_t k = 0; k < 12u; ++k) {
                x[k] = _mm512_setr_pd(
                    p[0u + k], p[12u + k], p[24u + k], p[36u + k],
                    p[48u + k], p[60u + k], p[72u + k], p[84u + k]);
            }
            apply_h12_hsw_regs<8>(x, y);
            alignas(64) double tmp[8];
            for (std::size_t k = 0; k < 12u; ++k) {
                const __m512d outv = do_scale ? _mm512_mul_pd(y[k], vs) : y[k];
                _mm512_store_pd(tmp, outv);
                p[0u + k] = tmp[0]; p[12u + k] = tmp[1]; p[24u + k] = tmp[2]; p[36u + k] = tmp[3];
                p[48u + k] = tmp[4]; p[60u + k] = tmp[5]; p[72u + k] = tmp[6]; p[84u + k] = tmp[7];
            }
        }
    }
#endif
#if defined(__AVX2__)
    if (stride == 1u) {
        const __m256d vs256 = _mm256_set1_pd(scale);
        for (; base + 4u * 12u <= total; base += 4u * 12u) {
            double* p = buf + base;
            __m256d x[12];
            __m256d y[12];
            for (std::size_t k = 0; k < 12u; ++k) {
                x[k] = _mm256_setr_pd(p[0u + k], p[12u + k], p[24u + k], p[36u + k]);
            }
            apply_h12_hsw_regs<4>(x, y);
            alignas(32) double tmp[4];
            for (std::size_t k = 0; k < 12u; ++k) {
                const __m256d outv = do_scale ? _mm256_mul_pd(y[k], vs256) : y[k];
                _mm256_store_pd(tmp, outv);
                p[0u + k] = tmp[0]; p[12u + k] = tmp[1]; p[24u + k] = tmp[2]; p[36u + k] = tmp[3];
            }
        }
    }
#endif

    for (; base < total; base += chunk) {
        double* p = buf + base;
        std::size_t j = 0;
#if defined(__AVX512F__)
        for (; j + 8u <= stride; j += 8u) {
            apply_h12_hsw_slice<8>(p, stride, j, scale, do_scale);
        }
#endif
#if defined(__AVX2__)
        for (; j + 4u <= stride; j += 4u) {
            apply_h12_hsw_slice<4>(p, stride, j, scale, do_scale);
        }
#endif
#if CONE_RABITQ_HAS_SSE2
        for (; j + 2u <= stride; j += 2u) {
            apply_h12_hsw_slice<2>(p, stride, j, scale, do_scale);
        }
#endif
        for (; j < stride; ++j) {
            apply_h12_hsw_slice<1>(p, stride, j, scale, do_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// 51-Op (42 adds/subs + 9 muls-by-3) GF(9) = F_3 x F_3 C_10 Conference Core
// ---------------------------------------------------------------------------

/// Computes y = C_10 * x with exact norm^2 = 9 (exact rational orthogonal factor 3).
/// Replaces `2.0 * r` / `2.0 * c` with IEEE-754 bit-exact `r + r` / `c + c` (eliminating 6 muls).
template <std::size_t W>
inline void apply_c10_gf9_regs(
    const typename SimdF64<W>::Reg (&x)[10],
    typename SimdF64<W>::Reg (&y)[10]) noexcept {
    using S = SimdF64<W>;
    using R = typename S::Reg;

    const R r0 = S::add(S::add(x[1], x[2]), x[3]);
    const R r1 = S::add(S::add(x[4], x[5]), x[6]);
    const R r2 = S::add(S::add(x[7], x[8]), x[9]);
    const R s9 = S::add(S::add(r0, r1), r2);

    const R c0 = S::add(S::add(x[1], x[4]), x[7]);
    const R c1 = S::add(S::add(x[2], x[5]), x[8]);
    const R c2 = S::add(S::add(x[3], x[6]), x[9]);

    const R three = S::set1(3.0);

    const R t0 = S::sub(x[0], s9);
    const R p0 = S::add(t0, S::add(r0, r0));
    const R p1 = S::add(t0, S::add(r1, r1));
    const R p2 = S::add(t0, S::add(r2, r2));

    const R q0 = S::add(c0, c0);
    const R q1 = S::add(c1, c1);
    const R q2 = S::add(c2, c2);

    y[0] = s9;
    y[1] = S::sub(S::add(p0, q0), S::mul(three, x[1]));
    y[2] = S::sub(S::add(p0, q1), S::mul(three, x[2]));
    y[3] = S::sub(S::add(p0, q2), S::mul(three, x[3]));
    y[4] = S::sub(S::add(p1, q0), S::mul(three, x[4]));
    y[5] = S::sub(S::add(p1, q1), S::mul(three, x[5]));
    y[6] = S::sub(S::add(p1, q2), S::mul(three, x[6]));
    y[7] = S::sub(S::add(p2, q0), S::mul(three, x[7]));
    y[8] = S::sub(S::add(p2, q1), S::mul(three, x[8]));
    y[9] = S::sub(S::add(p2, q2), S::mul(three, x[9]));
}

template <std::size_t W>
inline void apply_c10_gf9_slice(
    double* base,
    std::size_t stride,
    std::size_t j,
    double scale = 1.0,
    bool do_scale = false) noexcept {
    using S = SimdF64<W>;
    using R = typename S::Reg;
    R x[10];
    R y[10];
    for (std::size_t k = 0; k < 10u; ++k) {
        x[k] = S::load(base + k * stride + j);
    }
    apply_c10_gf9_regs<W>(x, y);
    if (do_scale) {
        const R vs = S::set1(scale);
        for (std::size_t k = 0; k < 10u; ++k) {
            S::store(base + k * stride + j, S::mul(y[k], vs));
        }
    } else {
        for (std::size_t k = 0; k < 10u; ++k) {
            S::store(base + k * stride + j, y[k]);
        }
    }
}

inline void apply_c10_gf9_strided(
    double* buf,
    std::size_t total,
    std::size_t stride,
    double scale = 1.0,
    bool do_scale = false) noexcept {
    const std::size_t chunk = 10u * stride;
    std::size_t base = 0;

#if defined(__AVX512F__)
    if (stride == 1u) {
        // Pack 8 contiguous 10-element chunks into full 512-bit ZMM registers (2.7x faster at D = 200, 1000).
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 80u <= total; base += 80u) {
            double* p = buf + base;
            __m512d x[10];
            __m512d y[10];
            for (std::size_t k = 0; k < 10u; ++k) {
                x[k] = _mm512_setr_pd(
                    p[0u + k], p[10u + k], p[20u + k], p[30u + k],
                    p[40u + k], p[50u + k], p[60u + k], p[70u + k]);
            }
            apply_c10_gf9_regs<8>(x, y);
            alignas(64) double tmp[8];
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m512d outv = do_scale ? _mm512_mul_pd(y[k], vs) : y[k];
                _mm512_store_pd(tmp, outv);
                p[0u + k] = tmp[0]; p[10u + k] = tmp[1]; p[20u + k] = tmp[2]; p[30u + k] = tmp[3];
                p[40u + k] = tmp[4]; p[50u + k] = tmp[5]; p[60u + k] = tmp[6]; p[70u + k] = tmp[7];
            }
        }
    } else if (stride == 4u) {
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 2u * chunk <= total; base += 2u * chunk) {
            double* p0 = buf + base;
            double* p1 = buf + base + chunk;
            __m512d x[10];
            __m512d y[10];
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m256d lo = _mm256_loadu_pd(p0 + k * 4u);
                const __m256d hi = _mm256_loadu_pd(p1 + k * 4u);
                x[k] = _mm512_insertf64x4(_mm512_castpd256_pd512(lo), hi, 1);
            }
            apply_c10_gf9_regs<8>(x, y);
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m512d outv = do_scale ? _mm512_mul_pd(y[k], vs) : y[k];
                _mm256_storeu_pd(p0 + k * 4u, _mm512_castpd512_pd256(outv));
                _mm256_storeu_pd(p1 + k * 4u, _mm512_extractf64x4_pd(outv, 1));
            }
        }
    }
#endif
#if defined(__AVX2__)
    if (stride == 1u) {
        const __m256d vs256 = _mm256_set1_pd(scale);
        for (; base + 40u <= total; base += 40u) {
            double* p = buf + base;
            __m256d x[10];
            __m256d y[10];
            for (std::size_t k = 0; k < 10u; ++k) {
                x[k] = _mm256_setr_pd(p[0u + k], p[10u + k], p[20u + k], p[30u + k]);
            }
            apply_c10_gf9_regs<4>(x, y);
            alignas(32) double tmp[4];
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m256d outv = do_scale ? _mm256_mul_pd(y[k], vs256) : y[k];
                _mm256_store_pd(tmp, outv);
                p[0u + k] = tmp[0]; p[10u + k] = tmp[1]; p[20u + k] = tmp[2]; p[30u + k] = tmp[3];
            }
        }
    }
#endif

    for (; base < total; base += chunk) {
        double* p = buf + base;
        std::size_t j = 0;
#if defined(__AVX512F__)
        for (; j + 8u <= stride; j += 8u) {
            apply_c10_gf9_slice<8>(p, stride, j, scale, do_scale);
        }
#endif
#if defined(__AVX2__)
        for (; j + 4u <= stride; j += 4u) {
            apply_c10_gf9_slice<4>(p, stride, j, scale, do_scale);
        }
#endif
#if CONE_RABITQ_HAS_SSE2
        for (; j + 2u <= stride; j += 2u) {
            apply_c10_gf9_slice<2>(p, stride, j, scale, do_scale);
        }
#endif
        for (; j < stride; ++j) {
            apply_c10_gf9_slice<1>(p, stride, j, scale, do_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// 142-Op (124 adds/subs + 18 muls-by-3) Paley-II GF(9) H_20 Butterfly
// ---------------------------------------------------------------------------

#if defined(__AVX512F__)
/// Pure AVX512F 8x8 double-precision in-register matrix transpose (zero AVX512DQ dependency).
inline void transpose8x8_avx512(__m512d (&r)[8]) noexcept {
    const __m512d t0 = _mm512_unpacklo_pd(r[0], r[1]);
    const __m512d t1 = _mm512_unpackhi_pd(r[0], r[1]);
    const __m512d t2 = _mm512_unpacklo_pd(r[2], r[3]);
    const __m512d t3 = _mm512_unpackhi_pd(r[2], r[3]);
    const __m512d t4 = _mm512_unpacklo_pd(r[4], r[5]);
    const __m512d t5 = _mm512_unpackhi_pd(r[4], r[5]);
    const __m512d t6 = _mm512_unpacklo_pd(r[6], r[7]);
    const __m512d t7 = _mm512_unpackhi_pd(r[6], r[7]);

    const __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
    const __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
    const __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xDD);
    const __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xDD);
    const __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x88);
    const __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x88);
    const __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xDD);
    const __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xDD);

    r[0] = _mm512_shuffle_f64x2(s0, s4, 0x88);
    r[1] = _mm512_shuffle_f64x2(s1, s5, 0x88);
    r[2] = _mm512_shuffle_f64x2(s2, s6, 0x88);
    r[3] = _mm512_shuffle_f64x2(s3, s7, 0x88);
    r[4] = _mm512_shuffle_f64x2(s0, s4, 0xDD);
    r[5] = _mm512_shuffle_f64x2(s1, s5, 0xDD);
    r[6] = _mm512_shuffle_f64x2(s2, s6, 0xDD);
    r[7] = _mm512_shuffle_f64x2(s3, s7, 0xDD);
}

inline void pack8x2_avx512(const __m128d (&h)[8], __m512d& v0, __m512d& v1) noexcept {
    const __m256d lo0 = _mm256_insertf128_pd(
        _mm256_castpd128_pd256(_mm_unpacklo_pd(h[0], h[1])), _mm_unpacklo_pd(h[2], h[3]), 1);
    const __m256d hi0 = _mm256_insertf128_pd(
        _mm256_castpd128_pd256(_mm_unpacklo_pd(h[4], h[5])), _mm_unpacklo_pd(h[6], h[7]), 1);
    v0 = _mm512_insertf64x4(_mm512_castpd256_pd512(lo0), hi0, 1);

    const __m256d lo1 = _mm256_insertf128_pd(
        _mm256_castpd128_pd256(_mm_unpackhi_pd(h[0], h[1])), _mm_unpackhi_pd(h[2], h[3]), 1);
    const __m256d hi1 = _mm256_insertf128_pd(
        _mm256_castpd128_pd256(_mm_unpackhi_pd(h[4], h[5])), _mm_unpackhi_pd(h[6], h[7]), 1);
    v1 = _mm512_insertf64x4(_mm512_castpd256_pd512(lo1), hi1, 1);
}

inline void store8x2_strided_avx512(
    double* p,
    std::size_t row_stride,
    std::size_t off,
    __m512d v0,
    __m512d v1) noexcept {
    const __m512d lo = _mm512_unpacklo_pd(v0, v1);
    const __m512d hi = _mm512_unpackhi_pd(v0, v1);
    const __m256d lo_a = _mm512_castpd512_pd256(lo);
    const __m256d lo_b = _mm512_extractf64x4_pd(lo, 1);
    const __m256d hi_a = _mm512_castpd512_pd256(hi);
    const __m256d hi_b = _mm512_extractf64x4_pd(hi, 1);
    _mm_storeu_pd(p + 0u * row_stride + off, _mm256_castpd256_pd128(lo_a));
    _mm_storeu_pd(p + 1u * row_stride + off, _mm256_castpd256_pd128(hi_a));
    _mm_storeu_pd(p + 2u * row_stride + off, _mm256_extractf128_pd(lo_a, 1));
    _mm_storeu_pd(p + 3u * row_stride + off, _mm256_extractf128_pd(hi_a, 1));
    _mm_storeu_pd(p + 4u * row_stride + off, _mm256_castpd256_pd128(lo_b));
    _mm_storeu_pd(p + 5u * row_stride + off, _mm256_castpd256_pd128(hi_b));
    _mm_storeu_pd(p + 6u * row_stride + off, _mm256_extractf128_pd(lo_b, 1));
    _mm_storeu_pd(p + 7u * row_stride + off, _mm256_extractf128_pd(hi_b, 1));
}
#endif

#if defined(__AVX2__)
/// Pure AVX2 4x4 double-precision in-register matrix transpose.
inline void transpose4x4_avx2(__m256d (&r)[4]) noexcept {
    const __m256d t0 = _mm256_unpacklo_pd(r[0], r[1]);
    const __m256d t1 = _mm256_unpackhi_pd(r[0], r[1]);
    const __m256d t2 = _mm256_unpacklo_pd(r[2], r[3]);
    const __m256d t3 = _mm256_unpackhi_pd(r[2], r[3]);
    r[0] = _mm256_permute2f128_pd(t0, t2, 0x20);
    r[1] = _mm256_permute2f128_pd(t1, t3, 0x20);
    r[2] = _mm256_permute2f128_pd(t0, t2, 0x31);
    r[3] = _mm256_permute2f128_pd(t1, t3, 0x31);
}

inline void store4x2_strided_avx2(
    double* p,
    std::size_t row_stride,
    std::size_t off,
    __m256d v0,
    __m256d v1) noexcept {
    const __m256d lo = _mm256_unpacklo_pd(v0, v1);
    const __m256d hi = _mm256_unpackhi_pd(v0, v1);
    _mm_storeu_pd(p + 0u * row_stride + off, _mm256_castpd256_pd128(lo));
    _mm_storeu_pd(p + 1u * row_stride + off, _mm256_castpd256_pd128(hi));
    _mm_storeu_pd(p + 2u * row_stride + off, _mm256_extractf128_pd(lo, 1));
    _mm_storeu_pd(p + 3u * row_stride + off, _mm256_extractf128_pd(hi, 1));
}
#endif

/// Computes H_20 * (a, b) = (C_10(a+b) + (a-b), C_10(a-b) - (a+b)) with exact +-1 entries (norm^2 = 20).
template <std::size_t W>
inline void apply_h20_paley2_slice(
    double* base,
    std::size_t stride,
    std::size_t j,
    double scale = 1.0,
    bool do_scale = false) noexcept {
    using S = SimdF64<W>;
    using R = typename S::Reg;
    R u[10];
    R w[10];
    for (std::size_t k = 0; k < 10u; ++k) {
        const R a = S::load(base + k * stride + j);
        const R b = S::load(base + (k + 10u) * stride + j);
        u[k] = S::add(a, b);
        w[k] = S::sub(a, b);
    }
    R cu[10];
    apply_c10_gf9_regs<W>(u, cu);
    if (do_scale) {
        const R vs = S::set1(scale);
        for (std::size_t k = 0; k < 10u; ++k) {
            S::store(base + k * stride + j, S::mul(S::add(cu[k], w[k]), vs));
        }
        R cw[10];
        apply_c10_gf9_regs<W>(w, cw);
        for (std::size_t k = 0; k < 10u; ++k) {
            S::store(base + (k + 10u) * stride + j, S::mul(S::sub(cw[k], u[k]), vs));
        }
    } else {
        for (std::size_t k = 0; k < 10u; ++k) {
            S::store(base + k * stride + j, S::add(cu[k], w[k]));
        }
        R cw[10];
        apply_c10_gf9_regs<W>(w, cw);
        for (std::size_t k = 0; k < 10u; ++k) {
            S::store(base + (k + 10u) * stride + j, S::sub(cw[k], u[k]));
        }
    }
}

inline void apply_h20_paley2_strided(
    double* buf,
    std::size_t total,
    std::size_t stride,
    double scale = 1.0,
    bool do_scale = false) noexcept {
    const std::size_t chunk = 20u * stride;
    std::size_t base = 0;

#if defined(__AVX512F__)
    if (stride == 4u) {
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 2u * chunk <= total; base += 2u * chunk) {
            double* p0 = buf + base;
            double* p1 = buf + base + chunk;
            __m512d u[10];
            __m512d w[10];
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m512d a = _mm512_insertf64x4(
                    _mm512_castpd256_pd512(_mm256_loadu_pd(p0 + k * 4u)),
                    _mm256_loadu_pd(p1 + k * 4u),
                    1);
                const __m512d b = _mm512_insertf64x4(
                    _mm512_castpd256_pd512(_mm256_loadu_pd(p0 + (k + 10u) * 4u)),
                    _mm256_loadu_pd(p1 + (k + 10u) * 4u),
                    1);
                u[k] = _mm512_add_pd(a, b);
                w[k] = _mm512_sub_pd(a, b);
            }
            __m512d cu[10];
            apply_c10_gf9_regs<8>(u, cu);
            for (std::size_t k = 0; k < 10u; ++k) {
                __m512d outv = _mm512_add_pd(cu[k], w[k]);
                if (do_scale) outv = _mm512_mul_pd(outv, vs);
                _mm256_storeu_pd(p0 + k * 4u, _mm512_castpd512_pd256(outv));
                _mm256_storeu_pd(p1 + k * 4u, _mm512_extractf64x4_pd(outv, 1));
            }
            __m512d cw[10];
            apply_c10_gf9_regs<8>(w, cw);
            for (std::size_t k = 0; k < 10u; ++k) {
                __m512d outv = _mm512_sub_pd(cw[k], u[k]);
                if (do_scale) outv = _mm512_mul_pd(outv, vs);
                _mm256_storeu_pd(p0 + (k + 10u) * 4u, _mm512_castpd512_pd256(outv));
                _mm256_storeu_pd(p1 + (k + 10u) * 4u, _mm512_extractf64x4_pd(outv, 1));
            }
        }
    } else if (stride == 2u) {
        // Pack 4 chunks of stride 2 (40 doubles each = 160 doubles) into 512-bit ZMM registers (e.g. D = 800).
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 4u * chunk <= total; base += 4u * chunk) {
            double* p0 = buf + base;
            double* p1 = buf + base + chunk;
            double* p2 = buf + base + 2u * chunk;
            double* p3 = buf + base + 3u * chunk;
            __m512d u[10];
            __m512d w[10];
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m256d a_lo = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0 + k * 2u)), _mm_loadu_pd(p1 + k * 2u), 1);
                const __m256d a_hi = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p2 + k * 2u)), _mm_loadu_pd(p3 + k * 2u), 1);
                const __m512d a = _mm512_insertf64x4(_mm512_castpd256_pd512(a_lo), a_hi, 1);
                const __m256d b_lo = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0 + (k + 10u) * 2u)),
                    _mm_loadu_pd(p1 + (k + 10u) * 2u),
                    1);
                const __m256d b_hi = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p2 + (k + 10u) * 2u)),
                    _mm_loadu_pd(p3 + (k + 10u) * 2u),
                    1);
                const __m512d b = _mm512_insertf64x4(_mm512_castpd256_pd512(b_lo), b_hi, 1);
                u[k] = _mm512_add_pd(a, b);
                w[k] = _mm512_sub_pd(a, b);
            }
            __m512d cu[10];
            apply_c10_gf9_regs<8>(u, cu);
            for (std::size_t k = 0; k < 10u; ++k) {
                __m512d outv = _mm512_add_pd(cu[k], w[k]);
                if (do_scale) outv = _mm512_mul_pd(outv, vs);
                const __m256d lo = _mm512_castpd512_pd256(outv);
                const __m256d hi = _mm512_extractf64x4_pd(outv, 1);
                _mm_storeu_pd(p0 + k * 2u, _mm256_castpd256_pd128(lo));
                _mm_storeu_pd(p1 + k * 2u, _mm256_extractf128_pd(lo, 1));
                _mm_storeu_pd(p2 + k * 2u, _mm256_castpd256_pd128(hi));
                _mm_storeu_pd(p3 + k * 2u, _mm256_extractf128_pd(hi, 1));
            }
            __m512d cw[10];
            apply_c10_gf9_regs<8>(w, cw);
            for (std::size_t k = 0; k < 10u; ++k) {
                __m512d outv = _mm512_sub_pd(cw[k], u[k]);
                if (do_scale) outv = _mm512_mul_pd(outv, vs);
                const __m256d lo = _mm512_castpd512_pd256(outv);
                const __m256d hi = _mm512_extractf64x4_pd(outv, 1);
                _mm_storeu_pd(p0 + (k + 10u) * 2u, _mm256_castpd256_pd128(lo));
                _mm_storeu_pd(p1 + (k + 10u) * 2u, _mm256_extractf128_pd(lo, 1));
                _mm_storeu_pd(p2 + (k + 10u) * 2u, _mm256_castpd256_pd128(hi));
                _mm_storeu_pd(p3 + (k + 10u) * 2u, _mm256_extractf128_pd(hi, 1));
            }
        }
    } else if (stride == 1u) {
        // Pack 8 contiguous 20-element chunks (160 doubles) via in-register 8x8 + 8x2 transposes
        // after fused contiguous a +- b pre-butterflies (0.0-ULP bit-exact, zero AVX512DQ ops).
        const __m512d vs = _mm512_set1_pd(scale);
        for (; base + 8u * 20u <= total; base += 8u * 20u) {
            double* p = buf + base;
            __m512d u_lo[8];
            __m512d w_lo[8];
            __m128d u_hi[8];
            __m128d w_hi[8];
            for (std::size_t c = 0; c < 8u; ++c) {
                const __m512d a0 = _mm512_loadu_pd(p + c * 20u);
                const __m512d b0 = _mm512_loadu_pd(p + c * 20u + 10u);
                u_lo[c] = _mm512_add_pd(a0, b0);
                w_lo[c] = _mm512_sub_pd(a0, b0);
                const __m128d a1 = _mm_loadu_pd(p + c * 20u + 8u);
                const __m128d b1 = _mm_loadu_pd(p + c * 20u + 18u);
                u_hi[c] = _mm_add_pd(a1, b1);
                w_hi[c] = _mm_sub_pd(a1, b1);
            }
            transpose8x8_avx512(u_lo);
            transpose8x8_avx512(w_lo);
            __m512d u[10];
            __m512d w[10];
            for (std::size_t k = 0; k < 8u; ++k) {
                u[k] = u_lo[k];
                w[k] = w_lo[k];
            }
            pack8x2_avx512(u_hi, u[8], u[9]);
            pack8x2_avx512(w_hi, w[8], w[9]);

            __m512d cu[10];
            apply_c10_gf9_regs<8>(u, cu);
            __m512d oa[8];
            for (std::size_t k = 0; k < 8u; ++k) {
                __m512d outv = _mm512_add_pd(cu[k], w[k]);
                if (do_scale) outv = _mm512_mul_pd(outv, vs);
                oa[k] = outv;
            }
            transpose8x8_avx512(oa);
            for (std::size_t c = 0; c < 8u; ++c) {
                _mm512_storeu_pd(p + c * 20u, oa[c]);
            }
            __m512d oa8 = _mm512_add_pd(cu[8], w[8]);
            __m512d oa9 = _mm512_add_pd(cu[9], w[9]);
            if (do_scale) {
                oa8 = _mm512_mul_pd(oa8, vs);
                oa9 = _mm512_mul_pd(oa9, vs);
            }
            store8x2_strided_avx512(p, 20u, 8u, oa8, oa9);

            __m512d cw[10];
            apply_c10_gf9_regs<8>(w, cw);
            __m512d ob[8];
            for (std::size_t k = 0; k < 8u; ++k) {
                __m512d outv = _mm512_sub_pd(cw[k], u[k]);
                if (do_scale) outv = _mm512_mul_pd(outv, vs);
                ob[k] = outv;
            }
            transpose8x8_avx512(ob);
            for (std::size_t c = 0; c < 8u; ++c) {
                _mm512_storeu_pd(p + c * 20u + 10u, ob[c]);
            }
            __m512d ob8 = _mm512_sub_pd(cw[8], u[8]);
            __m512d ob9 = _mm512_sub_pd(cw[9], u[9]);
            if (do_scale) {
                ob8 = _mm512_mul_pd(ob8, vs);
                ob9 = _mm512_mul_pd(ob9, vs);
            }
            store8x2_strided_avx512(p, 20u, 18u, ob8, ob9);
        }
    }
#endif
#if defined(__AVX2__)
    if (stride == 2u) {
        // Pack 2 chunks of stride 2 (40 doubles each = 80 doubles) into 256-bit YMM registers.
        const __m256d vs256 = _mm256_set1_pd(scale);
        for (; base + 2u * chunk <= total; base += 2u * chunk) {
            double* p0 = buf + base;
            double* p1 = buf + base + chunk;
            __m256d u[10];
            __m256d w[10];
            for (std::size_t k = 0; k < 10u; ++k) {
                const __m256d a = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0 + k * 2u)), _mm_loadu_pd(p1 + k * 2u), 1);
                const __m256d b = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0 + (k + 10u) * 2u)),
                    _mm_loadu_pd(p1 + (k + 10u) * 2u),
                    1);
                u[k] = _mm256_add_pd(a, b);
                w[k] = _mm256_sub_pd(a, b);
            }
            __m256d cu[10];
            apply_c10_gf9_regs<4>(u, cu);
            for (std::size_t k = 0; k < 10u; ++k) {
                __m256d outv = _mm256_add_pd(cu[k], w[k]);
                if (do_scale) outv = _mm256_mul_pd(outv, vs256);
                _mm_storeu_pd(p0 + k * 2u, _mm256_castpd256_pd128(outv));
                _mm_storeu_pd(p1 + k * 2u, _mm256_extractf128_pd(outv, 1));
            }
            __m256d cw[10];
            apply_c10_gf9_regs<4>(w, cw);
            for (std::size_t k = 0; k < 10u; ++k) {
                __m256d outv = _mm256_sub_pd(cw[k], u[k]);
                if (do_scale) outv = _mm256_mul_pd(outv, vs256);
                _mm_storeu_pd(p0 + (k + 10u) * 2u, _mm256_castpd256_pd128(outv));
                _mm_storeu_pd(p1 + (k + 10u) * 2u, _mm256_extractf128_pd(outv, 1));
            }
        }
    } else if (stride == 1u) {
        // Pack 4 contiguous 20-element chunks (80 doubles) via in-register 4x4 + 4x2 transposes.
        // Also handles the 4-chunk remainder after AVX-512 (e.g. D = 400 = 2 * 160 + 80 -> 0 scalar tail).
        const __m256d vs256 = _mm256_set1_pd(scale);
        for (; base + 4u * 20u <= total; base += 4u * 20u) {
            double* p = buf + base;
            __m256d u0[4];
            __m256d u1[4];
            __m256d w0[4];
            __m256d w1[4];
            __m128d u2[4];
            __m128d w2[4];
            for (std::size_t c = 0; c < 4u; ++c) {
                const __m256d a0 = _mm256_loadu_pd(p + c * 20u);
                const __m256d b0 = _mm256_loadu_pd(p + c * 20u + 10u);
                u0[c] = _mm256_add_pd(a0, b0);
                w0[c] = _mm256_sub_pd(a0, b0);
                const __m256d a1 = _mm256_loadu_pd(p + c * 20u + 4u);
                const __m256d b1 = _mm256_loadu_pd(p + c * 20u + 14u);
                u1[c] = _mm256_add_pd(a1, b1);
                w1[c] = _mm256_sub_pd(a1, b1);
                const __m128d a2 = _mm_loadu_pd(p + c * 20u + 8u);
                const __m128d b2 = _mm_loadu_pd(p + c * 20u + 18u);
                u2[c] = _mm_add_pd(a2, b2);
                w2[c] = _mm_sub_pd(a2, b2);
            }
            transpose4x4_avx2(u0);
            transpose4x4_avx2(u1);
            transpose4x4_avx2(w0);
            transpose4x4_avx2(w1);
            __m256d u[10];
            __m256d w[10];
            for (std::size_t k = 0; k < 4u; ++k) {
                u[k] = u0[k];
                u[k + 4u] = u1[k];
                w[k] = w0[k];
                w[k + 4u] = w1[k];
            }
            u[8] = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_unpacklo_pd(u2[0], u2[1])), _mm_unpacklo_pd(u2[2], u2[3]), 1);
            u[9] = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_unpackhi_pd(u2[0], u2[1])), _mm_unpackhi_pd(u2[2], u2[3]), 1);
            w[8] = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_unpacklo_pd(w2[0], w2[1])), _mm_unpacklo_pd(w2[2], w2[3]), 1);
            w[9] = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_unpackhi_pd(w2[0], w2[1])), _mm_unpackhi_pd(w2[2], w2[3]), 1);

            __m256d cu[10];
            apply_c10_gf9_regs<4>(u, cu);
            __m256d oa0[4];
            __m256d oa1[4];
            for (std::size_t k = 0; k < 4u; ++k) {
                __m256d v0 = _mm256_add_pd(cu[k], w[k]);
                __m256d v1 = _mm256_add_pd(cu[k + 4u], w[k + 4u]);
                if (do_scale) {
                    v0 = _mm256_mul_pd(v0, vs256);
                    v1 = _mm256_mul_pd(v1, vs256);
                }
                oa0[k] = v0;
                oa1[k] = v1;
            }
            transpose4x4_avx2(oa0);
            transpose4x4_avx2(oa1);
            for (std::size_t c = 0; c < 4u; ++c) {
                _mm256_storeu_pd(p + c * 20u, oa0[c]);
                _mm256_storeu_pd(p + c * 20u + 4u, oa1[c]);
            }
            __m256d oa8 = _mm256_add_pd(cu[8], w[8]);
            __m256d oa9 = _mm256_add_pd(cu[9], w[9]);
            if (do_scale) {
                oa8 = _mm256_mul_pd(oa8, vs256);
                oa9 = _mm256_mul_pd(oa9, vs256);
            }
            store4x2_strided_avx2(p, 20u, 8u, oa8, oa9);

            __m256d cw[10];
            apply_c10_gf9_regs<4>(w, cw);
            __m256d ob0[4];
            __m256d ob1[4];
            for (std::size_t k = 0; k < 4u; ++k) {
                __m256d v0 = _mm256_sub_pd(cw[k], u[k]);
                __m256d v1 = _mm256_sub_pd(cw[k + 4u], u[k + 4u]);
                if (do_scale) {
                    v0 = _mm256_mul_pd(v0, vs256);
                    v1 = _mm256_mul_pd(v1, vs256);
                }
                ob0[k] = v0;
                ob1[k] = v1;
            }
            transpose4x4_avx2(ob0);
            transpose4x4_avx2(ob1);
            for (std::size_t c = 0; c < 4u; ++c) {
                _mm256_storeu_pd(p + c * 20u + 10u, ob0[c]);
                _mm256_storeu_pd(p + c * 20u + 14u, ob1[c]);
            }
            __m256d ob8 = _mm256_sub_pd(cw[8], u[8]);
            __m256d ob9 = _mm256_sub_pd(cw[9], u[9]);
            if (do_scale) {
                ob8 = _mm256_mul_pd(ob8, vs256);
                ob9 = _mm256_mul_pd(ob9, vs256);
            }
            store4x2_strided_avx2(p, 20u, 18u, ob8, ob9);
        }
    }
#endif

    for (; base < total; base += chunk) {
        double* p = buf + base;
        std::size_t j = 0;
#if defined(__AVX512F__)
        for (; j + 8u <= stride; j += 8u) {
            apply_h20_paley2_slice<8>(p, stride, j, scale, do_scale);
        }
#endif
#if defined(__AVX2__)
        for (; j + 4u <= stride; j += 4u) {
            apply_h20_paley2_slice<4>(p, stride, j, scale, do_scale);
        }
#endif
#if CONE_RABITQ_HAS_SSE2
        for (; j + 2u <= stride; j += 2u) {
            apply_h20_paley2_slice<2>(p, stride, j, scale, do_scale);
        }
#endif
        for (; j < stride; ++j) {
            apply_h20_paley2_slice<1>(p, stride, j, scale, do_scale);
        }
    }
}

/// Bit-exact SIMD-accelerated normalized radix-2 FWHT (matches scalar & Hippo bit-for-bit).
inline void fwht_pow2_inplace(
    double* buf,
    std::size_t n,
    const double* opt_signs = nullptr) noexcept {
    fwht_pow2_unnorm_inplace(buf, n, opt_signs, 1.0 / std::sqrt(static_cast<double>(n)), true);
}

template <std::size_t W>
inline void mix3_slice(double* buf, std::size_t block, std::size_t j) noexcept {
    using S = SimdF64<W>;
    using R = typename S::Reg;
    constexpr double kTwoThirds = 2.0 / 3.0;
    const R two_thirds = S::set1(kTwoThirds);
    const R a = S::load(buf + j);
    const R b = S::load(buf + block + j);
    const R c = S::load(buf + 2u * block + j);
    const R s = S::mul(two_thirds, S::add(S::add(a, b), c));
    S::store(buf + j, S::sub(s, a));
    S::store(buf + block + j, S::sub(s, b));
    S::store(buf + 2u * block + j, S::sub(s, c));
}

/// Bit-exact SIMD-accelerated 3x3 Householder Mix3 (matches scalar & Hippo bit-for-bit).
inline void mix3_inplace(double* buf, std::size_t block) noexcept {
    std::size_t j = 0;
#if defined(__AVX512F__)
    for (; j + 8u <= block; j += 8u) {
        mix3_slice<8>(buf, block, j);
    }
#endif
#if defined(__AVX2__)
    for (; j + 4u <= block; j += 4u) {
        mix3_slice<4>(buf, block, j);
    }
#endif
#if CONE_RABITQ_HAS_SSE2
    for (; j + 2u <= block; j += 2u) {
        mix3_slice<2>(buf, block, j);
    }
#endif
    for (; j < block; ++j) {
        mix3_slice<1>(buf, block, j);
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
///   3. Wht3Mix3 (zero-padding 3 * 2^k, bit-exact with Hippo at D = 768),
///   4. KroneckerHadamard (SIMD-native zero-padding / minimal-padding Kronecker products of
///      52-add Half-Skew-Williamson H_12, 142-op Paley-II GF(9) H_20, 51-op C_10, and H_{2^m}).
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
        } else if (kind_ == RotatorKind::KroneckerHadamard) {
            padded_dims_ = next_kronecker_hadamard_dim(dims_);
            kh_plan_ = factorize_kronecker_hadamard(padded_dims_);
            signs_ = splitmix32_rademacher_signs(3 * padded_dims_, seed_);
            double norm_sq_round = static_cast<double>(kh_plan_.pow2);
            for (std::size_t i = 0; i < kh_plan_.k12; ++i) norm_sq_round *= 3.0;
            for (std::size_t i = 0; i < kh_plan_.k20; ++i) norm_sq_round *= 20.0;
            for (std::size_t i = 0; i < kh_plan_.k10; ++i) norm_sq_round *= 9.0;
            kh_final_scale_ = 1.0 / (norm_sq_round * std::sqrt(norm_sq_round));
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
    [[nodiscard]] KroneckerHadamardPlan kronecker_plan() const noexcept { return kh_plan_; }
    [[nodiscard]] bool is_exact_flat_hadamard() const noexcept {
        return kind_ == RotatorKind::KroneckerHadamard && kh_plan_.exact_flat_hadamard;
    }

    /// Rotate input vector (length >= dims_) into Float64 output buffer (length >= padded_dims_).
    void rotate_f64(std::span<const float> in_vec, std::span<double> out_vec) const {
        if (in_vec.size() < dims_ || out_vec.size() < padded_dims_) {
            throw std::invalid_argument("Rotator buffer size mismatch.");
        }
        if (kind_ == RotatorKind::Wht3Mix3) {
            rotate_wht3_mix3_impl(in_vec, out_vec);
        } else if (kind_ == RotatorKind::PaddedFht) {
            rotate_padded_fht_impl(in_vec, out_vec);
        } else if (kind_ == RotatorKind::KroneckerHadamard) {
            rotate_kronecker_hadamard_impl(in_vec, out_vec);
        } else {
            rotate_haar_impl(in_vec, out_vec);
        }
    }

    /// Rotate input vector into Float32 output buffer (length >= padded_dims_).
    /// Zero heap allocation for all padded_dims <= 4096 (tiered stack scratch avoids
    /// large stack-page probes for small dimensions).
    void rotate_f32(std::span<const float> in_vec, std::span<float> out_vec) const {
        if (out_vec.size() < padded_dims_) {
            throw std::invalid_argument("Rotator float32 output buffer too small.");
        }
        if (padded_dims_ <= 512u) {
            rotate_f32_stack<512u>(in_vec, out_vec);
        } else if (padded_dims_ <= 4096u) {
            rotate_f32_stack<4096u>(in_vec, out_vec);
        } else {
            std::vector<double> tmp(padded_dims_);
            rotate_f64(in_vec, tmp);
            for (std::size_t i = 0; i < padded_dims_; ++i) {
                out_vec[i] = static_cast<float>(tmp[i]);
            }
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
    template <std::size_t kStackCap>
    void rotate_f32_stack(std::span<const float> in_vec, std::span<float> out_vec) const {
        alignas(64) double stack_buf[kStackCap];
        rotate_f64(in_vec, std::span<double>(stack_buf, padded_dims_));
        for (std::size_t i = 0; i < padded_dims_; ++i) {
            out_vec[i] = static_cast<float>(stack_buf[i]);
        }
    }

    void rotate_wht3_mix3_impl(
        std::span<const float> in_vec,
        std::span<double> out_vec) const noexcept {
        const std::size_t n = padded_dims_;
        const std::size_t blk = n / 3u;
        double* buf = out_vec.data();

        // Round 1: H_blk^3(D_1 * x)
        detail::load_sanitize_mul_f32_to_f64(in_vec.data(), signs_.data(), buf, n, n);
        detail::fwht_pow2_inplace(buf, blk);
        detail::fwht_pow2_inplace(buf + blk, blk);
        detail::fwht_pow2_inplace(buf + 2u * blk, blk);

        // Round 2: M_3(H_blk^3(D_2 * x))
        const double* s2 = signs_.data() + n;
        detail::fwht_pow2_inplace(buf, blk, s2);
        detail::fwht_pow2_inplace(buf + blk, blk, s2 + blk);
        detail::fwht_pow2_inplace(buf + 2u * blk, blk, s2 + 2u * blk);
        detail::mix3_inplace(buf, blk);

        // Round 3: M_3(H_blk^3(D_3 * x))
        const double* s3 = signs_.data() + 2u * n;
        detail::fwht_pow2_inplace(buf, blk, s3);
        detail::fwht_pow2_inplace(buf + blk, blk, s3 + blk);
        detail::fwht_pow2_inplace(buf + 2u * blk, blk, s3 + 2u * blk);
        detail::mix3_inplace(buf, blk);
    }

    void rotate_padded_fht_impl(
        std::span<const float> in_vec,
        std::span<double> out_vec) const noexcept {
        const std::size_t n = padded_dims_;
        double* buf = out_vec.data();

        detail::load_sanitize_mul_f32_to_f64(in_vec.data(), signs_.data(), buf, dims_, n);
        detail::fwht_pow2_inplace(buf, n);

        for (std::size_t r = 1u; r < 3u; ++r) {
            detail::fwht_pow2_inplace(buf, n, signs_.data() + r * n);
        }
    }

    void rotate_kronecker_hadamard_impl(
        std::span<const float> in_vec,
        std::span<double> out_vec) const noexcept {
        const std::size_t n = padded_dims_;
        double* buf = out_vec.data();
        const std::size_t total_outer = kh_plan_.k10 + kh_plan_.k12 + kh_plan_.k20;

        // Round 1: SIMD load + NaN/Inf sanitization + D_1 sign flip + zero padding.
        detail::load_sanitize_mul_f32_to_f64(in_vec.data(), signs_.data(), buf, dims_, n);

        auto apply_kronecker_round = [&](const double* opt_signs, bool apply_final_scale) noexcept {
            const bool scale_in_pow2 = apply_final_scale && (total_outer == 0u);
            detail::fwht_blocks_unnorm_inplace(
                buf, n, kh_plan_.pow2, opt_signs, kh_final_scale_, scale_in_pow2);
            std::size_t stride = kh_plan_.pow2;
            std::size_t outer_idx = 0;
            for (std::size_t t = 0; t < kh_plan_.k10; ++t, ++outer_idx) {
                const bool scale_now = apply_final_scale && (outer_idx + 1u == total_outer);
                detail::apply_c10_gf9_strided(buf, n, stride, kh_final_scale_, scale_now);
                stride *= 10u;
            }
            for (std::size_t t = 0; t < kh_plan_.k12; ++t, ++outer_idx) {
                const bool scale_now = apply_final_scale && (outer_idx + 1u == total_outer);
                detail::apply_h12_hsw_strided(buf, n, stride, kh_final_scale_, scale_now);
                stride *= 12u;
            }
            for (std::size_t t = 0; t < kh_plan_.k20; ++t, ++outer_idx) {
                const bool scale_now = apply_final_scale && (outer_idx + 1u == total_outer);
                detail::apply_h20_paley2_strided(buf, n, stride, kh_final_scale_, scale_now);
                stride *= 20u;
            }
        };

        // Round 1 (D_1 already applied during SIMD load).
        apply_kronecker_round(nullptr, false);

        // Round 2: fused D_2 sign flip + Kronecker-Hadamard transform.
        apply_kronecker_round(signs_.data() + n, false);

        // Round 3: fused D_3 sign flip + Kronecker-Hadamard transform + single deferred normalization.
        apply_kronecker_round(signs_.data() + 2u * n, true);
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
        std::vector<double> a(n * n);
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                a[j * n + i] = rng.next_normal();
            }
        }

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
    KroneckerHadamardPlan kh_plan_{};
    double kh_final_scale_ = 1.0;
    std::vector<double> signs_;
    std::vector<double> haar_mat_;
};

} // namespace cone_rabitq

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma float_control(pop)
#endif
