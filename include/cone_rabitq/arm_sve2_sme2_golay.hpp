#pragma once
// Cone-RaBitQ ARMv9.3 SVE2 (svebitperm BEXT) + NEON (64-entry vqtbl4q) + SME2 (BMOPA)
// Formally certified by proofs/lean/Armv9GolaySme2Proof.lean (Lean 4.36.0, 0 sorryAx).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <setjmp.h>
#include <signal.h>
#if defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif
#endif

namespace cone_rabitq::arm_v9 {

// Exact systematic [24, 12, 8] extended binary Golay generator rows (matches golay_leech.hpp).
inline constexpr std::array<std::uint32_t, 12> kG24SysRows = {
    0x45F001u, 0x1E7002u, 0xD2B004u, 0x793008u,
    0x379010u, 0x6AD020u, 0xAD5040u, 0x9DA080u,
    0xA6E100u, 0xCB6200u, 0xF1C400u, 0xFE0800u,
};

// Exact integer multi-layer weights matching golay_leech.hpp (3xGolay 1.5b, 4xGolay 2.0b).
inline constexpr std::array<std::int32_t, 4> kThreeGolayWeights = {4, 3, 2, 0};
inline constexpr std::array<std::int32_t, 4> kFourGolayWeights = {8, 6, 4, 3};

[[nodiscard]] inline std::uint32_t encode_g24(std::uint32_t msg12) noexcept {
    std::uint32_t cw = 0;
    for (std::size_t k = 0; k < 12; ++k) {
        if ((msg12 >> k) & 1u) cw ^= kG24SysRows[k];
    }
    return cw & 0xFFFFFFu;
}

[[nodiscard]] inline std::int32_t scalar_bipolar_dot24(std::uint32_t u, std::uint32_t v) noexcept {
    const std::uint32_t diff = (u ^ v) & 0xFFFFFFu;
    const std::uint32_t hd = static_cast<std::uint32_t>(__builtin_popcount(diff));
    return 24 - 2 * static_cast<std::int32_t>(hd);
}

// Lean Theorem 3 (`sve2_bext_paired_12bit_unpack_exact`): unpacks paired 12-bit Golay messages
// stored in 24-bit lanes (m0 in [0..11], m1 in [12..23]) using SVE2 svebitperm BEXT.
inline void unpack_golay12_pairs_scalar(
    const std::uint64_t* packed_pairs,
    std::uint64_t* out_m0,
    std::uint64_t* out_m1,
    std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t w = packed_pairs[i];
        out_m0[i] = w & 0xFFFULL;
        out_m1[i] = (w >> 12) & 0xFFFULL;
    }
}

inline void unpack_golay12_pairs_sve2_bext(
    const std::uint64_t* packed_pairs,
    std::uint64_t* out_m0,
    std::uint64_t* out_m1,
    std::size_t n) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE2)
    const std::size_t vl = svcntd();
    const svuint64_t mask_lo = svdup_n_u64(0x0000000000000FFFULL);
    const svuint64_t mask_hi = svdup_n_u64(0x0000000000FFF000ULL);
    std::size_t i = 0;
    for (; i + vl <= n; i += vl) {
        const svbool_t pg = svptrue_b64();
        const svuint64_t v = svld1_u64(pg, packed_pairs + i);
        svst1_u64(pg, out_m0 + i, svbext_u64(v, mask_lo));
        svst1_u64(pg, out_m1 + i, svbext_u64(v, mask_hi));
    }
    if (i < n) {
        const svbool_t pg = svwhilelt_b64(i, n);
        const svuint64_t v = svld1_u64(pg, packed_pairs + i);
        svst1_u64(pg, out_m0 + i, svbext_u64(v, mask_lo));
        svst1_u64(pg, out_m1 + i, svbext_u64(v, mask_hi));
    }
#else
    unpack_golay12_pairs_scalar(packed_pairs, out_m0, out_m1, n);
#endif
}

// Lean Theorem 4 (`vqtbl4q_sextet_decomp_g24_exact`): 4 x 64-entry asymmetric Golay-24 sextet LUT
// distance using single-instruction NEON vqtbl4q_s8 (ARMv9 counterpart to AVX-512 VBMI vpermb).
inline void golay24_sextet_lut_scalar(
    const std::uint8_t* s0,
    const std::uint8_t* s1,
    const std::uint8_t* s2,
    const std::uint8_t* s3,
    const std::int8_t lut0[64],
    const std::int8_t lut1[64],
    const std::int8_t lut2[64],
    const std::int8_t lut3[64],
    std::int32_t* out_scores,
    std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        out_scores[i] = static_cast<std::int32_t>(lut0[s0[i] & 63u]) +
                        static_cast<std::int32_t>(lut1[s1[i] & 63u]) +
                        static_cast<std::int32_t>(lut2[s2[i] & 63u]) +
                        static_cast<std::int32_t>(lut3[s3[i] & 63u]);
    }
}

inline void golay24_sextet_lut_neon_vqtbl4q(
    const std::uint8_t* s0,
    const std::uint8_t* s1,
    const std::uint8_t* s2,
    const std::uint8_t* s3,
    const std::int8_t lut0[64],
    const std::int8_t lut1[64],
    const std::int8_t lut2[64],
    const std::int8_t lut3[64],
    std::int32_t* out_scores,
    std::size_t n) noexcept {
#if defined(__aarch64__)
    const int8x16x4_t t0 = vld1q_s8_x4(lut0);
    const int8x16x4_t t1 = vld1q_s8_x4(lut1);
    const int8x16x4_t t2 = vld1q_s8_x4(lut2);
    const int8x16x4_t t3 = vld1q_s8_x4(lut3);
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const int8x16_t v0 = vqtbl4q_s8(t0, vld1q_u8(s0 + i));
        const int8x16_t v1 = vqtbl4q_s8(t1, vld1q_u8(s1 + i));
        const int8x16_t v2 = vqtbl4q_s8(t2, vld1q_u8(s2 + i));
        const int8x16_t v3 = vqtbl4q_s8(t3, vld1q_u8(s3 + i));
        const int16x8_t lo01 = vaddl_s8(vget_low_s8(v0), vget_low_s8(v1));
        const int16x8_t hi01 = vaddl_s8(vget_high_s8(v0), vget_high_s8(v1));
        const int16x8_t lo23 = vaddl_s8(vget_low_s8(v2), vget_low_s8(v3));
        const int16x8_t hi23 = vaddl_s8(vget_high_s8(v2), vget_high_s8(v3));
        const int16x8_t lo = vaddq_s16(lo01, lo23);
        const int16x8_t hi = vaddq_s16(hi01, hi23);
        vst1q_s32(out_scores + i + 0, vmovl_s16(vget_low_s16(lo)));
        vst1q_s32(out_scores + i + 4, vmovl_s16(vget_high_s16(lo)));
        vst1q_s32(out_scores + i + 8, vmovl_s16(vget_low_s16(hi)));
        vst1q_s32(out_scores + i + 12, vmovl_s16(vget_high_s16(hi)));
    }
    if (i < n) {
        golay24_sextet_lut_scalar(s0 + i, s1 + i, s2 + i, s3 + i, lut0, lut1, lut2, lut3, out_scores + i, n - i);
    }
#else
    golay24_sextet_lut_scalar(s0, s1, s2, s3, lut0, lut1, lut2, lut3, out_scores, n);
#endif
}

// Lean Theorem 1 (`bmopa_xnor32_golay24_exact`):
// Exact 16 x 16 batched Golay-24 inner-product tile using SME2 BMOPA (`smebi32i32`, SVL=64B).
// Inputs: `q_blocks` has shape [n_blk][16] uint32_t (each < 2^24, top 8 bits = 0)
//         `db_blocks` has shape [n_blk][16] uint32_t (each < 2^24, top 8 bits = 0)
// Output: `out_dots[r * 16 + c]` = sum_{b=0..n_blk-1} bipolarDot24(q[b][r], db[b][c])
//                                = 2 * bmopa_acc[r][c] - 40 * n_blk.
inline void golay24_tile16x16_scalar(
    const std::uint32_t* q_blocks,
    const std::uint32_t* db_blocks,
    std::size_t n_blk,
    std::int32_t out_dots[256]) noexcept {
    for (std::size_t r = 0; r < 16; ++r) {
        for (std::size_t c = 0; c < 16; ++c) {
            std::int32_t acc = 0;
            for (std::size_t b = 0; b < n_blk; ++b) {
                acc += scalar_bipolar_dot24(q_blocks[b * 16 + r], db_blocks[b * 16 + c]);
            }
            out_dots[r * 16 + c] = acc;
        }
    }
}

// 4-tile (16 queries x 64 db vectors) scalar reference matching ZA0..ZA3 layout.
// `db_4tiles` consists of 4 contiguous 16-vector strips of length `n_blk * 16` each.
// Output layout: `out_dots[t * 256 + r * 16 + c]` for tile `t in 0..3`.
inline void golay24_tile16x64_scalar(
    const std::uint32_t* q_blocks,
    const std::uint32_t* db_4tiles,
    std::size_t n_blk,
    std::int32_t out_dots[1024]) noexcept {
    const std::size_t strip_stride = n_blk * 16;
    for (std::size_t t = 0; t < 4; ++t) {
        golay24_tile16x16_scalar(q_blocks, db_4tiles + t * strip_stride, n_blk, out_dots + t * 256);
    }
}

// Lean Theorem 2 (`bmopa_multilayer_golay4_exact`):
// Exact fused 4-layer weighted Golay-24 inner-product tile (3xGolay w={4,3,2,0}, 4xGolay w={8,6,4,3}).
// Interleaved slab layout: `q_4x` and `db_4x` have shape [n_blk][4][16] uint32_t (each < 2^24).
inline void golay_multilayer_4x_tile16x16_scalar(
    const std::uint32_t* q_4x,
    const std::uint32_t* db_4x,
    std::size_t n_blk,
    const std::array<std::int32_t, 4>& weights,
    std::int32_t out_dots[256]) noexcept {
    for (std::size_t r = 0; r < 16; ++r) {
        for (std::size_t c = 0; c < 16; ++c) {
            std::int64_t acc = 0;
            for (std::size_t b = 0; b < n_blk; ++b) {
                for (std::size_t l = 0; l < 4; ++l) {
                    const std::size_t base = (b * 4 + l) * 16;
                    acc += static_cast<std::int64_t>(weights[l]) *
                           scalar_bipolar_dot24(q_4x[base + r], db_4x[base + c]);
                }
            }
            out_dots[r * 16 + c] = static_cast<std::int32_t>(acc);
        }
    }
}

#if defined(__aarch64__)
namespace detail {
inline thread_local sigjmp_buf g_sme2_jmp;
inline void sme2_sigill_handler(int) { siglongjmp(g_sme2_jmp, 1); }
}  // namespace detail

[[nodiscard]] inline bool probe_sme2_svl64_this_thread() noexcept {
    struct sigaction sa{}, old{};
    sa.sa_handler = detail::sme2_sigill_handler;
    sigaction(SIGILL, &sa, &old);
    if (sigsetjmp(detail::g_sme2_jmp, 1) != 0) {
        sigaction(SIGILL, &old, nullptr);
        return false;
    }
    std::uint64_t svl = 0;
    __asm__ volatile(".arch_extension sme\n rdsvl %0, #1" : "=r"(svl));
    sigaction(SIGILL, &old, nullptr);
    return svl == 64ULL;
}

[[nodiscard]] inline bool runtime_has_sme2_svl64() noexcept {
    static const bool supported = probe_sme2_svl64_this_thread();
    return supported;
}

__attribute__((noinline)) inline bool golay24_tile16x16_bmopa_sme2(
    const std::uint32_t* q_blocks,
    const std::uint32_t* db_blocks,
    std::size_t n_blk,
    std::int32_t out_dots[256]) noexcept {
    if (!runtime_has_sme2_svl64()) {
        golay24_tile16x16_scalar(q_blocks, db_blocks, n_blk, out_dots);
        return false;
    }
    alignas(64) std::int32_t raw_tile[256];
    const std::uint32_t* qp = q_blocks;
    const std::uint32_t* dp = db_blocks;
    std::int32_t* op = raw_tile;
    std::size_t rem = n_blk;

    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.s\n"
        "zero {za}\n"
        "cbz %[rem], 2f\n"
        "1:\n"
        "ld1w {z0.s}, p0/z, [%[qp]]\n"
        "ld1w {z1.s}, p0/z, [%[dp]]\n"
        "bmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"
        "add %[qp], %[qp], #64\n"
        "add %[dp], %[dp], #64\n"
        "subs %[rem], %[rem], #1\n"
        "b.ne 1b\n"
        "2:\n"
        "mov w12, #0\n"
        "3:\n"
        "st1w {za0h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "smstop\n"
        : [qp] "+r"(qp), [dp] "+r"(dp), [op] "+r"(op), [rem] "+r"(rem)
        :
        : "x12", "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
          "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15");

    const std::int32_t bias = 40 * static_cast<std::int32_t>(n_blk);
    for (std::size_t idx = 0; idx < 256; ++idx) {
        out_dots[idx] = 2 * raw_tile[idx] - bias;
    }
    return true;
}

// 4-tile ZA0..ZA3 batched 16 x 64 Golay-24 SME2 BMOPA kernel (4x ILP, 4:1 query reuse).
__attribute__((noinline)) inline bool golay24_tile16x64_bmopa_sme2(
    const std::uint32_t* q_blocks,
    const std::uint32_t* db_4tiles,
    std::size_t n_blk,
    std::int32_t out_dots[1024]) noexcept {
    if (!runtime_has_sme2_svl64()) {
        golay24_tile16x64_scalar(q_blocks, db_4tiles, n_blk, out_dots);
        return false;
    }
    alignas(64) std::int32_t raw_tiles[1024];
    const std::size_t strip_stride = n_blk * 16;
    const std::uint32_t* qp = q_blocks;
    const std::uint32_t* d0 = db_4tiles;
    const std::uint32_t* d1 = db_4tiles + strip_stride;
    const std::uint32_t* d2 = db_4tiles + 2 * strip_stride;
    const std::uint32_t* d3 = db_4tiles + 3 * strip_stride;
    std::int32_t* op = raw_tiles;
    std::size_t rem = n_blk;

    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.s\n"
        "zero {za}\n"
        "cbz %[rem], 2f\n"
        "1:\n"
        "ld1w {z0.s}, p0/z, [%[qp]]\n"
        "ld1w {z1.s}, p0/z, [%[d0]]\n"
        "bmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"
        "ld1w {z2.s}, p0/z, [%[d1]]\n"
        "bmopa za1.s, p0/m, p0/m, z0.s, z2.s\n"
        "ld1w {z3.s}, p0/z, [%[d2]]\n"
        "bmopa za2.s, p0/m, p0/m, z0.s, z3.s\n"
        "ld1w {z4.s}, p0/z, [%[d3]]\n"
        "bmopa za3.s, p0/m, p0/m, z0.s, z4.s\n"
        "add %[qp], %[qp], #64\n"
        "add %[d0], %[d0], #64\n"
        "add %[d1], %[d1], #64\n"
        "add %[d2], %[d2], #64\n"
        "add %[d3], %[d3], #64\n"
        "subs %[rem], %[rem], #1\n"
        "b.ne 1b\n"
        "2:\n"
        "mov w12, #0\n"
        "3:\n"
        "st1w {za0h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "mov w12, #0\n"
        "4:\n"
        "st1w {za1h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 4b\n"
        "mov w12, #0\n"
        "5:\n"
        "st1w {za2h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 5b\n"
        "mov w12, #0\n"
        "6:\n"
        "st1w {za3h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 6b\n"
        "smstop\n"
        : [qp] "+r"(qp), [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [d3] "+r"(d3),
          [op] "+r"(op), [rem] "+r"(rem)
        :
        : "x12", "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
          "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15");

    const std::int32_t bias = 40 * static_cast<std::int32_t>(n_blk);
    for (std::size_t idx = 0; idx < 1024; ++idx) {
        out_dots[idx] = 2 * raw_tiles[idx] - bias;
    }
    return true;
}

// Fused 4-layer weighted Golay-24 SME2 BMOPA kernel (all 4 layers in ZA0..ZA3, single smstart/smstop).
// Exact algebraic equivalence certified by Lean Theorem 2 (`bmopa_multilayer_golay4_exact`).
__attribute__((noinline)) inline bool golay_multilayer_4x_tile16x16_bmopa_sme2(
    const std::uint32_t* q_4x,
    const std::uint32_t* db_4x,
    std::size_t n_blk,
    const std::array<std::int32_t, 4>& weights,
    std::int32_t out_dots[256]) noexcept {
    if (!runtime_has_sme2_svl64()) {
        golay_multilayer_4x_tile16x16_scalar(q_4x, db_4x, n_blk, weights, out_dots);
        return false;
    }
    alignas(64) std::int32_t raw_tiles[1024];
    const std::uint32_t* qp = q_4x;
    const std::uint32_t* dp = db_4x;
    std::int32_t* op = raw_tiles;
    std::size_t rem = n_blk;

    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.s\n"
        "zero {za}\n"
        "cbz %[rem], 2f\n"
        "1:\n"
        "ld1w {z0.s}, p0/z, [%[qp]]\n"
        "ld1w {z1.s}, p0/z, [%[dp]]\n"
        "bmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"
        "ld1w {z2.s}, p0/z, [%[qp], #1, mul vl]\n"
        "ld1w {z3.s}, p0/z, [%[dp], #1, mul vl]\n"
        "bmopa za1.s, p0/m, p0/m, z2.s, z3.s\n"
        "ld1w {z4.s}, p0/z, [%[qp], #2, mul vl]\n"
        "ld1w {z5.s}, p0/z, [%[dp], #2, mul vl]\n"
        "bmopa za2.s, p0/m, p0/m, z4.s, z5.s\n"
        "ld1w {z6.s}, p0/z, [%[qp], #3, mul vl]\n"
        "ld1w {z7.s}, p0/z, [%[dp], #3, mul vl]\n"
        "bmopa za3.s, p0/m, p0/m, z6.s, z7.s\n"
        "add %[qp], %[qp], #256\n"
        "add %[dp], %[dp], #256\n"
        "subs %[rem], %[rem], #1\n"
        "b.ne 1b\n"
        "2:\n"
        "mov w12, #0\n"
        "3:\n"
        "st1w {za0h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "mov w12, #0\n"
        "4:\n"
        "st1w {za1h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 4b\n"
        "mov w12, #0\n"
        "5:\n"
        "st1w {za2h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 5b\n"
        "mov w12, #0\n"
        "6:\n"
        "st1w {za3h.s[w12, 0]}, p0, [%[op]]\n"
        "add %[op], %[op], #64\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 6b\n"
        "smstop\n"
        : [qp] "+r"(qp), [dp] "+r"(dp), [op] "+r"(op), [rem] "+r"(rem)
        :
        : "x12", "cc", "memory",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7",
          "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15");

    const std::int64_t w0 = weights[0];
    const std::int64_t w1 = weights[1];
    const std::int64_t w2 = weights[2];
    const std::int64_t w3 = weights[3];
    const std::int64_t bias = 40LL * (w0 + w1 + w2 + w3) * static_cast<std::int64_t>(n_blk);
    for (std::size_t idx = 0; idx < 256; ++idx) {
        const std::int64_t weighted =
            w0 * raw_tiles[idx] +
            w1 * raw_tiles[256 + idx] +
            w2 * raw_tiles[512 + idx] +
            w3 * raw_tiles[768 + idx];
        out_dots[idx] = static_cast<std::int32_t>(2LL * weighted - bias);
    }
    return true;
}
#else
[[nodiscard]] inline bool probe_sme2_svl64_this_thread() noexcept { return false; }
[[nodiscard]] inline bool runtime_has_sme2_svl64() noexcept { return false; }
inline bool golay24_tile16x16_bmopa_sme2(
    const std::uint32_t* q_blocks,
    const std::uint32_t* db_blocks,
    std::size_t n_blk,
    std::int32_t out_dots[256]) noexcept {
    golay24_tile16x16_scalar(q_blocks, db_blocks, n_blk, out_dots);
    return false;
}
inline bool golay24_tile16x64_bmopa_sme2(
    const std::uint32_t* q_blocks,
    const std::uint32_t* db_4tiles,
    std::size_t n_blk,
    std::int32_t out_dots[1024]) noexcept {
    golay24_tile16x64_scalar(q_blocks, db_4tiles, n_blk, out_dots);
    return false;
}
inline bool golay_multilayer_4x_tile16x16_bmopa_sme2(
    const std::uint32_t* q_4x,
    const std::uint32_t* db_4x,
    std::size_t n_blk,
    const std::array<std::int32_t, 4>& weights,
    std::int32_t out_dots[256]) noexcept {
    golay_multilayer_4x_tile16x16_scalar(q_4x, db_4x, n_blk, weights, out_dots);
    return false;
}
#endif

}  // namespace cone_rabitq::arm_v9
