// Cone-RaBitQ Cross-Arch (x86_64 <-> ARMv9.3 Tensor G6) Bit-Exact Parity & Throughput Benchmark
#include "cone_rabitq/arm_sve2_sme2_golay.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace cone_rabitq::arm_v9;

static std::uint64_t splitmix64(std::uint64_t& s) noexcept {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static std::uint64_t fnv1a_u64(std::uint64_t h, std::uint64_t x) noexcept {
    return (h ^ x) * 0x100000001b3ULL;
}

int main() {
    constexpr std::size_t N = 100000;
    constexpr int REPS_BEXT = 200;
    constexpr int REPS_LUT = 200;
    constexpr std::size_t N_BLK_TILE = 64;   // 64 * 24D = 1536D vectors
    constexpr int REPS_BMOPA = 40000;

    std::uint64_t rng = 0x20261231c0ae0001ULL;
    std::vector<std::uint64_t> packed(N), m0_s(N), m1_s(N), m0_v(N), m1_v(N);
    std::vector<std::uint8_t> s0(N), s1(N), s2(N), s3(N);
    std::vector<std::int32_t> lut_s(N), lut_v(N);

    for (std::size_t i = 0; i < N; ++i) {
        const std::uint32_t a = static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu);
        const std::uint32_t b = static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu);
        packed[i] = static_cast<std::uint64_t>(a) | (static_cast<std::uint64_t>(b) << 12);
        const std::uint32_t cw = encode_g24(a);
        s0[i] = static_cast<std::uint8_t>(cw & 63u);
        s1[i] = static_cast<std::uint8_t>((cw >> 6) & 63u);
        s2[i] = static_cast<std::uint8_t>((cw >> 12) & 63u);
        s3[i] = static_cast<std::uint8_t>((cw >> 18) & 63u);
    }
    std::int8_t lut0[64], lut1[64], lut2[64], lut3[64];
    for (int k = 0; k < 64; ++k) {
        lut0[k] = static_cast<std::int8_t>((k * 7 - 60) % 63);
        lut1[k] = static_cast<std::int8_t>((k * 11 - 50) % 63);
        lut2[k] = static_cast<std::int8_t>((k * 13 - 40) % 63);
        lut3[k] = static_cast<std::int8_t>((k * 17 - 30) % 63);
    }

    // 1. Paired 12-bit Golay BEXT unpack benchmark + parity
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_BEXT; ++r) unpack_golay12_pairs_scalar(packed.data(), m0_s.data(), m1_s.data(), N);
    double dt_bext_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_BEXT; ++r) unpack_golay12_pairs_sve2_bext(packed.data(), m0_v.data(), m1_v.data(), N);
    double dt_bext_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    std::uint64_t bext_mismatches = 0;
    std::uint64_t chk_bext = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < N; ++i) {
        if (m0_s[i] != m0_v[i] || m1_s[i] != m1_v[i]) ++bext_mismatches;
        chk_bext = fnv1a_u64(chk_bext, m0_s[i] ^ (m1_s[i] << 16));
    }

    // 2. 4-sextet 64-entry Golay-24 LUT (vqtbl4q vs scalar) + parity
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_LUT; ++r) {
        golay24_sextet_lut_scalar(s0.data(), s1.data(), s2.data(), s3.data(), lut0, lut1, lut2, lut3, lut_s.data(), N);
    }
    double dt_lut_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();

    auto t3 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_LUT; ++r) {
        golay24_sextet_lut_neon_vqtbl4q(s0.data(), s1.data(), s2.data(), s3.data(), lut0, lut1, lut2, lut3, lut_v.data(), N);
    }
    double dt_lut_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();

    std::uint64_t lut_mismatches = 0;
    std::uint64_t chk_lut = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < N; ++i) {
        if (lut_s[i] != lut_v[i]) ++lut_mismatches;
        chk_lut = fnv1a_u64(chk_lut, static_cast<std::uint64_t>(static_cast<std::uint32_t>(lut_s[i])));
    }

    // 3. Real data-driven 16x16 Golay-24 (1536D = 64 blocks) SME2 BMOPA tile parity + throughput
    alignas(64) std::uint32_t q_blk[N_BLK_TILE * 16];
    alignas(64) std::uint32_t db_blk[N_BLK_TILE * 16];
    for (std::size_t i = 0; i < N_BLK_TILE * 16; ++i) {
        q_blk[i] = encode_g24(static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu));
        db_blk[i] = encode_g24(static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu));
    }
    alignas(64) std::int32_t tile_s[256]{};
    alignas(64) std::int32_t tile_v[256]{};

    auto t4 = std::chrono::steady_clock::now();
    for (int r = 0; r < 500; ++r) golay24_tile16x16_scalar(q_blk, db_blk, N_BLK_TILE, tile_s);
    double dt_tile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count() / 500.0;

    bool used_sme2 = golay24_tile16x16_bmopa_sme2(q_blk, db_blk, N_BLK_TILE, tile_v);
    auto t5 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS_BMOPA; ++r) {
        golay24_tile16x16_bmopa_sme2(q_blk, db_blk, N_BLK_TILE, tile_v);
    }
    double dt_tile_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5).count() / REPS_BMOPA;

    std::uint64_t tile_mismatches = 0;
    std::uint64_t chk_tile = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (tile_s[i] != tile_v[i]) ++tile_mismatches;
        chk_tile = fnv1a_u64(chk_tile, static_cast<std::uint64_t>(static_cast<std::uint32_t>(tile_s[i])));
    }

    const double bext_s_mvps = (static_cast<double>(N) * REPS_BEXT) / dt_bext_s / 1e6;
    const double bext_v_mvps = (static_cast<double>(N) * REPS_BEXT) / dt_bext_v / 1e6;
    const double lut_s_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_s / 1e6;
    const double lut_v_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_v / 1e6;
    // Real 24D effective bit-ops per tile: 256 pairs * 64 blocks * 24 dims * 2 ops/MAC = 786,432 ops
    const double tile_eff_gops = (256.0 * static_cast<double>(N_BLK_TILE) * 24.0 * 2.0) / dt_tile_v / 1e9;
    const double tile_speedup = dt_tile_s / dt_tile_v;

    std::printf("{\n");
#if defined(__aarch64__)
    std::printf("  \"arch\": \"aarch64\",\n");
#else
    std::printf("  \"arch\": \"x86_64\",\n");
#endif
    std::printf("  \"sme2_bmopa_active\": %s,\n", used_sme2 ? "true" : "false");
    std::printf("  \"checksum_bext_100k\": \"0x%016" PRIx64 "\",\n", chk_bext);
    std::printf("  \"checksum_vqtbl4q_100k\": \"0x%016" PRIx64 "\",\n", chk_lut);
    std::printf("  \"checksum_bmopa_tile256_1536d\": \"0x%016" PRIx64 "\",\n", chk_tile);
    std::printf("  \"bext_mismatches\": %" PRIu64 ",\n", bext_mismatches);
    std::printf("  \"vqtbl4q_mismatches\": %" PRIu64 ",\n", lut_mismatches);
    std::printf("  \"bmopa_tile_mismatches\": %" PRIu64 ",\n", tile_mismatches);
    std::printf("  \"bext_scalar_mvps\": %.2f,\n", bext_s_mvps);
    std::printf("  \"bext_sve2_mvps\": %.2f,\n", bext_v_mvps);
    std::printf("  \"vqtbl4q_scalar_mvps\": %.2f,\n", lut_s_mvps);
    std::printf("  \"vqtbl4q_neon_mvps\": %.2f,\n", lut_v_mvps);
    std::printf("  \"bmopa_tile_1536d_us\": %.3f,\n", dt_tile_v * 1e6);
    std::printf("  \"bmopa_tile_effective_golay24_gops\": %.2f,\n", tile_eff_gops);
    std::printf("  \"bmopa_tile_speedup_vs_scalar\": %.2f\n", tile_speedup);
    std::printf("}\n");
    return (bext_mismatches == 0 && lut_mismatches == 0 && tile_mismatches == 0) ? 0 : 1;
}
