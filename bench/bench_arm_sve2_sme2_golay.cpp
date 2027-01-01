// Cone-RaBitQ Cross-Arch (x86_64 <-> ARMv9.3 Tensor G6) Bit-Exact Parity & Multi-Core Benchmark
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "cone_rabitq/arm_sve2_sme2_golay.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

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

static std::vector<int> detect_sorted_online_cores() {
    std::vector<int> cores;
#if defined(__linux__)
    cpu_set_t orig{};
    if (sched_getaffinity(0, sizeof(orig), &orig) == 0) {
        std::vector<std::pair<std::uint64_t, int>> ranked;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &orig)) continue;
            cpu_set_t mask{};
            CPU_ZERO(&mask);
            CPU_SET(c, &mask);
            if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
                std::uint64_t freq = static_cast<std::uint64_t>(c);
                char path[128];
                std::snprintf(path, sizeof(path),
                              "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
                if (FILE* f = std::fopen(path, "r")) {
                    unsigned long long khz = 0;
                    if (std::fscanf(f, "%llu", &khz) == 1 && khz > 0) freq = khz;
                    std::fclose(f);
                }
                ranked.emplace_back(freq, c);
            }
        }
        sched_setaffinity(0, sizeof(orig), &orig);
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& a, const auto& b) {
                      return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);
                  });
        for (const auto& p : ranked) cores.push_back(p.second);
    }
#endif
    if (cores.empty()) {
        unsigned hw = std::thread::hardware_concurrency();
        int n = hw > 0 ? static_cast<int>(hw) : 1;
        for (int c = 0; c < n; ++c) cores.push_back(c);
    }
    return cores;
}

static int probe_sme2_cores(const std::vector<int>& cores) noexcept {
#if defined(__linux__) && defined(__aarch64__)
    cpu_set_t orig{};
    if (sched_getaffinity(0, sizeof(orig), &orig) != 0) {
        return runtime_has_sme2_svl64() ? 1 : 0;
    }
    int verified = 0;
    for (int c : cores) {
        cpu_set_t mask{};
        CPU_ZERO(&mask);
        CPU_SET(c, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
            if (probe_sme2_svl64_this_thread()) ++verified;
        }
    }
    sched_setaffinity(0, sizeof(orig), &orig);
    return verified;
#else
    (void)cores;
    return runtime_has_sme2_svl64() ? 1 : 0;
#endif
}

template <typename Fn>
static double run_multicore_throughput(
    int n_threads,
    const std::vector<int>& sorted_cores,
    double ops_per_thread,
    Fn&& worker_fn) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
#if defined(__linux__)
            if (t < static_cast<int>(sorted_cores.size())) {
                cpu_set_t mask{};
                CPU_ZERO(&mask);
                CPU_SET(sorted_cores[static_cast<std::size_t>(t)], &mask);
                sched_setaffinity(0, sizeof(mask), &mask);
            }
#endif
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
            }
            worker_fn(t);
        });
    }
    while (ready.load(std::memory_order_acquire) < n_threads) {
        std::this_thread::yield();
    }
    const auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (ops_per_thread * static_cast<double>(n_threads)) / dt;
}

int main() {
    constexpr std::size_t N = 100000;
    constexpr int REPS_BEXT = 200;
    constexpr int REPS_LUT = 200;
    constexpr std::size_t N_BLK_TILE = 64;  // 64 * 24D = 1536D vectors
    constexpr int REPS_BMOPA = 40000;

    const std::vector<int> sorted_cores = detect_sorted_online_cores();
    const int online_cores = static_cast<int>(sorted_cores.size());
    const int sme2_cores = probe_sme2_cores(sorted_cores);
    const std::array<int, 4> thread_counts = {
        1,
        std::min(2, online_cores),
        std::min(4, online_cores),
        online_cores
    };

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

    // 3. Real 16x16 Golay-24 (1536D = 64 blocks) SME2 BMOPA tile parity + throughput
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
    const int reps_bmopa_1t = used_sme2 ? REPS_BMOPA : 500;
    auto t5 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_bmopa_1t; ++r) {
        golay24_tile16x16_bmopa_sme2(q_blk, db_blk, N_BLK_TILE, tile_v);
    }
    double dt_tile_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t5).count() / reps_bmopa_1t;

    std::uint64_t tile_mismatches = 0;
    std::uint64_t chk_tile = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (tile_s[i] != tile_v[i]) ++tile_mismatches;
        chk_tile = fnv1a_u64(chk_tile, static_cast<std::uint64_t>(static_cast<std::uint32_t>(tile_s[i])));
    }

    // 4. 4-tile ZA0..ZA3 batched 16x64 Golay-24 (1536D) SME2 BMOPA parity + throughput
    alignas(64) std::uint32_t db_4tiles[4 * N_BLK_TILE * 16];
    for (std::size_t i = 0; i < 4 * N_BLK_TILE * 16; ++i) {
        db_4tiles[i] = encode_g24(static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu));
    }
    alignas(64) std::int32_t tile64_s[1024]{};
    alignas(64) std::int32_t tile64_v[1024]{};

    auto t6 = std::chrono::steady_clock::now();
    for (int r = 0; r < 150; ++r) golay24_tile16x64_scalar(q_blk, db_4tiles, N_BLK_TILE, tile64_s);
    double dt_t64_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t6).count() / 150.0;

    golay24_tile16x64_bmopa_sme2(q_blk, db_4tiles, N_BLK_TILE, tile64_v);
    const int reps_t64 = used_sme2 ? 25000 : 150;
    auto t7 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_t64; ++r) golay24_tile16x64_bmopa_sme2(q_blk, db_4tiles, N_BLK_TILE, tile64_v);
    double dt_t64_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t7).count() / reps_t64;

    std::uint64_t t64_mismatches = 0;
    std::uint64_t chk_t64 = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 1024; ++i) {
        if (tile64_s[i] != tile64_v[i]) ++t64_mismatches;
        chk_t64 = fnv1a_u64(chk_t64, static_cast<std::uint64_t>(static_cast<std::uint32_t>(tile64_s[i])));
    }

    // 5. Fused 4-layer 4xGolay (w={8,6,4,3}, 2.0 bpd, 1536D) ZA0..ZA3 SME2 BMOPA parity + throughput
    alignas(64) std::uint32_t q_4x[N_BLK_TILE * 4 * 16];
    alignas(64) std::uint32_t db_4x[N_BLK_TILE * 4 * 16];
    for (std::size_t i = 0; i < N_BLK_TILE * 4 * 16; ++i) {
        q_4x[i] = encode_g24(static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu));
        db_4x[i] = encode_g24(static_cast<std::uint32_t>(splitmix64(rng) & 0xFFFu));
    }
    alignas(64) std::int32_t g4x_s[256]{};
    alignas(64) std::int32_t g4x_v[256]{};

    auto t8 = std::chrono::steady_clock::now();
    for (int r = 0; r < 150; ++r) {
        golay_multilayer_4x_tile16x16_scalar(q_4x, db_4x, N_BLK_TILE, kFourGolayWeights, g4x_s);
    }
    double dt_g4x_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t8).count() / 150.0;

    golay_multilayer_4x_tile16x16_bmopa_sme2(q_4x, db_4x, N_BLK_TILE, kFourGolayWeights, g4x_v);
    const int reps_g4x = used_sme2 ? 25000 : 150;
    auto t9 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps_g4x; ++r) {
        golay_multilayer_4x_tile16x16_bmopa_sme2(q_4x, db_4x, N_BLK_TILE, kFourGolayWeights, g4x_v);
    }
    double dt_g4x_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - t9).count() / reps_g4x;

    std::uint64_t g4x_mismatches = 0;
    std::uint64_t chk_g4x = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < 256; ++i) {
        if (g4x_s[i] != g4x_v[i]) ++g4x_mismatches;
        chk_g4x = fnv1a_u64(chk_g4x, static_cast<std::uint64_t>(static_cast<std::uint32_t>(g4x_s[i])));
    }

    // 6. Multi-core scaling (1T, 2T, 4T, online_cores) with bit-exact verification on every thread
    std::atomic<std::uint64_t> mc_mismatches{0};
    std::array<double, 4> mc_t64_gops{};
    std::array<double, 4> mc_g4x_gops{};
    std::array<double, 4> mc_lut_mvps{};
    std::array<double, 4> mc_bext_mvps{};

    const int mc_tile_reps = used_sme2 ? 20000 : 150;
    const double t64_ops_per_call = 1024.0 * static_cast<double>(N_BLK_TILE) * 24.0 * 2.0;
    const double g4x_ops_per_call = 256.0 * 4.0 * static_cast<double>(N_BLK_TILE) * 24.0 * 2.0;
    constexpr int MC_VEC_REPS = 600;

    std::vector<std::vector<std::int32_t>> mc_lut_bufs(static_cast<std::size_t>(online_cores), std::vector<std::int32_t>(N, 0));
    std::vector<std::vector<std::uint64_t>> mc_m0_bufs(static_cast<std::size_t>(online_cores), std::vector<std::uint64_t>(N, 0));
    std::vector<std::vector<std::uint64_t>> mc_m1_bufs(static_cast<std::size_t>(online_cores), std::vector<std::uint64_t>(N, 0));

    for (std::size_t idx = 0; idx < thread_counts.size(); ++idx) {
        const int nt = thread_counts[idx];

        mc_t64_gops[idx] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(mc_tile_reps) * t64_ops_per_call / 1e9,
            [&](int) {
                alignas(64) std::int32_t local_out[1024]{};
                for (int r = 0; r < mc_tile_reps; ++r) {
                    golay24_tile16x64_bmopa_sme2(q_blk, db_4tiles, N_BLK_TILE, local_out);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < 1024; ++i) {
                    if (local_out[i] != tile64_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });

        mc_g4x_gops[idx] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(mc_tile_reps) * g4x_ops_per_call / 1e9,
            [&](int) {
                alignas(64) std::int32_t local_out[256]{};
                for (int r = 0; r < mc_tile_reps; ++r) {
                    golay_multilayer_4x_tile16x16_bmopa_sme2(q_4x, db_4x, N_BLK_TILE, kFourGolayWeights, local_out);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < 256; ++i) {
                    if (local_out[i] != g4x_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });

        mc_lut_mvps[idx] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(N) * MC_VEC_REPS / 1e6,
            [&](int tid) {
                auto& local_out = mc_lut_bufs[static_cast<std::size_t>(tid)];
                for (int r = 0; r < MC_VEC_REPS; ++r) {
                    golay24_sextet_lut_neon_vqtbl4q(
                        s0.data(), s1.data(), s2.data(), s3.data(),
                        lut0, lut1, lut2, lut3, local_out.data(), N);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (local_out[i] != lut_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });

        mc_bext_mvps[idx] = run_multicore_throughput(
            nt, sorted_cores, static_cast<double>(N) * MC_VEC_REPS / 1e6,
            [&](int tid) {
                auto& lm0 = mc_m0_bufs[static_cast<std::size_t>(tid)];
                auto& lm1 = mc_m1_bufs[static_cast<std::size_t>(tid)];
                for (int r = 0; r < MC_VEC_REPS; ++r) {
                    unpack_golay12_pairs_sve2_bext(packed.data(), lm0.data(), lm1.data(), N);
                }
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (lm0[i] != m0_s[i] || lm1[i] != m1_s[i]) ++bad;
                }
                if (bad) mc_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });
    }

    // 7. Heterogeneous Fused Pipeline: 1 Prime SME2 (cpu6) + 6 Worker SVE2/NEON cores (cpu5..cpu0)
    const int het_workers = std::min(6, std::max(1, online_cores - 1));
    std::atomic<std::uint64_t> het_mismatches{0};

    auto run_het_window = [&](auto&& prime_step, auto&& prime_verify, double prime_ops_per_iter,
                              double& out_prime_gops, double& out_worker_mvps, double& out_window_ms) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<bool> stop{false};
        std::atomic<std::uint64_t> prime_iters{0};
        std::atomic<std::uint64_t> worker_passes{0};
        const int batch = used_sme2 ? 64 : 4;

        std::thread prime_th([&]() {
#if defined(__linux__)
            cpu_set_t mask{};
            CPU_ZERO(&mask);
            CPU_SET(sorted_cores[0], &mask);
            sched_setaffinity(0, sizeof(mask), &mask);
#endif
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
            }
            std::uint64_t iters = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                for (int b = 0; b < batch; ++b) prime_step();
                iters += static_cast<std::uint64_t>(batch);
            }
            prime_iters.store(iters, std::memory_order_relaxed);
            std::uint64_t bad = prime_verify();
            if (bad) het_mismatches.fetch_add(bad, std::memory_order_relaxed);
        });

        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(het_workers));
        for (int w = 0; w < het_workers; ++w) {
            workers.emplace_back([&, w]() {
#if defined(__linux__)
                const std::size_t core_idx = static_cast<std::size_t>((w + 1) < online_cores ? (w + 1) : (online_cores - 1));
                cpu_set_t mask{};
                CPU_ZERO(&mask);
                CPU_SET(sorted_cores[core_idx], &mask);
                sched_setaffinity(0, sizeof(mask), &mask);
#endif
                auto& lm0 = mc_m0_bufs[static_cast<std::size_t>(w)];
                auto& lm1 = mc_m1_bufs[static_cast<std::size_t>(w)];
                auto& llut = mc_lut_bufs[static_cast<std::size_t>(w)];
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                }
                std::uint64_t passes = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    unpack_golay12_pairs_sve2_bext(packed.data(), lm0.data(), lm1.data(), N);
                    golay24_sextet_lut_neon_vqtbl4q(
                        s0.data(), s1.data(), s2.data(), s3.data(),
                        lut0, lut1, lut2, lut3, llut.data(), N);
                    ++passes;
                }
                worker_passes.fetch_add(passes, std::memory_order_relaxed);
                std::uint64_t bad = 0;
                for (std::size_t i = 0; i < N; ++i) {
                    if (lm0[i] != m0_s[i] || lm1[i] != m1_s[i] || llut[i] != lut_s[i]) ++bad;
                }
                if (bad) het_mismatches.fetch_add(bad, std::memory_order_relaxed);
            });
        }

        while (ready.load(std::memory_order_acquire) < (1 + het_workers)) {
            std::this_thread::yield();
        }
        const auto tw0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        stop.store(true, std::memory_order_release);
        prime_th.join();
        for (auto& th : workers) th.join();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        out_window_ms = dt * 1e3;
        out_prime_gops = (static_cast<double>(prime_iters.load()) * prime_ops_per_iter) / dt / 1e9;
        out_worker_mvps = (static_cast<double>(worker_passes.load()) * static_cast<double>(N)) / dt / 1e6;
    };

    alignas(64) std::int32_t het_t64_out[1024]{};
    double het_t64_gops = 0.0, het_t64_worker_mvps = 0.0, het_t64_ms = 0.0;
    run_het_window(
        [&]() { golay24_tile16x64_bmopa_sme2(q_blk, db_4tiles, N_BLK_TILE, het_t64_out); },
        [&]() {
            std::uint64_t bad = 0;
            for (std::size_t i = 0; i < 1024; ++i) if (het_t64_out[i] != tile64_s[i]) ++bad;
            return bad;
        },
        t64_ops_per_call, het_t64_gops, het_t64_worker_mvps, het_t64_ms);

    alignas(64) std::int32_t het_g4x_out[256]{};
    double het_g4x_gops = 0.0, het_g4x_worker_mvps = 0.0, het_g4x_ms = 0.0;
    run_het_window(
        [&]() { golay_multilayer_4x_tile16x16_bmopa_sme2(q_4x, db_4x, N_BLK_TILE, kFourGolayWeights, het_g4x_out); },
        [&]() {
            std::uint64_t bad = 0;
            for (std::size_t i = 0; i < 256; ++i) if (het_g4x_out[i] != g4x_s[i]) ++bad;
            return bad;
        },
        g4x_ops_per_call, het_g4x_gops, het_g4x_worker_mvps, het_g4x_ms);

    const double bext_s_mvps = (static_cast<double>(N) * REPS_BEXT) / dt_bext_s / 1e6;
    const double bext_v_mvps = (static_cast<double>(N) * REPS_BEXT) / dt_bext_v / 1e6;
    const double lut_s_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_s / 1e6;
    const double lut_v_mvps = (static_cast<double>(N) * REPS_LUT) / dt_lut_v / 1e6;
    const double tile_eff_gops = (256.0 * static_cast<double>(N_BLK_TILE) * 24.0 * 2.0) / dt_tile_v / 1e9;
    const double t64_eff_gops = t64_ops_per_call / dt_t64_v / 1e9;
    const double g4x_eff_gops = g4x_ops_per_call / dt_g4x_v / 1e9;
    const std::uint64_t total_mc_bad = mc_mismatches.load();
    const std::uint64_t total_het_bad = het_mismatches.load();

    std::printf("{\n");
#if defined(__aarch64__)
    std::printf("  \"arch\": \"aarch64\",\n");
#else
    std::printf("  \"arch\": \"x86_64\",\n");
#endif
    std::printf("  \"online_cores\": %d,\n", online_cores);
    std::printf("  \"sme2_cores_verified\": %d,\n", sme2_cores);
    std::printf("  \"sme2_bmopa_active\": %s,\n", used_sme2 ? "true" : "false");
    std::printf("  \"checksum_bext_100k\": \"0x%016" PRIx64 "\",\n", chk_bext);
    std::printf("  \"checksum_vqtbl4q_100k\": \"0x%016" PRIx64 "\",\n", chk_lut);
    std::printf("  \"checksum_bmopa_tile256_1536d\": \"0x%016" PRIx64 "\",\n", chk_tile);
    std::printf("  \"checksum_bmopa_tile16x64_1536d\": \"0x%016" PRIx64 "\",\n", chk_t64);
    std::printf("  \"checksum_golay4x_tile256_1536d\": \"0x%016" PRIx64 "\",\n", chk_g4x);
    std::printf("  \"bext_mismatches\": %" PRIu64 ",\n", bext_mismatches);
    std::printf("  \"vqtbl4q_mismatches\": %" PRIu64 ",\n", lut_mismatches);
    std::printf("  \"bmopa_tile_mismatches\": %" PRIu64 ",\n", tile_mismatches);
    std::printf("  \"bmopa_tile16x64_mismatches\": %" PRIu64 ",\n", t64_mismatches);
    std::printf("  \"golay4x_tile_mismatches\": %" PRIu64 ",\n", g4x_mismatches);
    std::printf("  \"multicore_mismatches\": %" PRIu64 ",\n", total_mc_bad);
    std::printf("  \"bext_scalar_mvps\": %.2f,\n", bext_s_mvps);
    std::printf("  \"bext_sve2_mvps\": %.2f,\n", bext_v_mvps);
    std::printf("  \"vqtbl4q_scalar_mvps\": %.2f,\n", lut_s_mvps);
    std::printf("  \"vqtbl4q_neon_mvps\": %.2f,\n", lut_v_mvps);
    std::printf("  \"bmopa_tile_1536d_us\": %.3f,\n", dt_tile_v * 1e6);
    std::printf("  \"bmopa_tile_effective_golay24_gops\": %.2f,\n", tile_eff_gops);
    std::printf("  \"bmopa_tile_speedup_vs_scalar\": %.2f,\n", dt_tile_s / dt_tile_v);
    std::printf("  \"bmopa_tile16x64_1536d_us\": %.3f,\n", dt_t64_v * 1e6);
    std::printf("  \"bmopa_tile16x64_effective_golay24_gops\": %.2f,\n", t64_eff_gops);
    std::printf("  \"bmopa_tile16x64_speedup_vs_scalar\": %.2f,\n", dt_t64_s / dt_t64_v);
    std::printf("  \"golay4x_tile_1536d_us\": %.3f,\n", dt_g4x_v * 1e6);
    std::printf("  \"golay4x_effective_gops\": %.2f,\n", g4x_eff_gops);
    std::printf("  \"golay4x_speedup_vs_scalar\": %.2f,\n", dt_g4x_s / dt_g4x_v);
    std::printf("  \"multicore_threads\": [%d, %d, %d, %d],\n",
                thread_counts[0], thread_counts[1], thread_counts[2], thread_counts[3]);
    std::printf("  \"multicore_bmopa_16x64_gops\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_t64_gops[0], mc_t64_gops[1], mc_t64_gops[2], mc_t64_gops[3]);
    std::printf("  \"multicore_golay4x_gops\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_g4x_gops[0], mc_g4x_gops[1], mc_g4x_gops[2], mc_g4x_gops[3]);
    std::printf("  \"multicore_vqtbl4q_neon_mvps\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_lut_mvps[0], mc_lut_mvps[1], mc_lut_mvps[2], mc_lut_mvps[3]);
    std::printf("  \"multicore_bext_sve2_mvps\": {\"t1\": %.2f, \"t2\": %.2f, \"t4\": %.2f, \"tmax\": %.2f},\n",
                mc_bext_mvps[0], mc_bext_mvps[1], mc_bext_mvps[2], mc_bext_mvps[3]);
    std::printf("  \"heterogeneous_fused_pipeline\": {\n");
    std::printf("    \"prime_sme2_threads\": 1,\n");
    std::printf("    \"worker_sve2_neon_threads\": %d,\n", het_workers);
    std::printf("    \"bmopa_window_ms\": %.1f,\n", het_t64_ms);
    std::printf("    \"concurrent_bmopa_16x64_gops\": %.2f,\n", het_t64_gops);
    std::printf("    \"bmopa_sme2_retention_pct\": %.1f,\n", (t64_eff_gops > 0.0) ? (100.0 * het_t64_gops / t64_eff_gops) : 0.0);
    std::printf("    \"concurrent_bmopa_workers_fused_bext_vqtbl4q_mvps\": %.2f,\n", het_t64_worker_mvps);
    std::printf("    \"golay4x_window_ms\": %.1f,\n", het_g4x_ms);
    std::printf("    \"concurrent_golay4x_gops\": %.2f,\n", het_g4x_gops);
    std::printf("    \"golay4x_sme2_retention_pct\": %.1f,\n", (g4x_eff_gops > 0.0) ? (100.0 * het_g4x_gops / g4x_eff_gops) : 0.0);
    std::printf("    \"concurrent_golay4x_workers_fused_bext_vqtbl4q_mvps\": %.2f,\n", het_g4x_worker_mvps);
    std::printf("    \"mismatches\": %" PRIu64 "\n", total_het_bad);
    std::printf("  }\n");
    std::printf("}\n");

    const bool ok = (bext_mismatches == 0 && lut_mismatches == 0 && tile_mismatches == 0 &&
                     t64_mismatches == 0 && g4x_mismatches == 0 && total_mc_bad == 0 && total_het_bad == 0);
    return ok ? 0 : 1;
}
