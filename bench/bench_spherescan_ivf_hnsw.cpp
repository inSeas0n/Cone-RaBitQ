// End-to-End IVF & HNSW Recall/QPS Benchmark for Cone-RaBitQ + SphereScan (AVX-512 VBMI)
// Uses production `cone_rabitq/cone_rabitq.hpp` (`KroneckerHadamard` rotator, `quantizer.hpp`,
// `fastscan.hpp`, `spherescan_codebooks.hpp`, Theorem 1 Spherical-Wilson, Theorem 2 factored alpha*).
//
// Features:
//   - Fused in-register AVX-512 FastScan + Stage-1.1 linear pre-filter (apples-to-apples for BOTH
//     Cone-RaBitQ-1b and SphereScan; zero est_res_buf write/read on hot path, exact FP64 Stage-1.2
//     Spherical-Wilson + Corollary-1 eta_lut_rho soundness).
//   - Cached centroid dot products (zero redundant D-dim dot products across nprobe clusters).
//   - Zero-allocation HNSW heaps + sign-baked lut256 1xRow scoring + software prefetching.
//   - Contention-aware hardware instrumentation: core affinity pinning, thread priority boost,
//     GetSystemTimes background CPU load telemetry & quiescence wait gate, QueryThreadCycleTime
//     preemption-immune cycles/query + cpu_qps/cpu_p99_ms, and interleaved multi-round sweeps.
//
// Compiles cleanly with MSVC /W4:
//   cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W4 /fp:precise /IC:\Antigravity\Cone-RaBitQ\include ^
//      /Fo:C:\Antigravity\Cone-RaBitQ\build\bench_spherescan_ivf_hnsw.obj ^
//      bench_spherescan_ivf_hnsw.cpp /Fe:C:\Antigravity\Cone-RaBitQ\build\bench_spherescan_ivf_hnsw.new.exe

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cone_rabitq/cone_rabitq.hpp"

namespace {

using namespace cone_rabitq;

// ============================================================================
// Contention-Aware Hardware Telemetry, Core Pinning & Quiescence Gate
// ============================================================================

struct HarnessConfig {
    int pin_core = -1;            // -1 = auto (last physical core), -2 = disable, >= 0 = explicit core
    bool high_priority = true;
    bool interleaved = true;
    int rounds = 3;
    double wait_quiescent_s = 0.0;
    double max_bg_load_pct = 15.0;
    std::uint64_t verify_lb_pairs = 100000u;
    int actual_pinned_core = -1;
    bool actual_high_priority = false;
    double cycles_per_ms = 0.0;
};

struct SysCpuSnap {
    std::uint64_t idle = 0;
    std::uint64_t kernel = 0;
    std::uint64_t user = 0;
    bool valid = false;
};

inline SysCpuSnap capture_sys_cpu() noexcept {
    SysCpuSnap s{};
#ifdef _WIN32
    FILETIME ft_idle{}, ft_kernel{}, ft_user{};
    if (GetSystemTimes(&ft_idle, &ft_kernel, &ft_user)) {
        auto to_u64 = [](FILETIME ft) noexcept -> std::uint64_t {
            return (static_cast<std::uint64_t>(ft.dwHighDateTime) << 32) |
                   static_cast<std::uint64_t>(ft.dwLowDateTime);
        };
        s.idle = to_u64(ft_idle);
        s.kernel = to_u64(ft_kernel);
        s.user = to_u64(ft_user);
        s.valid = true;
    }
#endif
    return s;
}

inline double compute_sys_cpu_busy_pct(SysCpuSnap a, SysCpuSnap b) noexcept {
    if (!a.valid || !b.valid) return -1.0;
    const std::uint64_t d_idle = (b.idle >= a.idle) ? (b.idle - a.idle) : 0u;
    const std::uint64_t d_kernel = (b.kernel >= a.kernel) ? (b.kernel - a.kernel) : 0u;
    const std::uint64_t d_user = (b.user >= a.user) ? (b.user - a.user) : 0u;
    const std::uint64_t d_total = d_kernel + d_user; // Windows kernel time includes idle time
    if (d_total == 0u) return 0.0;
    const std::uint64_t d_busy = (d_total >= d_idle) ? (d_total - d_idle) : 0u;
    return std::clamp(100.0 * static_cast<double>(d_busy) / static_cast<double>(d_total), 0.0, 100.0);
}

inline std::uint64_t query_thread_cycles() noexcept {
#ifdef _WIN32
    ULONG64 cyc = 0;
    if (QueryThreadCycleTime(GetCurrentThread(), &cyc)) {
        return static_cast<std::uint64_t>(cyc);
    }
#endif
    return 0u;
}

inline int apply_thread_pinning(int requested_core) noexcept {
    if (requested_core == -2) return -1;
#ifdef _WIN32
    const unsigned hw = std::thread::hardware_concurrency();
    int core = requested_core;
    if (core < 0) {
        // Pick the highest even logical CPU (last physical core, away from Core 0 OS interrupts).
        core = (hw >= 4u) ? static_cast<int>((hw - 2u) & ~1u) : 0;
    }
    if (core >= 0 && core < 64) {
        const DWORD_PTR mask = DWORD_PTR{1} << static_cast<unsigned>(core);
        if (SetThreadAffinityMask(GetCurrentThread(), mask) != 0) {
            return core;
        }
    }
#else
    (void)requested_core;
#endif
    return -1;
}

inline bool apply_high_priority(bool enable) noexcept {
    if (!enable) return false;
#ifdef _WIN32
    return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0;
#else
    return false;
#endif
}

// Calibrate active pinned-core CPU frequency (cycles per millisecond) via short unpreempted spins.
// Because OS preemption pauses QueryThreadCycleTime while steady_clock keeps ticking, preemption
// strictly lowers (d_cycles / d_wall_ms); taking the maximum across 5 spins recovers true active GHz.
inline double calibrate_core_cycles_per_ms() noexcept {
#ifdef _WIN32
    volatile std::uint64_t sink = 0x9e3779b97f4a7c15ull;
    double best_cpm = 0.0;
    for (int trial = 0; trial < 5; ++trial) {
        const auto w0 = std::chrono::steady_clock::now();
        const std::uint64_t c0 = query_thread_cycles();
        std::uint64_t x = sink + static_cast<std::uint64_t>(trial);
        for (int it = 0; it < 2000000; ++it) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
        }
        sink = x;
        const std::uint64_t c1 = query_thread_cycles();
        const auto w1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
        if (ms > 0.05 && c1 > c0) {
            best_cpm = std::max(best_cpm, static_cast<double>(c1 - c0) / ms);
        }
    }
    return best_cpm;
#else
    return 0.0;
#endif
}

inline double wait_for_quiescence(double max_wait_s, double max_bg_load_pct) {
    auto sample_once = []() -> double {
        const auto s0 = capture_sys_cpu();
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const auto s1 = capture_sys_cpu();
        return compute_sys_cpu_busy_pct(s0, s1);
    };
    double load = sample_once();
    if (max_wait_s <= 0.0 || load < 0.0 || load <= max_bg_load_pct) {
        return load;
    }
    std::printf("[HARNESS] System CPU load %.1f%% > %.1f%% threshold; waiting up to %.0fs for quiescence...\n",
        load, max_bg_load_pct, max_wait_s);
    std::fflush(stdout);
    const auto t_start = std::chrono::steady_clock::now();
    int quiet_streak = 0;
    while (true) {
        load = sample_once();
        if (load <= max_bg_load_pct) {
            ++quiet_streak;
            if (quiet_streak >= 2) {
                std::printf("[HARNESS] Quiescence reached (bg_cpu_pct=%.1f%%).\n", load);
                std::fflush(stdout);
                return load;
            }
        } else {
            quiet_streak = 0;
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (elapsed >= max_wait_s) {
            std::printf("[HARNESS] Quiescence wait timed out after %.1fs (bg_cpu_pct=%.1f%%); proceeding with hardware cycle telemetry.\n",
                elapsed, load);
            std::fflush(stdout);
            return load;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

// ============================================================================
// Fast AVX-512 Exact FP32 Distance Primitives (Shared Identically by ALL Methods)
// ============================================================================

inline float dot_avx512(const float* a, const float* b, std::size_t d) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 31u < d; i += 32u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
    }
    for (; i + 15u < d; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < d; ++i) sum += a[i] * b[i];
    return sum;
}

inline float l2_sqr_avx512(const float* a, const float* b, std::size_t d) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 31u < d; i += 32u) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 15u < d; i += 16u) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < d; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

inline float exact_dist(const float* a, const float* b, std::size_t d, bool is_cosine) noexcept {
    return is_cosine ? (1.0f - dot_avx512(a, b, d)) : l2_sqr_avx512(a, b, d);
}

inline void prefetch_vec(const float* ptr, std::size_t d) noexcept {
    const char* p = reinterpret_cast<const char*>(ptr);
    const std::size_t bytes = std::min<std::size_t>(d * sizeof(float), 512u);
    for (std::size_t off = 0; off < bytes; off += 64u) {
        _mm_prefetch(p + off, _MM_HINT_T0);
    }
}

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<T> buf(count);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) {
        std::fprintf(stderr, "Short read on %s\n", path.c_str());
        std::exit(1);
    }
    return buf;
}

// Zero-allocation reusable binary heap over std::vector (eliminates per-query malloc/free in HNSW!)
template <typename T, typename Cmp = std::less<T>>
struct ReusableHeap {
    std::vector<T> data;
    Cmp cmp{};

    void reserve(std::size_t n) { data.reserve(n); }
    void clear() noexcept { data.clear(); }
    bool empty() const noexcept { return data.empty(); }
    std::size_t size() const noexcept { return data.size(); }
    const T& top() const noexcept { return data.front(); }

    void push(const T& v) {
        data.push_back(v);
        std::push_heap(data.begin(), data.end(), cmp);
    }
    void pop() {
        std::pop_heap(data.begin(), data.end(), cmp);
        data.pop_back();
    }
    void replace_top(const T& v) {
        std::pop_heap(data.begin(), data.end(), cmp);
        data.back() = v;
        std::push_heap(data.begin(), data.end(), cmp);
    }
};

// Load external f64 [K, d] codebook file and transpose to SoA [d, K] float32.
struct OwnedCodebook {
    std::string name;
    std::size_t d = 8;
    std::size_t K = 128;
    std::vector<float> soa;
    bool is_kerdock = false;

    static OwnedCodebook from_preset(SphereScanPreset p) {
        const auto v = get_spherescan_codebook(p);
        OwnedCodebook o;
        o.name = std::string(v.name);
        o.d = v.block_dims;
        o.K = v.num_lines;
        o.soa.assign(v.lines_soa, v.lines_soa + o.d * o.K);
        o.is_kerdock = v.use_kerdock_nr16_fwht;
        return o;
    }

    static OwnedCodebook from_f64_bin(const std::string& nm, const std::string& path, std::size_t dim, std::size_t n_lines) {
        OwnedCodebook o;
        o.name = nm;
        o.d = dim;
        o.K = n_lines;
        o.soa.assign(dim * n_lines, 0.0f);
        auto raw = read_bin<double>(path, n_lines * dim);
        for (std::size_t k = 0; k < n_lines; ++k) {
            double n2 = 0.0;
            for (std::size_t c = 0; c < dim; ++c) n2 += raw[k * dim + c] * raw[k * dim + c];
            const double inv = 1.0 / std::sqrt(std::max(n2, 1e-300));
            for (std::size_t c = 0; c < dim; ++c) {
                o.soa[c * n_lines + k] = static_cast<float>(raw[k * dim + c] * inv);
            }
        }
        return o;
    }

    SphereScanCodebookView view() const noexcept {
        return SphereScanCodebookView{name, d, K, soa.data(), is_kerdock};
    }
};

// ============================================================================
// PART A: End-to-End Cone-RaBitQ IVF Engine (1-bit LUT6 vs SphereScan VPERMI2B)
//   All methods share identical clusters, KroneckerHadamard rotator, Theorem 2
//   zero-LUT-rebuild alpha*, fused in-register AVX-512 Stage-1.1 linear pre-filter,
//   exact FP64 Stage-1.2 Spherical-Wilson tightening (+ Corollary 1 eta_lut_rho),
//   and AVX-512 exact FP32 rerank!
// ============================================================================

struct IvfMethodSpec {
    std::string label;
    bool is_rabitq_1b = false;
    OwnedCodebook cb;
    SphereScanLutPrecision prec = SphereScanLutPrecision::Signed7Bit;
};

struct IvfCluster {
    std::vector<std::uint32_t> ids;
    std::vector<std::uint8_t> blocks; // RaBitQ: n_blk * G * 16; SphereScan: n_blk * L * 64
    std::vector<float> s_scale;
    std::vector<float> c_est_raw;
    std::vector<float> bias_x_c;
    std::vector<float> net_bias;      // Precomputed static: bias_x_c - c_est_raw
    std::vector<float> res_norm;
    std::vector<float> x_norm_sq;
    std::vector<float> tan_theta;
    std::vector<float> res_tan_pad;   // Precomputed static: res_norm * tan_theta * (1 + 1e-5f)
};

struct IvfResult {
    std::string method;
    std::size_t nprobe = 0;
    double delta = 0.0;
    double recall10 = 0.0;
    double qps = 0.0;
    double p50_ms = 0.0;
    double p99_ms = 0.0;
    double cpu_qps = 0.0;
    double cpu_p50_ms = 0.0;
    double cpu_p99_ms = 0.0;
    double cycles_per_query = 0.0;
    double preemption_ratio = 1.0;
    double bg_cpu_pct = 0.0;
    bool quiescent = true;
    double lut_us = 0.0;
    double mean_reranks = 0.0;
    double mean_scanned = 0.0;
    double mean_align = 0.0;
    double mean_tan = 0.0;
    double code_mb = 0.0;
    double lb_viol_rate = 0.0;
    std::uint64_t lb_checks = 0;
    std::uint64_t lb_viols = 0;
};

class UnifiedIvfIndex {
public:
    UnifiedIvfIndex(
        const IvfMethodSpec& spec,
        std::size_t dim,
        std::size_t n_clusters,
        bool is_cosine)
        : spec_(spec),
          dim_(dim),
          n_clusters_(n_clusters),
          is_cosine_(is_cosine),
          rot_(dim, RotatorKind::KroneckerHadamard, kDefaultRotSeed) {
        d_eff_ = rot_.padded_dims();
        if (spec_.is_rabitq_1b) {
            num_groups_ = d_eff_ / kGroupDims;
            blk_sz_ = kBlockSize;
        } else {
            num_groups_ = (d_eff_ + spec_.cb.d - 1u) / spec_.cb.d;
            blk_sz_ = kSphereScanBlockSize;
        }
    }

    const std::string& label() const noexcept { return spec_.label; }

    void build(
        const float* base,
        std::size_t n_points,
        const float* centroids,
        const std::uint32_t* assign) {
        raw_base_ = base;
        n_points_ = n_points;
        centroids_raw_.assign(centroids, centroids + n_clusters_ * dim_);
        centroids_rot_.assign(n_clusters_ * d_eff_, 0.0f);
        centroid_norm_sq_.assign(n_clusters_, 0.0);

        for (std::size_t c = 0; c < n_clusters_; ++c) {
            std::span<const float> c_raw(centroids_raw_.data() + c * dim_, dim_);
            std::span<float> c_rot(centroids_rot_.data() + c * d_eff_, d_eff_);
            rot_.rotate_f32(c_raw, c_rot);
            centroid_norm_sq_[c] = norm_sq_f64(c_raw);
        }

        std::vector<std::vector<std::uint32_t>> members(n_clusters_);
        for (std::size_t i = 0; i < n_points_; ++i) {
            members[assign[i]].push_back(static_cast<std::uint32_t>(i));
        }

        clusters_.clear();
        clusters_.resize(n_clusters_);

        std::vector<double> t_align(8, 0.0);
        std::vector<double> t_tan(8, 0.0);
        std::vector<std::uint64_t> t_cnt(8, 0);
        std::vector<std::thread> ts;
        const auto cb_view = spec_.is_rabitq_1b ? SphereScanCodebookView{} : spec_.cb.view();

        for (int t = 0; t < 8; ++t) {
            const std::size_t c0 = n_clusters_ * static_cast<std::size_t>(t) / 8u;
            const std::size_t c1 = n_clusters_ * static_cast<std::size_t>(t + 1) / 8u;
            ts.emplace_back([&, t, c0, c1, cb_view]() {
                std::vector<float> res(dim_);
                std::vector<double> rot64(d_eff_);
                std::vector<float> rot32(d_eff_);
                double local_a = 0.0, local_t = 0.0;
                std::uint64_t local_n = 0;

                for (std::size_t c = c0; c < c1; ++c) {
                    auto& cl = clusters_[c];
                    cl.ids = std::move(members[c]);
                    const std::size_t cnt = cl.ids.size();
                    const std::size_t n_blks = (cnt + blk_sz_ - 1u) / blk_sz_;
                    const std::size_t pad_cnt = n_blks * blk_sz_;
                    const std::size_t blk_bytes = spec_.is_rabitq_1b
                                                      ? (num_groups_ * 16u)
                                                      : (num_groups_ * kSphereScanBlockSize);
                    cl.blocks.assign(n_blks * blk_bytes, 0u);
                    cl.s_scale.assign(pad_cnt, 0.0f);
                    cl.c_est_raw.assign(pad_cnt, 0.0f);
                    cl.bias_x_c.assign(pad_cnt, 0.0f);
                    cl.net_bias.assign(pad_cnt, 0.0f);
                    cl.res_norm.assign(pad_cnt, 0.0f);
                    cl.x_norm_sq.assign(pad_cnt, 0.0f);
                    cl.tan_theta.assign(pad_cnt, 100.0f);
                    cl.res_tan_pad.assign(pad_cnt, 0.0f);

                    std::span<const float> c_raw(centroids_raw_.data() + c * dim_, dim_);
                    std::span<const float> c_rot(centroids_rot_.data() + c * d_eff_, d_eff_);

                    for (std::size_t slot = 0; slot < cnt; ++slot) {
                        const std::uint32_t pid = cl.ids[slot];
                        std::span<const float> x_raw(raw_base_ + static_cast<std::size_t>(pid) * dim_, dim_);
                        double x_sq = 0.0, bias = 0.0;
                        compute_residual(x_raw, c_raw, res, x_sq, bias);
                        const double r_sq = norm_sq_f64(res);
                        const double r_norm = (r_sq > 0.0 && std::isfinite(r_sq)) ? std::sqrt(r_sq) : 0.0;

                        cl.x_norm_sq[slot] = static_cast<float>(x_sq);
                        cl.bias_x_c[slot] = static_cast<float>(bias);
                        cl.res_norm[slot] = static_cast<float>(r_norm);
                        if (!(r_norm > 0.0)) {
                            cl.net_bias[slot] = cl.bias_x_c[slot];
                            cl.res_tan_pad[slot] = 0.0f;
                            continue;
                        }

                        if (spec_.is_rabitq_1b) {
                            rot_.rotate_f64(res, rot64);
                            std::vector<std::uint8_t> nibs(num_groups_, 0u);
                            double l1 = 0.0;
                            double qbar_dot_c = 0.0;
                            for (std::size_t g = 0; g < num_groups_; ++g) {
                                const std::size_t b = g << 2;
                                std::uint8_t nib = 0u;
                                for (std::size_t k = 0; k < 4u; ++k) {
                                    const double rv = rot64[b + k];
                                    l1 += std::abs(rv);
                                    const bool pos = (rv >= 0.0);
                                    if (pos) nib |= static_cast<std::uint8_t>(1u << k);
                                    qbar_dot_c += pos ? static_cast<double>(c_rot[b + k])
                                                      : -static_cast<double>(c_rot[b + k]);
                                }
                                nibs[g] = nib;
                            }
                            pack_nibbles_into_block(nibs, slot, num_groups_, cl.blocks);
                            const double sqrt_d = std::sqrt(static_cast<double>(d_eff_));
                            const double align_c1 = std::min(1.0, l1 / (sqrt_d * r_norm));
                            const double sc = (l1 > 0.0) ? (r_sq / l1) : 0.0;
                            cl.s_scale[slot] = static_cast<float>(sc);
                            cl.c_est_raw[slot] = static_cast<float>(sc * qbar_dot_c);
                            cl.tan_theta[slot] = static_cast<float>(compute_tan_from_alignment(align_c1));
                            cl.net_bias[slot] = static_cast<float>(bias - sc * qbar_dot_c);
                            cl.res_tan_pad[slot] = static_cast<float>(r_norm * static_cast<double>(cl.tan_theta[slot]) * 1.00001);
                            local_a += align_c1;
                            local_t += static_cast<double>(cl.tan_theta[slot]);
                            ++local_n;
                        } else {
                            rot_.rotate_f32(res, rot32);
                            const auto enc = encode_spherescan_rotated(rot32, x_sq, bias, r_norm, cb_view, c_rot);
                            pack_spherescan_codes_into_block64(enc.codes, slot, num_groups_, cl.blocks);
                            cl.s_scale[slot] = enc.scale;
                            cl.c_est_raw[slot] = enc.c_est_raw;
                            cl.tan_theta[slot] = enc.tan_theta;
                            cl.net_bias[slot] = static_cast<float>(bias - static_cast<double>(enc.c_est_raw));
                            cl.res_tan_pad[slot] = static_cast<float>(r_norm * static_cast<double>(enc.tan_theta) * 1.00001);
                            local_a += static_cast<double>(enc.alignment_c);
                            local_t += static_cast<double>(enc.tan_theta);
                            ++local_n;
                        }
                    }
                }
                t_align[t] = local_a;
                t_tan[t] = local_t;
                t_cnt[t] = local_n;
            });
        }
        for (auto& th : ts) th.join();

        double sum_a = 0.0, sum_t = 0.0;
        std::uint64_t tot_n = 0;
        for (int t = 0; t < 8; ++t) {
            sum_a += t_align[t];
            sum_t += t_tan[t];
            tot_n += t_cnt[t];
        }
        mean_align_ = tot_n ? (sum_a / static_cast<double>(tot_n)) : 0.0;
        mean_tan_ = tot_n ? (sum_t / static_cast<double>(tot_n)) : 0.0;
        std::size_t tot_code_bytes = 0;
        for (const auto& cl : clusters_) tot_code_bytes += cl.blocks.size();
        code_mb_ = static_cast<double>(tot_code_bytes) / (1024.0 * 1024.0);
    }

    IvfResult evaluate(
        const float* queries,
        std::size_t n_queries,
        const std::uint32_t* gt,
        std::size_t gt_k,
        std::size_t k,
        std::size_t nprobe,
        double delta,
        const HarnessConfig& hcfg,
        bool measure_lb_viol = false,
        std::uint64_t min_lb_pairs = 100000u) const {
        const std::size_t eff_nprobe = std::min(nprobe, n_clusters_);
        const double u_delta = compute_spherical_quantile_u(d_eff_, delta);
        const auto cb_view = spec_.is_rabitq_1b ? SphereScanCodebookView{} : spec_.cb.view();

        std::vector<double> q_rot64(d_eff_);
        std::vector<float> q_rot32(d_eff_);
        std::vector<std::uint8_t> lut6(spec_.is_rabitq_1b ? num_groups_ * 16u : 0u);
        std::vector<std::int8_t> lut_ss(spec_.is_rabitq_1b ? 0u : num_groups_ * 128u);
        std::vector<std::pair<float, std::uint32_t>> probe_list(n_clusters_);
        std::vector<float> q_dot_centroids(n_clusters_, 0.0f);
        std::vector<float> est_res_buf(measure_lb_viol ? 4096u : 0u);

        std::vector<double> lat_ms;
        std::vector<double> cpu_ms;
        std::vector<double> cyc_q;
        lat_ms.reserve(n_queries);
        cpu_ms.reserve(n_queries);
        cyc_q.reserve(n_queries);
        double total_lut_us = 0.0;

        using HeapEntry = std::pair<float, std::uint32_t>;
        std::vector<HeapEntry> heap;
        heap.reserve(k + 1u);

        std::uint64_t total_hits = 0;
        std::uint64_t total_reranks = 0;
        std::uint64_t total_scanned = 0;
        std::uint64_t lb_viols = 0;
        std::uint64_t lb_checks = 0;

        const SysCpuSnap sys_t0 = capture_sys_cpu();

        for (std::size_t qi = 0; qi < n_queries; ++qi) {
            const float* q_raw = queries + qi * dim_;
            const std::uint64_t cyc0 = query_thread_cycles();
            const auto t0 = std::chrono::steady_clock::now();

            const double q_norm_sq = static_cast<double>(dot_avx512(q_raw, q_raw, dim_));
            const float q_norm_sq_f = static_cast<float>(q_norm_sq);

            // Rank centroids identically & cache q_dot_centroids to avoid redundant D-dim dots in nprobe loop!
            if (is_cosine_) {
                for (std::size_t c = 0; c < n_clusters_; ++c) {
                    const float* cr = centroids_raw_.data() + c * dim_;
                    const float dot_c = dot_avx512(q_raw, cr, dim_);
                    q_dot_centroids[c] = dot_c;
                    probe_list[c] = {1.0f - dot_c, static_cast<std::uint32_t>(c)};
                }
            } else {
                for (std::size_t c = 0; c < n_clusters_; ++c) {
                    const float* cr = centroids_raw_.data() + c * dim_;
                    probe_list[c] = {l2_sqr_avx512(q_raw, cr, dim_), static_cast<std::uint32_t>(c)};
                }
            }
            std::partial_sort(
                probe_list.begin(),
                probe_list.begin() + static_cast<std::ptrdiff_t>(eff_nprobe),
                probe_list.end());

            // Build ONE single shared query LUT for ALL nprobe clusters!
            const auto tl0 = std::chrono::steady_clock::now();
            Lut6Meta meta6{};
            SphereScanLutMeta meta_ss{};
            if (spec_.is_rabitq_1b) {
                rot_.rotate_f64(std::span<const float>(q_raw, dim_), q_rot64);
                meta6 = build_lut6(q_rot64, lut6);
            } else {
                rot_.rotate_f32(std::span<const float>(q_raw, dim_), q_rot32);
                meta_ss = build_spherescan_lut(std::span<const float>(q_rot32), cb_view, lut_ss, spec_.prec);
            }
            const auto tl1 = std::chrono::steady_clock::now();
            total_lut_us += std::chrono::duration<double, std::micro>(tl1 - tl0).count();

            heap.clear();
            auto push_heap = [&](float d_val, std::uint32_t pid) {
                if (heap.size() < k) {
                    heap.emplace_back(d_val, pid);
                    std::push_heap(heap.begin(), heap.end());
                } else if (d_val < heap.front().first) {
                    std::pop_heap(heap.begin(), heap.end());
                    heap.back() = {d_val, pid};
                    std::push_heap(heap.begin(), heap.end());
                }
            };
            float dist_k = std::numeric_limits<float>::max();
            float min_ip_thresh = -std::numeric_limits<float>::max();

            const float eta_lut_max_f = spec_.is_rabitq_1b ? meta6.eta_lut_max : meta_ss.eta_lut_max;
            const double eta_lut_max_d = static_cast<double>(eta_lut_max_f);
            const float delta_f = spec_.is_rabitq_1b ? meta6.delta : meta_ss.delta;
            const float inner_offset_f = spec_.is_rabitq_1b ? (meta6.lo_total + meta6.eta_lut_max) : meta_ss.eta_lut_max;
            const __m512 v_delta = _mm512_set1_ps(delta_f);
            const __m512 v_inner_off = _mm512_set1_ps(inner_offset_f);
            const __m512 v_qnsq = _mm512_set1_ps(q_norm_sq_f);
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_two = _mm512_set1_ps(2.0f);

            for (std::size_t p = 0; p < eff_nprobe; ++p) {
                const std::uint32_t cid = probe_list[p].second;
                const auto& cl = clusters_[cid];
                const std::size_t cnt = cl.ids.size();
                if (cnt == 0) continue;

                const double c_nsq = centroid_norm_sq_[cid];
                const double q_dot_c = is_cosine_
                                           ? static_cast<double>(q_dot_centroids[cid])
                                           : static_cast<double>(dot_avx512(
                                                 q_raw, centroids_raw_.data() + static_cast<std::size_t>(cid) * dim_, dim_));
                const double alpha = (c_nsq > 1e-12) ? (q_dot_c / c_nsq) : 1.0;
                const double q_bias = q_dot_c - alpha * c_nsq;
                const double q_eff_norm = std::sqrt(std::max(0.0, q_norm_sq - alpha * q_dot_c));

                const float alpha_f = static_cast<float>(alpha);
                const float q_bias_f = static_cast<float>(q_bias);
                const float q_eff_udel_f = static_cast<float>(q_eff_norm * u_delta);

                const __m512 v_alpha = _mm512_set1_ps(alpha_f);
                const __m512 v_qbias = _mm512_set1_ps(q_bias_f);
                const __m512 v_qeff_udel = _mm512_set1_ps(q_eff_udel_f);

                const std::size_t n_blks = (cnt + blk_sz_ - 1u) / blk_sz_;
                const std::size_t blk_bytes = spec_.is_rabitq_1b
                                                  ? (num_groups_ * 16u)
                                                  : (num_groups_ * kSphereScanBlockSize);

                auto process_chunk16 = [&](__m512i i32_16, std::size_t slot) noexcept {
                    if (slot >= cnt) return;
                    const std::size_t rem = std::min<std::size_t>(16u, cnt - slot);
                    const __mmask16 valid_m = (rem == 16u) ? __mmask16{0xFFFFu}
                                                           : static_cast<__mmask16>((1u << rem) - 1u);

                    const __m512 f_sum = _mm512_cvtepi32_ps(i32_16);
                    const __m512 inner_plus_eta = _mm512_fmadd_ps(v_delta, f_sum, v_inner_off);
                    const __m512 s = _mm512_loadu_ps(cl.s_scale.data() + slot);
                    const __m512 nb = _mm512_loadu_ps(cl.net_bias.data() + slot);
                    const __m512 rt = _mm512_loadu_ps(cl.res_tan_pad.data() + slot);

                    // Fused sound linear upper bound (zero est_res_buf traffic, 3 static streams!):
                    // ip_ub_lin = s * (delta * sum + lo_total + eta_lut) + alpha * (bias - c_est)
                    //             + (res_norm * tan_theta * 1.00001) * (q_eff * u_delta) + q_bias
                    const __m512 base_ub = _mm512_fmadd_ps(v_alpha, nb, _mm512_fmadd_ps(rt, v_qeff_udel, v_qbias));
                    const __m512 ip_ub_lin = _mm512_fmadd_ps(s, inner_plus_eta, base_ub);

                    __mmask16 mask;
                    if (is_cosine_) {
                        mask = static_cast<__mmask16>(
                            _mm512_cmp_ps_mask(ip_ub_lin, _mm512_set1_ps(min_ip_thresh), _CMP_GT_OQ) & valid_m);
                    } else {
                        const __m512 xsq = _mm512_loadu_ps(cl.x_norm_sq.data() + slot);
                        const __m512 lb_lin = _mm512_max_ps(
                            v_zero, _mm512_fnmadd_ps(v_two, ip_ub_lin, _mm512_add_ps(xsq, v_qnsq)));
                        mask = static_cast<__mmask16>(
                            _mm512_cmp_ps_mask(lb_lin, _mm512_set1_ps(dist_k), _CMP_LT_OQ) & valid_m);
                    }

                    if (!mask) return;

                    alignas(64) std::int32_t tmp16[16];
                    _mm512_store_si512(tmp16, i32_16);
                    while (mask) {
                        const unsigned bit = _tzcnt_u32(static_cast<unsigned>(mask));
                        mask &= static_cast<__mmask16>(mask - 1u);
                        if (mask) {
                            const unsigned next_bit = _tzcnt_u32(static_cast<unsigned>(mask));
                            const std::uint32_t next_pid = cl.ids[slot + next_bit];
                            prefetch_vec(raw_base_ + static_cast<std::size_t>(next_pid) * dim_, dim_);
                        }
                        const std::size_t idx = slot + bit;
                        const double denom_d = static_cast<double>(cl.res_norm[idx]) * q_eff_norm;
                        const double b_d = alpha * static_cast<double>(cl.bias_x_c[idx]) + q_bias;
                        float lb_w = 0.0f;
                        if (denom_d > 1e-12) {
                            const float inner_ex = spec_.is_rabitq_1b
                                                       ? (meta6.delta * static_cast<float>(tmp16[bit]) + meta6.lo_total)
                                                       : (meta_ss.delta * static_cast<float>(tmp16[bit]));
                            const double est_res_d =
                                static_cast<double>(cl.s_scale[idx]) * static_cast<double>(inner_ex) -
                                alpha * static_cast<double>(cl.c_est_raw[idx]);
                            const double rho_hat = est_res_d / denom_d;
                            const double w_d = static_cast<double>(cl.tan_theta[idx]) * u_delta;
                            const double eta_lut_rho =
                                (static_cast<double>(cl.s_scale[idx]) * eta_lut_max_d) / denom_d;
                            const double rho_ub =
                                spherical_wilson_upper_bound_with_lut_error(rho_hat, w_d, eta_lut_rho);
                            const double ip_ub = denom_d * rho_ub + b_d;
                            lb_w = is_cosine_
                                       ? static_cast<float>(1.0 - ip_ub)
                                       : static_cast<float>(std::max(
                                             0.0, static_cast<double>(cl.x_norm_sq[idx]) + q_norm_sq - 2.0 * ip_ub));
                        } else {
                            lb_w = is_cosine_
                                       ? static_cast<float>(1.0 - b_d)
                                       : static_cast<float>(std::max(
                                             0.0, static_cast<double>(cl.x_norm_sq[idx]) + q_norm_sq - 2.0 * b_d));
                        }
                        if (lb_w < dist_k) {
                            ++total_reranks;
                            const std::uint32_t pid = cl.ids[idx];
                            const float exact_d =
                                exact_dist(q_raw, raw_base_ + static_cast<std::size_t>(pid) * dim_, dim_, is_cosine_);
                            push_heap(exact_d, pid);
                            if (heap.size() == k) {
                                dist_k = heap.front().first;
                                min_ip_thresh = 1.0f - dist_k - 1e-6f;
                            }
                        }
                    }
                };

                if (!measure_lb_viol) {
                    // Hot path: fused in-register FastScan + Stage-1.1 (ZERO est_res_buf memory traffic!)
                    if (spec_.is_rabitq_1b && num_groups_ <= 1024u) {
                        for (std::size_t blk = 0; blk < n_blks; ++blk) {
                            const std::uint8_t* b_ptr = cl.blocks.data() + blk * blk_bytes;
                            if (blk + 1u < n_blks) {
                                _mm_prefetch(reinterpret_cast<const char*>(b_ptr + blk_bytes), _MM_HINT_T0);
                            }
                            __m256i acc_lo, acc_hi;
                            detail::score_block32_lut6_raw_avx512(b_ptr, lut6.data(), num_groups_, acc_lo, acc_hi);
                            const std::size_t vec_base = blk * kBlockSize;
                            process_chunk16(_mm512_cvtepu16_epi32(acc_lo), vec_base + 0u);
                            process_chunk16(_mm512_cvtepu16_epi32(acc_hi), vec_base + 16u);
                        }
                    } else if (!spec_.is_rabitq_1b) {
                        for (std::size_t blk = 0; blk < n_blks; ++blk) {
                            const std::uint8_t* b_ptr = cl.blocks.data() + blk * blk_bytes;
                            if (blk + 1u < n_blks) {
                                _mm_prefetch(reinterpret_cast<const char*>(b_ptr + blk_bytes), _MM_HINT_T0);
                            }
                            __m512i sum0, sum1, sum2, sum3;
                            detail::score_spherescan_block64_raw_zmm_avx512(
                                b_ptr, lut_ss.data(), num_groups_, cb_view.num_lines, meta_ss.max_q,
                                sum0, sum1, sum2, sum3);
                            const std::size_t vec_base = blk * kSphereScanBlockSize;
                            process_chunk16(sum0, vec_base + 0u);
                            process_chunk16(sum1, vec_base + 16u);
                            process_chunk16(sum2, vec_base + 32u);
                            process_chunk16(sum3, vec_base + 48u);
                        }
                    } else {
                        // Ultra-high-D fallback (num_groups > 1024 for 1-bit RaBitQ)
                        const std::size_t pad_cnt = n_blks * blk_sz_;
                        if (est_res_buf.size() < pad_cnt) est_res_buf.resize(pad_cnt);
                        score_blocks(
                            n_blks, num_groups_, cl.blocks.data(), lut6.data(),
                            cl.s_scale.data(), cl.c_est_raw.data(), est_res_buf.data(),
                            meta6.delta, meta6.lo_total, 0.0f, -alpha_f);
                        for (std::size_t slot = 0; slot < cnt; ++slot) {
                            const double denom_d = static_cast<double>(cl.res_norm[slot]) * q_eff_norm;
                            const double b_d = alpha * static_cast<double>(cl.bias_x_c[slot]) + q_bias;
                            float lb_w = 0.0f;
                            if (denom_d > 1e-12) {
                                const double eta_lut_rho =
                                    (static_cast<double>(cl.s_scale[slot]) * eta_lut_max_d) / denom_d;
                                const double rho_ub = spherical_wilson_upper_bound_with_lut_error(
                                    static_cast<double>(est_res_buf[slot]) / denom_d,
                                    static_cast<double>(cl.tan_theta[slot]) * u_delta,
                                    eta_lut_rho);
                                const double ip_ub = denom_d * rho_ub + b_d;
                                lb_w = is_cosine_
                                           ? static_cast<float>(1.0 - ip_ub)
                                           : static_cast<float>(std::max(
                                                 0.0, static_cast<double>(cl.x_norm_sq[slot]) + q_norm_sq - 2.0 * ip_ub));
                            } else {
                                lb_w = is_cosine_
                                           ? static_cast<float>(1.0 - b_d)
                                           : static_cast<float>(std::max(
                                                 0.0, static_cast<double>(cl.x_norm_sq[slot]) + q_norm_sq - 2.0 * b_d));
                            }
                            if (lb_w < dist_k) {
                                ++total_reranks;
                                const std::uint32_t pid = cl.ids[slot];
                                const float exact_d =
                                    exact_dist(q_raw, raw_base_ + static_cast<std::size_t>(pid) * dim_, dim_, is_cosine_);
                                push_heap(exact_d, pid);
                                if (heap.size() == k) {
                                    dist_k = heap.front().first;
                                    min_ip_thresh = 1.0f - dist_k - 1e-6f;
                                }
                            }
                        }
                    }
                } else {
                    // Diagnostic soundness verification pass (checks >= min_lb_pairs exact pairs!)
                    const std::size_t pad_cnt = n_blks * blk_sz_;
                    if (est_res_buf.size() < pad_cnt) est_res_buf.resize(pad_cnt);
                    if (spec_.is_rabitq_1b) {
                        score_blocks(
                            n_blks, num_groups_, cl.blocks.data(), lut6.data(),
                            cl.s_scale.data(), cl.c_est_raw.data(), est_res_buf.data(),
                            meta6.delta, meta6.lo_total, 0.0f, -alpha_f);
                    } else {
                        score_spherescan_blocks(
                            n_blks, num_groups_, cl.blocks.data(), lut_ss.data(),
                            cl.s_scale.data(), cl.c_est_raw.data(), est_res_buf.data(),
                            meta_ss.delta, 0.0f, -alpha_f, cb_view.num_lines, meta_ss.max_q);
                    }
                    if (lb_checks < min_lb_pairs) {
                        for (std::size_t s = 0; s < cnt && lb_checks < min_lb_pairs; ++s) {
                            const std::uint32_t pid = cl.ids[s];
                            const double ex = static_cast<double>(
                                exact_dist(q_raw, raw_base_ + static_cast<std::size_t>(pid) * dim_, dim_, is_cosine_));
                            const double denom_d = static_cast<double>(cl.res_norm[s]) * q_eff_norm;
                            const double b_d = alpha * static_cast<double>(cl.bias_x_c[s]) + q_bias;
                            double lb = is_cosine_
                                            ? (1.0 - b_d)
                                            : std::max(0.0, static_cast<double>(cl.x_norm_sq[s]) + q_norm_sq - 2.0 * b_d);
                            if (denom_d > 1e-12) {
                                const double eta_lut_rho =
                                    (static_cast<double>(cl.s_scale[s]) * eta_lut_max_d) / denom_d;
                                const double rho_ub = spherical_wilson_upper_bound_with_lut_error(
                                    static_cast<double>(est_res_buf[s]) / denom_d,
                                    static_cast<double>(cl.tan_theta[s]) * u_delta,
                                    eta_lut_rho);
                                const double ip_ub = denom_d * rho_ub + b_d;
                                lb = is_cosine_
                                         ? (1.0 - ip_ub)
                                         : std::max(0.0, static_cast<double>(cl.x_norm_sq[s]) + q_norm_sq - 2.0 * ip_ub);
                            }
                            ++lb_checks;
                            if (lb > ex + 1e-4) ++lb_viols;
                        }
                    }
                }
                total_scanned += cnt;
            }

            const auto t1 = std::chrono::steady_clock::now();
            const std::uint64_t cyc1 = query_thread_cycles();
            const double w_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double dq_cyc = (cyc1 >= cyc0) ? static_cast<double>(cyc1 - cyc0) : 0.0;
            const double c_ms = (hcfg.cycles_per_ms > 0.0 && dq_cyc > 0.0) ? (dq_cyc / hcfg.cycles_per_ms) : w_ms;
            lat_ms.push_back(w_ms);
            cpu_ms.push_back(c_ms);
            cyc_q.push_back(dq_cyc);

            const std::uint32_t* gt_row = gt + qi * gt_k;
            for (const auto& [dv, pid] : heap) {
                (void)dv;
                for (std::size_t g = 0; g < k; ++g) {
                    if (pid == gt_row[g]) {
                        ++total_hits;
                        break;
                    }
                }
            }
        }

        const SysCpuSnap sys_t1 = capture_sys_cpu();

        IvfResult res{};
        res.method = spec_.label;
        res.nprobe = eff_nprobe;
        res.delta = delta;
        res.recall10 = static_cast<double>(total_hits) / static_cast<double>(n_queries * k);
        res.mean_reranks = static_cast<double>(total_reranks) / static_cast<double>(n_queries);
        res.mean_scanned = static_cast<double>(total_scanned) / static_cast<double>(n_queries);
        res.mean_align = mean_align_;
        res.mean_tan = mean_tan_;
        res.code_mb = code_mb_;
        res.lut_us = total_lut_us / static_cast<double>(n_queries);
        res.lb_viol_rate = lb_checks ? (static_cast<double>(lb_viols) / static_cast<double>(lb_checks)) : 0.0;
        res.lb_checks = lb_checks;
        res.lb_viols = lb_viols;

        double sum_wall = 0.0, sum_cpu = 0.0, sum_cyc = 0.0;
        for (double ms : lat_ms) sum_wall += ms;
        for (double ms : cpu_ms) sum_cpu += ms;
        for (double cy : cyc_q) sum_cyc += cy;

        res.qps = (sum_wall > 0.0) ? (static_cast<double>(n_queries) * 1000.0 / sum_wall) : 0.0;
        res.cpu_qps = (sum_cpu > 0.0) ? (static_cast<double>(n_queries) * 1000.0 / sum_cpu) : res.qps;
        res.cycles_per_query = sum_cyc / static_cast<double>(n_queries);
        res.preemption_ratio = (sum_cpu > 0.0) ? (sum_wall / sum_cpu) : 1.0;
        res.bg_cpu_pct = compute_sys_cpu_busy_pct(sys_t0, sys_t1);
        res.quiescent = (res.bg_cpu_pct <= hcfg.max_bg_load_pct) && (res.preemption_ratio <= 1.05);

        std::sort(lat_ms.begin(), lat_ms.end());
        std::sort(cpu_ms.begin(), cpu_ms.end());
        res.p50_ms = lat_ms[lat_ms.size() / 2u];
        res.p99_ms = lat_ms[std::min(lat_ms.size() - 1u, static_cast<std::size_t>(lat_ms.size() * 0.99))];
        res.cpu_p50_ms = cpu_ms[cpu_ms.size() / 2u];
        res.cpu_p99_ms = cpu_ms[std::min(cpu_ms.size() - 1u, static_cast<std::size_t>(cpu_ms.size() * 0.99))];
        return res;
    }

private:
    IvfMethodSpec spec_;
    std::size_t dim_ = 0;
    std::size_t d_eff_ = 0;
    std::size_t n_clusters_ = 0;
    std::size_t num_groups_ = 0;
    std::size_t blk_sz_ = 64;
    bool is_cosine_ = true;
    Rotator rot_;

    const float* raw_base_ = nullptr;
    std::size_t n_points_ = 0;
    std::vector<float> centroids_raw_;
    std::vector<float> centroids_rot_;
    std::vector<double> centroid_norm_sq_;
    std::vector<IvfCluster> clusters_;
    double mean_align_ = 0.0;
    double mean_tan_ = 0.0;
    double code_mb_ = 0.0;
};

// ============================================================================
// PART B: End-to-End HNSW Benchmark (Shared Graph: FP32 vs Cone-RaBitQ-1b vs
//         SphereScan-8D-Lloyd/Remez vs SphereScan-12D/16D/24D)
//   Evaluates BOTH:
//     1) 1x Zero-Duplication Contiguous Codes (with sign-baked lut256 + prefetch)
//     2) Neighbor-Block FastScan VPERMI2B (ONE AVX-512 block call per hop!)
// ============================================================================

struct HnswGraph {
    std::size_t N = 0;
    std::size_t dim = 0;
    std::size_t M = 16;
    std::size_t M0 = 32;
    bool is_cosine = true;
    int max_level = 0;
    std::uint32_t entry_point = 0;
    std::vector<int> levels;
    std::vector<std::vector<std::vector<std::uint32_t>>> upper_links;
    std::vector<std::uint32_t> l0_links;
    std::vector<std::uint8_t> l0_deg;

    void build(const float* base, std::size_t n_pts, std::size_t d, bool cosine,
               std::size_t m = 16, std::size_t m0 = 32, std::size_t ef_c = 100) {
        N = n_pts;
        dim = d;
        M = m;
        M0 = m0;
        is_cosine = cosine;
        levels.assign(N, 0);
        upper_links.resize(N);
        l0_links.assign(N * M0, 0u);
        l0_deg.assign(N, 0u);

        std::uint64_t rng_s = 20261208ull;
        auto next_u01 = [&]() -> double {
            std::uint64_t z = (rng_s += 0x9e3779b97f4a7c15ull);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
        };
        const double mL = 1.0 / std::log(static_cast<double>(M));
        for (std::size_t i = 0; i < N; ++i) {
            const double u = std::max(1e-12, next_u01());
            levels[i] = static_cast<int>(-std::log(u) * mL);
            if (levels[i] > 0) upper_links[i].resize(static_cast<std::size_t>(levels[i]));
        }

        entry_point = 0;
        max_level = levels[0];

        std::vector<std::uint32_t> visited_tag(N, 0u);
        std::uint32_t cur_tag = 0;

        using DistId = std::pair<float, std::uint32_t>;
        auto search_layer = [&](const float* q, std::uint32_t ep, std::size_t ef, int lvl) -> std::vector<DistId> {
            ++cur_tag;
            if (cur_tag == 0) {
                std::fill(visited_tag.begin(), visited_tag.end(), 0u);
                cur_tag = 1u;
            }
            std::priority_queue<DistId, std::vector<DistId>, std::greater<DistId>> cand;
            std::priority_queue<DistId> top;
            const float d0 = exact_dist(q, base + static_cast<std::size_t>(ep) * dim, dim, is_cosine);
            visited_tag[ep] = cur_tag;
            cand.push({d0, ep});
            top.push({d0, ep});
            float worst = d0;

            while (!cand.empty()) {
                const auto [cd, u] = cand.top();
                cand.pop();
                if (cd > worst && top.size() >= ef) break;

                const std::uint32_t* nbrs = nullptr;
                std::size_t deg = 0;
                if (lvl == 0) {
                    nbrs = l0_links.data() + static_cast<std::size_t>(u) * M0;
                    deg = l0_deg[u];
                } else {
                    const auto& vec = upper_links[u][static_cast<std::size_t>(lvl - 1)];
                    nbrs = vec.data();
                    deg = vec.size();
                }

                for (std::size_t i = 0; i < deg; ++i) {
                    const std::uint32_t v = nbrs[i];
                    if (visited_tag[v] == cur_tag) continue;
                    visited_tag[v] = cur_tag;
                    const float dv = exact_dist(q, base + static_cast<std::size_t>(v) * dim, dim, is_cosine);
                    if (top.size() < ef || dv < worst) {
                        cand.push({dv, v});
                        top.push({dv, v});
                        if (top.size() > ef) top.pop();
                        worst = top.top().first;
                    }
                }
            }
            std::vector<DistId> out;
            out.reserve(top.size());
            while (!top.empty()) {
                out.push_back(top.top());
                top.pop();
            }
            std::reverse(out.begin(), out.end());
            return out;
        };

        auto select_heuristic = [&](std::vector<DistId>& cands, std::size_t cap) -> std::vector<std::uint32_t> {
            std::sort(cands.begin(), cands.end());
            std::vector<std::uint32_t> sel;
            sel.reserve(cap);
            std::vector<std::uint32_t> discarded;
            for (const auto& [d_q, id] : cands) {
                if (sel.size() >= cap) break;
                bool good = true;
                const float* vp = base + static_cast<std::size_t>(id) * dim;
                for (std::uint32_t s : sel) {
                    if (exact_dist(vp, base + static_cast<std::size_t>(s) * dim, dim, is_cosine) < d_q) {
                        good = false;
                        break;
                    }
                }
                if (good) sel.push_back(id);
                else discarded.push_back(id);
            }
            for (std::uint32_t id : discarded) {
                if (sel.size() >= cap) break;
                sel.push_back(id);
            }
            return sel;
        };

        for (std::size_t id = 1; id < N; ++id) {
            const float* x = base + id * dim;
            const int lvl = levels[id];
            std::uint32_t curr = entry_point;
            float curr_d = exact_dist(x, base + static_cast<std::size_t>(curr) * dim, dim, is_cosine);

            for (int l = max_level; l > lvl; --l) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    const auto& nbrs = upper_links[curr][static_cast<std::size_t>(l - 1)];
                    for (std::uint32_t v : nbrs) {
                        const float dv = exact_dist(x, base + static_cast<std::size_t>(v) * dim, dim, is_cosine);
                        if (dv < curr_d) {
                            curr_d = dv;
                            curr = v;
                            changed = true;
                        }
                    }
                }
            }

            const int top_l = std::min(lvl, max_level);
            for (int l = top_l; l >= 0; --l) {
                auto w = search_layer(x, curr, ef_c, l);
                if (!w.empty()) curr = w[0].second;
                const std::size_t cap = (l == 0) ? M0 : M;
                auto chosen = select_heuristic(w, M);
                if (l == 0) {
                    l0_deg[id] = static_cast<std::uint8_t>(chosen.size());
                    std::copy(chosen.begin(), chosen.end(), l0_links.begin() + static_cast<std::ptrdiff_t>(id * M0));
                    for (std::uint32_t nb : chosen) {
                        if (l0_deg[nb] < M0) {
                            l0_links[static_cast<std::size_t>(nb) * M0 + l0_deg[nb]++] = static_cast<std::uint32_t>(id);
                        } else {
                            std::vector<DistId> nc;
                            nc.reserve(M0 + 1u);
                            const float* nbp = base + static_cast<std::size_t>(nb) * dim;
                            for (std::size_t j = 0; j < M0; ++j) {
                                const std::uint32_t o = l0_links[static_cast<std::size_t>(nb) * M0 + j];
                                nc.push_back({exact_dist(nbp, base + static_cast<std::size_t>(o) * dim, dim, is_cosine), o});
                            }
                            nc.push_back({exact_dist(nbp, x, dim, is_cosine), static_cast<std::uint32_t>(id)});
                            auto pruned = select_heuristic(nc, cap);
                            l0_deg[nb] = static_cast<std::uint8_t>(pruned.size());
                            std::copy(pruned.begin(), pruned.end(), l0_links.begin() + static_cast<std::ptrdiff_t>(nb * M0));
                        }
                    }
                } else {
                    upper_links[id][static_cast<std::size_t>(l - 1)] = chosen;
                    for (std::uint32_t nb : chosen) {
                        auto& nl = upper_links[nb][static_cast<std::size_t>(l - 1)];
                        nl.push_back(static_cast<std::uint32_t>(id));
                        if (nl.size() > cap) {
                            std::vector<DistId> nc;
                            nc.reserve(nl.size());
                            const float* nbp = base + static_cast<std::size_t>(nb) * dim;
                            for (std::uint32_t o : nl) {
                                nc.push_back({exact_dist(nbp, base + static_cast<std::size_t>(o) * dim, dim, is_cosine), o});
                            }
                            nl = select_heuristic(nc, cap);
                        }
                    }
                }
            }
            if (lvl > max_level) {
                max_level = lvl;
                entry_point = static_cast<std::uint32_t>(id);
            }
        }
    }
};

struct HnswResult {
    std::string method;
    std::size_t ef = 0;
    std::size_t rerank_k = 0;
    double recall10 = 0.0;
    double qps = 0.0;
    double p50_ms = 0.0;
    double p99_ms = 0.0;
    double cpu_qps = 0.0;
    double cpu_p50_ms = 0.0;
    double cpu_p99_ms = 0.0;
    double cycles_per_query = 0.0;
    double preemption_ratio = 1.0;
    double bg_cpu_pct = 0.0;
    bool quiescent = true;
    double mean_hops = 0.0;
    double mean_reranks = 0.0;
    double code_mb = 0.0;
};

HnswResult eval_hnsw_fp32(
    const HnswGraph& g,
    const float* base,
    const float* queries,
    std::size_t n_queries,
    const std::uint32_t* gt,
    std::size_t gt_k,
    std::size_t k,
    std::size_t ef,
    const HarnessConfig& hcfg) {
    using DistId = std::pair<float, std::uint32_t>;
    std::vector<std::uint32_t> vis(g.N, 0u);
    std::uint32_t tag = 0;
    std::vector<double> lat_ms, cpu_ms, cyc_q;
    lat_ms.reserve(n_queries);
    cpu_ms.reserve(n_queries);
    cyc_q.reserve(n_queries);
    std::uint64_t hits = 0, hops = 0, dist_evals = 0;

    ReusableHeap<DistId, std::greater<DistId>> cand;
    ReusableHeap<DistId, std::less<DistId>> top;
    cand.reserve(ef * 4u + 64u);
    top.reserve(ef + 4u);
    std::vector<DistId> res;
    res.reserve(ef + 4u);

    const SysCpuSnap sys_t0 = capture_sys_cpu();

    for (std::size_t qi = 0; qi < n_queries; ++qi) {
        const float* q = queries + qi * g.dim;
        const std::uint64_t cyc0 = query_thread_cycles();
        const auto t0 = std::chrono::steady_clock::now();

        std::uint32_t curr = g.entry_point;
        float curr_d = exact_dist(q, base + static_cast<std::size_t>(curr) * g.dim, g.dim, g.is_cosine);
        ++dist_evals;
        for (int l = g.max_level; l >= 1; --l) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t v : g.upper_links[curr][static_cast<std::size_t>(l - 1)]) {
                    const float dv = exact_dist(q, base + static_cast<std::size_t>(v) * g.dim, g.dim, g.is_cosine);
                    ++dist_evals;
                    if (dv < curr_d) { curr_d = dv; curr = v; changed = true; }
                }
            }
        }

        ++tag;
        if (tag == 0) { std::fill(vis.begin(), vis.end(), 0u); tag = 1u; }
        cand.clear();
        top.clear();
        vis[curr] = tag;
        cand.push({curr_d, curr});
        top.push({curr_d, curr});
        float worst = curr_d;

        while (!cand.empty()) {
            const auto [cd, u] = cand.top();
            cand.pop();
            if (cd > worst && top.size() >= ef) break;
            ++hops;
            const std::uint32_t* nbrs = g.l0_links.data() + static_cast<std::size_t>(u) * g.M0;
            const std::size_t deg = g.l0_deg[u];
            for (std::size_t i = 0; i < deg; ++i) {
                const std::uint32_t v = nbrs[i];
                if (vis[v] == tag) continue;
                vis[v] = tag;
                if (i + 1u < deg) {
                    prefetch_vec(base + static_cast<std::size_t>(nbrs[i + 1u]) * g.dim, g.dim);
                }
                const float dv = exact_dist(q, base + static_cast<std::size_t>(v) * g.dim, g.dim, g.is_cosine);
                ++dist_evals;
                if (top.size() < ef || dv < worst) {
                    cand.push({dv, v});
                    if (top.size() < ef) top.push({dv, v});
                    else top.replace_top({dv, v});
                    worst = top.top().first;
                }
            }
        }
        res = top.data;
        std::sort(res.begin(), res.end());

        const auto t1 = std::chrono::steady_clock::now();
        const std::uint64_t cyc1 = query_thread_cycles();
        const double w_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double dq_cyc = (cyc1 >= cyc0) ? static_cast<double>(cyc1 - cyc0) : 0.0;
        const double c_ms = (hcfg.cycles_per_ms > 0.0 && dq_cyc > 0.0) ? (dq_cyc / hcfg.cycles_per_ms) : w_ms;
        lat_ms.push_back(w_ms);
        cpu_ms.push_back(c_ms);
        cyc_q.push_back(dq_cyc);

        const std::uint32_t* gt_row = gt + qi * gt_k;
        for (std::size_t i = 0; i < std::min(k, res.size()); ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                if (res[i].second == gt_row[j]) { ++hits; break; }
            }
        }
    }

    const SysCpuSnap sys_t1 = capture_sys_cpu();

    HnswResult r{};
    r.method = "HNSW-FP32-Exact";
    r.ef = ef;
    r.rerank_k = 0;
    r.recall10 = static_cast<double>(hits) / static_cast<double>(n_queries * k);
    r.mean_hops = static_cast<double>(hops) / static_cast<double>(n_queries);
    r.mean_reranks = static_cast<double>(dist_evals) / static_cast<double>(n_queries);
    r.code_mb = static_cast<double>(g.N * g.dim * sizeof(float)) / (1024.0 * 1024.0);
    double sum_wall = 0.0, sum_cpu = 0.0, sum_cyc = 0.0;
    for (double ms : lat_ms) sum_wall += ms;
    for (double ms : cpu_ms) sum_cpu += ms;
    for (double cy : cyc_q) sum_cyc += cy;
    r.qps = static_cast<double>(n_queries) * 1000.0 / sum_wall;
    r.cpu_qps = (sum_cpu > 0.0) ? (static_cast<double>(n_queries) * 1000.0 / sum_cpu) : r.qps;
    r.cycles_per_query = sum_cyc / static_cast<double>(n_queries);
    r.preemption_ratio = (sum_cpu > 0.0) ? (sum_wall / sum_cpu) : 1.0;
    r.bg_cpu_pct = compute_sys_cpu_busy_pct(sys_t0, sys_t1);
    r.quiescent = (r.bg_cpu_pct <= hcfg.max_bg_load_pct) && (r.preemption_ratio <= 1.05);
    std::sort(lat_ms.begin(), lat_ms.end());
    std::sort(cpu_ms.begin(), cpu_ms.end());
    r.p50_ms = lat_ms[lat_ms.size() / 2u];
    r.p99_ms = lat_ms[std::min(lat_ms.size() - 1u, static_cast<std::size_t>(lat_ms.size() * 0.99))];
    r.cpu_p50_ms = cpu_ms[cpu_ms.size() / 2u];
    r.cpu_p99_ms = cpu_ms[std::min(cpu_ms.size() - 1u, static_cast<std::size_t>(cpu_ms.size() * 0.99))];
    return r;
}

class CompressedHnswIndex {
public:
    CompressedHnswIndex(
        const HnswGraph& g,
        const IvfMethodSpec& spec,
        const float* base,
        bool build_nbr_blocks)
        : g_(g),
          spec_(spec),
          base_(base),
          has_nbr_blocks_(build_nbr_blocks),
          rot_(g.dim, RotatorKind::KroneckerHadamard, kDefaultRotSeed) {
        d_eff_ = rot_.padded_dims();
        L_ = spec_.is_rabitq_1b ? (d_eff_ / kGroupDims) : ((d_eff_ + spec_.cb.d - 1u) / spec_.cb.d);

        mean_.assign(g.dim, 0.0f);
        std::vector<double> acc(g.dim, 0.0);
        for (std::size_t i = 0; i < g.N; ++i) {
            const float* x = base + i * g.dim;
            for (std::size_t d = 0; d < g.dim; ++d) acc[d] += static_cast<double>(x[d]);
        }
        for (std::size_t d = 0; d < g.dim; ++d) mean_[d] = static_cast<float>(acc[d] / static_cast<double>(g.N));
        mean_norm_sq_ = norm_sq_f64(mean_);
        mean_rot_ = rot_.rotate(mean_);

        row_bytes_ = spec_.is_rabitq_1b ? (L_ / 2u) : L_;
        row_codes_.assign(g.N * row_bytes_, 0u);
        s_scale_.assign(g.N, 0.0f);
        bias_.assign(g.N, 0.0f);
        c_est_raw_.assign(g.N, 0.0f);
        x_norm_sq_.assign(g.N, 0.0f);

        const auto cb_view = spec_.is_rabitq_1b ? SphereScanCodebookView{} : spec_.cb.view();
        std::vector<std::thread> ts;
        for (int t = 0; t < 8; ++t) {
            const std::size_t i0 = g.N * static_cast<std::size_t>(t) / 8u;
            const std::size_t i1 = g.N * static_cast<std::size_t>(t + 1) / 8u;
            ts.emplace_back([&, i0, i1, cb_view]() {
                std::vector<float> res(g.dim);
                std::vector<double> r64(d_eff_);
                std::vector<float> r32(d_eff_);
                for (std::size_t i = i0; i < i1; ++i) {
                    std::span<const float> x(base + i * g.dim, g.dim);
                    double xsq = 0.0, b = 0.0;
                    compute_residual(x, mean_, res, xsq, b);
                    const double rsq = norm_sq_f64(res);
                    const double rn = (rsq > 0.0) ? std::sqrt(rsq) : 0.0;
                    x_norm_sq_[i] = static_cast<float>(xsq);
                    bias_[i] = static_cast<float>(b);
                    if (!(rn > 0.0)) continue;
                    if (spec_.is_rabitq_1b) {
                        rot_.rotate_f64(res, r64);
                        double l1 = 0.0, qm = 0.0;
                        std::uint8_t* dst = row_codes_.data() + i * row_bytes_;
                        for (std::size_t p = 0; p < row_bytes_; ++p) {
                            std::uint8_t lo = 0, hi = 0;
                            for (std::size_t sub = 0; sub < 2u; ++sub) {
                                const std::size_t base_d = ((p << 1) + sub) << 2;
                                std::uint8_t nib = 0;
                                for (std::size_t k = 0; k < 4u; ++k) {
                                    const double rv = r64[base_d + k];
                                    l1 += std::abs(rv);
                                    const bool pos = (rv >= 0.0);
                                    if (pos) nib |= static_cast<std::uint8_t>(1u << k);
                                    qm += pos ? static_cast<double>(mean_rot_[base_d + k])
                                              : -static_cast<double>(mean_rot_[base_d + k]);
                                }
                                if (sub == 0) lo = nib; else hi = nib;
                            }
                            dst[p] = static_cast<std::uint8_t>(lo | (hi << 4));
                        }
                        const double sc = (l1 > 0.0) ? (rsq / l1) : 0.0;
                        s_scale_[i] = static_cast<float>(sc);
                        c_est_raw_[i] = static_cast<float>(sc * qm);
                    } else {
                        rot_.rotate_f32(res, r32);
                        const auto enc = encode_spherescan_rotated(r32, xsq, b, rn, cb_view, mean_rot_);
                        std::memcpy(row_codes_.data() + i * row_bytes_, enc.codes.data(), L_);
                        s_scale_[i] = enc.scale;
                        c_est_raw_[i] = enc.c_est_raw;
                    }
                }
            });
        }
        for (auto& th : ts) th.join();

        row_code_mb_ = static_cast<double>(row_codes_.size()) / (1024.0 * 1024.0);

        if (has_nbr_blocks_) {
            nbr_blk_bytes_ = spec_.is_rabitq_1b ? (L_ * 16u) : (L_ * kSphereScanBlockSize32);
            nbr_blocks_.assign(g.N * nbr_blk_bytes_, 0u);
            for (std::size_t u = 0; u < g.N; ++u) {
                const std::uint32_t* nbrs = g.l0_links.data() + u * g.M0;
                const std::size_t deg = g.l0_deg[u];
                std::span<std::uint8_t> blk(nbr_blocks_.data() + u * nbr_blk_bytes_, nbr_blk_bytes_);
                if (spec_.is_rabitq_1b) {
                    std::vector<std::uint8_t> nibs(L_);
                    for (std::size_t j = 0; j < std::min<std::size_t>(deg, kBlockSize); ++j) {
                        const std::uint8_t* rc = row_codes_.data() + static_cast<std::size_t>(nbrs[j]) * row_bytes_;
                        for (std::size_t p = 0; p < row_bytes_; ++p) {
                            nibs[p << 1] = rc[p] & 0x0Fu;
                            nibs[(p << 1) + 1u] = rc[p] >> 4;
                        }
                        pack_nibbles_into_block(nibs, j, L_, blk);
                    }
                } else {
                    for (std::size_t j = 0; j < std::min<std::size_t>(deg, kSphereScanBlockSize32); ++j) {
                        const std::uint8_t* rc = row_codes_.data() + static_cast<std::size_t>(nbrs[j]) * row_bytes_;
                        pack_spherescan_codes_into_block32(std::span<const std::uint8_t>(rc, L_), j, L_, blk);
                    }
                }
            }
            nbr_code_mb_ = static_cast<double>(nbr_blocks_.size()) / (1024.0 * 1024.0);
        }
    }

    HnswResult evaluate(
        const float* queries,
        std::size_t n_queries,
        const std::uint32_t* gt,
        std::size_t gt_k,
        std::size_t k,
        std::size_t ef,
        std::size_t rerank_k,
        bool use_nbr_blocks,
        const HarnessConfig& hcfg) const {
        using DistId = std::pair<float, std::uint32_t>;
        const auto cb_view = spec_.is_rabitq_1b ? SphereScanCodebookView{} : spec_.cb.view();
        std::vector<std::uint32_t> vis(g_.N, 0u);
        std::uint32_t tag = 0;

        std::vector<double> q_rot64(d_eff_);
        std::vector<float> q_rot32(d_eff_);
        std::vector<std::uint8_t> lut6(spec_.is_rabitq_1b ? L_ * 16u : 0u);
        std::vector<std::int8_t> lut_ss(spec_.is_rabitq_1b ? 0u : L_ * 128u);
        std::vector<std::int8_t> lut256((!spec_.is_rabitq_1b && !use_nbr_blocks) ? L_ * 256u : 0u);

        std::vector<double> lat_ms, cpu_ms, cyc_q;
        lat_ms.reserve(n_queries);
        cpu_ms.reserve(n_queries);
        cyc_q.reserve(n_queries);
        std::uint64_t hits = 0, hops = 0, reranks = 0;

        // Reusable zero-alloc per-query buffers
        ReusableHeap<DistId, std::greater<DistId>> cand;
        ReusableHeap<DistId, std::less<DistId>> top;
        cand.reserve(ef * 4u + 64u);
        top.reserve(ef + 4u);
        std::vector<DistId> beam;
        beam.reserve(ef + 4u);
        std::vector<DistId> final_res;
        final_res.reserve(rerank_k + 4u);

        alignas(64) std::int32_t raw32[32];
        alignas(64) float dummy_s[32];
        alignas(64) float dummy_b[32];
        alignas(64) float out32[32];
        std::fill_n(dummy_s, 32, 1.0f);
        std::fill_n(dummy_b, 32, 0.0f);

        const SysCpuSnap sys_t0 = capture_sys_cpu();

        for (std::size_t qi = 0; qi < n_queries; ++qi) {
            const float* q_raw = queries + qi * g_.dim;
            const std::uint64_t cyc0 = query_thread_cycles();
            const auto t0 = std::chrono::steady_clock::now();

            const double q_norm_sq = static_cast<double>(dot_avx512(q_raw, q_raw, g_.dim));
            const auto proj = compute_alpha_star_projection(
                std::span<const float>(q_raw, g_.dim), std::span<const float>(mean_));
            const float alpha_f = static_cast<float>(proj.meta.alpha_star);
            const float q_bias_f = static_cast<float>(proj.meta.query_bias);
            const float q_nsq_f = static_cast<float>(q_norm_sq);

            Lut6Meta meta6{};
            SphereScanLutMeta meta_ss{};
            if (spec_.is_rabitq_1b) {
                rot_.rotate_f64(proj.q_proj, q_rot64);
                meta6 = build_lut6(q_rot64, lut6);
            } else {
                rot_.rotate_f32(proj.q_proj, q_rot32);
                meta_ss = build_spherescan_lut(std::span<const float>(q_rot32), cb_view, lut_ss, spec_.prec);
                if (!use_nbr_blocks) {
                    expand_spherescan_lut256(lut_ss.data(), L_, lut256.data());
                }
            }

            auto score_one_row = [&](std::uint32_t id) noexcept -> float {
                float inner = 0.0f;
                if (spec_.is_rabitq_1b) {
                    const std::uint8_t* rc = row_codes_.data() + static_cast<std::size_t>(id) * row_bytes_;
                    std::uint32_t s0 = 0, s1 = 0;
                    std::size_t p = 0;
                    for (; p + 1u < row_bytes_; p += 2u) {
                        const std::uint8_t b0 = rc[p];
                        const std::uint8_t b1 = rc[p + 1u];
                        const std::size_t lb0 = p << 5;
                        s0 += lut6[lb0 + (b0 & 0x0Fu)] + lut6[lb0 + 16u + (b0 >> 4)];
                        s1 += lut6[lb0 + 32u + (b1 & 0x0Fu)] + lut6[lb0 + 48u + (b1 >> 4)];
                    }
                    std::uint32_t sum = s0 + s1;
                    for (; p < row_bytes_; ++p) {
                        const std::uint8_t byte = rc[p];
                        const std::size_t lb = p << 5;
                        sum += lut6[lb + (byte & 0x0Fu)] + lut6[lb + 16u + (byte >> 4)];
                    }
                    inner = meta6.delta * static_cast<float>(sum) + meta6.lo_total;
                } else if (!use_nbr_blocks) {
                    const std::uint8_t* rc = row_codes_.data() + static_cast<std::size_t>(id) * L_;
                    const std::int32_t sum = score_spherescan_row_lut256(rc, lut256.data(), L_);
                    inner = meta_ss.delta * static_cast<float>(sum);
                } else {
                    const std::uint8_t* rc = row_codes_.data() + static_cast<std::size_t>(id) * L_;
                    std::int32_t sum = 0;
                    for (std::size_t g = 0; g < L_; ++g) {
                        const std::uint8_t c = rc[g];
                        const std::int32_t v = static_cast<std::int32_t>(lut_ss[(g << 7) + (c & 0x7Fu)]);
                        sum += (c & 0x80u) ? -v : v;
                    }
                    inner = meta_ss.delta * static_cast<float>(sum);
                }
                const float est_ip = s_scale_[id] * inner + alpha_f * bias_[id] + q_bias_f;
                return g_.is_cosine ? (1.0f - est_ip) : (x_norm_sq_[id] + q_nsq_f - 2.0f * est_ip);
            };

            std::uint32_t curr = g_.entry_point;
            float curr_d = score_one_row(curr);
            for (int l = g_.max_level; l >= 1; --l) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    for (std::uint32_t v : g_.upper_links[curr][static_cast<std::size_t>(l - 1)]) {
                        const float dv = score_one_row(v);
                        if (dv < curr_d) { curr_d = dv; curr = v; changed = true; }
                    }
                }
            }

            ++tag;
            if (tag == 0) { std::fill(vis.begin(), vis.end(), 0u); tag = 1u; }
            cand.clear();
            top.clear();
            vis[curr] = tag;
            cand.push({curr_d, curr});
            top.push({curr_d, curr});
            float worst = curr_d;

            while (!cand.empty()) {
                const auto [cd, u] = cand.top();
                cand.pop();
                if (cd > worst && top.size() >= ef) break;
                ++hops;
                const std::uint32_t* nbrs = g_.l0_links.data() + static_cast<std::size_t>(u) * g_.M0;
                const std::size_t deg = g_.l0_deg[u];

                if (use_nbr_blocks && has_nbr_blocks_) {
                    const std::uint8_t* b_ptr = nbr_blocks_.data() + static_cast<std::size_t>(u) * nbr_blk_bytes_;
                    if (!cand.empty()) {
                        const std::uint32_t next_u = cand.top().second;
                        _mm_prefetch(
                            reinterpret_cast<const char*>(nbr_blocks_.data() + static_cast<std::size_t>(next_u) * nbr_blk_bytes_),
                            _MM_HINT_T0);
                    }
                    if (spec_.is_rabitq_1b) {
                        score_blocks(
                            1u, L_, b_ptr, lut6.data(),
                            dummy_s, dummy_b, out32, meta6.delta, meta6.lo_total, 0.0f, 0.0f);
                        for (std::size_t i = 0; i < deg; ++i) {
                            const std::uint32_t v = nbrs[i];
                            if (vis[v] == tag) continue;
                            vis[v] = tag;
                            const float est_ip = s_scale_[v] * out32[i] + alpha_f * bias_[v] + q_bias_f;
                            const float dv = g_.is_cosine ? (1.0f - est_ip) : (x_norm_sq_[v] + q_nsq_f - 2.0f * est_ip);
                            if (top.size() < ef || dv < worst) {
                                cand.push({dv, v});
                                if (top.size() < ef) top.push({dv, v});
                                else top.replace_top({dv, v});
                                worst = top.top().first;
                            }
                        }
                    } else {
                        score_spherescan_block32_raw(
                            b_ptr, lut_ss.data(), L_, raw32, cb_view.num_lines, meta_ss.max_q);
                        for (std::size_t i = 0; i < deg; ++i) {
                            const std::uint32_t v = nbrs[i];
                            if (vis[v] == tag) continue;
                            vis[v] = tag;
                            const float inner = meta_ss.delta * static_cast<float>(raw32[i]);
                            const float est_ip = s_scale_[v] * inner + alpha_f * bias_[v] + q_bias_f;
                            const float dv = g_.is_cosine ? (1.0f - est_ip) : (x_norm_sq_[v] + q_nsq_f - 2.0f * est_ip);
                            if (top.size() < ef || dv < worst) {
                                cand.push({dv, v});
                                if (top.size() < ef) top.push({dv, v});
                                else top.replace_top({dv, v});
                                worst = top.top().first;
                            }
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < deg; ++i) {
                        const std::uint32_t v = nbrs[i];
                        if (i + 1u < deg) {
                            const std::uint32_t nv = nbrs[i + 1u];
                            _mm_prefetch(reinterpret_cast<const char*>(row_codes_.data() + static_cast<std::size_t>(nv) * row_bytes_), _MM_HINT_T0);
                        }
                        if (vis[v] == tag) continue;
                        vis[v] = tag;
                        const float dv = score_one_row(v);
                        if (top.size() < ef || dv < worst) {
                            cand.push({dv, v});
                            if (top.size() < ef) top.push({dv, v});
                            else top.replace_top({dv, v});
                            worst = top.top().first;
                        }
                    }
                }
            }

            beam = top.data;
            const std::size_t n_rr = std::min(rerank_k, beam.size());
            std::partial_sort(beam.begin(), beam.begin() + static_cast<std::ptrdiff_t>(n_rr), beam.end());

            final_res.clear();
            for (std::size_t i = 0; i < n_rr; ++i) {
                const std::uint32_t pid = beam[i].second;
                if (i + 1u < n_rr) {
                    prefetch_vec(base_ + static_cast<std::size_t>(beam[i + 1u].second) * g_.dim, g_.dim);
                }
                const float ex = exact_dist(q_raw, base_ + static_cast<std::size_t>(pid) * g_.dim, g_.dim, g_.is_cosine);
                final_res.emplace_back(ex, pid);
            }
            reranks += n_rr;
            std::sort(final_res.begin(), final_res.end());

            const auto t1 = std::chrono::steady_clock::now();
            const std::uint64_t cyc1 = query_thread_cycles();
            const double w_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double dq_cyc = (cyc1 >= cyc0) ? static_cast<double>(cyc1 - cyc0) : 0.0;
            const double c_ms = (hcfg.cycles_per_ms > 0.0 && dq_cyc > 0.0) ? (dq_cyc / hcfg.cycles_per_ms) : w_ms;
            lat_ms.push_back(w_ms);
            cpu_ms.push_back(c_ms);
            cyc_q.push_back(dq_cyc);

            const std::uint32_t* gt_row = gt + qi * gt_k;
            for (std::size_t i = 0; i < std::min(k, final_res.size()); ++i) {
                for (std::size_t j = 0; j < k; ++j) {
                    if (final_res[i].second == gt_row[j]) { ++hits; break; }
                }
            }
        }

        const SysCpuSnap sys_t1 = capture_sys_cpu();

        HnswResult r{};
        r.method = spec_.label + (use_nbr_blocks ? "[NbrBlk]" : "[1xRow]");
        r.ef = ef;
        r.rerank_k = rerank_k;
        r.recall10 = static_cast<double>(hits) / static_cast<double>(n_queries * k);
        r.mean_hops = static_cast<double>(hops) / static_cast<double>(n_queries);
        r.mean_reranks = static_cast<double>(reranks) / static_cast<double>(n_queries);
        r.code_mb = use_nbr_blocks ? nbr_code_mb_ : row_code_mb_;
        double sum_wall = 0.0, sum_cpu = 0.0, sum_cyc = 0.0;
        for (double ms : lat_ms) sum_wall += ms;
        for (double ms : cpu_ms) sum_cpu += ms;
        for (double cy : cyc_q) sum_cyc += cy;
        r.qps = static_cast<double>(n_queries) * 1000.0 / sum_wall;
        r.cpu_qps = (sum_cpu > 0.0) ? (static_cast<double>(n_queries) * 1000.0 / sum_cpu) : r.qps;
        r.cycles_per_query = sum_cyc / static_cast<double>(n_queries);
        r.preemption_ratio = (sum_cpu > 0.0) ? (sum_wall / sum_cpu) : 1.0;
        r.bg_cpu_pct = compute_sys_cpu_busy_pct(sys_t0, sys_t1);
        r.quiescent = (r.bg_cpu_pct <= hcfg.max_bg_load_pct) && (r.preemption_ratio <= 1.05);
        std::sort(lat_ms.begin(), lat_ms.end());
        std::sort(cpu_ms.begin(), cpu_ms.end());
        r.p50_ms = lat_ms[lat_ms.size() / 2u];
        r.p99_ms = lat_ms[std::min(lat_ms.size() - 1u, static_cast<std::size_t>(lat_ms.size() * 0.99))];
        r.cpu_p50_ms = cpu_ms[cpu_ms.size() / 2u];
        r.cpu_p99_ms = cpu_ms[std::min(cpu_ms.size() - 1u, static_cast<std::size_t>(cpu_ms.size() * 0.99))];
        return r;
    }

private:
    const HnswGraph& g_;
    IvfMethodSpec spec_;
    const float* base_ = nullptr;
    bool has_nbr_blocks_ = false;
    Rotator rot_;
    std::size_t d_eff_ = 0;
    std::size_t L_ = 0;
    std::size_t row_bytes_ = 0;
    std::size_t nbr_blk_bytes_ = 0;

    std::vector<float> mean_;
    std::vector<float> mean_rot_;
    double mean_norm_sq_ = 0.0;
    std::vector<std::uint8_t> row_codes_;
    std::vector<std::uint8_t> nbr_blocks_;
    std::vector<float> s_scale_;
    std::vector<float> bias_;
    std::vector<float> c_est_raw_;
    std::vector<float> x_norm_sq_;
    double row_code_mb_ = 0.0;
    double nbr_code_mb_ = 0.0;
};

template <typename T>
double median_of(std::vector<T> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    return static_cast<double>(vals[vals.size() / 2u]);
}

IvfResult reduce_ivf_rounds(const std::vector<IvfResult>& rounds, const HarnessConfig& hcfg) {
    IvfResult out = rounds.front();
    std::vector<double> qps_v, p50_v, p99_v, cqps_v, cp50_v, cp99_v, cyc_v, pre_v, bg_v, lut_v;
    for (const auto& r : rounds) {
        qps_v.push_back(r.qps);
        p50_v.push_back(r.p50_ms);
        p99_v.push_back(r.p99_ms);
        cqps_v.push_back(r.cpu_qps);
        cp50_v.push_back(r.cpu_p50_ms);
        cp99_v.push_back(r.cpu_p99_ms);
        cyc_v.push_back(r.cycles_per_query);
        pre_v.push_back(r.preemption_ratio);
        bg_v.push_back(r.bg_cpu_pct);
        lut_v.push_back(r.lut_us);
    }
    out.qps = median_of(qps_v);
    out.p50_ms = median_of(p50_v);
    out.p99_ms = median_of(p99_v);
    out.cpu_qps = median_of(cqps_v);
    out.cpu_p50_ms = median_of(cp50_v);
    out.cpu_p99_ms = median_of(cp99_v);
    out.cycles_per_query = median_of(cyc_v);
    out.preemption_ratio = median_of(pre_v);
    out.bg_cpu_pct = median_of(bg_v);
    out.lut_us = median_of(lut_v);
    out.quiescent = (out.bg_cpu_pct <= hcfg.max_bg_load_pct) && (out.preemption_ratio <= 1.05);
    return out;
}

HnswResult reduce_hnsw_rounds(const std::vector<HnswResult>& rounds, const HarnessConfig& hcfg) {
    HnswResult out = rounds.front();
    std::vector<double> qps_v, p50_v, p99_v, cqps_v, cp50_v, cp99_v, cyc_v, pre_v, bg_v;
    for (const auto& r : rounds) {
        qps_v.push_back(r.qps);
        p50_v.push_back(r.p50_ms);
        p99_v.push_back(r.p99_ms);
        cqps_v.push_back(r.cpu_qps);
        cp50_v.push_back(r.cpu_p50_ms);
        cp99_v.push_back(r.cpu_p99_ms);
        cyc_v.push_back(r.cycles_per_query);
        pre_v.push_back(r.preemption_ratio);
        bg_v.push_back(r.bg_cpu_pct);
    }
    out.qps = median_of(qps_v);
    out.p50_ms = median_of(p50_v);
    out.p99_ms = median_of(p99_v);
    out.cpu_qps = median_of(cqps_v);
    out.cpu_p50_ms = median_of(cp50_v);
    out.cpu_p99_ms = median_of(cp99_v);
    out.cycles_per_query = median_of(cyc_v);
    out.preemption_ratio = median_of(pre_v);
    out.bg_cpu_pct = median_of(bg_v);
    out.quiescent = (out.bg_cpu_pct <= hcfg.max_bg_load_pct) && (out.preemption_ratio <= 1.05);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    // Usage:
    //   1. Standalone 960D soundness + preset benchmark:
    //      bench_spherescan_ivf_hnsw.exe --verify-lb-pairs <min_pairs> [options]
    //   2. Real dataset benchmark:
    //      bench_spherescan_ivf_hnsw.exe <data_dir> <N> <D> <n_clusters> <N_q> <gt_k> <is_cosine:1|0>
    //                                    <e8q_fs_bin> <run_hnsw:1|0> <out_json> [options]
    // Options:
    //   --verify-lb-pairs <M>      Minimum exact lower-bound pairs to verify (default 100000)
    //   --pin-core <id|auto|none>  Pin timed query thread to physical core (default auto)
    //   --high-priority            Boost timed thread priority (default ON)
    //   --normal-priority          Keep default thread priority
    //   --interleaved              Interleave timed rounds across methods (default ON)
    //   --no-interleaved           Run sequential per-method passes
    //   --rounds <R>               Timed rounds per operating point for median (default 3)
    //   --wait-quiescent <sec>     Wait up to <sec> for system CPU load <= --max-bg-load (default 0)
    //   --max-bg-load <pct>        Quiescent threshold in % total system CPU (default 15.0)
    HarnessConfig hcfg{};
    std::vector<std::string> pos;
    bool saw_verify_flag = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--verify-lb-pairs" && i + 1 < argc) {
            hcfg.verify_lb_pairs = std::stoull(argv[++i]);
            saw_verify_flag = true;
        } else if (arg == "--pin-core" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") hcfg.pin_core = -1;
            else if (v == "none") hcfg.pin_core = -2;
            else hcfg.pin_core = std::stoi(v);
        } else if (arg == "--high-priority") {
            hcfg.high_priority = true;
        } else if (arg == "--normal-priority") {
            hcfg.high_priority = false;
        } else if (arg == "--interleaved") {
            hcfg.interleaved = true;
        } else if (arg == "--no-interleaved") {
            hcfg.interleaved = false;
        } else if (arg == "--rounds" && i + 1 < argc) {
            hcfg.rounds = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--wait-quiescent" && i + 1 < argc) {
            hcfg.wait_quiescent_s = std::stod(argv[++i]);
        } else if (arg == "--max-bg-load" && i + 1 < argc) {
            hcfg.max_bg_load_pct = std::stod(argv[++i]);
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        } else {
            pos.push_back(arg);
        }
    }

    hcfg.actual_pinned_core = apply_thread_pinning(hcfg.pin_core);
    hcfg.actual_high_priority = apply_high_priority(hcfg.high_priority);
    const double initial_bg_pct = wait_for_quiescence(hcfg.wait_quiescent_s, hcfg.max_bg_load_pct);
    hcfg.cycles_per_ms = calibrate_core_cycles_per_ms();

    const bool standalone_verify = pos.empty() && saw_verify_flag;
    if (standalone_verify) {
        const std::size_t N = 16384u;
        const std::size_t D = 960u;
        const std::size_t n_clusters = 64u;
        const std::size_t N_q = 128u;
        const std::size_t gt_k = 10u;
        const bool is_cosine = true;
        const double delta = 1e-3;

        std::mt19937_64 rng(20261208ull);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto normalize_row = [&](float* v) {
            double n2 = 0.0;
            for (std::size_t c = 0; c < D; ++c) n2 += static_cast<double>(v[c]) * static_cast<double>(v[c]);
            const float inv = static_cast<float>(1.0 / std::sqrt(std::max(n2, 1e-12)));
            for (std::size_t c = 0; c < D; ++c) v[c] *= inv;
        };

        std::vector<float> global_axis(D);
        for (float& x : global_axis) x = nd(rng);
        normalize_row(global_axis.data());

        std::vector<float> centroids(n_clusters * D);
        for (std::size_t c = 0; c < n_clusters; ++c) {
            float* cr = centroids.data() + c * D;
            for (std::size_t d = 0; d < D; ++d) cr[d] = 0.65f * global_axis[d] + 0.76f * nd(rng) / std::sqrt(static_cast<float>(D));
            normalize_row(cr);
        }
        std::vector<float> base(N * D);
        std::vector<std::uint32_t> assign(N);
        for (std::size_t i = 0; i < N; ++i) {
            const std::uint32_t cid = static_cast<std::uint32_t>(i % n_clusters);
            assign[i] = cid;
            float* xr = base.data() + i * D;
            const float* cr = centroids.data() + static_cast<std::size_t>(cid) * D;
            for (std::size_t d = 0; d < D; ++d) xr[d] = 0.85f * cr[d] + 0.52f * nd(rng) / std::sqrt(static_cast<float>(D));
            normalize_row(xr);
        }
        std::vector<float> queries(N_q * D);
        for (std::size_t q = 0; q < N_q; ++q) {
            const std::uint32_t cid = static_cast<std::uint32_t>((q * 7u) % n_clusters);
            float* qr = queries.data() + q * D;
            const float* cr = centroids.data() + static_cast<std::size_t>(cid) * D;
            for (std::size_t d = 0; d < D; ++d) qr[d] = 0.85f * cr[d] + 0.52f * nd(rng) / std::sqrt(static_cast<float>(D));
            normalize_row(qr);
        }
        std::vector<std::uint32_t> gt(N_q * gt_k);
        for (std::size_t q = 0; q < N_q; ++q) {
            std::vector<std::pair<float, std::uint32_t>> dists(N);
            const float* qr = queries.data() + q * D;
            for (std::size_t i = 0; i < N; ++i) {
                dists[i] = {exact_dist(qr, base.data() + i * D, D, is_cosine), static_cast<std::uint32_t>(i)};
            }
            std::partial_sort(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(gt_k), dists.end());
            for (std::size_t j = 0; j < gt_k; ++j) gt[q * gt_k + j] = dists[j].second;
        }

        std::vector<IvfMethodSpec> specs = {
            {"Cone-RaBitQ-1b", true, {}, SphereScanLutPrecision::Signed7Bit},
            {"SphereScan-8D-Lloyd-1.0b", false, OwnedCodebook::from_preset(SphereScanPreset::D8_Lloyd), SphereScanLutPrecision::Signed7Bit},
            {"SphereScan-8D-Remez-1.0b", false, OwnedCodebook::from_preset(SphereScanPreset::D8_Remez), SphereScanLutPrecision::Signed7Bit},
            {"SphereScan-12D-Lloyd-0.67b", false, OwnedCodebook::from_preset(SphereScanPreset::D12_Lloyd), SphereScanLutPrecision::Signed7Bit},
            {"SphereScan-16D-NR16-0.50b", false, OwnedCodebook::from_preset(SphereScanPreset::D16_NR16), SphereScanLutPrecision::Signed7Bit},
            {"SphereScan-16D-Remez-0.50b", false, OwnedCodebook::from_preset(SphereScanPreset::D16_Remez), SphereScanLutPrecision::Signed7Bit},
            {"SphereScan-24D-Lloyd-0.33b", false, OwnedCodebook::from_preset(SphereScanPreset::D24_Lloyd), SphereScanLutPrecision::Signed7Bit},
        };

        std::printf("=== STANDALONE 960D SOUNDNESS & PRESET BENCHMARK (N=%zu, D=%zu, K=%zu, Nq=%zu, min_lb_pairs=%llu, delta=%.0e, backend=%.*s, core=%d, cal=%.2f GHz, bg=%.1f%%) ===\n",
            N, D, n_clusters, N_q, static_cast<unsigned long long>(hcfg.verify_lb_pairs), delta,
            (int)active_simd_backend().size(), active_simd_backend().data(),
            hcfg.actual_pinned_core, hcfg.cycles_per_ms / 1e6, initial_bg_pct);
        std::printf("%-29s | np  | R@10   |    QPS  | cpuQPS  | LUTus | Reranks | E[a]   | CodeMB | LBviol (viols/checks)\n", "Method");
        std::printf("%s\n", std::string(126, '-').c_str());

        bool all_ok = true;
        for (const auto& sp : specs) {
            UnifiedIvfIndex idx(sp, D, n_clusters, is_cosine);
            idx.build(base.data(), N, centroids.data(), assign.data());
            (void)idx.evaluate(queries.data(), 32u, gt.data(), gt_k, 10u, 16u, delta, hcfg, false);
            std::vector<IvfResult> rds;
            for (int r = 0; r < hcfg.rounds; ++r) {
                rds.push_back(idx.evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, 16u, delta, hcfg, false));
            }
            IvfResult med = reduce_ivf_rounds(rds, hcfg);
            IvfResult diag = idx.evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, 16u, delta, hcfg, true, hcfg.verify_lb_pairs);
            std::printf("%-29s | %3zu | %.4f | %7.1f | %7.1f | %5.1f | %7.1f | %.4f | %6.2f | %.6f (%llu/%llu)\n",
                med.method.c_str(), med.nprobe, med.recall10, med.qps, med.cpu_qps, med.lut_us,
                med.mean_reranks, med.mean_align, med.code_mb, diag.lb_viol_rate,
                static_cast<unsigned long long>(diag.lb_viols), static_cast<unsigned long long>(diag.lb_checks));
            std::fflush(stdout);
            if (diag.lb_checks < hcfg.verify_lb_pairs || diag.lb_viol_rate > 2.5 * delta) {
                all_ok = false;
            }
        }
        return all_ok ? 0 : 2;
    }

    if (pos.size() < 10u) {
        std::fprintf(stderr,
            "Usage:\n  %s --verify-lb-pairs <min_pairs> [options]\n"
            "  %s <data_dir> <N> <D> <n_clusters> <N_q> <gt_k> <is_cosine> <e8q_fs_bin> <run_hnsw> <out_json> [options]\n",
            argv[0], argv[0]);
        return 1;
    }
    const std::string data_dir = pos[0];
    const std::size_t N = std::stoull(pos[1]);
    const std::size_t D = std::stoull(pos[2]);
    const std::size_t n_clusters = std::stoull(pos[3]);
    const std::size_t N_q = std::stoull(pos[4]);
    const std::size_t gt_k = std::stoull(pos[5]);
    const bool is_cosine = (std::stoi(pos[6]) != 0);
    const std::string e8q_fs_bin = pos[7];
    const bool run_hnsw = (std::stoi(pos[8]) != 0);
    const std::string out_json = pos[9];

    std::printf("Loading %s (N=%zu, D=%zu, K=%zu, Nq=%zu, cosine=%d, backend=%.*s, core=%d, prio=%d, cal=%.2f GHz, bg=%.1f%%, interleaved=%d)...\n",
        data_dir.c_str(), N, D, n_clusters, N_q, (int)is_cosine,
        (int)active_simd_backend().size(), active_simd_backend().data(),
        hcfg.actual_pinned_core, (int)hcfg.actual_high_priority, hcfg.cycles_per_ms / 1e6,
        initial_bg_pct, (int)hcfg.interleaved);
    std::fflush(stdout);

    const auto base = read_bin<float>(data_dir + "\\base.f32", N * D);
    const auto centroids = read_bin<float>(data_dir + "\\centroids.f32", n_clusters * D);
    const auto assign = read_bin<std::uint32_t>(data_dir + "\\assign.u32", N);
    const auto queries = read_bin<float>(data_dir + "\\query.f32", N_q * D);
    const auto gt = read_bin<std::uint32_t>(data_dir + "\\gt.u32", N_q * gt_k);

    std::vector<IvfMethodSpec> specs;
    specs.push_back(IvfMethodSpec{"Cone-RaBitQ-1b", true, {}, SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"E8Q-FS-1.0b", false, OwnedCodebook::from_f64_bin("E8Q-FS", e8q_fs_bin, 8, 128), SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-8D-Lloyd-1.0b(7b)", false, OwnedCodebook::from_preset(SphereScanPreset::D8_Lloyd), SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-8D-Lloyd-1.0b(8b)", false, OwnedCodebook::from_preset(SphereScanPreset::D8_Lloyd), SphereScanLutPrecision::Signed8Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-8D-Remez-1.0b", false, OwnedCodebook::from_preset(SphereScanPreset::D8_Remez), SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-12D-Lloyd-0.67b", false, OwnedCodebook::from_preset(SphereScanPreset::D12_Lloyd), SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-16D-NR16-0.5b", false, OwnedCodebook::from_preset(SphereScanPreset::D16_NR16), SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-16D-Remez-0.5b", false, OwnedCodebook::from_preset(SphereScanPreset::D16_Remez), SphereScanLutPrecision::Signed7Bit});
    specs.push_back(IvfMethodSpec{"SphereScan-24D-Lloyd-0.33b", false, OwnedCodebook::from_preset(SphereScanPreset::D24_Lloyd), SphereScanLutPrecision::Signed7Bit});

    std::vector<std::size_t> nprobes = (n_clusters <= 512u)
                                           ? std::vector<std::size_t>{16u, 32u, 64u}
                                           : std::vector<std::size_t>{32u, 64u, 128u};
    const double delta = 1e-3;

    std::printf("\n=== END-TO-END IVF BENCHMARK (delta=%.0e, median-of-%d %s, fused in-reg Stage-1.1) ===\n",
        delta, hcfg.rounds, hcfg.interleaved ? "interleaved" : "sequential");
    std::printf("%-29s | np  | R@10   |    QPS  | cpuQPS  | P50ms | P99ms | cP99m | LUTus | Reranks | E[a]   | CodeMB | LBviol | BG%%\n", "Method");
    std::printf("%s\n", std::string(143, '-').c_str());

    std::vector<IvfResult> ivf_results;
    if (hcfg.interleaved) {
        std::vector<std::unique_ptr<UnifiedIvfIndex>> indices;
        indices.reserve(specs.size());
        for (const auto& sp : specs) {
            auto idx = std::make_unique<UnifiedIvfIndex>(sp, D, n_clusters, is_cosine);
            idx->build(base.data(), N, centroids.data(), assign.data());
            indices.push_back(std::move(idx));
        }

        // rounds_grid[method_idx][np_idx][round]
        std::vector<std::vector<std::vector<IvfResult>>> grid(
            specs.size(), std::vector<std::vector<IvfResult>>(nprobes.size()));

        // Warmup all methods on smallest nprobe
        for (std::size_t mi = 0; mi < specs.size(); ++mi) {
            (void)indices[mi]->evaluate(queries.data(), std::min<std::size_t>(N_q, 32u), gt.data(), gt_k, 10u, nprobes.front(), delta, hcfg, false);
        }
        // Interleave rounds across ALL methods and ALL nprobes symmetrically!
        for (int rd = 0; rd < hcfg.rounds; ++rd) {
            for (std::size_t ni = 0; ni < nprobes.size(); ++ni) {
                const std::size_t np = nprobes[ni];
                for (std::size_t mi = 0; mi < specs.size(); ++mi) {
                    const std::size_t m_ord = (rd % 2 == 0) ? mi : (specs.size() - 1u - mi);
                    grid[m_ord][ni].push_back(
                        indices[m_ord]->evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, np, delta, hcfg, false));
                }
            }
        }
        // Soundness diagnostics & emit ordered by (method, nprobe)
        for (std::size_t mi = 0; mi < specs.size(); ++mi) {
            for (std::size_t ni = 0; ni < nprobes.size(); ++ni) {
                IvfResult med = reduce_ivf_rounds(grid[mi][ni], hcfg);
                IvfResult diag = indices[mi]->evaluate(
                    queries.data(), N_q, gt.data(), gt_k, 10u, nprobes[ni], delta, hcfg, true, hcfg.verify_lb_pairs);
                med.lb_viol_rate = diag.lb_viol_rate;
                med.lb_checks = diag.lb_checks;
                med.lb_viols = diag.lb_viols;
                ivf_results.push_back(med);
                std::printf("%-29s | %3zu | %.4f | %7.1f | %7.1f | %5.2f | %5.2f | %5.2f | %5.1f | %7.1f | %.4f | %6.1f | %.4f | %4.1f\n",
                    med.method.c_str(), med.nprobe, med.recall10, med.qps, med.cpu_qps,
                    med.p50_ms, med.p99_ms, med.cpu_p99_ms, med.lut_us, med.mean_reranks,
                    med.mean_align, med.code_mb, med.lb_viol_rate, med.bg_cpu_pct);
                std::fflush(stdout);
            }
        }
    } else {
        for (const auto& sp : specs) {
            UnifiedIvfIndex idx(sp, D, n_clusters, is_cosine);
            idx.build(base.data(), N, centroids.data(), assign.data());
            for (std::size_t np : nprobes) {
                (void)idx.evaluate(queries.data(), std::min<std::size_t>(N_q, 32u), gt.data(), gt_k, 10u, np, delta, hcfg, false);
                std::vector<IvfResult> rds;
                for (int rd = 0; rd < hcfg.rounds; ++rd) {
                    rds.push_back(idx.evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, np, delta, hcfg, false));
                }
                IvfResult med = reduce_ivf_rounds(rds, hcfg);
                IvfResult diag = idx.evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, np, delta, hcfg, true, hcfg.verify_lb_pairs);
                med.lb_viol_rate = diag.lb_viol_rate;
                med.lb_checks = diag.lb_checks;
                med.lb_viols = diag.lb_viols;
                ivf_results.push_back(med);
                std::printf("%-29s | %3zu | %.4f | %7.1f | %7.1f | %5.2f | %5.2f | %5.2f | %5.1f | %7.1f | %.4f | %6.1f | %.4f | %4.1f\n",
                    med.method.c_str(), med.nprobe, med.recall10, med.qps, med.cpu_qps,
                    med.p50_ms, med.p99_ms, med.cpu_p99_ms, med.lut_us, med.mean_reranks,
                    med.mean_align, med.code_mb, med.lb_viol_rate, med.bg_cpu_pct);
                std::fflush(stdout);
            }
        }
    }

    // PART B: End-to-End HNSW Benchmark on Shared Graph
    std::vector<HnswResult> hnsw_results;
    if (run_hnsw) {
        std::printf("\n=== BUILDING SHARED HNSW GRAPH (N=%zu, M=16, M0=32, efC=100) ===\n", N);
        std::fflush(stdout);
        const auto tb0 = std::chrono::steady_clock::now();
        HnswGraph graph;
        graph.build(base.data(), N, D, is_cosine, 16u, 32u, 100u);
        const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        std::printf("Built HNSW graph in %.2f s (max_level=%d).\n", build_s, graph.max_level);

        std::printf("\n=== END-TO-END HNSW BENCHMARK (median-of-%d %s, zero-alloc heaps + lut256 1xRow) ===\n",
            hcfg.rounds, hcfg.interleaved ? "interleaved" : "sequential");
        std::printf("%-36s |  ef | rrK | R@10   |     QPS |  cpuQPS | P50ms | P99ms | cP99m |  Hops | Reranks | CodeMB | BG%%\n", "Method");
        std::printf("%s\n", std::string(134, '-').c_str());

        // 1. Exact FP32 HNSW baseline (interleaved across ef values)
        const std::vector<std::size_t> fp32_efs = {32u, 64u, 128u};
        std::vector<std::vector<HnswResult>> fp32_grid(fp32_efs.size());
        (void)eval_hnsw_fp32(graph, base.data(), queries.data(), std::min<std::size_t>(N_q, 32u), gt.data(), gt_k, 10u, 32u, hcfg);
        for (int rd = 0; rd < hcfg.rounds; ++rd) {
            for (std::size_t ei = 0; ei < fp32_efs.size(); ++ei) {
                fp32_grid[ei].push_back(
                    eval_hnsw_fp32(graph, base.data(), queries.data(), N_q, gt.data(), gt_k, 10u, fp32_efs[ei], hcfg));
            }
        }
        for (std::size_t ei = 0; ei < fp32_efs.size(); ++ei) {
            HnswResult med = reduce_hnsw_rounds(fp32_grid[ei], hcfg);
            hnsw_results.push_back(med);
            std::printf("%-36s | %3zu | %3zu | %.4f | %7.1f | %7.1f | %5.2f | %5.2f | %5.2f | %5.1f | %7.1f | %6.1f | %4.1f\n",
                med.method.c_str(), med.ef, med.rerank_k, med.recall10, med.qps, med.cpu_qps,
                med.p50_ms, med.p99_ms, med.cpu_p99_ms, med.mean_hops, med.mean_reranks, med.code_mb, med.bg_cpu_pct);
            std::fflush(stdout);
        }

        // 2. Compressed HNSW (interleaved across (mode, ef) within each index to cap peak RAM cleanly!)
        const std::vector<std::size_t> hnsw_spec_ids = {0u, 1u, 2u, 4u, 5u, 6u, 7u, 8u};
        const std::vector<std::pair<std::size_t, std::size_t>> ef_rr_pairs = {
            {48u, 32u}, {80u, 48u}, {128u, 64u}
        };
        for (std::size_t sid : hnsw_spec_ids) {
            CompressedHnswIndex cidx(graph, specs[sid], base.data(), true);
            // Warmup both modes
            (void)cidx.evaluate(queries.data(), std::min<std::size_t>(N_q, 32u), gt.data(), gt_k, 10u, 48u, 32u, false, hcfg);
            (void)cidx.evaluate(queries.data(), std::min<std::size_t>(N_q, 32u), gt.data(), gt_k, 10u, 48u, 32u, true, hcfg);
            // grid[mode_idx][ef_idx][round]
            std::vector<std::vector<std::vector<HnswResult>>> hgrid(
                2u, std::vector<std::vector<HnswResult>>(ef_rr_pairs.size()));
            for (int rd = 0; rd < hcfg.rounds; ++rd) {
                for (std::size_t mi = 0; mi < 2u; ++mi) {
                    const bool use_nbr = (mi == 1u);
                    for (std::size_t ei = 0; ei < ef_rr_pairs.size(); ++ei) {
                        const std::size_t e_ord = (hcfg.interleaved && (rd % 2 == 1)) ? (ef_rr_pairs.size() - 1u - ei) : ei;
                        const auto [ef, rrk] = ef_rr_pairs[e_ord];
                        hgrid[mi][e_ord].push_back(
                            cidx.evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, ef, rrk, use_nbr, hcfg));
                    }
                }
            }
            for (std::size_t mi = 0; mi < 2u; ++mi) {
                for (std::size_t ei = 0; ei < ef_rr_pairs.size(); ++ei) {
                    HnswResult med = reduce_hnsw_rounds(hgrid[mi][ei], hcfg);
                    hnsw_results.push_back(med);
                    std::printf("%-36s | %3zu | %3zu | %.4f | %7.1f | %7.1f | %5.2f | %5.2f | %5.2f | %5.1f | %7.1f | %6.1f | %4.1f\n",
                        med.method.c_str(), med.ef, med.rerank_k, med.recall10, med.qps, med.cpu_qps,
                        med.p50_ms, med.p99_ms, med.cpu_p99_ms, med.mean_hops, med.mean_reranks, med.code_mb, med.bg_cpu_pct);
                    std::fflush(stdout);
                }
            }
        }
    }

    // Write JSON output (backward-compatible schema + hardware cycle / quiescence telemetry!)
    std::string safe_data_dir = data_dir;
    std::replace(safe_data_dir.begin(), safe_data_dir.end(), '\\', '/');
    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n  \"dataset\": \"" << safe_data_dir << "\",\n  \"N\": " << N << ",\n  \"D\": " << D
        << ",\n  \"n_clusters\": " << n_clusters << ",\n  \"N_q\": " << N_q
        << ",\n  \"harness\": {\"backend\":\"" << active_simd_backend()
        << "\",\"pinned_core\":" << hcfg.actual_pinned_core
        << ",\"high_priority\":" << (hcfg.actual_high_priority ? "true" : "false")
        << ",\"interleaved\":" << (hcfg.interleaved ? "true" : "false")
        << ",\"rounds\":" << hcfg.rounds
        << ",\"max_bg_load_pct\":" << hcfg.max_bg_load_pct
        << ",\"calibrated_ghz\":" << (hcfg.cycles_per_ms / 1e6) << "}"
        << ",\n  \"ivf\": [\n";
    for (std::size_t i = 0; i < ivf_results.size(); ++i) {
        const auto& r = ivf_results[i];
        ofs << "    {\"method\":\"" << r.method << "\",\"nprobe\":" << r.nprobe
            << ",\"delta\":" << r.delta << ",\"recall10\":" << r.recall10
            << ",\"qps\":" << r.qps << ",\"p50_ms\":" << r.p50_ms << ",\"p99_ms\":" << r.p99_ms
            << ",\"cpu_qps\":" << r.cpu_qps << ",\"cpu_p50_ms\":" << r.cpu_p50_ms << ",\"cpu_p99_ms\":" << r.cpu_p99_ms
            << ",\"cycles_per_query\":" << r.cycles_per_query
            << ",\"preemption_ratio\":" << r.preemption_ratio
            << ",\"bg_cpu_pct\":" << r.bg_cpu_pct
            << ",\"quiescent\":" << (r.quiescent ? "true" : "false")
            << ",\"lut_us\":" << r.lut_us << ",\"mean_reranks\":" << r.mean_reranks
            << ",\"mean_scanned\":" << r.mean_scanned << ",\"mean_align\":" << r.mean_align
            << ",\"mean_tan\":" << r.mean_tan << ",\"code_mb\":" << r.code_mb
            << ",\"lb_viol_rate\":" << r.lb_viol_rate << "}"
            << (i + 1u < ivf_results.size() ? ",\n" : "\n");
    }
    ofs << "  ],\n  \"hnsw\": [\n";
    for (std::size_t i = 0; i < hnsw_results.size(); ++i) {
        const auto& r = hnsw_results[i];
        ofs << "    {\"method\":\"" << r.method << "\",\"ef\":" << r.ef
            << ",\"rerank_k\":" << r.rerank_k << ",\"recall10\":" << r.recall10
            << ",\"qps\":" << r.qps << ",\"p50_ms\":" << r.p50_ms << ",\"p99_ms\":" << r.p99_ms
            << ",\"cpu_qps\":" << r.cpu_qps << ",\"cpu_p50_ms\":" << r.cpu_p50_ms << ",\"cpu_p99_ms\":" << r.cpu_p99_ms
            << ",\"cycles_per_query\":" << r.cycles_per_query
            << ",\"preemption_ratio\":" << r.preemption_ratio
            << ",\"bg_cpu_pct\":" << r.bg_cpu_pct
            << ",\"quiescent\":" << (r.quiescent ? "true" : "false")
            << ",\"mean_hops\":" << r.mean_hops << ",\"mean_reranks\":" << r.mean_reranks
            << ",\"code_mb\":" << r.code_mb << "}"
            << (i + 1u < hnsw_results.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    std::printf("\nWrote %s\n", out_json.c_str());
    return 0;
}
