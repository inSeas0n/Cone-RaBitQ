// Cone-RaBitQ v3.0.0 End-to-End Real-Dataset IVF & HNSW Benchmark:
// Algebraic GFNI-Golay/Leech (0.333b / 0.500b / 0.750b / 1.000b) &
// Progressive Split-Slab 2xGolay (0.50b Stage-1 -> 1.00b Stage-2 sharing ONE 8 KiB LUT)
// head-to-head against Cone-RaBitQ-1b and SphereScan-8D/12D/16D/24D in the EXACT SAME
// interleaved quiescent AVX-512+GFNI+VBMI process!
//
// Compiles cleanly with MSVC /W4 /fp:precise:
//   cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W4 /fp:precise /Iinclude ^
//      /Fo:build_v3\bench_golay_leech.obj ^
//      bench\bench_golay_leech_ivf_hnsw.cpp /Fe:build_v3\bench_golay_leech.exe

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
// Hardware Telemetry, Core Pinning & Quiescence Gate
// ============================================================================

struct HarnessConfig {
    int pin_core = -1;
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

SysCpuSnap capture_sys_cpu() noexcept {
    SysCpuSnap s{};
#ifdef _WIN32
    FILETIME id{}, ke{}, us{};
    if (GetSystemTimes(&id, &ke, &us)) {
        auto to_u64 = [](FILETIME ft) -> std::uint64_t {
            return (static_cast<std::uint64_t>(ft.dwHighDateTime) << 32) |
                   static_cast<std::uint64_t>(ft.dwLowDateTime);
        };
        s.idle = to_u64(id);
        s.kernel = to_u64(ke);
        s.user = to_u64(us);
        s.valid = true;
    }
#endif
    return s;
}

double compute_bg_cpu_pct(const SysCpuSnap& a, const SysCpuSnap& b) noexcept {
    if (!a.valid || !b.valid) return 0.0;
    const std::uint64_t d_idle = b.idle - a.idle;
    const std::uint64_t d_tot = (b.kernel - a.kernel) + (b.user - a.user);
    if (d_tot == 0) return 0.0;
    const std::uint64_t busy = (d_tot > d_idle) ? (d_tot - d_idle) : 0u;
    return 100.0 * static_cast<double>(busy) / static_cast<double>(d_tot);
}

int apply_thread_pinning(int requested_core) noexcept {
#ifdef _WIN32
    if (requested_core == -2) return -1;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    int core = requested_core;
    if (core < 0) core = static_cast<int>(hw >= 2u ? (hw - 2u) : 0u);
    if (core >= 64) core = 63;
    const DWORD_PTR mask = DWORD_PTR{1} << static_cast<unsigned>(core);
    if (SetThreadAffinityMask(GetCurrentThread(), mask) != 0) return core;
#else
    (void)requested_core;
#endif
    return -1;
}

bool apply_high_priority(bool enable) noexcept {
#ifdef _WIN32
    if (!enable) return false;
    return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0;
#else
    (void)enable;
    return false;
#endif
}

std::uint64_t query_thread_cycles() noexcept {
#ifdef _WIN32
    ULONG64 cyc = 0;
    if (QueryThreadCycleTime(GetCurrentThread(), &cyc)) return static_cast<std::uint64_t>(cyc);
#endif
    return __rdtsc();
}

double calibrate_core_cycles_per_ms() noexcept {
    const std::uint64_t c0 = query_thread_cycles();
    const auto t0 = std::chrono::steady_clock::now();
    volatile std::uint64_t sink = 0x123456789ABCDEF0ull;
    while (std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
               .count() < 50.0) {
        for (int i = 0; i < 4096; ++i) sink = sink * 6364136223846793005ull + 1442695040888963407ull;
    }
    const std::uint64_t c1 = query_thread_cycles();
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    return static_cast<double>(c1 - c0) / std::max(ms, 1.0);
}

double wait_for_quiescence(double max_wait_s, double max_bg_pct) {
    const auto t0 = std::chrono::steady_clock::now();
    double last_bg = 0.0;
    for (;;) {
        const SysCpuSnap s0 = capture_sys_cpu();
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const SysCpuSnap s1 = capture_sys_cpu();
        last_bg = compute_bg_cpu_pct(s0, s1);
        if (last_bg <= max_bg_pct) break;
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= max_wait_s) break;
    }
    return last_bg;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

double percentile_of(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx =
        std::min(v.size() - 1u, static_cast<std::size_t>(p * static_cast<double>(v.size())));
    return v[idx];
}

// ============================================================================
// Fast Exact AVX-512 Distance Primitives & Binary Reader
// ============================================================================

inline float dot_avx512(const float* a, const float* b, std::size_t dim) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32u <= dim; i += 32u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16u <= dim; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
}

inline float l2_sqr_avx512(const float* a, const float* b, std::size_t dim) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32u <= dim; i += 32u) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16u <= dim; i += 16u) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float exact_dist(const float* a, const float* b, std::size_t dim, bool is_cosine) noexcept {
    return is_cosine ? (1.0f - dot_avx512(a, b, dim)) : l2_sqr_avx512(a, b, dim);
}

inline void prefetch_vec(const float* ptr, std::size_t dim) noexcept {
    const char* p = reinterpret_cast<const char*>(ptr);
    const std::size_t bytes = dim * sizeof(float);
    const std::size_t lim = std::min<std::size_t>(bytes, 1024u);
    for (std::size_t off = 0; off < lim; off += 64u) _mm_prefetch(p + off, _MM_HINT_T0);
}

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t count) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<T> v(count);
    ifs.read(reinterpret_cast<char*>(v.data()),
             static_cast<std::streamsize>(count * sizeof(T)));
    if (!ifs) {
        std::fprintf(stderr, "Short read on %s\n", path.c_str());
        std::exit(1);
    }
    return v;
}

// ============================================================================
// Unified Method Specification (RaBitQ-1b + SphereScan + GFNI-Golay/Leech + Prog)
// ============================================================================

enum class MethodFamily : std::uint8_t {
    RaBitQ1b = 0,
    SphereScan = 1,
    GolayLeech = 2,
    ExRaBitQ2b = 3,
    E8QFS = 4,
};

std::vector<float> build_e8q_lines_soa() {
    std::vector<std::array<float, 8>> lines;
    lines.reserve(128);
    const float inv_s2 = static_cast<float>(1.0 / std::sqrt(2.0));
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (float sj : {-1.0f, 1.0f}) {
                std::array<float, 8> v{};
                v[static_cast<std::size_t>(i)] = inv_s2;
                v[static_cast<std::size_t>(j)] = sj * inv_s2;
                lines.push_back(v);
            }
        }
    }
    const float inv_s8 = static_cast<float>(1.0 / std::sqrt(8.0));
    for (unsigned mask = 0; mask < 128u; ++mask) {
        unsigned pop = 0;
        for (unsigned b = 0; b < 7u; ++b) pop += (mask >> b) & 1u;
        if ((pop & 1u) == 0u) {
            std::array<float, 8> v{};
            v[0] = inv_s8;
            for (unsigned b = 0; b < 7u; ++b) v[b + 1u] = ((mask >> b) & 1u) ? -inv_s8 : inv_s8;
            lines.push_back(v);
        }
    }
    for (int i = 0; i < 8; ++i) {
        std::array<float, 8> v{};
        v[static_cast<std::size_t>(i)] = 1.0f;
        lines.push_back(v);
    }
    std::vector<float> soa(8u * 128u, 0.0f);
    for (std::size_t k = 0; k < 128u; ++k) {
        for (std::size_t c = 0; c < 8u; ++c) soa[c * 128u + k] = lines[k][c];
    }
    return soa;
}

struct MethodSpec {
    std::string name;
    MethodFamily family = MethodFamily::RaBitQ1b;
    SphereScanPreset ss_preset = SphereScanPreset::D16_NR16;
    SphereScanLutPrecision ss_prec = SphereScanLutPrecision::Signed7Bit;
    GolayLeechPreset gl_preset = GolayLeechPreset::GolayG24_050b;
    bool preserve_m1_exact = false;
};

struct IvfResult {
    std::string method;
    std::size_t nprobe = 0;
    double delta = 1e-3;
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
    double mean_stage2_checks = 0.0;
    double mean_scanned = 0.0;
    double mean_align = 0.0;
    double mean_align_s2 = 0.0;
    double mean_tan = 0.0;
    double code_mb = 0.0;
    double stage1_code_mb = 0.0;
    double lb_viol_rate = 0.0;
    std::uint64_t lb_viols = 0;
    std::uint64_t lb_checks = 0;
    double build_s = 0.0;
};

// ============================================================================
// Unified Multi-Threaded IVF Index (Fused In-Register Hot Path for ALL Methods!)
// ============================================================================

struct ClusterData {
    std::vector<std::uint32_t> ids;
    std::vector<std::uint8_t> blocks;       ///< Primary striped codes
    std::vector<std::uint8_t> blocks_m2;    ///< Striped m2 (2x/3x/4xGolay) or lo plane (ExRaBitQ2b)
    std::vector<std::uint8_t> blocks_m3;    ///< Striped m3 (3x/4xGolay)
    std::vector<std::uint8_t> blocks_m4;    ///< Striped m4 (4xGolay)
    std::vector<std::uint8_t> row_m2;       ///< Contiguous row-major [m2 (|| m3 || m4)] (Progressive)

    // Primary metadata (Stage-1 for ProgressiveTwoGolay)
    std::vector<float> s_scale;
    std::vector<float> c_est_raw;
    std::vector<float> net_bias;     ///< bias_x_c - c_est_raw
    std::vector<float> res_tan_pad;  ///< res_norm * tan_theta * 1.00001f
    std::vector<float> bias_x_c;
    std::vector<float> x_norm_sq;
    std::vector<float> res_norm;
    std::vector<float> tan_theta;

    // Stage-2 metadata (ProgressiveTwoGolay only)
    std::vector<float> s2_scale;
    std::vector<float> c2_est_raw;
    std::vector<float> tan2_theta;
};

class UnifiedV3IvfIndex {
public:
    UnifiedV3IvfIndex(const MethodSpec& spec, std::size_t dim, std::size_t n_clusters, bool is_cosine)
        : spec_(spec),
          dim_(dim),
          n_clusters_(n_clusters),
          is_cosine_(is_cosine),
          rot_(dim, RotatorKind::KroneckerHadamard, kDefaultRotSeed) {
        d_rot_ = rot_.padded_dims();
        if (spec_.family == MethodFamily::RaBitQ1b || spec_.family == MethodFamily::ExRaBitQ2b) {
            d_eff_ = d_rot_;
            num_groups_ = d_eff_ / 4u;
            blk_sz_ = kBlockSize;
        } else if (spec_.family == MethodFamily::SphereScan) {
            cb_view_ = get_spherescan_codebook(spec_.ss_preset);
            d_eff_ = ((d_rot_ + cb_view_.block_dims - 1u) / cb_view_.block_dims) * cb_view_.block_dims;
            num_groups_ = d_eff_ / cb_view_.block_dims;
            blk_sz_ = kSphereScanBlockSize;
        } else if (spec_.family == MethodFamily::E8QFS) {
            e8q_storage_ = build_e8q_lines_soa();
            cb_view_ = SphereScanCodebookView{"E8Q-FS-1.0b", 8u, 128u, e8q_storage_.data(), false};
            d_eff_ = ((d_rot_ + 7u) / 8u) * 8u;
            num_groups_ = d_eff_ / 8u;
            blk_sz_ = kSphereScanBlockSize;
        } else {
            n_blk24_ = golay_num_blocks24(d_rot_);
            n_blk24_pad_ = golay_padded_blocks24(d_rot_, spec_.gl_preset);
            d_eff_ = n_blk24_pad_ * 24u;
            num_groups_ = n_blk24_pad_;
            blk_sz_ = kGolayBlockSize;
        }
    }

    void build(const float* base, std::size_t n_pts, const float* centroids, const std::uint32_t* assign) {
        const auto t0 = std::chrono::steady_clock::now();
        raw_base_ = base;
        n_pts_ = n_pts;
        centroids_raw_.assign(centroids, centroids + n_clusters_ * dim_);
        centroid_norm_sq_.resize(n_clusters_);
        centroids_rot_.assign(n_clusters_ * d_eff_, 0.0f);

        std::vector<float> tmp_rot(d_rot_);
        for (std::size_t c = 0; c < n_clusters_; ++c) {
            const float* cr = centroids_raw_.data() + c * dim_;
            centroid_norm_sq_[c] = static_cast<double>(dot_avx512(cr, cr, dim_));
            rot_.rotate_f32(std::span<const float>(cr, dim_), tmp_rot);
            std::copy_n(tmp_rot.data(), d_rot_, centroids_rot_.data() + c * d_eff_);
        }

        clusters_.assign(n_clusters_, ClusterData{});
        for (std::size_t i = 0; i < n_pts; ++i) {
            clusters_[assign[i]].ids.push_back(static_cast<std::uint32_t>(i));
        }

        // Parallel encode across 8 threads (partitioned by cluster)
        const std::size_t n_threads = std::min<std::size_t>(
            std::max<std::size_t>(1u, std::thread::hardware_concurrency() / 2u), 8u);
        std::vector<double> t_align(n_threads, 0.0);
        std::vector<double> t_align2(n_threads, 0.0);
        std::vector<double> t_tan(n_threads, 0.0);
        std::vector<std::uint64_t> t_cnt(n_threads, 0);
        std::vector<std::uint64_t> t_code_b(n_threads, 0);
        std::vector<std::uint64_t> t_s1_b(n_threads, 0);

        const auto& gtb = golay_tables();
        std::vector<std::thread> workers;
        for (std::size_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                std::vector<float> res(dim_);
                std::vector<float> r_rot_raw(d_rot_);
                std::vector<double> r_rot64(d_rot_);
                std::vector<float> r_rot(d_eff_, 0.0f);
                std::vector<std::uint8_t> nibs(num_groups_);
                std::vector<std::uint8_t> nibs_lo(num_groups_);
                std::vector<std::uint8_t> g8_buf(n_blk24_pad_, 0);
                std::vector<std::uint16_t> m1_buf(n_blk24_pad_, 0);
                std::vector<std::uint16_t> m2_buf(n_blk24_pad_, 0);
                std::vector<std::uint16_t> m3_buf(n_blk24_pad_, 0);
                std::vector<std::uint16_t> m4_buf(n_blk24_pad_, 0);
                std::vector<std::uint8_t> spk_buf(n_blk24_pad_, 0);

                for (std::size_t cid = tid; cid < n_clusters_; cid += n_threads) {
                    auto& cl = clusters_[cid];
                    const std::size_t cnt = cl.ids.size();
                    if (cnt == 0) continue;

                    const std::size_t n_blks = (cnt + blk_sz_ - 1u) / blk_sz_;
                    const std::size_t pad_cnt = n_blks * blk_sz_;
                    const float* cr = centroids_raw_.data() + cid * dim_;
                    const float* crot = centroids_rot_.data() + cid * d_eff_;

                    cl.s_scale.assign(pad_cnt, 0.0f);
                    cl.c_est_raw.assign(pad_cnt, 0.0f);
                    cl.net_bias.assign(pad_cnt, 0.0f);
                    cl.res_tan_pad.assign(pad_cnt, 0.0f);
                    cl.bias_x_c.assign(pad_cnt, 0.0f);
                    cl.x_norm_sq.assign(pad_cnt, 0.0f);
                    cl.res_norm.assign(pad_cnt, 0.0f);
                    cl.tan_theta.assign(pad_cnt, 100.0f);

                    if (spec_.family == MethodFamily::RaBitQ1b) {
                        cl.blocks.assign(n_blks * num_groups_ * 16u, 0);
                        t_code_b[tid] += cl.blocks.size();
                        t_s1_b[tid] += cl.blocks.size();
                    } else if (spec_.family == MethodFamily::ExRaBitQ2b) {
                        cl.blocks.assign(n_blks * num_groups_ * 16u, 0);
                        cl.blocks_m2.assign(n_blks * num_groups_ * 16u, 0);
                        t_code_b[tid] += cl.blocks.size() + cl.blocks_m2.size();
                        t_s1_b[tid] += cl.blocks.size() + cl.blocks_m2.size();
                    } else if (spec_.family == MethodFamily::SphereScan || spec_.family == MethodFamily::E8QFS) {
                        cl.blocks.assign(n_blks * num_groups_ * kSphereScanBlockSize, 0);
                        t_code_b[tid] += cl.blocks.size();
                        t_s1_b[tid] += cl.blocks.size();
                    } else {
                        const std::size_t bpv = golay_primary_bytes_per_vec(n_blk24_pad_, spec_.gl_preset);
                        const std::size_t row_b = (n_blk24_pad_ / 2u) * 3u;
                        const std::size_t layer_b = n_blks * row_b * kGolayBlockSize;
                        cl.blocks.assign(n_blks * bpv * kGolayBlockSize, 0);
                        t_s1_b[tid] += cl.blocks.size();
                        t_code_b[tid] += cl.blocks.size();
                        if (spec_.gl_preset == GolayLeechPreset::TwoGolay_100b) {
                            cl.blocks_m2.assign(layer_b, 0);
                            t_code_b[tid] += layer_b;
                            t_s1_b[tid] += layer_b;
                        } else if (spec_.gl_preset == GolayLeechPreset::ThreeGolay_150b) {
                            cl.blocks_m2.assign(layer_b, 0);
                            cl.blocks_m3.assign(layer_b, 0);
                            t_code_b[tid] += 2u * layer_b;
                            t_s1_b[tid] += 2u * layer_b;
                        } else if (spec_.gl_preset == GolayLeechPreset::FourGolay_200b) {
                            cl.blocks_m2.assign(layer_b, 0);
                            cl.blocks_m3.assign(layer_b, 0);
                            cl.blocks_m4.assign(layer_b, 0);
                            t_code_b[tid] += 3u * layer_b;
                            t_s1_b[tid] += 3u * layer_b;
                        } else if (is_progressive_golay_preset(spec_.gl_preset)) {
                            const std::size_t ex_l = golay_num_layers(spec_.gl_preset) - 1u;
                            cl.row_m2.assign(cnt * ex_l * row_b, 0);
                            t_code_b[tid] += cl.row_m2.size();
                            cl.s2_scale.assign(pad_cnt, 0.0f);
                            cl.c2_est_raw.assign(pad_cnt, 0.0f);
                            cl.tan2_theta.assign(pad_cnt, 100.0f);
                        }
                    }

                    for (std::size_t slot = 0; slot < cnt; ++slot) {
                        const float* x = base + static_cast<std::size_t>(cl.ids[slot]) * dim_;
                        double x_nsq = 0.0, x_dot_c = 0.0, r_nsq = 0.0;
                        for (std::size_t d = 0; d < dim_; ++d) {
                            const double xd = x[d], cd = cr[d], rd = xd - cd;
                            res[d] = static_cast<float>(rd);
                            x_nsq += xd * xd;
                            x_dot_c += xd * cd;
                            r_nsq += rd * rd;
                        }
                        const double r_norm = std::sqrt(r_nsq);
                        cl.bias_x_c[slot] = static_cast<float>(x_dot_c);
                        cl.x_norm_sq[slot] = static_cast<float>(x_nsq);
                        cl.res_norm[slot] = static_cast<float>(r_norm);

                        if (!(r_norm > 1e-12)) {
                            cl.tan_theta[slot] = 0.0f;
                            cl.net_bias[slot] = static_cast<float>(x_dot_c);
                            continue;
                        }

                        if (spec_.family == MethodFamily::RaBitQ1b) {
                            rot_.rotate_f64(res, r_rot64);
                            double sum_abs = 0.0, dot_mo = 0.0;
                            for (std::size_t g = 0; g < num_groups_; ++g) {
                                std::uint8_t nib = 0;
                                for (std::size_t k = 0; k < 4u; ++k) {
                                    const std::size_t idx = g * 4u + k;
                                    const double rv = r_rot64[idx];
                                    const bool pos = (rv >= 0.0);
                                    if (pos) nib |= static_cast<std::uint8_t>(1u << k);
                                    sum_abs += std::abs(rv);
                                    dot_mo += (pos ? 1.0 : -1.0) * static_cast<double>(crot[idx]);
                                }
                                nibs[g] = nib;
                            }
                            pack_nibbles_into_block(nibs, slot, num_groups_, cl.blocks);
                            const double align = std::clamp(
                                sum_abs / (r_norm * std::sqrt(static_cast<double>(d_eff_))), 1e-6, 1.0);
                            const double sc = r_nsq / sum_abs;
                            const double tan_t = compute_tan_from_alignment(align);
                            cl.s_scale[slot] = static_cast<float>(sc);
                            cl.c_est_raw[slot] = static_cast<float>(sc * dot_mo);
                            cl.net_bias[slot] = static_cast<float>(x_dot_c - sc * dot_mo);
                            cl.tan_theta[slot] = static_cast<float>(tan_t);
                            cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan_t * 1.00001);
                            t_align[tid] += align;
                            t_tan[tid] += tan_t;
                            t_cnt[tid] += 1;
                        } else if (spec_.family == MethodFamily::ExRaBitQ2b) {
                            rot_.rotate_f64(res, r_rot64);
                            const double tau = 0.9957 * (r_norm / std::sqrt(static_cast<double>(d_eff_)));
                            double dot_rv = 0.0, dot_mo = 0.0, v_nsq = 0.0;
                            for (std::size_t g = 0; g < num_groups_; ++g) {
                                std::uint8_t nh = 0, nl = 0;
                                for (std::size_t k = 0; k < 4u; ++k) {
                                    const std::size_t idx = g * 4u + k;
                                    const double rv = r_rot64[idx];
                                    const bool bh = (rv >= 0.0);
                                    const bool bl = (rv >= tau) || (rv >= -tau && rv < 0.0);
                                    if (bh) nh |= static_cast<std::uint8_t>(1u << k);
                                    if (bl) nl |= static_cast<std::uint8_t>(1u << k);
                                    const double v = (bh ? 2.0 : -2.0) + (bl ? 1.0 : -1.0);
                                    dot_rv += rv * v;
                                    dot_mo += v * static_cast<double>(crot[idx]);
                                    v_nsq += v * v;
                                }
                                nibs[g] = nh;
                                nibs_lo[g] = nl;
                            }
                            pack_nibbles_into_block(nibs, slot, num_groups_, cl.blocks);
                            pack_nibbles_into_block(nibs_lo, slot, num_groups_, cl.blocks_m2);
                            const double align = std::clamp(dot_rv / (r_norm * std::sqrt(v_nsq)), 1e-6, 1.0);
                            const double sc = r_nsq / dot_rv;
                            const double tan_t = compute_tan_from_alignment(align);
                            cl.s_scale[slot] = static_cast<float>(sc);
                            cl.c_est_raw[slot] = static_cast<float>(sc * dot_mo);
                            cl.net_bias[slot] = static_cast<float>(x_dot_c - sc * dot_mo);
                            cl.tan_theta[slot] = static_cast<float>(tan_t);
                            cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan_t * 1.00001);
                            t_align[tid] += align;
                            t_tan[tid] += tan_t;
                            t_cnt[tid] += 1;
                        } else if (spec_.family == MethodFamily::SphereScan || spec_.family == MethodFamily::E8QFS) {
                            rot_.rotate_f32(res, r_rot_raw);
                            std::fill(r_rot.begin(), r_rot.end(), 0.0f);
                            std::copy_n(r_rot_raw.data(), d_rot_, r_rot.data());
                            const std::size_t bd = cb_view_.block_dims;
                            const std::size_t K = cb_view_.num_lines;
                            std::vector<float> dots(K);
                            double dot_ro = 0.0, dot_mo = 0.0;
                            const std::size_t blk = slot >> 6;
                            const std::size_t lane = slot & 63u;
                            std::uint8_t* b_ptr =
                                cl.blocks.data() + blk * num_groups_ * kSphereScanBlockSize;
                            for (std::size_t g = 0; g < num_groups_; ++g) {
                                const float* rb = r_rot.data() + g * bd;
                                const float* mb = crot + g * bd;
                                detail::spherescan_subspace_dots(rb, cb_view_, dots.data());
                                std::size_t best_k = 0;
                                float best_abs = -1.0f;
                                bool best_neg = false;
                                for (std::size_t k = 0; k < K; ++k) {
                                    const float a = std::fabs(dots[k]);
                                    if (a > best_abs) {
                                        best_abs = a;
                                        best_k = k;
                                        best_neg = (dots[k] < 0.0f);
                                    }
                                }
                                b_ptr[g * kSphereScanBlockSize + lane] =
                                    static_cast<std::uint8_t>(best_k | (best_neg ? 0x80u : 0u));
                                dot_ro += static_cast<double>(best_abs);
                                double dm = 0.0;
                                for (std::size_t c = 0; c < bd; ++c) {
                                    dm += static_cast<double>(mb[c]) *
                                          static_cast<double>(cb_view_.lines_soa[c * K + best_k]);
                                }
                                dot_mo += best_neg ? -dm : dm;
                            }
                            const double o_norm = std::sqrt(static_cast<double>(num_groups_));
                            const double align = (dot_ro > 1e-12)
                                                     ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0)
                                                     : 1e-6;
                            const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
                            const double tan_t = compute_tan_from_alignment(align);
                            cl.s_scale[slot] = static_cast<float>(sc);
                            cl.c_est_raw[slot] = static_cast<float>(sc * dot_mo);
                            cl.net_bias[slot] = static_cast<float>(x_dot_c - sc * dot_mo);
                            cl.tan_theta[slot] = static_cast<float>(tan_t);
                            cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan_t * 1.00001);
                            t_align[tid] += align;
                            t_tan[tid] += tan_t;
                            t_cnt[tid] += 1;
                        } else {
                            // Algebraic GFNI-Golay / Leech / Progressive 2xGolay
                            rot_.rotate_f32(res, r_rot_raw);
                            std::fill(r_rot.begin(), r_rot.end(), 0.0f);
                            std::copy_n(r_rot_raw.data(), d_rot_, r_rot.data());

                            if (spec_.gl_preset == GolayLeechPreset::GolayG8_033b) {
                                double dot_ro = 0.0, dot_mo = 0.0;
                                for (std::size_t b = 0; b < n_blk24_; ++b) {
                                    const float* rb = r_rot.data() + 24u * b;
                                    const float* mb = crot + 24u * b;
                                    const std::uint8_t m = encode_g8_block(rb);
                                    g8_buf[b] = m;
                                    const std::uint32_t cw = gtb.g8_bits[m];
                                    for (std::size_t j = 0; j < 24u; ++j) {
                                        const double sgn = ((cw >> j) & 1u) ? -1.0 : 1.0;
                                        dot_ro += static_cast<double>(rb[j]) * sgn;
                                        dot_mo += static_cast<double>(mb[j]) * sgn;
                                    }
                                }
                                pack_g8_into_stripe64(g8_buf, slot, n_blk24_pad_, cl.blocks);
                                const double o_norm = std::sqrt(static_cast<double>(24u * n_blk24_));
                                const double align = (dot_ro > 1e-12)
                                                         ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0)
                                                         : 1e-6;
                                const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
                                const double tan_t = compute_tan_from_alignment(align);
                                cl.s_scale[slot] = static_cast<float>(sc);
                                cl.c_est_raw[slot] = static_cast<float>(sc * dot_mo);
                                cl.net_bias[slot] = static_cast<float>(x_dot_c - sc * dot_mo);
                                cl.tan_theta[slot] = static_cast<float>(tan_t);
                                cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan_t * 1.00001);
                                t_align[tid] += align;
                                t_tan[tid] += tan_t;
                                t_cnt[tid] += 1;
                            } else if (spec_.gl_preset == GolayLeechPreset::GolayG24_050b) {
                                std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
                                double dot_ro = 0.0, dot_mo = 0.0;
                                for (std::size_t b = 0; b < n_blk24_; ++b) {
                                    const float* rb = r_rot.data() + 24u * b;
                                    const float* mb = crot + 24u * b;
                                    const std::uint16_t m = encode_g24_sys_block(rb);
                                    m1_buf[b] = m;
                                    const std::uint32_t cw = gtb.g24_bits[m];
                                    for (std::size_t j = 0; j < 24u; ++j) {
                                        const double sgn = ((cw >> j) & 1u) ? -1.0 : 1.0;
                                        dot_ro += static_cast<double>(rb[j]) * sgn;
                                        dot_mo += static_cast<double>(mb[j]) * sgn;
                                    }
                                }
                                pack_g24_into_stripe64(m1_buf, slot, n_blk24_pad_, cl.blocks);
                                const double o_norm = std::sqrt(static_cast<double>(24u * n_blk24_));
                                const double align = (dot_ro > 1e-12)
                                                         ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0)
                                                         : 1e-6;
                                const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
                                const double tan_t = compute_tan_from_alignment(align);
                                cl.s_scale[slot] = static_cast<float>(sc);
                                cl.c_est_raw[slot] = static_cast<float>(sc * dot_mo);
                                cl.net_bias[slot] = static_cast<float>(x_dot_c - sc * dot_mo);
                                cl.tan_theta[slot] = static_cast<float>(tan_t);
                                cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan_t * 1.00001);
                                t_align[tid] += align;
                                t_tan[tid] += tan_t;
                                t_cnt[tid] += 1;
                            } else if (spec_.gl_preset == GolayLeechPreset::LeechShape3_075b) {
                                std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
                                std::fill(spk_buf.begin(), spk_buf.end(), std::uint8_t{0});
                                double dot_ro = 0.0, dot_mo = 0.0;
                                for (std::size_t b = 0; b < n_blk24_; ++b) {
                                    const float* rb = r_rot.data() + 24u * b;
                                    const float* mb = crot + 24u * b;
                                    const auto [m, ks] = encode_leech_shape3_block(rb);
                                    m1_buf[b] = m;
                                    spk_buf[b] = ks;
                                    const std::uint32_t cw = gtb.g24_bits[m];
                                    const int k_idx = ks & 31;
                                    for (int j = 0; j < 24; ++j) {
                                        const double sgn = ((cw >> j) & 1u) ? -1.0 : 1.0;
                                        const double vj = (j == k_idx) ? (-3.0 * sgn) : sgn;
                                        dot_ro += static_cast<double>(rb[j]) * vj;
                                        dot_mo += static_cast<double>(mb[j]) * vj;
                                    }
                                }
                                pack_leech_shape3_into_stripe64(m1_buf, spk_buf, slot, n_blk24_pad_, cl.blocks);
                                const double o_norm = std::sqrt(static_cast<double>(32u * n_blk24_));
                                const double align = (dot_ro > 1e-12)
                                                         ? std::clamp(dot_ro / (r_norm * o_norm), 1e-6, 1.0)
                                                         : 1e-6;
                                const double sc = (dot_ro > 1e-12) ? (r_nsq / dot_ro) : 0.0;
                                const double tan_t = compute_tan_from_alignment(align);
                                cl.s_scale[slot] = static_cast<float>(sc);
                                cl.c_est_raw[slot] = static_cast<float>(sc * dot_mo);
                                cl.net_bias[slot] = static_cast<float>(x_dot_c - sc * dot_mo);
                                cl.tan_theta[slot] = static_cast<float>(tan_t);
                                cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan_t * 1.00001);
                                t_align[tid] += align;
                                t_tan[tid] += tan_t;
                                t_cnt[tid] += 1;
                            } else if (spec_.gl_preset == GolayLeechPreset::TwoGolay_100b ||
                                       spec_.gl_preset == GolayLeechPreset::ProgressiveTwoGolay) {
                                std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
                                std::fill(m2_buf.begin(), m2_buf.end(), std::uint16_t{0});
                                const float alpha_blk = optimal_2xgolay_alpha(d_rot_, r_norm);
                                double dot_r1 = 0.0, dot_m1 = 0.0, dot_r12 = 0.0, dot_m12 = 0.0;
                                std::uint64_t norm12_sq = 0;
                                for (std::size_t b = 0; b < n_blk24_; ++b) {
                                    const float* rb = r_rot.data() + 24u * b;
                                    const float* mb = crot + 24u * b;
                                    const auto [m1, m2] = encode_2xgolay_block(rb, alpha_blk, spec_.preserve_m1_exact);
                                    m1_buf[b] = m1;
                                    m2_buf[b] = m2;
                                    const std::uint32_t cw1 = gtb.g24_bits[m1];
                                    const std::uint32_t cw2 = gtb.g24_bits[m2];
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
                                pack_g24_into_stripe64(m1_buf, slot, n_blk24_pad_, cl.blocks);
                                const double o12_norm = std::sqrt(static_cast<double>(norm12_sq));
                                const double c12 = (dot_r12 > 1e-12 && o12_norm > 0.0)
                                                       ? std::clamp(dot_r12 / (r_norm * o12_norm), 1e-6, 1.0)
                                                       : 1e-6;
                                const double sc12 = (dot_r12 > 1e-12) ? (r_nsq / dot_r12) : 0.0;
                                const double tan12 = compute_tan_from_alignment(c12);

                                if (spec_.gl_preset == GolayLeechPreset::TwoGolay_100b) {
                                    pack_g24_into_stripe64(m2_buf, slot, n_blk24_pad_, cl.blocks_m2);
                                    cl.s_scale[slot] = static_cast<float>(sc12);
                                    cl.c_est_raw[slot] = static_cast<float>(sc12 * dot_m12);
                                    cl.net_bias[slot] = static_cast<float>(x_dot_c - sc12 * dot_m12);
                                    cl.tan_theta[slot] = static_cast<float>(tan12);
                                    cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan12 * 1.00001);
                                    t_align[tid] += c12;
                                    t_tan[tid] += tan12;
                                    t_cnt[tid] += 1;
                                } else {
                                    const std::size_t row_b = (n_blk24_pad_ / 2u) * 3u;
                                    pack_g24_row(
                                        m2_buf, n_blk24_pad_,
                                        std::span<std::uint8_t>(cl.row_m2.data() + slot * row_b, row_b));
                                    const double o1_norm = std::sqrt(static_cast<double>(24u * n_blk24_));
                                    const double c1 = (dot_r1 > 1e-12)
                                                          ? std::clamp(dot_r1 / (r_norm * o1_norm), 1e-6, 1.0)
                                                          : 1e-6;
                                    const double sc1 = (dot_r1 > 1e-12) ? (r_nsq / dot_r1) : 0.0;
                                    const double tan1 = compute_tan_from_alignment(c1);

                                    cl.s_scale[slot] = static_cast<float>(sc1);
                                    cl.c_est_raw[slot] = static_cast<float>(sc1 * dot_m1);
                                    cl.net_bias[slot] = static_cast<float>(x_dot_c - sc1 * dot_m1);
                                    cl.tan_theta[slot] = static_cast<float>(tan1);
                                    cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan1 * 1.00001);

                                    cl.s2_scale[slot] = static_cast<float>(sc12);
                                    cl.c2_est_raw[slot] = static_cast<float>(sc12 * dot_m12);
                                    cl.tan2_theta[slot] = static_cast<float>(tan12);

                                    t_align[tid] += c1;
                                    t_align2[tid] += c12;
                                    t_tan[tid] += tan12;
                                    t_cnt[tid] += 1;
                                }
                            } else if (spec_.gl_preset == GolayLeechPreset::ThreeGolay_150b ||
                                       spec_.gl_preset == GolayLeechPreset::ProgressiveThreeGolay) {
                                std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
                                std::fill(m2_buf.begin(), m2_buf.end(), std::uint16_t{0});
                                std::fill(m3_buf.begin(), m3_buf.end(), std::uint16_t{0});
                                const float alpha_blk = optimal_3xgolay_alpha(d_rot_, r_norm);
                                double dot_r1 = 0.0, dot_m1 = 0.0, dot_r3 = 0.0, dot_m3 = 0.0;
                                std::uint64_t norm3_sq = 0;
                                for (std::size_t b = 0; b < n_blk24_; ++b) {
                                    const float* rb = r_rot.data() + 24u * b;
                                    const float* mb = crot + 24u * b;
                                    const auto ms = encode_3xgolay_block(rb, alpha_blk, spec_.preserve_m1_exact);
                                    m1_buf[b] = ms[0]; m2_buf[b] = ms[1]; m3_buf[b] = ms[2];
                                    const std::uint32_t cw1 = gtb.g24_bits[ms[0]];
                                    const std::uint32_t cw2 = gtb.g24_bits[ms[1]];
                                    const std::uint32_t cw3 = gtb.g24_bits[ms[2]];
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
                                pack_g24_into_stripe64(m1_buf, slot, n_blk24_pad_, cl.blocks);
                                const double o3_norm = std::sqrt(static_cast<double>(norm3_sq));
                                const double c3a = (dot_r3 > 1e-12 && o3_norm > 0.0)
                                                       ? std::clamp(dot_r3 / (r_norm * o3_norm), 1e-6, 1.0)
                                                       : 1e-6;
                                const double sc3 = (dot_r3 > 1e-12) ? (r_nsq / dot_r3) : 0.0;
                                const double tan3 = compute_tan_from_alignment(c3a);
                                if (spec_.gl_preset == GolayLeechPreset::ThreeGolay_150b) {
                                    pack_g24_into_stripe64(m2_buf, slot, n_blk24_pad_, cl.blocks_m2);
                                    pack_g24_into_stripe64(m3_buf, slot, n_blk24_pad_, cl.blocks_m3);
                                    cl.s_scale[slot] = static_cast<float>(sc3);
                                    cl.c_est_raw[slot] = static_cast<float>(sc3 * dot_m3);
                                    cl.net_bias[slot] = static_cast<float>(x_dot_c - sc3 * dot_m3);
                                    cl.tan_theta[slot] = static_cast<float>(tan3);
                                    cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan3 * 1.00001);
                                    t_align[tid] += c3a;
                                    t_tan[tid] += tan3;
                                    t_cnt[tid] += 1;
                                } else {
                                    const std::size_t row_b = (n_blk24_pad_ / 2u) * 3u;
                                    std::uint8_t* dst = cl.row_m2.data() + slot * 2u * row_b;
                                    pack_g24_row(m2_buf, n_blk24_pad_, std::span<std::uint8_t>(dst, row_b));
                                    pack_g24_row(m3_buf, n_blk24_pad_, std::span<std::uint8_t>(dst + row_b, row_b));
                                    const double o1_norm = std::sqrt(static_cast<double>(24u * n_blk24_));
                                    const double c1 = (dot_r1 > 1e-12) ? std::clamp(dot_r1 / (r_norm * o1_norm), 1e-6, 1.0) : 1e-6;
                                    const double sc1 = (dot_r1 > 1e-12) ? (r_nsq / dot_r1) : 0.0;
                                    const double tan1 = compute_tan_from_alignment(c1);
                                    cl.s_scale[slot] = static_cast<float>(sc1);
                                    cl.c_est_raw[slot] = static_cast<float>(sc1 * dot_m1);
                                    cl.net_bias[slot] = static_cast<float>(x_dot_c - sc1 * dot_m1);
                                    cl.tan_theta[slot] = static_cast<float>(tan1);
                                    cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan1 * 1.00001);
                                    cl.s2_scale[slot] = static_cast<float>(sc3);
                                    cl.c2_est_raw[slot] = static_cast<float>(sc3 * dot_m3);
                                    cl.tan2_theta[slot] = static_cast<float>(tan3);
                                    t_align[tid] += c1;
                                    t_align2[tid] += c3a;
                                    t_tan[tid] += tan3;
                                    t_cnt[tid] += 1;
                                }
                            } else {
                                std::fill(m1_buf.begin(), m1_buf.end(), std::uint16_t{0});
                                std::fill(m2_buf.begin(), m2_buf.end(), std::uint16_t{0});
                                std::fill(m3_buf.begin(), m3_buf.end(), std::uint16_t{0});
                                std::fill(m4_buf.begin(), m4_buf.end(), std::uint16_t{0});
                                const float alpha_blk = optimal_4xgolay_alpha(d_rot_, r_norm);
                                double dot_r1 = 0.0, dot_m1 = 0.0, dot_r4 = 0.0, dot_m4 = 0.0;
                                std::uint64_t norm4_sq = 0;
                                for (std::size_t b = 0; b < n_blk24_; ++b) {
                                    const float* rb = r_rot.data() + 24u * b;
                                    const float* mb = crot + 24u * b;
                                    const auto ms = encode_4xgolay_block(rb, alpha_blk, spec_.preserve_m1_exact);
                                    m1_buf[b] = ms[0]; m2_buf[b] = ms[1]; m3_buf[b] = ms[2]; m4_buf[b] = ms[3];
                                    const std::uint32_t cw1 = gtb.g24_bits[ms[0]];
                                    const std::uint32_t cw2 = gtb.g24_bits[ms[1]];
                                    const std::uint32_t cw3 = gtb.g24_bits[ms[2]];
                                    const std::uint32_t cw4 = gtb.g24_bits[ms[3]];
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
                                pack_g24_into_stripe64(m1_buf, slot, n_blk24_pad_, cl.blocks);
                                const double o4_norm = std::sqrt(static_cast<double>(norm4_sq));
                                const double c4a = (dot_r4 > 1e-12 && o4_norm > 0.0)
                                                       ? std::clamp(dot_r4 / (r_norm * o4_norm), 1e-6, 1.0)
                                                       : 1e-6;
                                const double sc4 = (dot_r4 > 1e-12) ? (r_nsq / dot_r4) : 0.0;
                                const double tan4 = compute_tan_from_alignment(c4a);
                                if (spec_.gl_preset == GolayLeechPreset::FourGolay_200b) {
                                    pack_g24_into_stripe64(m2_buf, slot, n_blk24_pad_, cl.blocks_m2);
                                    pack_g24_into_stripe64(m3_buf, slot, n_blk24_pad_, cl.blocks_m3);
                                    pack_g24_into_stripe64(m4_buf, slot, n_blk24_pad_, cl.blocks_m4);
                                    cl.s_scale[slot] = static_cast<float>(sc4);
                                    cl.c_est_raw[slot] = static_cast<float>(sc4 * dot_m4);
                                    cl.net_bias[slot] = static_cast<float>(x_dot_c - sc4 * dot_m4);
                                    cl.tan_theta[slot] = static_cast<float>(tan4);
                                    cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan4 * 1.00001);
                                    t_align[tid] += c4a;
                                    t_tan[tid] += tan4;
                                    t_cnt[tid] += 1;
                                } else {
                                    const std::size_t row_b = (n_blk24_pad_ / 2u) * 3u;
                                    std::uint8_t* dst = cl.row_m2.data() + slot * 3u * row_b;
                                    pack_g24_row(m2_buf, n_blk24_pad_, std::span<std::uint8_t>(dst, row_b));
                                    pack_g24_row(m3_buf, n_blk24_pad_, std::span<std::uint8_t>(dst + row_b, row_b));
                                    pack_g24_row(m4_buf, n_blk24_pad_, std::span<std::uint8_t>(dst + 2u * row_b, row_b));
                                    const double o1_norm = std::sqrt(static_cast<double>(24u * n_blk24_));
                                    const double c1 = (dot_r1 > 1e-12) ? std::clamp(dot_r1 / (r_norm * o1_norm), 1e-6, 1.0) : 1e-6;
                                    const double sc1 = (dot_r1 > 1e-12) ? (r_nsq / dot_r1) : 0.0;
                                    const double tan1 = compute_tan_from_alignment(c1);
                                    cl.s_scale[slot] = static_cast<float>(sc1);
                                    cl.c_est_raw[slot] = static_cast<float>(sc1 * dot_m1);
                                    cl.net_bias[slot] = static_cast<float>(x_dot_c - sc1 * dot_m1);
                                    cl.tan_theta[slot] = static_cast<float>(tan1);
                                    cl.res_tan_pad[slot] = static_cast<float>(r_norm * tan1 * 1.00001);
                                    cl.s2_scale[slot] = static_cast<float>(sc4);
                                    cl.c2_est_raw[slot] = static_cast<float>(sc4 * dot_m4);
                                    cl.tan2_theta[slot] = static_cast<float>(tan4);
                                    t_align[tid] += c1;
                                    t_align2[tid] += c4a;
                                    t_tan[tid] += tan4;
                                    t_cnt[tid] += 1;
                                }
                            }
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        std::uint64_t tot_cnt = 0, tot_code = 0, tot_s1 = 0;
        double sum_a = 0.0, sum_a2 = 0.0, sum_t = 0.0;
        for (std::size_t t = 0; t < n_threads; ++t) {
            tot_cnt += t_cnt[t];
            tot_code += t_code_b[t];
            tot_s1 += t_s1_b[t];
            sum_a += t_align[t];
            sum_a2 += t_align2[t];
            sum_t += t_tan[t];
        }
        mean_align_ = (tot_cnt > 0) ? (sum_a / static_cast<double>(tot_cnt)) : 0.0;
        mean_align_s2_ = (tot_cnt > 0 && sum_a2 > 0.0) ? (sum_a2 / static_cast<double>(tot_cnt)) : mean_align_;
        mean_tan_ = (tot_cnt > 0) ? (sum_t / static_cast<double>(tot_cnt)) : 0.0;
        code_mb_ = static_cast<double>(tot_code) / (1024.0 * 1024.0);
        stage1_code_mb_ = static_cast<double>(tot_s1) / (1024.0 * 1024.0);
        build_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
        std::uint64_t min_lb_checks = 0u) const {
        const std::size_t eff_nprobe = std::min(nprobe, n_clusters_);
        const bool is_prog =
            (spec_.family == MethodFamily::GolayLeech &&
             is_progressive_golay_preset(spec_.gl_preset));
        // For 2-stage Progressive, use Bonferroni delta/2 per stage so total union-bound error <= delta!
        const double u_delta = compute_spherical_quantile_u(d_rot_, is_prog ? (0.5 * delta) : delta);
        const double u_delta2 = is_prog ? compute_spherical_quantile_u(d_rot_, 0.5 * delta) : u_delta;

        std::vector<double> q_rot64(d_rot_);
        std::vector<float> q_rot32(d_eff_, 0.0f);
        std::vector<std::uint8_t> lut6((spec_.family == MethodFamily::RaBitQ1b || spec_.family == MethodFamily::ExRaBitQ2b) ? num_groups_ * 16u : 0u);
        std::vector<std::int8_t> lut_ss((spec_.family == MethodFamily::SphereScan || spec_.family == MethodFamily::E8QFS) ? num_groups_ * 128u : 0u);
        std::vector<std::uint8_t> sex_lut(spec_.family == MethodFamily::GolayLeech ? n_blk24_pad_ * 4u * 64u : 0u);
        std::vector<std::uint8_t> spk_lut(
            (spec_.family == MethodFamily::GolayLeech &&
             spec_.gl_preset == GolayLeechPreset::LeechShape3_075b)
                ? n_blk24_pad_ * 64u
                : 0u);

        std::vector<std::pair<float, std::uint32_t>> probe_list(n_clusters_);
        std::vector<float> q_dot_centroids(n_clusters_, 0.0f);

        std::vector<double> lat_ms, cpu_ms, cyc_q;
        lat_ms.reserve(n_queries);
        cpu_ms.reserve(n_queries);
        cyc_q.reserve(n_queries);
        double total_lut_us = 0.0;

        using HeapEntry = std::pair<float, std::uint32_t>;
        std::vector<HeapEntry> heap;
        heap.reserve(k + 1u);

        std::uint64_t total_hits = 0;
        std::uint64_t total_reranks = 0;
        std::uint64_t total_stage2 = 0;
        std::uint64_t total_scanned = 0;
        std::uint64_t lb_viols = 0;
        std::uint64_t lb_checks = 0;

        const std::size_t row_m2_bytes = (n_blk24_pad_ / 2u) * 3u;
        const std::size_t prog_extra_layers =
            is_prog ? (golay_num_layers(spec_.gl_preset) - 1u) : 1u;
        const std::size_t prog_row_stride = prog_extra_layers * row_m2_bytes;
        const std::size_t primary_bpv = (spec_.family == MethodFamily::GolayLeech)
                                            ? golay_primary_bytes_per_vec(n_blk24_pad_, spec_.gl_preset)
                                            : 0u;

        const SysCpuSnap sys_t0 = capture_sys_cpu();

        for (std::size_t qi = 0; qi < n_queries; ++qi) {
            const float* q_raw = queries + qi * dim_;
            const std::uint64_t cyc0 = query_thread_cycles();
            const auto t0 = std::chrono::steady_clock::now();

            const double q_norm_sq = static_cast<double>(dot_avx512(q_raw, q_raw, dim_));
            const float q_norm_sq_f = static_cast<float>(q_norm_sq);

            if (is_cosine_) {
                for (std::size_t c = 0; c < n_clusters_; ++c) {
                    const float dot_c = dot_avx512(q_raw, centroids_raw_.data() + c * dim_, dim_);
                    q_dot_centroids[c] = dot_c;
                    probe_list[c] = {1.0f - dot_c, static_cast<std::uint32_t>(c)};
                }
            } else {
                for (std::size_t c = 0; c < n_clusters_; ++c) {
                    probe_list[c] = {l2_sqr_avx512(q_raw, centroids_raw_.data() + c * dim_, dim_),
                                     static_cast<std::uint32_t>(c)};
                }
            }
            std::partial_sort(
                probe_list.begin(),
                probe_list.begin() + static_cast<std::ptrdiff_t>(eff_nprobe),
                probe_list.end());

            // Build ONE single shared query LUT for ALL nprobe clusters!
            const auto tl0 = std::chrono::steady_clock::now();
            float delta_f = 0.0f;
            float lo_total_f = 0.0f;
            float eta_lut_max_f = 0.0f;
            float eta_lut_s2_f = 0.0f;
            float lo_s2_f = 0.0f;
            std::uint8_t ss_max_q = 63;

            if (spec_.family == MethodFamily::RaBitQ1b || spec_.family == MethodFamily::ExRaBitQ2b) {
                rot_.rotate_f64(std::span<const float>(q_raw, dim_), q_rot64);
                const auto m6 = build_lut6(q_rot64, lut6);
                const float wm = (spec_.family == MethodFamily::ExRaBitQ2b) ? 3.0f : 1.0f;
                delta_f = m6.delta;
                lo_total_f = wm * m6.lo_total;
                eta_lut_max_f = wm * m6.eta_lut_max;
            } else if (spec_.family == MethodFamily::SphereScan || spec_.family == MethodFamily::E8QFS) {
                std::fill(q_rot32.begin(), q_rot32.end(), 0.0f);
                rot_.rotate_f32(std::span<const float>(q_raw, dim_), std::span<float>(q_rot32.data(), d_rot_));
                const auto mss = build_spherescan_lut(std::span<const float>(q_rot32), cb_view_, lut_ss, spec_.ss_prec);
                delta_f = mss.delta;
                lo_total_f = 0.0f;
                eta_lut_max_f = mss.eta_lut_max;
                ss_max_q = mss.max_q;
            } else {
                std::fill(q_rot32.begin(), q_rot32.end(), 0.0f);
                rot_.rotate_f32(std::span<const float>(q_raw, dim_), std::span<float>(q_rot32.data(), d_rot_));
                if (spec_.gl_preset == GolayLeechPreset::LeechShape3_075b) {
                    const auto ml = build_leech_shape3_lut(
                        std::span<const float>(q_rot32.data(), d_rot_), n_blk24_pad_, sex_lut, spk_lut);
                    delta_f = ml.delta;
                    lo_total_f = ml.lo_total;
                    eta_lut_max_f = ml.eta_lut_max;
                } else {
                    const auto mg = build_golay_sextet_lut(
                        std::span<const float>(q_rot32.data(), d_rot_), n_blk24_pad_, sex_lut, 255u);
                    delta_f = mg.delta;
                    const float w_pri = static_cast<float>(golay_primary_weight_sum(spec_.gl_preset));
                    const float w_s2 = static_cast<float>(golay_stage2_weight_sum(spec_.gl_preset));
                    lo_total_f = w_pri * mg.lo_total;
                    eta_lut_max_f = w_pri * mg.eta_lut_max;
                    lo_s2_f = w_s2 * mg.lo_total;
                    eta_lut_s2_f = w_s2 * mg.eta_lut_max;
                }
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

            const double delta_d = static_cast<double>(delta_f);
            const double lo_total_d = static_cast<double>(lo_total_f);
            const double eta_lut_max_d = static_cast<double>(eta_lut_max_f);
            const double lo_s2_d = static_cast<double>(lo_s2_f);
            const double eta_lut_s2_d = static_cast<double>(eta_lut_s2_f);

            const __m512 v_delta = _mm512_set1_ps(delta_f);
            const __m512 v_inner_off = _mm512_set1_ps(lo_total_f + eta_lut_max_f);
            const __m512 v_qnsq = _mm512_set1_ps(q_norm_sq_f);
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_two = _mm512_set1_ps(2.0f);

            for (std::size_t p = 0; p < eff_nprobe; ++p) {
                const std::uint32_t cid = probe_list[p].second;
                const auto& cl = clusters_[cid];
                const std::size_t cnt = cl.ids.size();
                if (cnt == 0) continue;

                const double c_nsq = centroid_norm_sq_[cid];
                const double q_dot_c =
                    is_cosine_
                        ? static_cast<double>(q_dot_centroids[cid])
                        : static_cast<double>(dot_avx512(
                              q_raw, centroids_raw_.data() + static_cast<std::size_t>(cid) * dim_, dim_));
                const double alpha = (c_nsq > 1e-12) ? (q_dot_c / c_nsq) : 1.0;
                const double q_bias = q_dot_c - alpha * c_nsq;
                const double q_eff_norm = std::sqrt(std::max(0.0, q_norm_sq - alpha * q_dot_c));

                const __m512 v_alpha = _mm512_set1_ps(static_cast<float>(alpha));
                const __m512 v_qbias = _mm512_set1_ps(static_cast<float>(q_bias));
                const __m512 v_qeff_udel = _mm512_set1_ps(static_cast<float>(q_eff_norm * u_delta));

                const std::size_t n_blks = (cnt + blk_sz_ - 1u) / blk_sz_;

                auto process_chunk16 = [&](__m512i i32_16, std::size_t slot) noexcept {
                    if (slot >= cnt) return;
                    const std::size_t rem = std::min<std::size_t>(16u, cnt - slot);
                    const __mmask16 valid_m =
                        (rem == 16u) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);

                    if (measure_lb_viol) {
                        alignas(64) std::int32_t tmp16[16];
                        _mm512_store_si512(tmp16, i32_16);
                        for (std::size_t b = 0; b < rem; ++b) {
                            const std::size_t idx = slot + b;
                            const double denom_d = static_cast<double>(cl.res_norm[idx]) * q_eff_norm;
                            const double b_d = alpha * static_cast<double>(cl.bias_x_c[idx]) + q_bias;
                            double lb_final = 0.0;
                            if (denom_d > 1e-12) {
                                const double inner_ex = delta_d * static_cast<double>(tmp16[b]) + lo_total_d;
                                const double est_res =
                                    static_cast<double>(cl.s_scale[idx]) * inner_ex -
                                    alpha * static_cast<double>(cl.c_est_raw[idx]);
                                const double rho_ub1 = spherical_wilson_upper_bound_with_lut_error(
                                    est_res / denom_d,
                                    static_cast<double>(cl.tan_theta[idx]) * u_delta,
                                    (static_cast<double>(cl.s_scale[idx]) * eta_lut_max_d) / denom_d);
                                double ip_ub = denom_d * rho_ub1 + b_d;
                                if (is_prog) {
                                    const std::uint8_t* ptr = cl.row_m2.data() + idx * prog_row_stride;
                                    std::int32_t raw_s2 = 0;
                                    if (spec_.gl_preset == GolayLeechPreset::ProgressiveTwoGolay) {
                                        const std::int32_t a2 = score_g24_row_raw(ptr, sex_lut.data(), n_blk24_pad_);
                                        raw_s2 = 3 * tmp16[b] + 2 * a2;
                                    } else if (spec_.gl_preset == GolayLeechPreset::ProgressiveThreeGolay) {
                                        raw_s2 = 4 * tmp16[b] + score_g24_row2_weighted_raw(
                                            ptr, ptr + row_m2_bytes, 3, 2, sex_lut.data(), n_blk24_pad_);
                                    } else {
                                        raw_s2 = 8 * tmp16[b] + score_g24_row3_weighted_raw(
                                            ptr, ptr + row_m2_bytes, ptr + 2u * row_m2_bytes,
                                            6, 4, 3, sex_lut.data(), n_blk24_pad_);
                                    }
                                    const double inner12 =
                                        delta_d * static_cast<double>(raw_s2) + lo_s2_d;
                                    const double est_res2 =
                                        static_cast<double>(cl.s2_scale[idx]) * inner12 -
                                        alpha * static_cast<double>(cl.c2_est_raw[idx]);
                                    const double rho_ub2 = spherical_wilson_upper_bound_with_lut_error(
                                        est_res2 / denom_d,
                                        static_cast<double>(cl.tan2_theta[idx]) * u_delta2,
                                        (static_cast<double>(cl.s2_scale[idx]) * eta_lut_s2_d) / denom_d);
                                    ip_ub = std::min(ip_ub, denom_d * rho_ub2 + b_d);
                                }
                                lb_final = is_cosine_
                                               ? (1.0 - ip_ub)
                                               : std::max(0.0, static_cast<double>(cl.x_norm_sq[idx]) + q_norm_sq - 2.0 * ip_ub);
                            } else {
                                lb_final = is_cosine_
                                               ? (1.0 - b_d)
                                               : std::max(0.0, static_cast<double>(cl.x_norm_sq[idx]) + q_norm_sq - 2.0 * b_d);
                            }
                            if (lb_checks < min_lb_checks) {
                                const std::uint32_t pid = cl.ids[idx];
                                const float ex_d = exact_dist(
                                    q_raw, raw_base_ + static_cast<std::size_t>(pid) * dim_, dim_, is_cosine_);
                                ++lb_checks;
                                if (lb_final > static_cast<double>(ex_d) + 1e-4) ++lb_viols;
                            }
                        }
                        return;
                    }

                    const __m512 f_sum = _mm512_cvtepi32_ps(i32_16);
                    const __m512 inner_plus_eta = _mm512_fmadd_ps(v_delta, f_sum, v_inner_off);
                    const __m512 s = _mm512_loadu_ps(cl.s_scale.data() + slot);
                    const __m512 nb = _mm512_loadu_ps(cl.net_bias.data() + slot);
                    const __m512 rt = _mm512_loadu_ps(cl.res_tan_pad.data() + slot);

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
                    if (!is_prog) {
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
                                const double inner_ex = delta_d * static_cast<double>(tmp16[bit]) + lo_total_d;
                                const double est_res_d =
                                    static_cast<double>(cl.s_scale[idx]) * inner_ex -
                                    alpha * static_cast<double>(cl.c_est_raw[idx]);
                                const double rho_ub = spherical_wilson_upper_bound_with_lut_error(
                                    est_res_d / denom_d,
                                    static_cast<double>(cl.tan_theta[idx]) * u_delta,
                                    (static_cast<double>(cl.s_scale[idx]) * eta_lut_max_d) / denom_d);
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
                    } else {
                        // Pipelined Progressive Stage-1 -> Stage-2 (`row_m2` prefetch) -> Exact (`raw_base_` prefetch)
                        std::size_t s1_idx[16];
                        std::int32_t s1_raw[16];
                        double s1_denom[16];
                        double s1_b[16];
                        std::size_t n_s1 = 0;

                        while (mask) {
                            const unsigned bit = _tzcnt_u32(static_cast<unsigned>(mask));
                            mask &= static_cast<__mmask16>(mask - 1u);
                            const std::size_t idx = slot + bit;
                            const double denom_d = static_cast<double>(cl.res_norm[idx]) * q_eff_norm;
                            const double b_d = alpha * static_cast<double>(cl.bias_x_c[idx]) + q_bias;
                            float lb_w = 0.0f;
                            if (denom_d > 1e-12) {
                                const double inner_ex = delta_d * static_cast<double>(tmp16[bit]) + lo_total_d;
                                const double est_res_d =
                                    static_cast<double>(cl.s_scale[idx]) * inner_ex -
                                    alpha * static_cast<double>(cl.c_est_raw[idx]);
                                const double rho_ub = spherical_wilson_upper_bound_with_lut_error(
                                    est_res_d / denom_d,
                                    static_cast<double>(cl.tan_theta[idx]) * u_delta,
                                    (static_cast<double>(cl.s_scale[idx]) * eta_lut_max_d) / denom_d);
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
                                const char* rptr = reinterpret_cast<const char*>(cl.row_m2.data() + idx * prog_row_stride);
                                for (std::size_t pf = 0; pf < prog_row_stride; pf += 64u) {
                                    _mm_prefetch(rptr + pf, _MM_HINT_T0);
                                }
                                s1_idx[n_s1] = idx;
                                s1_raw[n_s1] = tmp16[bit];
                                s1_denom[n_s1] = denom_d;
                                s1_b[n_s1] = b_d;
                                ++n_s1;
                            }
                        }

                        std::uint32_t s2_pids[16];
                        float s2_lbs[16];
                        std::size_t n_s2 = 0;
                        for (std::size_t si = 0; si < n_s1; ++si) {
                            const std::size_t idx = s1_idx[si];
                            const double denom_d = s1_denom[si];
                            float lb_w2 = 0.0f;
                            if (denom_d > 1e-12) {
                                ++total_stage2;
                                const std::uint8_t* ptr = cl.row_m2.data() + idx * prog_row_stride;
                                std::int32_t raw_s2 = 0;
                                if (spec_.gl_preset == GolayLeechPreset::ProgressiveTwoGolay) {
                                    const std::int32_t a2 = score_g24_row_raw(ptr, sex_lut.data(), n_blk24_pad_);
                                    raw_s2 = 3 * s1_raw[si] + 2 * a2;
                                } else if (spec_.gl_preset == GolayLeechPreset::ProgressiveThreeGolay) {
                                    raw_s2 = 4 * s1_raw[si] + score_g24_row2_weighted_raw(
                                        ptr, ptr + row_m2_bytes, 3, 2, sex_lut.data(), n_blk24_pad_);
                                } else {
                                    raw_s2 = 8 * s1_raw[si] + score_g24_row3_weighted_raw(
                                        ptr, ptr + row_m2_bytes, ptr + 2u * row_m2_bytes,
                                        6, 4, 3, sex_lut.data(), n_blk24_pad_);
                                }
                                const double inner12 =
                                    delta_d * static_cast<double>(raw_s2) + lo_s2_d;
                                const double est_res2 =
                                    static_cast<double>(cl.s2_scale[idx]) * inner12 -
                                    alpha * static_cast<double>(cl.c2_est_raw[idx]);
                                const double rho_ub2 = spherical_wilson_upper_bound_with_lut_error(
                                    est_res2 / denom_d,
                                    static_cast<double>(cl.tan2_theta[idx]) * u_delta2,
                                    (static_cast<double>(cl.s2_scale[idx]) * eta_lut_s2_d) / denom_d);
                                const double ip_ub2 = denom_d * rho_ub2 + s1_b[si];
                                lb_w2 =
                                    is_cosine_
                                        ? static_cast<float>(1.0 - ip_ub2)
                                        : static_cast<float>(std::max(
                                              0.0, static_cast<double>(cl.x_norm_sq[idx]) + q_norm_sq - 2.0 * ip_ub2));
                            }
                            if (lb_w2 < dist_k) {
                                const std::uint32_t pid = cl.ids[idx];
                                prefetch_vec(raw_base_ + static_cast<std::size_t>(pid) * dim_, dim_);
                                s2_pids[n_s2] = pid;
                                s2_lbs[n_s2] = lb_w2;
                                ++n_s2;
                            }
                        }
                        for (std::size_t ri = 0; ri < n_s2; ++ri) {
                            if (s2_lbs[ri] >= dist_k) continue;
                            ++total_reranks;
                            const std::uint32_t pid = s2_pids[ri];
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

                if (spec_.family == MethodFamily::RaBitQ1b) {
                    const std::size_t blk_bytes = num_groups_ * 16u;
                    for (std::size_t blk = 0; blk < n_blks; ++blk) {
                        const std::uint8_t* b_ptr = cl.blocks.data() + blk * blk_bytes;
                        if (blk + 1u < n_blks) _mm_prefetch(reinterpret_cast<const char*>(b_ptr + blk_bytes), _MM_HINT_T0);
                        __m256i acc_lo, acc_hi;
                        detail::score_block32_lut6_raw_avx512(b_ptr, lut6.data(), num_groups_, acc_lo, acc_hi);
                        const std::size_t vb = blk * kBlockSize;
                        process_chunk16(_mm512_cvtepu16_epi32(acc_lo), vb + 0u);
                        process_chunk16(_mm512_cvtepu16_epi32(acc_hi), vb + 16u);
                    }
                } else if (spec_.family == MethodFamily::ExRaBitQ2b) {
                    const std::size_t blk_bytes = num_groups_ * 16u;
                    for (std::size_t blk = 0; blk < n_blks; ++blk) {
                        const std::uint8_t* p_hi = cl.blocks.data() + blk * blk_bytes;
                        const std::uint8_t* p_lo = cl.blocks_m2.data() + blk * blk_bytes;
                        if (blk + 1u < n_blks) {
                            _mm_prefetch(reinterpret_cast<const char*>(p_hi + blk_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(p_lo + blk_bytes), _MM_HINT_T0);
                        }
                        __m256i h_lo, h_hi, l_lo, l_hi;
                        detail::score_block32_lut6_raw_avx512(p_hi, lut6.data(), num_groups_, h_lo, h_hi);
                        detail::score_block32_lut6_raw_avx512(p_lo, lut6.data(), num_groups_, l_lo, l_hi);
                        const std::size_t vb = blk * kBlockSize;
                        process_chunk16(
                            _mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h_lo), 1), _mm512_cvtepu16_epi32(l_lo)),
                            vb + 0u);
                        process_chunk16(
                            _mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h_hi), 1), _mm512_cvtepu16_epi32(l_hi)),
                            vb + 16u);
                    }
                } else if (spec_.family == MethodFamily::SphereScan || spec_.family == MethodFamily::E8QFS) {
                    const std::size_t blk_bytes = num_groups_ * kSphereScanBlockSize;
                    for (std::size_t blk = 0; blk < n_blks; ++blk) {
                        const std::uint8_t* b_ptr = cl.blocks.data() + blk * blk_bytes;
                        if (blk + 1u < n_blks) _mm_prefetch(reinterpret_cast<const char*>(b_ptr + blk_bytes), _MM_HINT_T0);
                        __m512i s0, s1, s2, s3;
                        detail::score_spherescan_block64_raw_zmm_avx512(
                            b_ptr, lut_ss.data(), num_groups_, cb_view_.num_lines, ss_max_q, s0, s1, s2, s3);
                        const std::size_t vb = blk * kSphereScanBlockSize;
                        process_chunk16(s0, vb + 0u);
                        process_chunk16(s1, vb + 16u);
                        process_chunk16(s2, vb + 32u);
                        process_chunk16(s3, vb + 48u);
                    }
                } else {
                    const std::size_t blk_bytes = primary_bpv * kGolayBlockSize;
                    const std::size_t m2_blk_bytes = (n_blk24_pad_ / 2u) * 3u * kGolayBlockSize;
                    for (std::size_t blk = 0; blk < n_blks; ++blk) {
                        const std::uint8_t* p1 = cl.blocks.data() + blk * blk_bytes;
                        if (blk + 1u < n_blks) _mm_prefetch(reinterpret_cast<const char*>(p1 + blk_bytes), _MM_HINT_T0);
                        __m512i s0, s1, s2, s3;
                        if (spec_.gl_preset == GolayLeechPreset::GolayG8_033b) {
                            detail::score_g8_block64_raw_zmm_avx512(p1, sex_lut.data(), n_blk24_pad_, s0, s1, s2, s3);
                        } else if (spec_.gl_preset == GolayLeechPreset::GolayG24_050b ||
                                   is_progressive_golay_preset(spec_.gl_preset)) {
                            detail::score_g24_block64_raw_zmm_avx512(p1, sex_lut.data(), n_blk24_pad_, s0, s1, s2, s3);
                        } else if (spec_.gl_preset == GolayLeechPreset::LeechShape3_075b) {
                            detail::score_leech_shape3_block64_raw_zmm_avx512(
                                p1, sex_lut.data(), spk_lut.data(), n_blk24_pad_, s0, s1, s2, s3);
                        } else if (spec_.gl_preset == GolayLeechPreset::TwoGolay_100b) {
                            const std::uint8_t* p2 = cl.blocks_m2.data() + blk * m2_blk_bytes;
                            if (blk + 1u < n_blks) _mm_prefetch(reinterpret_cast<const char*>(p2 + m2_blk_bytes), _MM_HINT_T0);
                            detail::score_2xgolay_block64_raw_zmm_avx512(
                                p1, p2, sex_lut.data(), n_blk24_pad_, s0, s1, s2, s3);
                        } else if (spec_.gl_preset == GolayLeechPreset::ThreeGolay_150b) {
                            const std::size_t off = blk * m2_blk_bytes;
                            const std::uint8_t* p2 = cl.blocks_m2.data() + off;
                            const std::uint8_t* p3 = cl.blocks_m3.data() + off;
                            detail::score_3xgolay_block64_raw_zmm_avx512(
                                p1, p2, p3, sex_lut.data(), n_blk24_pad_, s0, s1, s2, s3);
                        } else {
                            const std::size_t off = blk * m2_blk_bytes;
                            const std::uint8_t* p2 = cl.blocks_m2.data() + off;
                            const std::uint8_t* p3 = cl.blocks_m3.data() + off;
                            const std::uint8_t* p4 = cl.blocks_m4.data() + off;
                            detail::score_4xgolay_block64_raw_zmm_avx512(
                                p1, p2, p3, p4, sex_lut.data(), n_blk24_pad_, s0, s1, s2, s3);
                        }
                        const std::size_t vb = blk * kGolayBlockSize;
                        process_chunk16(s0, vb + 0u);
                        process_chunk16(s1, vb + 16u);
                        process_chunk16(s2, vb + 32u);
                        process_chunk16(s3, vb + 48u);
                    }
                }
                total_scanned += cnt;
            }

            const auto t1 = std::chrono::steady_clock::now();
            const std::uint64_t cyc1 = query_thread_cycles();
            const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double q_cyc = static_cast<double>(cyc1 - cyc0);
            lat_ms.push_back(wall_ms);
            cyc_q.push_back(q_cyc);
            cpu_ms.push_back(hcfg.cycles_per_ms > 0.0 ? (q_cyc / hcfg.cycles_per_ms) : wall_ms);

            if (!measure_lb_viol) {
                const std::uint32_t* gt_row = gt + qi * gt_k;
                for (const auto& entry : heap) {
                    for (std::size_t j = 0; j < k; ++j) {
                        if (entry.second == gt_row[j]) {
                            ++total_hits;
                            break;
                        }
                    }
                }
            }
            if (measure_lb_viol && lb_checks >= min_lb_checks) break;
        }

        const SysCpuSnap sys_t1 = capture_sys_cpu();
        const double total_wall_ms = std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0);
        const double total_cpu_ms = std::accumulate(cpu_ms.begin(), cpu_ms.end(), 0.0);
        const double total_cyc = std::accumulate(cyc_q.begin(), cyc_q.end(), 0.0);
        const double nq_d = static_cast<double>(std::max<std::size_t>(1u, lat_ms.size()));

        IvfResult res{};
        res.method = spec_.name;
        res.nprobe = eff_nprobe;
        res.delta = delta;
        res.recall10 = static_cast<double>(total_hits) / (nq_d * static_cast<double>(k));
        res.qps = (total_wall_ms > 0.0) ? (1000.0 * nq_d / total_wall_ms) : 0.0;
        res.p50_ms = percentile_of(lat_ms, 0.50);
        res.p99_ms = percentile_of(lat_ms, 0.99);
        res.cpu_qps = (total_cpu_ms > 0.0) ? (1000.0 * nq_d / total_cpu_ms) : 0.0;
        res.cpu_p50_ms = percentile_of(cpu_ms, 0.50);
        res.cpu_p99_ms = percentile_of(cpu_ms, 0.99);
        res.cycles_per_query = total_cyc / nq_d;
        res.preemption_ratio = (total_cpu_ms > 0.0) ? (total_wall_ms / total_cpu_ms) : 1.0;
        res.bg_cpu_pct = compute_bg_cpu_pct(sys_t0, sys_t1);
        res.quiescent = (res.bg_cpu_pct <= hcfg.max_bg_load_pct) && (res.preemption_ratio <= 1.05);
        res.lut_us = total_lut_us / nq_d;
        res.mean_reranks = static_cast<double>(total_reranks) / nq_d;
        res.mean_stage2_checks = static_cast<double>(total_stage2) / nq_d;
        res.mean_scanned = static_cast<double>(total_scanned) / nq_d;
        res.mean_align = mean_align_;
        res.mean_align_s2 = mean_align_s2_;
        res.mean_tan = mean_tan_;
        res.code_mb = code_mb_;
        res.stage1_code_mb = stage1_code_mb_;
        res.lb_viols = lb_viols;
        res.lb_checks = lb_checks;
        res.lb_viol_rate = (lb_checks > 0u) ? (static_cast<double>(lb_viols) / static_cast<double>(lb_checks)) : 0.0;
        res.build_s = build_s_;
        return res;
    }

private:
    MethodSpec spec_;
    std::size_t dim_ = 0;
    std::size_t d_rot_ = 0;
    std::size_t d_eff_ = 0;
    std::size_t n_blk24_ = 0;
    std::size_t n_blk24_pad_ = 0;
    std::size_t num_groups_ = 0;
    std::size_t blk_sz_ = 64;
    std::size_t n_clusters_ = 0;
    std::size_t n_pts_ = 0;
    bool is_cosine_ = true;
    Rotator rot_;
    std::vector<float> e8q_storage_;
    SphereScanCodebookView cb_view_{};

    const float* raw_base_ = nullptr;
    std::vector<float> centroids_raw_;
    std::vector<double> centroid_norm_sq_;
    std::vector<float> centroids_rot_;
    std::vector<ClusterData> clusters_;

    double mean_align_ = 0.0;
    double mean_align_s2_ = 0.0;
    double mean_tan_ = 0.0;
    double code_mb_ = 0.0;
    double stage1_code_mb_ = 0.0;
    double build_s_ = 0.0;
};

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

} // namespace

int main(int argc, char** argv) {
    // Usage:
    //   bench_golay_leech.exe <data_dir> <N> <D> <n_clusters> <N_q> <gt_k> <is_cosine:1|0> <out_json>
    //                         [--rounds R] [--wait-quiescent S] [--max-bg-load P] [--verify-lb-pairs M]
    HarnessConfig hcfg{};
    bool v31_suite = false;
    double delta_opt = 1e-3;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) hcfg.rounds = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--wait-quiescent" && i + 1 < argc) hcfg.wait_quiescent_s = std::stod(argv[++i]);
        else if (arg == "--max-bg-load" && i + 1 < argc) hcfg.max_bg_load_pct = std::stod(argv[++i]);
        else if (arg == "--verify-lb-pairs" && i + 1 < argc) hcfg.verify_lb_pairs = std::stoull(argv[++i]);
        else if (arg == "--delta" && i + 1 < argc) delta_opt = std::stod(argv[++i]);
        else if (arg == "--v31-suite") v31_suite = true;
        else if (arg == "--no-interleaved") hcfg.interleaved = false;
        else pos.push_back(arg);
    }
    if (pos.size() < 8u) {
        std::fprintf(stderr,
            "Usage: %s <data_dir> <N> <D> <n_clusters> <N_q> <gt_k> <is_cosine> <out_json> [opts]\n",
            argv[0]);
        return 1;
    }

    hcfg.actual_pinned_core = apply_thread_pinning(hcfg.pin_core);
    hcfg.actual_high_priority = apply_high_priority(hcfg.high_priority);
    const double init_bg = wait_for_quiescence(hcfg.wait_quiescent_s, hcfg.max_bg_load_pct);
    hcfg.cycles_per_ms = calibrate_core_cycles_per_ms();

    const std::string data_dir = pos[0];
    const std::size_t N = std::stoull(pos[1]);
    const std::size_t D = std::stoull(pos[2]);
    const std::size_t n_clusters = std::stoull(pos[3]);
    const std::size_t N_q = std::stoull(pos[4]);
    const std::size_t gt_k = std::stoull(pos[5]);
    const bool is_cosine = (std::stoi(pos[6]) != 0);
    const std::string out_json = pos[7];

    std::printf("Loading %s (N=%zu, D=%zu, K=%zu, Nq=%zu, cosine=%d, backend=%.*s/%.*s, core=%d, cal=%.2f GHz, bg=%.1f%%)...\n",
        data_dir.c_str(), N, D, n_clusters, N_q, (int)is_cosine,
        (int)active_simd_backend().size(), active_simd_backend().data(),
        (int)active_golay_simd_backend().size(), active_golay_simd_backend().data(),
        hcfg.actual_pinned_core, hcfg.cycles_per_ms / 1e6, init_bg);
    std::fflush(stdout);

    const auto base = read_bin<float>(data_dir + "\\base.f32", N * D);
    const auto centroids = read_bin<float>(data_dir + "\\centroids.f32", n_clusters * D);
    const auto assign = read_bin<std::uint32_t>(data_dir + "\\assign.u32", N);
    const auto queries = read_bin<float>(data_dir + "\\query.f32", N_q * D);
    const auto gt = read_bin<std::uint32_t>(data_dir + "\\gt.u32", N_q * gt_k);

    std::vector<MethodSpec> specs;
    if (v31_suite) {
        specs = {
            {"Cone-RaBitQ-1b", MethodFamily::RaBitQ1b, {}, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"ExRaBitQ-2.0b", MethodFamily::ExRaBitQ2b, {}, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"E8Q-FS-1.0b", MethodFamily::E8QFS, {}, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"GFNI-Leech-Shape3-0.75b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::LeechShape3_075b, false},
            {"GFNI-2xGolay-1.00b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::TwoGolay_100b, false},
            {"Progressive-GFNI-2xGolay", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::ProgressiveTwoGolay, false},
            {"GFNI-3xGolay-1.50b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::ThreeGolay_150b, false},
            {"GFNI-4xGolay-2.00b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::FourGolay_200b, false},
            {"Progressive-GFNI-3xGolay", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::ProgressiveThreeGolay, false},
            {"Progressive-GFNI-4xGolay", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::ProgressiveFourGolay, false},
        };
    } else {
        specs = {
            {"Cone-RaBitQ-1b", MethodFamily::RaBitQ1b, {}, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"SphereScan-8D-Lloyd-1.0b", MethodFamily::SphereScan, SphereScanPreset::D8_Lloyd, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"SphereScan-12D-Lloyd-0.67b", MethodFamily::SphereScan, SphereScanPreset::D12_Lloyd, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"SphereScan-16D-NR16-0.50b", MethodFamily::SphereScan, SphereScanPreset::D16_NR16, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"SphereScan-24D-Lloyd-0.33b", MethodFamily::SphereScan, SphereScanPreset::D24_Lloyd, SphereScanLutPrecision::Signed7Bit, {}, false},
            {"GFNI-Golay-[24,8,8]-0.33b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::GolayG8_033b, false},
            {"GFNI-Golay-G24-0.50b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::GolayG24_050b, false},
            {"GFNI-Leech-Shape3-0.75b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::LeechShape3_075b, false},
            {"GFNI-2xGolay-1.00b", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::TwoGolay_100b, false},
            {"Progressive-GFNI-2xGolay", MethodFamily::GolayLeech, {}, {}, GolayLeechPreset::ProgressiveTwoGolay, false},
        };
    }

    const std::vector<std::size_t> nprobes = (n_clusters <= 512u)
                                                 ? std::vector<std::size_t>{16u, 32u, 64u}
                                                 : std::vector<std::size_t>{32u, 64u, 128u};
    const double delta = delta_opt;

    // Build all indices upfront (8 threads each) for fair symmetric interleaved timing!
    std::vector<std::unique_ptr<UnifiedV3IvfIndex>> indices;
    indices.reserve(specs.size());
    for (const auto& sp : specs) {
        auto idx = std::make_unique<UnifiedV3IvfIndex>(sp, D, n_clusters, is_cosine);
        idx->build(base.data(), N, centroids.data(), assign.data());
        indices.push_back(std::move(idx));
    }

    std::printf("\n=== CONE-RABITQ v3.0.0 INTERLEAVED IVF BENCHMARK (delta=%.0e, median-of-%d) ===\n",
        delta, hcfg.rounds);
    std::printf("%-28s | np  | R@10   |    QPS  | cpuQPS  | P50ms | P99ms | LUTus | Stg2  | Reranks | E[a]   | S1MB/TotMB | LBviol | BG%%\n", "Method");
    std::printf("%s\n", std::string(150, '-').c_str());

    std::vector<std::vector<std::vector<IvfResult>>> grid(
        specs.size(), std::vector<std::vector<IvfResult>>(nprobes.size()));

    for (std::size_t mi = 0; mi < specs.size(); ++mi) {
        (void)indices[mi]->evaluate(queries.data(), std::min<std::size_t>(N_q, 32u), gt.data(), gt_k, 10u, nprobes.front(), delta, hcfg, false);
    }
    for (int rd = 0; rd < hcfg.rounds; ++rd) {
        for (std::size_t ni = 0; ni < nprobes.size(); ++ni) {
            for (std::size_t mi = 0; mi < specs.size(); ++mi) {
                const std::size_t m_ord = (rd % 2 == 0) ? mi : (specs.size() - 1u - mi);
                grid[m_ord][ni].push_back(
                    indices[m_ord]->evaluate(queries.data(), N_q, gt.data(), gt_k, 10u, nprobes[ni], delta, hcfg, false));
            }
        }
    }

    std::vector<IvfResult> ivf_results;
    for (std::size_t mi = 0; mi < specs.size(); ++mi) {
        for (std::size_t ni = 0; ni < nprobes.size(); ++ni) {
            IvfResult med = reduce_ivf_rounds(grid[mi][ni], hcfg);
            IvfResult diag = indices[mi]->evaluate(
                queries.data(), N_q, gt.data(), gt_k, 10u, nprobes[ni], delta, hcfg, true, hcfg.verify_lb_pairs);
            med.lb_viol_rate = diag.lb_viol_rate;
            med.lb_checks = diag.lb_checks;
            med.lb_viols = diag.lb_viols;
            ivf_results.push_back(med);
            std::printf("%-28s | %3zu | %.4f | %7.1f | %7.1f | %5.2f | %5.2f | %5.1f | %5.1f | %7.1f | %.4f | %5.1f/%5.1f | %.4f | %4.1f\n",
                med.method.c_str(), med.nprobe, med.recall10, med.qps, med.cpu_qps,
                med.p50_ms, med.p99_ms, med.lut_us, med.mean_stage2_checks, med.mean_reranks,
                med.mean_align_s2, med.stage1_code_mb, med.code_mb, med.lb_viol_rate, med.bg_cpu_pct);
            std::fflush(stdout);
        }
    }

    std::string safe_dir = data_dir;
    std::replace(safe_dir.begin(), safe_dir.end(), '\\', '/');
    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n  \"dataset\": \"" << safe_dir << "\",\n  \"N\": " << N << ",\n  \"D\": " << D
        << ",\n  \"n_clusters\": " << n_clusters << ",\n  \"N_q\": " << N_q
        << ",\n  \"metric\": \"" << (is_cosine ? "cosine" : "l2") << "\""
        << ",\n  \"harness\": {\"backend\":\"" << active_simd_backend()
        << "\",\"golay_backend\":\"" << active_golay_simd_backend()
        << "\",\"pinned_core\":" << hcfg.actual_pinned_core
        << ",\"high_priority\":" << (hcfg.actual_high_priority ? "true" : "false")
        << ",\"interleaved\":" << (hcfg.interleaved ? "true" : "false")
        << ",\"rounds\":" << hcfg.rounds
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
            << ",\"lut_us\":" << r.lut_us
            << ",\"mean_stage2_checks\":" << r.mean_stage2_checks
            << ",\"mean_reranks\":" << r.mean_reranks
            << ",\"mean_scanned\":" << r.mean_scanned
            << ",\"mean_align\":" << r.mean_align
            << ",\"mean_align_s2\":" << r.mean_align_s2
            << ",\"mean_tan\":" << r.mean_tan
            << ",\"stage1_code_mb\":" << r.stage1_code_mb
            << ",\"code_mb\":" << r.code_mb
            << ",\"build_s\":" << r.build_s
            << ",\"lb_viol_rate\":" << r.lb_viol_rate << "}"
            << (i + 1u < ivf_results.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    std::printf("\nWrote %s\n", out_json.c_str());
    return 0;
}
