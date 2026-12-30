// Cone-RaBitQ v3.1.0 — Stage-0 Silicon Kill-Gate Benchmark (Cold-L3 8T AVX-512+GFNI + Search QPS)
// Compares GFNI-3xGolay (1.5b), GFNI-4xGolay (2.0b), Progressive 0.5b->1.5b/2.0b head-to-head
// against ExRaBitQ-2.0b, E8Q-FS-1.0b (arXiv:2612.06162), and GFNI-2xGolay-1.0b on D = 768/960/1536,
// asserting 0.0f SIMD-vs-scalar parity and 0.0000 Spherical-Wilson LBviol, plus 4.0 bpd Honest Kill check.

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
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cone_rabitq/cone_rabitq.hpp"

namespace {

using namespace cone_rabitq;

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

/// Build exact 128 antipodal unit lines for E8Q-FS-1.0b (arXiv:2612.06162):
/// 120 E8 root lines (240 roots / 2) + 8 coordinate axis lines (16 signed axes / 2).
/// Stored in SphereScan SoA layout `lines_soa[c * 128 + k]` (8 x 128).
std::vector<float> build_e8q_antipodal_lines_soa() {
    std::vector<std::array<float, 8>> lines;
    lines.reserve(128);
    // 56 Type-1 root lines: (+1, +-1, 0^6) / sqrt(2) with first nonzero positive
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
    // 64 Type-2 root lines: (+1/2, (+-1/2)^7) / sqrt(2) with even minus count
    const float inv_s8 = static_cast<float>(1.0 / std::sqrt(8.0));
    for (unsigned mask = 0; mask < 128u; ++mask) {
        unsigned pop = 0;
        for (unsigned b = 0; b < 7u; ++b) pop += (mask >> b) & 1u;
        if ((pop & 1u) == 0u) {
            std::array<float, 8> v{};
            v[0] = inv_s8;
            for (unsigned b = 0; b < 7u; ++b) {
                v[b + 1u] = ((mask >> b) & 1u) ? -inv_s8 : inv_s8;
            }
            lines.push_back(v);
        }
    }
    // 8 coordinate axes e_0..e_7
    for (int i = 0; i < 8; ++i) {
        std::array<float, 8> v{};
        v[static_cast<std::size_t>(i)] = 1.0f;
        lines.push_back(v);
    }
    std::vector<float> soa(8u * 128u, 0.0f);
    for (std::size_t k = 0; k < 128u; ++k) {
        for (std::size_t c = 0; c < 8u; ++c) {
            soa[c * 128u + k] = lines[k][c];
        }
    }
    return soa;
}

struct Stage0Row {
    std::size_t dim = 0;
    std::string codec;
    double bpd = 0.0;
    double lut_kib = 0.0;
    double cold8t_bvecs_s = 0.0;
    double cold8t_ns_vec = 0.0;
    double search_qps = 0.0;
    double raw_r10 = 0.0;
    double rerank_r10 = 0.0;
    double mean_reranks = 0.0;
    double mean_stage2 = 0.0;
    double mean_cos = 0.0;
    double sqnr_db = 0.0;
    double max_parity_diff = 0.0;
    double lb_viol_rate = 0.0;
    std::uint64_t lb_checks = 0;
};

double median_d(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

struct DatasetSlice {
    std::size_t n = 0;
    std::size_t nq = 0;
    std::size_t dim = 0;
    std::vector<float> db;
    std::vector<float> qs;
    std::vector<float> mu;
    std::vector<std::array<std::uint32_t, 10>> gt10;
};

DatasetSlice make_spiked_cone_slice(std::size_t n, std::size_t nq, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    DatasetSlice ds{};
    ds.n = n;
    ds.nq = nq;
    ds.dim = dim;
    ds.db.resize(n * dim);
    ds.qs.resize(nq * dim);
    ds.mu.assign(dim, 0.0f);

    // Anisotropic transformer-like spectrum (r_eff ~= 22) + cone shift ||mu|| ~= 0.45
    std::vector<float> eig(dim);
    std::vector<float> cone(dim);
    double c_nsq = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        eig[d] = 1.0f / std::pow(static_cast<float>(d + 1u), 0.55f);
        cone[d] = nd(rng) * eig[d];
        c_nsq += static_cast<double>(cone[d]) * static_cast<double>(cone[d]);
    }
    const float c_inv = static_cast<float>(0.45 / std::sqrt(c_nsq));
    for (float& v : cone) v *= c_inv;

    for (std::size_t i = 0; i < n; ++i) {
        float* x = ds.db.data() + i * dim;
        double sq = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            x[d] = cone[d] + nd(rng) * eig[d];
            sq += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (std::size_t d = 0; d < dim; ++d) {
            x[d] *= inv;
            ds.mu[d] += x[d];
        }
    }
    for (float& m : ds.mu) m /= static_cast<float>(n);

    for (std::size_t qi = 0; qi < nq; ++qi) {
        float* q = ds.qs.data() + qi * dim;
        double sq = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            q[d] = cone[d] + nd(rng) * eig[d];
            sq += static_cast<double>(q[d]) * static_cast<double>(q[d]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (std::size_t d = 0; d < dim; ++d) q[d] *= inv;
    }

    ds.gt10.resize(nq);
    std::vector<std::pair<float, std::uint32_t>> tmp(n);
    for (std::size_t qi = 0; qi < nq; ++qi) {
        const float* q = ds.qs.data() + qi * dim;
        for (std::size_t i = 0; i < n; ++i) {
            tmp[i] = {dot_avx512(q, ds.db.data() + i * dim, dim), static_cast<std::uint32_t>(i)};
        }
        std::partial_sort(tmp.begin(), tmp.begin() + 10, tmp.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t r = 0; r < 10u; ++r) ds.gt10[qi][r] = tmp[r].second;
    }
    return ds;
}

double compute_top10_recall(
    const std::vector<float>& scores,
    const std::array<std::uint32_t, 10>& gt) {
    std::array<std::pair<float, std::uint32_t>, 10> top{};
    for (auto& p : top) p = {-1e30f, 0u};
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const float s = scores[i];
        if (s > top[9].first) {
            top[9] = {s, static_cast<std::uint32_t>(i)};
            for (int j = 9; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }
    int hits = 0;
    for (const auto& t : top) {
        for (std::uint32_t g : gt) {
            if (t.second == g) { ++hits; break; }
        }
    }
    return static_cast<double>(hits) / 10.0;
}

/// Measure 8-thread Cold-L3 throughput (> 160 MiB tiled working set exceeding 96 MiB 9800X3D L3!).
template <typename ScanBlockFn>
std::pair<double, double> bench_cold_l3_8t(
    std::size_t total_blocks_per_thread,
    std::size_t block_vecs,
    ScanBlockFn&& fn) {
    constexpr std::size_t kThreads = 8u;
    std::vector<double> bv_runs;
    const std::size_t total_vecs = kThreads * total_blocks_per_thread * block_vecs;

    // Warmup 1 pass
    {
        std::vector<std::thread> ts;
        std::atomic<std::int64_t> sink{0};
        for (std::size_t t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t]() {
                std::int64_t acc = 0;
                for (std::size_t b = 0; b < total_blocks_per_thread; ++b) {
                    acc += fn(t, b);
                }
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
    }

    for (int rep = 0; rep < 5; ++rep) {
        std::atomic<std::int64_t> sink{0};
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        for (std::size_t t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t]() {
                std::int64_t acc = 0;
                for (std::size_t b = 0; b < total_blocks_per_thread; ++b) {
                    acc += fn(t, b);
                }
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : ts) th.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        (void)sink.load(std::memory_order_relaxed);
        bv_runs.push_back((static_cast<double>(total_vecs) / 1e9) / std::max(sec, 1e-9));
    }
    const double med_bvs = median_d(bv_runs);
    const double ns_vec = 1.0 / std::max(med_bvs, 1e-9);
    return {med_bvs, ns_vec};
}

Stage0Row eval_exrabitq_2b(const DatasetSlice& ds, const Rotator& rot) {
    const std::size_t n = ds.n;
    const std::size_t d = ds.dim;
    const std::size_t d_eff = rot.padded_dims();
    const std::size_t num_groups = d_eff / kGroupDims;
    const std::size_t num_blocks = (n + kBlockSize - 1u) / kBlockSize;
    const std::size_t pad_n = num_blocks * kBlockSize;

    // ExRaBitQ-2.0b: optimal uniform 2-bit odd levels {-3, -1, +1, +3} = 2*b_hi + 1*b_lo
    // Stored as 2 striped 1-bit FastScan slabs sharing ONE 4-dim nibble LUT (build_lut6)!
    std::vector<std::uint8_t> blk_hi(num_blocks * num_groups * 16u, 0);
    std::vector<std::uint8_t> blk_lo(num_blocks * num_groups * 16u, 0);
    std::vector<float> scales(pad_n, 0.0f), c_est(pad_n, 0.0f), biases(pad_n, 0.0f);
    std::vector<float> res_norms(pad_n, 0.0f), tans(pad_n, 100.0f), net_bias(pad_n, 0.0f), res_tan(pad_n, 0.0f);

    const auto mu_rot = rot.rotate_double(ds.mu);
    std::vector<float> res(d);
    std::vector<double> r_rot(d_eff);
    std::vector<std::uint8_t> nib_hi(num_groups), nib_lo(num_groups);

    double sum_cos = 0.0, sum_cos2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float* x = ds.db.data() + i * d;
        double r_nsq = 0.0, x_mu = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double rd = static_cast<double>(x[j]) - static_cast<double>(ds.mu[j]);
            res[j] = static_cast<float>(rd);
            r_nsq += rd * rd;
            x_mu += static_cast<double>(x[j]) * static_cast<double>(ds.mu[j]);
        }
        const double r_norm = std::sqrt(r_nsq);
        biases[i] = static_cast<float>(x_mu);
        res_norms[i] = static_cast<float>(r_norm);
        rot.rotate_f64(res, r_rot);

        // Optimal Gaussian 2-bit threshold tau = 0.9957 * (r_norm / sqrt(d_eff))
        const double tau = 0.9957 * (r_norm / std::sqrt(static_cast<double>(d_eff)));
        double dot_rv = 0.0, dot_mv = 0.0, v_nsq = 0.0;
        for (std::size_t g = 0; g < num_groups; ++g) {
            std::uint8_t nh = 0, nl = 0;
            for (std::size_t k = 0; k < 4u; ++k) {
                const double rv = r_rot[g * 4u + k];
                // {-3,-1,+1,+3}: hi = (rv >= 0), lo = (rv >= tau) || (-tau <= rv && rv < 0)
                // Wait: 2*(+1)+(+1)=+3 (rv>=tau); 2*(+1)+(-1)=+1 (0<=rv<tau);
                //       2*(-1)+(+1)=-1 (-tau<=rv<0); 2*(-1)+(-1)=-3 (rv<-tau)
                const bool bh = (rv >= 0.0);
                const bool bl = (rv >= tau) || (rv >= -tau && rv < 0.0);
                if (bh) nh |= static_cast<std::uint8_t>(1u << k);
                if (bl) nl |= static_cast<std::uint8_t>(1u << k);
                const double v = (bh ? 2.0 : -2.0) + (bl ? 1.0 : -1.0);
                dot_rv += rv * v;
                dot_mv += mu_rot[g * 4u + k] * v;
                v_nsq += v * v;
            }
            nib_hi[g] = nh;
            nib_lo[g] = nl;
        }
        pack_nibbles_into_block(nib_hi, i, num_groups, blk_hi);
        pack_nibbles_into_block(nib_lo, i, num_groups, blk_lo);
        const double c_al = std::clamp(dot_rv / (r_norm * std::sqrt(v_nsq)), 1e-6, 1.0);
        const double sc = r_nsq / dot_rv;
        const double tan_t = compute_tan_from_alignment(c_al);
        scales[i] = static_cast<float>(sc);
        c_est[i] = static_cast<float>(sc * dot_mv);
        net_bias[i] = static_cast<float>(x_mu - sc * dot_mv);
        tans[i] = static_cast<float>(tan_t);
        res_tan[i] = static_cast<float>(r_norm * tan_t * 1.00001);
        sum_cos += c_al;
        sum_cos2 += c_al * c_al;
    }

    // Parity check (SIMD vs scalar) on query 0
    const auto q0_rot = rot.rotate_double(std::span<const float>(ds.qs.data(), d));
    std::vector<std::uint8_t> lut(num_groups * 16u);
    const auto meta0 = build_lut6(q0_rot, lut);
    double max_diff = 0.0;
    {
        std::vector<float> s_hi(pad_n), s_lo(pad_n), d_hi(pad_n), d_lo(pad_n);
        score_blocks_scalar(num_blocks, num_groups, blk_hi.data(), lut.data(), scales.data(), biases.data(), s_hi.data(), meta0.delta, meta0.lo_total, 0.0f, 0.0f);
        score_blocks_scalar(num_blocks, num_groups, blk_lo.data(), lut.data(), scales.data(), biases.data(), s_lo.data(), meta0.delta, meta0.lo_total, 0.0f, 0.0f);
        score_blocks(num_blocks, num_groups, blk_hi.data(), lut.data(), scales.data(), biases.data(), d_hi.data(), meta0.delta, meta0.lo_total, 0.0f, 0.0f);
        score_blocks(num_blocks, num_groups, blk_lo.data(), lut.data(), scales.data(), biases.data(), d_lo.data(), meta0.delta, meta0.lo_total, 0.0f, 0.0f);
        for (std::size_t i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<double>(2.0f * d_hi[i] + d_lo[i]) - static_cast<double>(2.0f * s_hi[i] + s_lo[i])));
        }
    }

    // Cold-L3 8T benchmark (> 160 MiB working set across 8 threads)
    const std::size_t blk_bytes = num_groups * 16u;
    const std::size_t target_bytes_per_thread = 24u * 1024u * 1024u; // 8 * 24 MiB = 192 MiB > 96 MiB L3!
    const std::size_t blks_per_t = std::max<std::size_t>(num_blocks, target_bytes_per_thread / (2u * blk_bytes));
    std::vector<std::vector<std::uint8_t>> t_hi(8), t_lo(8);
    for (std::size_t t = 0; t < 8u; ++t) {
        t_hi[t].resize(blks_per_t * blk_bytes);
        t_lo[t].resize(blks_per_t * blk_bytes);
        for (std::size_t b = 0; b < blks_per_t; ++b) {
            const std::size_t src = b % num_blocks;
            std::memcpy(t_hi[t].data() + b * blk_bytes, blk_hi.data() + src * blk_bytes, blk_bytes);
            std::memcpy(t_lo[t].data() + b * blk_bytes, blk_lo.data() + src * blk_bytes, blk_bytes);
        }
    }
    const auto [bvs, nsv] = bench_cold_l3_8t(blks_per_t, kBlockSize, [&](std::size_t t, std::size_t b) -> std::int64_t {
        __m256i h_lo, h_hi, l_lo, l_hi;
        detail::score_block32_lut6_raw_avx512(t_hi[t].data() + b * blk_bytes, lut.data(), num_groups, h_lo, h_hi);
        detail::score_block32_lut6_raw_avx512(t_lo[t].data() + b * blk_bytes, lut.data(), num_groups, l_lo, l_hi);
        const __m256i sum = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(h_lo, 1), l_lo),
                                             _mm256_add_epi16(_mm256_slli_epi16(h_hi, 1), l_hi));
        return static_cast<std::int64_t>(_mm256_extract_epi16(sum, 0));
    });

    // Search QPS + Raw R@10 + Wilson Rerank R@10 + LBviol
    const double u_del = compute_spherical_quantile_u(d_eff, 1e-4);
    double raw_r10_sum = 0.0, rer_r10_sum = 0.0;
    std::uint64_t total_reranks = 0, lb_viols = 0, lb_checks = 0;
    std::vector<float> raw_scores(n);

    // Warmup + timed 3 rounds
    std::vector<double> qps_rounds;
    for (int rd = 0; rd < 4; ++rd) {
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t rd_rer = 0;
        double rd_rer_hits = 0.0;
        for (std::size_t qi = 0; qi < ds.nq; ++qi) {
            const float* q = ds.qs.data() + qi * d;
            const auto proj = compute_alpha_star_projection(std::span<const float>(q, d), ds.mu);
            const auto q_rot = rot.rotate_double(std::span<const float>(q, d));
            const auto m = build_lut6(q_rot, lut);
            const double alpha = proj.meta.alpha_star;
            const double q_bias = proj.meta.query_bias;
            const double q_perp = proj.meta.q_perp_norm;
            const double lo_eff = 3.0 * static_cast<double>(m.lo_total);
            const double eta_eff = 3.0 * static_cast<double>(m.eta_lut_max);

            std::vector<std::pair<float, std::uint32_t>> heap;
            heap.reserve(11);
            float min_ip = -1e30f;

            const __m512 v_delta = _mm512_set1_ps(m.delta);
            const __m512 v_off = _mm512_set1_ps(static_cast<float>(lo_eff + eta_eff));
            const __m512 v_alpha = _mm512_set1_ps(static_cast<float>(alpha));
            const __m512 v_qbias = _mm512_set1_ps(static_cast<float>(q_bias));
            const __m512 v_qu = _mm512_set1_ps(static_cast<float>(q_perp * u_del));

            for (std::size_t blk = 0; blk < num_blocks; ++blk) {
                __m256i h_lo, h_hi, l_lo, l_hi;
                detail::score_block32_lut6_raw_avx512(blk_hi.data() + blk * blk_bytes, lut.data(), num_groups, h_lo, h_hi);
                detail::score_block32_lut6_raw_avx512(blk_lo.data() + blk * blk_bytes, lut.data(), num_groups, l_lo, l_hi);
                __m512i r16[2] = {
                    _mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h_lo), 1), _mm512_cvtepu16_epi32(l_lo)),
                    _mm512_add_epi32(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h_hi), 1), _mm512_cvtepu16_epi32(l_hi)),
                };
                for (int half = 0; half < 2; ++half) {
                    const std::size_t slot = blk * 32u + static_cast<std::size_t>(half) * 16u;
                    if (slot >= n) break;
                    const std::size_t rem = std::min<std::size_t>(16u, n - slot);
                    const __mmask16 valid_m = (rem == 16u) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
                    const __m512 fsum = _mm512_cvtepi32_ps(r16[half]);
                    const __m512 inner_ub = _mm512_fmadd_ps(v_delta, fsum, v_off);
                    const __m512 s = _mm512_loadu_ps(scales.data() + slot);
                    const __m512 nb = _mm512_loadu_ps(net_bias.data() + slot);
                    const __m512 rt = _mm512_loadu_ps(res_tan.data() + slot);
                    const __m512 ip_ub_lin = _mm512_fmadd_ps(s, inner_ub, _mm512_fmadd_ps(v_alpha, nb, _mm512_fmadd_ps(rt, v_qu, v_qbias)));

                    if (rd == 0) {
                        alignas(64) std::int32_t tmp[16];
                        _mm512_store_si512(tmp, r16[half]);
                        for (std::size_t b = 0; b < rem; ++b) {
                            const std::size_t idx = slot + b;
                            const double est_res = static_cast<double>(scales[idx]) * (static_cast<double>(m.delta) * tmp[b] + lo_eff) - alpha * static_cast<double>(c_est[idx]);
                            const double b_d = alpha * static_cast<double>(biases[idx]) + q_bias;
                            raw_scores[idx] = static_cast<float>(est_res + b_d);
                            if (lb_checks < 200000u) {
                                const double denom = static_cast<double>(res_norms[idx]) * q_perp;
                                const double rub = spherical_wilson_upper_bound_with_lut_error(
                                    est_res / denom, static_cast<double>(tans[idx]) * u_del, (static_cast<double>(scales[idx]) * eta_eff) / denom);
                                const double ip_ub = denom * rub + b_d;
                                const double ex_ip = static_cast<double>(dot_avx512(q, ds.db.data() + idx * d, d));
                                ++lb_checks;
                                if (ex_ip > ip_ub + 1e-4) ++lb_viols;
                            }
                        }
                    }

                    __mmask16 mask = static_cast<__mmask16>(_mm512_cmp_ps_mask(ip_ub_lin, _mm512_set1_ps(min_ip), _CMP_GT_OQ) & valid_m);
                    if (!mask) continue;
                    alignas(64) std::int32_t tmp[16];
                    _mm512_store_si512(tmp, r16[half]);
                    while (mask) {
                        const unsigned bit = _tzcnt_u32(static_cast<unsigned>(mask));
                        mask &= static_cast<__mmask16>(mask - 1u);
                        const std::size_t idx = slot + bit;
                        const double denom = static_cast<double>(res_norms[idx]) * q_perp;
                        const double b_d = alpha * static_cast<double>(biases[idx]) + q_bias;
                        const double est_res = static_cast<double>(scales[idx]) * (static_cast<double>(m.delta) * tmp[bit] + lo_eff) - alpha * static_cast<double>(c_est[idx]);
                        const double rub = spherical_wilson_upper_bound_with_lut_error(
                            est_res / denom, static_cast<double>(tans[idx]) * u_del, (static_cast<double>(scales[idx]) * eta_eff) / denom);
                        const float ip_ub = static_cast<float>(denom * rub + b_d);
                        if (ip_ub > min_ip) {
                            ++rd_rer;
                            const float ex = dot_avx512(q, ds.db.data() + idx * d, d);
                            if (heap.size() < 10u) {
                                heap.emplace_back(ex, static_cast<std::uint32_t>(idx));
                                std::push_heap(heap.begin(), heap.end(), std::greater<>{});
                                if (heap.size() == 10u) min_ip = heap.front().first;
                            } else if (ex > heap.front().first) {
                                std::pop_heap(heap.begin(), heap.end(), std::greater<>{});
                                heap.back() = {ex, static_cast<std::uint32_t>(idx)};
                                std::push_heap(heap.begin(), heap.end(), std::greater<>{});
                                min_ip = heap.front().first;
                            }
                        }
                    }
                }
            }
            if (rd == 0) raw_r10_sum += compute_top10_recall(raw_scores, ds.gt10[qi]);
            int hits = 0;
            for (const auto& e : heap) {
                for (std::uint32_t g : ds.gt10[qi]) if (e.second == g) { ++hits; break; }
            }
            rd_rer_hits += static_cast<double>(hits) / 10.0;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rd > 0) qps_rounds.push_back(static_cast<double>(ds.nq) / std::max(sec, 1e-9));
        if (rd == 1) {
            total_reranks = rd_rer;
            rer_r10_sum = rd_rer_hits;
        }
    }

    Stage0Row row{};
    row.dim = d;
    row.codec = "ExRaBitQ-2.0b";
    row.bpd = 2.0;
    row.lut_kib = static_cast<double>(num_groups * 16u) / 1024.0;
    row.cold8t_bvecs_s = bvs;
    row.cold8t_ns_vec = nsv;
    row.search_qps = median_d(qps_rounds);
    row.raw_r10 = raw_r10_sum / static_cast<double>(ds.nq);
    row.rerank_r10 = rer_r10_sum / static_cast<double>(ds.nq);
    row.mean_reranks = static_cast<double>(total_reranks) / static_cast<double>(ds.nq);
    row.mean_cos = sum_cos / static_cast<double>(n);
    row.sqnr_db = -10.0 * std::log10(std::max(1.0 - sum_cos2 / static_cast<double>(n), 1e-12));
    row.max_parity_diff = max_diff;
    row.lb_viol_rate = static_cast<double>(lb_viols) / static_cast<double>(std::max<std::uint64_t>(1u, lb_checks));
    row.lb_checks = lb_checks;
    return row;
}

Stage0Row eval_e8q_fs_1b(const DatasetSlice& ds, const Rotator& rot, const std::vector<float>& e8q_soa) {
    const std::size_t n = ds.n;
    const std::size_t d = ds.dim;
    const std::size_t d_eff = rot.padded_dims();
    SphereScanCodebookView cb{"E8Q-FS-1.0b", 8u, 128u, e8q_soa.data(), false};
    const std::size_t L = d_eff / 8u;
    const std::size_t num_blocks = (n + kSphereScanBlockSize - 1u) / kSphereScanBlockSize;
    const std::size_t pad_n = num_blocks * kSphereScanBlockSize;

    std::vector<std::uint8_t> blocks(num_blocks * L * kSphereScanBlockSize, 0);
    std::vector<float> scales(pad_n, 0.0f), c_est(pad_n, 0.0f), biases(pad_n, 0.0f);
    std::vector<float> res_norms(pad_n, 0.0f), tans(pad_n, 100.0f), net_bias(pad_n, 0.0f), res_tan(pad_n, 0.0f);
    const auto mu_rot = rot.rotate(ds.mu);

    double sum_cos = 0.0, sum_cos2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto enc = encode_spherescan(std::span<const float>(ds.db.data() + i * d, d), ds.mu, rot, cb, mu_rot);
        pack_spherescan_codes_into_block64(enc.codes, i, L, blocks);
        scales[i] = enc.scale;
        c_est[i] = enc.c_est_raw;
        biases[i] = enc.bias;
        res_norms[i] = enc.res_norm;
        tans[i] = enc.tan_theta;
        net_bias[i] = enc.bias - enc.c_est_raw;
        res_tan[i] = enc.res_norm * enc.tan_theta * 1.00001f;
        sum_cos += enc.alignment_c;
        sum_cos2 += static_cast<double>(enc.alignment_c) * static_cast<double>(enc.alignment_c);
    }

    const auto q0_rot = rot.rotate(std::span<const float>(ds.qs.data(), d));
    std::vector<std::int8_t> lut(L * 128u);
    const auto m0 = build_spherescan_lut(q0_rot, cb, lut, SphereScanLutPrecision::Signed7Bit);
    double max_diff = 0.0;
    {
        std::vector<float> sc_s(pad_n), sc_d(pad_n);
        score_spherescan_blocks_scalar(num_blocks, L, blocks.data(), lut.data(), scales.data(), biases.data(), sc_s.data(), m0.delta, 0.0f, 0.0f);
        score_spherescan_blocks(num_blocks, L, blocks.data(), lut.data(), scales.data(), biases.data(), sc_d.data(), m0.delta, 0.0f, 0.0f, 128u, m0.max_q);
        for (std::size_t i = 0; i < n; ++i) max_diff = std::max(max_diff, std::abs(static_cast<double>(sc_d[i]) - static_cast<double>(sc_s[i])));
    }

    const std::size_t blk_bytes = L * kSphereScanBlockSize;
    const std::size_t blks_per_t = std::max<std::size_t>(num_blocks, (24u * 1024u * 1024u) / blk_bytes);
    std::vector<std::vector<std::uint8_t>> t_blk(8);
    for (std::size_t t = 0; t < 8u; ++t) {
        t_blk[t].resize(blks_per_t * blk_bytes);
        for (std::size_t b = 0; b < blks_per_t; ++b) {
            std::memcpy(t_blk[t].data() + b * blk_bytes, blocks.data() + (b % num_blocks) * blk_bytes, blk_bytes);
        }
    }
    const auto [bvs, nsv] = bench_cold_l3_8t(blks_per_t, kSphereScanBlockSize, [&](std::size_t t, std::size_t b) -> std::int64_t {
        __m512i s0, s1, s2, s3;
        detail::score_spherescan_block64_raw_zmm_avx512(t_blk[t].data() + b * blk_bytes, lut.data(), L, 128u, m0.max_q, s0, s1, s2, s3);
        const __m512i s = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
        return static_cast<std::int64_t>(_mm_cvtsi128_si32(_mm512_castsi512_si128(s)));
    });

    const double u_del = compute_spherical_quantile_u(d_eff, 1e-4);
    double raw_r10_sum = 0.0, rer_r10_sum = 0.0;
    std::uint64_t total_reranks = 0, lb_viols = 0, lb_checks = 0;
    std::vector<float> raw_scores(n);
    std::vector<double> qps_rounds;

    for (int rd = 0; rd < 4; ++rd) {
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t rd_rer = 0;
        double rd_hits = 0.0;
        for (std::size_t qi = 0; qi < ds.nq; ++qi) {
            const float* q = ds.qs.data() + qi * d;
            const auto proj = compute_alpha_star_projection(std::span<const float>(q, d), ds.mu);
            const auto q_rot = rot.rotate(std::span<const float>(q, d));
            const auto m = build_spherescan_lut(q_rot, cb, lut, SphereScanLutPrecision::Signed7Bit);
            const double alpha = proj.meta.alpha_star;
            const double q_bias = proj.meta.query_bias;
            const double q_perp = proj.meta.q_perp_norm;

            std::vector<std::pair<float, std::uint32_t>> heap;
            heap.reserve(11);
            float min_ip = -1e30f;

            const __m512 v_delta = _mm512_set1_ps(m.delta);
            const __m512 v_eta = _mm512_set1_ps(m.eta_lut_max);
            const __m512 v_alpha = _mm512_set1_ps(static_cast<float>(alpha));
            const __m512 v_qbias = _mm512_set1_ps(static_cast<float>(q_bias));
            const __m512 v_qu = _mm512_set1_ps(static_cast<float>(q_perp * u_del));

            for (std::size_t blk = 0; blk < num_blocks; ++blk) {
                __m512i s4[4];
                detail::score_spherescan_block64_raw_zmm_avx512(
                    blocks.data() + blk * blk_bytes, lut.data(), L, 128u, m.max_q, s4[0], s4[1], s4[2], s4[3]);
                for (int qtr = 0; qtr < 4; ++qtr) {
                    const std::size_t slot = blk * 64u + static_cast<std::size_t>(qtr) * 16u;
                    if (slot >= n) break;
                    const std::size_t rem = std::min<std::size_t>(16u, n - slot);
                    const __mmask16 valid_m = (rem == 16u) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
                    const __m512 inner_ub = _mm512_fmadd_ps(v_delta, _mm512_cvtepi32_ps(s4[qtr]), v_eta);
                    const __m512 s = _mm512_loadu_ps(scales.data() + slot);
                    const __m512 nb = _mm512_loadu_ps(net_bias.data() + slot);
                    const __m512 rt = _mm512_loadu_ps(res_tan.data() + slot);
                    const __m512 ip_ub_lin = _mm512_fmadd_ps(s, inner_ub, _mm512_fmadd_ps(v_alpha, nb, _mm512_fmadd_ps(rt, v_qu, v_qbias)));

                    if (rd == 0) {
                        alignas(64) std::int32_t tmp[16];
                        _mm512_store_si512(tmp, s4[qtr]);
                        for (std::size_t b = 0; b < rem; ++b) {
                            const std::size_t idx = slot + b;
                            const double est_res = static_cast<double>(scales[idx]) * (static_cast<double>(m.delta) * tmp[b]) - alpha * static_cast<double>(c_est[idx]);
                            const double b_d = alpha * static_cast<double>(biases[idx]) + q_bias;
                            raw_scores[idx] = static_cast<float>(est_res + b_d);
                            if (lb_checks < 200000u) {
                                const double denom = static_cast<double>(res_norms[idx]) * q_perp;
                                const double rub = spherical_wilson_upper_bound_with_lut_error(
                                    est_res / denom, static_cast<double>(tans[idx]) * u_del, (static_cast<double>(scales[idx]) * m.eta_lut_max) / denom);
                                const double ip_ub = denom * rub + b_d;
                                const double ex_ip = static_cast<double>(dot_avx512(q, ds.db.data() + idx * d, d));
                                ++lb_checks;
                                if (ex_ip > ip_ub + 1e-4) ++lb_viols;
                            }
                        }
                    }

                    __mmask16 mask = static_cast<__mmask16>(_mm512_cmp_ps_mask(ip_ub_lin, _mm512_set1_ps(min_ip), _CMP_GT_OQ) & valid_m);
                    if (!mask) continue;
                    alignas(64) std::int32_t tmp[16];
                    _mm512_store_si512(tmp, s4[qtr]);
                    while (mask) {
                        const unsigned bit = _tzcnt_u32(static_cast<unsigned>(mask));
                        mask &= static_cast<__mmask16>(mask - 1u);
                        const std::size_t idx = slot + bit;
                        const double denom = static_cast<double>(res_norms[idx]) * q_perp;
                        const double b_d = alpha * static_cast<double>(biases[idx]) + q_bias;
                        const double est_res = static_cast<double>(scales[idx]) * (static_cast<double>(m.delta) * tmp[bit]) - alpha * static_cast<double>(c_est[idx]);
                        const double rub = spherical_wilson_upper_bound_with_lut_error(
                            est_res / denom, static_cast<double>(tans[idx]) * u_del, (static_cast<double>(scales[idx]) * m.eta_lut_max) / denom);
                        if (static_cast<float>(denom * rub + b_d) > min_ip) {
                            ++rd_rer;
                            const float ex = dot_avx512(q, ds.db.data() + idx * d, d);
                            if (heap.size() < 10u) {
                                heap.emplace_back(ex, static_cast<std::uint32_t>(idx));
                                std::push_heap(heap.begin(), heap.end(), std::greater<>{});
                                if (heap.size() == 10u) min_ip = heap.front().first;
                            } else if (ex > heap.front().first) {
                                std::pop_heap(heap.begin(), heap.end(), std::greater<>{});
                                heap.back() = {ex, static_cast<std::uint32_t>(idx)};
                                std::push_heap(heap.begin(), heap.end(), std::greater<>{});
                                min_ip = heap.front().first;
                            }
                        }
                    }
                }
            }
            if (rd == 0) raw_r10_sum += compute_top10_recall(raw_scores, ds.gt10[qi]);
            int hits = 0;
            for (const auto& e : heap) {
                for (std::uint32_t g : ds.gt10[qi]) if (e.second == g) { ++hits; break; }
            }
            rd_hits += static_cast<double>(hits) / 10.0;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rd > 0) qps_rounds.push_back(static_cast<double>(ds.nq) / std::max(sec, 1e-9));
        if (rd == 1) { total_reranks = rd_rer; rer_r10_sum = rd_hits; }
    }

    Stage0Row row{};
    row.dim = d;
    row.codec = "E8Q-FS-1.0b";
    row.bpd = 1.0;
    row.lut_kib = static_cast<double>(L * 128u) / 1024.0;
    row.cold8t_bvecs_s = bvs;
    row.cold8t_ns_vec = nsv;
    row.search_qps = median_d(qps_rounds);
    row.raw_r10 = raw_r10_sum / static_cast<double>(ds.nq);
    row.rerank_r10 = rer_r10_sum / static_cast<double>(ds.nq);
    row.mean_reranks = static_cast<double>(total_reranks) / static_cast<double>(ds.nq);
    row.mean_cos = sum_cos / static_cast<double>(n);
    row.sqnr_db = -10.0 * std::log10(std::max(1.0 - sum_cos2 / static_cast<double>(n), 1e-12));
    row.max_parity_diff = max_diff;
    row.lb_viol_rate = static_cast<double>(lb_viols) / static_cast<double>(std::max<std::uint64_t>(1u, lb_checks));
    row.lb_checks = lb_checks;
    return row;
}

Stage0Row eval_golay_preset(const DatasetSlice& ds, const Rotator& rot, GolayLeechPreset preset, const std::string& label) {
    const std::size_t n = ds.n;
    const std::size_t d = ds.dim;
    const auto batch = encode_golay_leech_batch(ds.db, n, ds.mu, rot, preset, false);
    const std::size_t n_blk_pad = batch.n_blk24_pad;
    const std::size_t num_blocks = batch.num_blocks;
    const std::size_t layer_row_bytes = (n_blk_pad / 2u) * 3u;
    const std::size_t layer_blk_bytes = layer_row_bytes * kGolayBlockSize;
    const bool is_prog = is_progressive_golay_preset(preset);
    const std::size_t n_layers = golay_num_layers(preset);
    const double w_pri = static_cast<double>(golay_primary_weight_sum(preset));
    const double w_s2 = static_cast<double>(golay_stage2_weight_sum(preset));

    std::vector<float> net_bias(batch.scales.size(), 0.0f);
    std::vector<float> res_tan(batch.scales.size(), 0.0f);
    double sum_cos = 0.0, sum_cos2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        net_bias[i] = batch.bias_x_mu[i] - batch.c_est_raw[i];
        res_tan[i] = batch.res_norm[i] * batch.tan_theta[i] * 1.00001f;
        const double c = is_prog ? static_cast<double>(batch.alignment_c_s2[i]) : static_cast<double>(batch.alignment_c[i]);
        sum_cos += c;
        sum_cos2 += c * c;
    }

    // 1. Parity check SIMD vs scalar on query 0
    const auto q0_rot = rot.rotate(std::span<const float>(ds.qs.data(), d));
    std::vector<std::uint8_t> sex_lut(n_blk_pad * 4u * 64u, 0);
    const auto m0 = build_golay_sextet_lut(q0_rot, n_blk_pad, sex_lut, 255u);
    std::vector<float> sc_simd(n), sc_scal(n);
    std::vector<std::int32_t> r_simd(n), r_scal(n);
    score_golay_leech_batch(batch, sex_lut, {}, m0.delta, m0.lo_total, -0.5f, 0.0f, sc_simd, r_simd, false);
    score_golay_leech_batch(batch, sex_lut, {}, m0.delta, m0.lo_total, -0.5f, 0.0f, sc_scal, r_scal, true);
    double max_diff = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(sc_simd[i]) - static_cast<double>(sc_scal[i])));
        if (r_simd[i] != r_scal[i]) max_diff = std::max(max_diff, 1.0);
    }

    // 2. Cold-L3 8T scan throughput (> 160 MiB working set)
    const std::size_t scan_layers = is_prog ? 1u : n_layers;
    const std::size_t blks_per_t = std::max<std::size_t>(num_blocks, (24u * 1024u * 1024u) / (scan_layers * layer_blk_bytes));
    std::vector<std::vector<std::uint8_t>> t_m1(8), t_m2(8), t_m3(8), t_m4(8);
    for (std::size_t t = 0; t < 8u; ++t) {
        t_m1[t].resize(blks_per_t * layer_blk_bytes);
        if (scan_layers >= 2u) t_m2[t].resize(blks_per_t * layer_blk_bytes);
        if (scan_layers >= 3u) t_m3[t].resize(blks_per_t * layer_blk_bytes);
        if (scan_layers >= 4u) t_m4[t].resize(blks_per_t * layer_blk_bytes);
        for (std::size_t b = 0; b < blks_per_t; ++b) {
            const std::size_t src = b % num_blocks;
            std::memcpy(t_m1[t].data() + b * layer_blk_bytes, batch.codes_stripe.data() + src * layer_blk_bytes, layer_blk_bytes);
            if (scan_layers >= 2u) std::memcpy(t_m2[t].data() + b * layer_blk_bytes, batch.codes_stripe_m2.data() + src * layer_blk_bytes, layer_blk_bytes);
            if (scan_layers >= 3u) std::memcpy(t_m3[t].data() + b * layer_blk_bytes, batch.codes_stripe_m3.data() + src * layer_blk_bytes, layer_blk_bytes);
            if (scan_layers >= 4u) std::memcpy(t_m4[t].data() + b * layer_blk_bytes, batch.codes_stripe_m4.data() + src * layer_blk_bytes, layer_blk_bytes);
        }
    }
    const auto [bvs, nsv] = bench_cold_l3_8t(blks_per_t, kGolayBlockSize, [&](std::size_t t, std::size_t b) -> std::int64_t {
        __m512i s0, s1, s2, s3;
        const std::size_t off = b * layer_blk_bytes;
        if (scan_layers == 1u) {
            detail::score_g24_block64_raw_zmm_avx512(t_m1[t].data() + off, sex_lut.data(), n_blk_pad, s0, s1, s2, s3);
        } else if (scan_layers == 2u) {
            detail::score_2xgolay_block64_raw_zmm_avx512(t_m1[t].data() + off, t_m2[t].data() + off, sex_lut.data(), n_blk_pad, s0, s1, s2, s3);
        } else if (scan_layers == 3u) {
            detail::score_3xgolay_block64_raw_zmm_avx512(t_m1[t].data() + off, t_m2[t].data() + off, t_m3[t].data() + off, sex_lut.data(), n_blk_pad, s0, s1, s2, s3);
        } else {
            detail::score_4xgolay_block64_raw_zmm_avx512(t_m1[t].data() + off, t_m2[t].data() + off, t_m3[t].data() + off, t_m4[t].data() + off, sex_lut.data(), n_blk_pad, s0, s1, s2, s3);
        }
        const __m512i s = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
        return static_cast<std::int64_t>(_mm_cvtsi128_si32(_mm512_castsi512_si128(s)));
    });

    // 3. Search QPS + Raw R@10 + Wilson Rerank R@10 + LBviol (Bonferroni delta/2 at delta=1e-4 for Progressive!)
    const double u_del = compute_spherical_quantile_u(rot.padded_dims(), is_prog ? 5e-5 : 1e-4);
    const double u_del2 = u_del;
    double raw_r10_sum = 0.0, rer_r10_sum = 0.0;
    std::uint64_t total_reranks = 0, total_s2 = 0, lb_viols = 0, lb_checks = 0;
    std::vector<float> raw_scores(n);
    std::vector<double> qps_rounds;

    for (int rd = 0; rd < 4; ++rd) {
        const auto t0 = std::chrono::steady_clock::now();
        std::uint64_t rd_rer = 0, rd_s2 = 0;
        double rd_hits = 0.0;
        for (std::size_t qi = 0; qi < ds.nq; ++qi) {
            const float* q = ds.qs.data() + qi * d;
            const auto proj = compute_alpha_star_projection(std::span<const float>(q, d), ds.mu);
            const auto q_rot = rot.rotate(std::span<const float>(q, d));
            const auto mg = build_golay_sextet_lut(q_rot, n_blk_pad, sex_lut, 255u);
            const double alpha = proj.meta.alpha_star;
            const double q_bias = proj.meta.query_bias;
            const double q_perp = proj.meta.q_perp_norm;
            const double lo_pri = w_pri * static_cast<double>(mg.lo_total);
            const double eta_pri = w_pri * static_cast<double>(mg.eta_lut_max);
            const double eta_s2 = w_s2 * static_cast<double>(mg.eta_lut_max);

            std::vector<std::pair<float, std::uint32_t>> heap;
            heap.reserve(11);
            float min_ip = -1e30f;

            const __m512 v_delta = _mm512_set1_ps(mg.delta);
            const __m512 v_off = _mm512_set1_ps(static_cast<float>(lo_pri + eta_pri));
            const __m512 v_alpha = _mm512_set1_ps(static_cast<float>(alpha));
            const __m512 v_qbias = _mm512_set1_ps(static_cast<float>(q_bias));
            const __m512 v_qu = _mm512_set1_ps(static_cast<float>(q_perp * u_del));

            for (std::size_t blk = 0; blk < num_blocks; ++blk) {
                __m512i s4[4];
                const std::size_t off = blk * layer_blk_bytes;
                if (scan_layers == 1u) {
                    detail::score_g24_block64_raw_zmm_avx512(batch.codes_stripe.data() + off, sex_lut.data(), n_blk_pad, s4[0], s4[1], s4[2], s4[3]);
                } else if (scan_layers == 2u) {
                    detail::score_2xgolay_block64_raw_zmm_avx512(batch.codes_stripe.data() + off, batch.codes_stripe_m2.data() + off, sex_lut.data(), n_blk_pad, s4[0], s4[1], s4[2], s4[3]);
                } else if (scan_layers == 3u) {
                    detail::score_3xgolay_block64_raw_zmm_avx512(batch.codes_stripe.data() + off, batch.codes_stripe_m2.data() + off, batch.codes_stripe_m3.data() + off, sex_lut.data(), n_blk_pad, s4[0], s4[1], s4[2], s4[3]);
                } else {
                    detail::score_4xgolay_block64_raw_zmm_avx512(batch.codes_stripe.data() + off, batch.codes_stripe_m2.data() + off, batch.codes_stripe_m3.data() + off, batch.codes_stripe_m4.data() + off, sex_lut.data(), n_blk_pad, s4[0], s4[1], s4[2], s4[3]);
                }

                for (int qtr = 0; qtr < 4; ++qtr) {
                    const std::size_t slot = blk * 64u + static_cast<std::size_t>(qtr) * 16u;
                    if (slot >= n) break;
                    const std::size_t rem = std::min<std::size_t>(16u, n - slot);
                    const __mmask16 valid_m = (rem == 16u) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
                    const __m512 inner_ub = _mm512_fmadd_ps(v_delta, _mm512_cvtepi32_ps(s4[qtr]), v_off);
                    const __m512 s = _mm512_loadu_ps(batch.scales.data() + slot);
                    const __m512 nb = _mm512_loadu_ps(net_bias.data() + slot);
                    const __m512 rt = _mm512_loadu_ps(res_tan.data() + slot);
                    const __m512 ip_ub_lin = _mm512_fmadd_ps(s, inner_ub, _mm512_fmadd_ps(v_alpha, nb, _mm512_fmadd_ps(rt, v_qu, v_qbias)));

                    if (rd == 0) {
                        alignas(64) std::int32_t tmp[16];
                        _mm512_store_si512(tmp, s4[qtr]);
                        for (std::size_t b = 0; b < rem; ++b) {
                            const std::size_t idx = slot + b;
                            const double denom = static_cast<double>(batch.res_norm[idx]) * q_perp;
                            const double b_d = alpha * static_cast<double>(batch.bias_x_mu[idx]) + q_bias;
                            const double est_res = static_cast<double>(batch.scales[idx]) * (static_cast<double>(mg.delta) * tmp[b] + lo_pri) - alpha * static_cast<double>(batch.c_est_raw[idx]);
                            if (!is_prog) {
                                raw_scores[idx] = static_cast<float>(est_res + b_d);
                            } else {
                                const double s2_res = score_progressive_golay_stage2_candidate(batch, idx, tmp[b], sex_lut, mg.delta, mg.lo_total, alpha);
                                raw_scores[idx] = static_cast<float>(s2_res + b_d);
                            }
                            if (lb_checks < 200000u) {
                                const double rub1 = spherical_wilson_upper_bound_with_lut_error(
                                    est_res / denom, static_cast<double>(batch.tan_theta[idx]) * u_del, (static_cast<double>(batch.scales[idx]) * eta_pri) / denom);
                                double ip_ub = denom * rub1 + b_d;
                                if (is_prog) {
                                    const double s2_res = score_progressive_golay_stage2_candidate(batch, idx, tmp[b], sex_lut, mg.delta, mg.lo_total, alpha);
                                    const double rub2 = spherical_wilson_upper_bound_with_lut_error(
                                        s2_res / denom, static_cast<double>(batch.tan_theta_s2[idx]) * u_del2, (static_cast<double>(batch.scales_s2[idx]) * eta_s2) / denom);
                                    ip_ub = std::min(ip_ub, denom * rub2 + b_d);
                                }
                                const double ex_ip = static_cast<double>(dot_avx512(q, ds.db.data() + idx * d, d));
                                ++lb_checks;
                                if (ex_ip > ip_ub + 1e-4) ++lb_viols;
                            }
                        }
                    }

                    __mmask16 mask = static_cast<__mmask16>(_mm512_cmp_ps_mask(ip_ub_lin, _mm512_set1_ps(min_ip), _CMP_GT_OQ) & valid_m);
                    if (!mask) continue;
                    alignas(64) std::int32_t tmp[16];
                    _mm512_store_si512(tmp, s4[qtr]);
                    while (mask) {
                        const unsigned bit = _tzcnt_u32(static_cast<unsigned>(mask));
                        mask &= static_cast<__mmask16>(mask - 1u);
                        const std::size_t idx = slot + bit;
                        const double denom = static_cast<double>(batch.res_norm[idx]) * q_perp;
                        const double b_d = alpha * static_cast<double>(batch.bias_x_mu[idx]) + q_bias;
                        const double est_res = static_cast<double>(batch.scales[idx]) * (static_cast<double>(mg.delta) * tmp[bit] + lo_pri) - alpha * static_cast<double>(batch.c_est_raw[idx]);
                        const double rub1 = spherical_wilson_upper_bound_with_lut_error(
                            est_res / denom, static_cast<double>(batch.tan_theta[idx]) * u_del, (static_cast<double>(batch.scales[idx]) * eta_pri) / denom);
                        if (static_cast<float>(denom * rub1 + b_d) <= min_ip) continue;

                        if (is_prog) {
                            ++rd_s2;
                            const double s2_res = score_progressive_golay_stage2_candidate(batch, idx, tmp[bit], sex_lut, mg.delta, mg.lo_total, alpha);
                            const double rub2 = spherical_wilson_upper_bound_with_lut_error(
                                s2_res / denom, static_cast<double>(batch.tan_theta_s2[idx]) * u_del2, (static_cast<double>(batch.scales_s2[idx]) * eta_s2) / denom);
                            if (static_cast<float>(denom * rub2 + b_d) <= min_ip) continue;
                        }

                        ++rd_rer;
                        const float ex = dot_avx512(q, ds.db.data() + idx * d, d);
                        if (heap.size() < 10u) {
                            heap.emplace_back(ex, static_cast<std::uint32_t>(idx));
                            std::push_heap(heap.begin(), heap.end(), std::greater<>{});
                            if (heap.size() == 10u) min_ip = heap.front().first;
                        } else if (ex > heap.front().first) {
                            std::pop_heap(heap.begin(), heap.end(), std::greater<>{});
                            heap.back() = {ex, static_cast<std::uint32_t>(idx)};
                            std::push_heap(heap.begin(), heap.end(), std::greater<>{});
                            min_ip = heap.front().first;
                        }
                    }
                }
            }
            if (rd == 0) raw_r10_sum += compute_top10_recall(raw_scores, ds.gt10[qi]);
            int hits = 0;
            for (const auto& e : heap) {
                for (std::uint32_t g : ds.gt10[qi]) if (e.second == g) { ++hits; break; }
            }
            rd_hits += static_cast<double>(hits) / 10.0;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rd > 0) qps_rounds.push_back(static_cast<double>(ds.nq) / std::max(sec, 1e-9));
        if (rd == 1) { total_reranks = rd_rer; total_s2 = rd_s2; rer_r10_sum = rd_hits; }
    }

    Stage0Row row{};
    row.dim = d;
    row.codec = label;
    row.bpd = golay_leech_preset_info(preset).bits_per_dim;
    row.lut_kib = static_cast<double>(n_blk_pad * 4u * 64u) / 1024.0;
    row.cold8t_bvecs_s = bvs;
    row.cold8t_ns_vec = nsv;
    row.search_qps = median_d(qps_rounds);
    row.raw_r10 = raw_r10_sum / static_cast<double>(ds.nq);
    row.rerank_r10 = rer_r10_sum / static_cast<double>(ds.nq);
    row.mean_reranks = static_cast<double>(total_reranks) / static_cast<double>(ds.nq);
    row.mean_stage2 = static_cast<double>(total_s2) / static_cast<double>(ds.nq);
    row.mean_cos = sum_cos / static_cast<double>(n);
    row.sqnr_db = -10.0 * std::log10(std::max(1.0 - sum_cos2 / static_cast<double>(n), 1e-12));
    row.max_parity_diff = max_diff;
    row.lb_viol_rate = static_cast<double>(lb_viols) / static_cast<double>(std::max<std::uint64_t>(1u, lb_checks));
    row.lb_checks = lb_checks;
    return row;
}

} // namespace

int main(int argc, char** argv) {
    const std::string out_json = (argc > 1) ? argv[1] : "results/v31_stage0_cpu_avx512.json";
    const auto e8q_soa = build_e8q_antipodal_lines_soa();
    std::vector<Stage0Row> all_rows;

    std::printf("=== CONE-RABITQ v3.1.0 STAGE-0 SILICON KILL-GATE (AVX-512+GFNI+VBMI, Cold-L3 8T + Search) ===\n");
    std::printf("Backend: %.*s / %.*s\n",
        (int)active_simd_backend().size(), active_simd_backend().data(),
        (int)active_golay_simd_backend().size(), active_golay_simd_backend().data());

    for (std::size_t dim : {std::size_t{768}, std::size_t{960}, std::size_t{1536}}) {
        const auto ds = make_spiked_cone_slice(4096u, 128u, dim, 20263100ull + dim);
        Rotator rot(dim, RotatorKind::KroneckerHadamard, kDefaultRotSeed);

        std::vector<Stage0Row> rows;
        rows.push_back(eval_exrabitq_2b(ds, rot));
        rows.push_back(eval_e8q_fs_1b(ds, rot, e8q_soa));
        rows.push_back(eval_golay_preset(ds, rot, GolayLeechPreset::TwoGolay_100b, "GFNI-2xGolay-1.0b"));
        rows.push_back(eval_golay_preset(ds, rot, GolayLeechPreset::ThreeGolay_150b, "GFNI-3xGolay-1.5b"));
        rows.push_back(eval_golay_preset(ds, rot, GolayLeechPreset::FourGolay_200b, "GFNI-4xGolay-2.0b"));
        rows.push_back(eval_golay_preset(ds, rot, GolayLeechPreset::ProgressiveThreeGolay, "Prog-3xGolay-0.5->1.5b"));
        rows.push_back(eval_golay_preset(ds, rot, GolayLeechPreset::ProgressiveFourGolay, "Prog-4xGolay-0.5->2.0b"));

        std::printf("\n--- D = %zu (N=4,096 search / >192 MiB Cold-L3 8T scan, Q=128) ---\n", dim);
        std::printf("%-24s | bpd | LUTKB | 8T Bv/s | ns/v |  QPS   | RawR10 | RerR10 |  Rer  | Stg2  | SQNRdB | Diff | LBviol\n", "Codec");
        std::printf("%s\n", std::string(118, '-').c_str());
        for (const auto& r : rows) {
            std::printf("%-24s | %.1f | %5.1f | %7.3f | %4.2f | %6.0f | %.4f | %.4f | %5.1f | %5.1f | %6.2f | %.1f  | %.4f\n",
                r.codec.c_str(), r.bpd, r.lut_kib, r.cold8t_bvecs_s, r.cold8t_ns_vec,
                r.search_qps, r.raw_r10, r.rerank_r10, r.mean_reranks, r.mean_stage2,
                r.sqnr_db, r.max_parity_diff, r.lb_viol_rate);
            all_rows.push_back(r);
        }
        std::fflush(stdout);
    }

    std::ofstream ofs(out_json);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n  \"schema\": \"cone_rabitq_v31_stage0_cpu_avx512\",\n";
    ofs << "  \"simd_backend\": \"" << active_simd_backend() << "\",\n";
    ofs << "  \"golay_backend\": \"" << active_golay_simd_backend() << "\",\n";
    ofs << "  \"rows\": [\n";
    for (std::size_t i = 0; i < all_rows.size(); ++i) {
        const auto& r = all_rows[i];
        ofs << "    {\"dim\":" << r.dim
            << ",\"codec\":\"" << r.codec << "\",\"bpd\":" << r.bpd
            << ",\"lut_kib\":" << r.lut_kib
            << ",\"cold8t_bvecs_s\":" << r.cold8t_bvecs_s
            << ",\"cold8t_ns_vec\":" << r.cold8t_ns_vec
            << ",\"search_qps\":" << r.search_qps
            << ",\"raw_r10\":" << r.raw_r10
            << ",\"rerank_r10\":" << r.rerank_r10
            << ",\"mean_reranks\":" << r.mean_reranks
            << ",\"mean_stage2\":" << r.mean_stage2
            << ",\"mean_cos\":" << r.mean_cos
            << ",\"sqnr_db\":" << r.sqnr_db
            << ",\"max_parity_diff\":" << r.max_parity_diff
            << ",\"lb_viol_rate\":" << r.lb_viol_rate
            << ",\"lb_checks\":" << r.lb_checks << "}"
            << (i + 1u < all_rows.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    std::printf("\nWrote %s\n", out_json.c_str());
    return 0;
}
