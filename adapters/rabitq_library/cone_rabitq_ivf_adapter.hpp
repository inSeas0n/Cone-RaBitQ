#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cone_rabitq/cone_rabitq.hpp"
#include "rabitqlib/core/metric.hpp"
#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/utils/space.hpp"

namespace cone_rabitq::adapters {

/// Evaluation ablation modes sharing the EXACT same RaBitQ-Library clusters, rotator,
/// binary codes, and single shared AVX2/AVX-512 SplitBatchQuery FastScan LUT.
enum class AblationMode : std::uint8_t {
    BaselineOrig1p9 = 0,     ///< Upstream RaBitQ-Library: fixed alpha=1, additive f_error (kConstEpsilon=1.9).
    LinearMatchedDelta = 1,  ///< Fixed alpha=1, additive linear bound calibrated at exact Student-t u_delta.
    SphericalWilsonOnly = 2, ///< Fixed alpha=1 + Theorem 1 Spherical-Wilson quadratic lower bound.
    AlphaStarLinear = 3,     ///< Theorem 2 zero-LUT-rebuild factored alpha* + linear u_delta bound.
    ConeRaBitQFull = 4,      ///< Full Cone-RaBitQ: Theorem 1 (Spherical-Wilson) + Theorem 2 (factored alpha*).
};

inline const char* ablation_mode_name(AblationMode m) noexcept {
    switch (m) {
        case AblationMode::BaselineOrig1p9: return "rabitq_orig_1p9";
        case AblationMode::LinearMatchedDelta: return "rabitq_linear_delta";
        case AblationMode::SphericalWilsonOnly: return "rabitq_wilson_only";
        case AblationMode::AlphaStarLinear: return "rabitq_alpha_star_linear";
        case AblationMode::ConeRaBitQFull: return "cone_rabitq";
    }
    return "unknown";
}

struct QueryMetrics {
    double recall_at_k = 0.0;
    double mean_reranks = 0.0;
    double mean_scanned = 0.0;
    double qps = 0.0;
    double p50_ms = 0.0;
    double p99_ms = 0.0;
    double stage1_rmse_all = 0.0;
    double stage1_rmse_in_cone = 0.0;
    double stage1_rmse_out_of_cone = 0.0;
    double out_of_cone_cluster_frac = 0.0;
    double lb_violation_rate = 0.0;
    std::uint64_t total_reranks = 0;
    std::uint64_t total_scanned = 0;
};

/// Zero-FFI-bias IVF adapter over upstream VectorDB-NTU/RaBitQ-Library.
/// Uses RaBitQ-Library's own FhtKacRotator / RandomOrthogonal rotator, BatchDataMap codes,
/// and AVX2/AVX-512 `split_batch_estdist` FastScan kernel across all 5 ablation modes.
class RaBitQLibraryIvfAdapter {
public:
    RaBitQLibraryIvfAdapter(
        std::size_t dim,
        std::size_t num_clusters,
        rabitqlib::MetricType metric,
        rabitqlib::RotatorType rot_type = rabitqlib::RotatorType::FhtKacRotator,
        std::uint32_t seed = cone_rabitq::kDefaultRotSeed)
        : dim_(dim),
          num_clusters_(num_clusters),
          metric_(metric),
          rot_type_(rot_type),
          seed_(seed) {
        if (dim_ == 0 || num_clusters_ == 0) {
            throw std::invalid_argument("dim and num_clusters must be > 0.");
        }
        padded_dim_ = ((dim_ + 63u) / 64u) * 64u;
        if (padded_dim_ < 64u) padded_dim_ = 64u;
        rotator_.reset(rabitqlib::choose_rotator<float>(dim_, rot_type_, padded_dim_, seed_));
        padded_dim_ = rotator_->size();
    }

    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] std::size_t padded_dim() const noexcept { return padded_dim_; }
    [[nodiscard]] std::size_t num_clusters() const noexcept { return num_clusters_; }

    /// Build cluster storage directly from precomputed centroids [K, dim] and cluster_ids [N].
    void build(
        const float* data,
        std::size_t n_points,
        const float* centroids,
        const std::uint32_t* cluster_ids) {
        raw_data_ = data;
        n_points_ = n_points;
        centroids_raw_.assign(centroids, centroids + num_clusters_ * dim_);
        centroids_rot_.assign(num_clusters_ * padded_dim_, 0.0f);
        centroid_norm_sq_.assign(num_clusters_, 0.0);

        for (std::size_t c = 0; c < num_clusters_; ++c) {
            const float* c_raw = centroids_raw_.data() + c * dim_;
            float* c_rot = centroids_rot_.data() + c * padded_dim_;
            rotator_->rotate(c_raw, c_rot);
            double nsq = 0.0;
            for (std::size_t d = 0; d < padded_dim_; ++d) {
                nsq += static_cast<double>(c_rot[d]) * static_cast<double>(c_rot[d]);
            }
            centroid_norm_sq_[c] = nsq;
        }

        std::vector<std::vector<std::uint32_t>> members(num_clusters_);
        for (std::size_t i = 0; i < n_points_; ++i) {
            const std::uint32_t cid = cluster_ids[i];
            if (cid >= num_clusters_) {
                throw std::invalid_argument("cluster_id out of bounds.");
            }
            members[cid].push_back(static_cast<std::uint32_t>(i));
        }

        clusters_.clear();
        clusters_.resize(num_clusters_);
        const std::size_t b_bytes = rabitqlib::BatchDataMap<float>::data_bytes(padded_dim_);
        const double inv_eps_sqrt =
            std::sqrt(static_cast<double>(padded_dim_ - 1u)) / 1.9;

        std::vector<float> rot_batch(rabitqlib::fastscan::kBatchSize * padded_dim_, 0.0f);
        for (std::size_t c = 0; c < num_clusters_; ++c) {
            auto& cl = clusters_[c];
            cl.ids = std::move(members[c]);
            const std::size_t cnt = cl.ids.size();
            const std::size_t num_batches =
                (cnt + rabitqlib::fastscan::kBatchSize - 1u) / rabitqlib::fastscan::kBatchSize;
            const std::size_t padded_cnt = num_batches * rabitqlib::fastscan::kBatchSize;

            cl.batch_storage.assign(num_batches * b_bytes, 0);
            cl.raw_contiguous.resize(cnt * dim_);
            cl.x_norm_sq.assign(padded_cnt, 0.0f);
            cl.res_norm.assign(padded_cnt, 0.0f);
            cl.bias_x_c.assign(padded_cnt, 0.0f);
            cl.c_est_raw.assign(padded_cnt, 0.0f);
            cl.s_scale.assign(padded_cnt, 0.0f);
            cl.tan1.assign(padded_cnt, 100.0f);

            const float* c_rot = centroids_rot_.data() + c * padded_dim_;
            const double c_nsq = centroid_norm_sq_[c];

            for (std::size_t b = 0; b < num_batches; ++b) {
                const std::size_t start = b * rabitqlib::fastscan::kBatchSize;
                const std::size_t bsz =
                    std::min(rabitqlib::fastscan::kBatchSize, cnt - start);
                for (std::size_t j = 0; j < bsz; ++j) {
                    const std::uint32_t pid = cl.ids[start + j];
                    const float* x_ptr = raw_data_ + static_cast<std::size_t>(pid) * dim_;
                    std::copy_n(x_ptr, dim_, cl.raw_contiguous.data() + (start + j) * dim_);
                    rotator_->rotate(x_ptr, rot_batch.data() + j * padded_dim_);
                }
                char* dst = cl.batch_storage.data() + b * b_bytes;
                rabitqlib::quant::quantize_one_batch<float, false>(
                    rot_batch.data(), c_rot, bsz, padded_dim_, dst, metric_);

                rabitqlib::ConstBatchDataMap<float> bmap(dst, padded_dim_);
                const auto f_add_view = bmap.f_add();
                const auto f_rescale_view = bmap.f_rescale();
                const auto f_error_view = bmap.f_error();

                for (std::size_t j = 0; j < bsz; ++j) {
                    const std::size_t slot = start + j;
                    const float* x_rot = rot_batch.data() + j * padded_dim_;
                    double x_sq = 0.0;
                    double r_sq = 0.0;
                    double x_dot_c = 0.0;
                    for (std::size_t d = 0; d < padded_dim_; ++d) {
                        const double xv = static_cast<double>(x_rot[d]);
                        const double cv = static_cast<double>(c_rot[d]);
                        const double rv = xv - cv;
                        x_sq += xv * xv;
                        r_sq += rv * rv;
                        x_dot_c += xv * cv;
                    }
                    const double r_norm = std::sqrt(r_sq);
                    const double f_add = static_cast<double>(f_add_view[j]);
                    const double f_rescale = static_cast<double>(f_rescale_view[j]);
                    const double f_error = static_cast<double>(f_error_view[j]);

                    cl.x_norm_sq[slot] = static_cast<float>(x_sq);
                    cl.res_norm[slot] = static_cast<float>(r_norm);
                    cl.bias_x_c[slot] = static_cast<float>(x_dot_c);

                    if (metric_ == rabitqlib::METRIC_L2) {
                        // f_add_L2 = ||r||^2 + 2 * s_i * <o_bar, c>
                        // f_rescale_L2 = -2 * s_i
                        // f_error_L2 = 2 * ||r|| * 1.9 * tan1 / sqrt(D - 1)
                        cl.c_est_raw[slot] = static_cast<float>(0.5 * (f_add - r_sq));
                        cl.s_scale[slot] = static_cast<float>(-0.5 * f_rescale);
                        cl.tan1[slot] = (r_norm > 1e-12)
                                            ? static_cast<float>((0.5 * f_error / r_norm) * inv_eps_sqrt)
                                            : 0.0f;
                    } else {
                        // f_add_IP = 1 - <r, c> + s_i * <o_bar, c>
                        // f_rescale_IP = -s_i
                        // f_error_IP = ||r|| * 1.9 * tan1 / sqrt(D - 1)
                        const double r_dot_c = x_dot_c - c_nsq;
                        cl.c_est_raw[slot] = static_cast<float>(f_add - 1.0 + r_dot_c);
                        cl.s_scale[slot] = static_cast<float>(-f_rescale);
                        cl.tan1[slot] = (r_norm > 1e-12)
                                            ? static_cast<float>((f_error / r_norm) * inv_eps_sqrt)
                                            : 0.0f;
                    }
                }
            }
        }
    }

    /// Evaluate one ablation mode across a batch of queries, returning QPS, recall,
    /// exact reranks, Stage-1 RMSE (in-cone vs out-of-cone), and LB violation rate.
    [[nodiscard]] QueryMetrics evaluate(
        const float* queries,
        std::size_t n_queries,
        const std::uint32_t* gt_ids,
        std::size_t gt_stride,
        std::size_t k,
        std::size_t nprobe,
        AblationMode mode,
        double delta = 1e-3,
        bool measure_stage1_diagnostics = true,
        bool use_hacc = false) const {
        const std::size_t eff_nprobe = std::min(nprobe, num_clusters_);
        const double u_delta = cone_rabitq::compute_spherical_quantile_u(padded_dim_, delta);
        const std::size_t b_bytes = rabitqlib::BatchDataMap<float>::data_bytes(padded_dim_);

        std::vector<float> q_rot(padded_dim_, 0.0f);
        std::vector<std::pair<float, std::uint32_t>> probe_list(num_clusters_);

        std::vector<double> latencies_ms;
        latencies_ms.reserve(n_queries);

        std::uint64_t total_hits = 0;
        std::uint64_t total_reranks = 0;
        std::uint64_t total_scanned = 0;
        double sum_sq_err_all = 0.0;
        std::uint64_t cnt_err_all = 0;
        double sum_sq_err_in = 0.0;
        std::uint64_t cnt_err_in = 0;
        double sum_sq_err_out = 0.0;
        std::uint64_t cnt_err_out = 0;
        std::uint64_t out_of_cone_clusters = 0;
        std::uint64_t total_probed_clusters = 0;
        std::uint64_t lb_violations = 0;
        std::uint64_t lb_checks = 0;

        // Top-k max-heap (largest distance on top).
        using HeapEntry = std::pair<float, std::uint32_t>;
        std::vector<HeapEntry> heap_buf;
        heap_buf.reserve(k + 1u);

        std::array<float, rabitqlib::fastscan::kBatchSize> est_dists{};
        std::array<float, rabitqlib::fastscan::kBatchSize> lower_bounds{};
        std::array<float, rabitqlib::fastscan::kBatchSize> ip_x0_qr{};

        // Warmup 1 query outside timing
        for (std::size_t qi = 0; qi < n_queries; ++qi) {
            const float* q_raw = queries + qi * dim_;
            const auto t0 = std::chrono::steady_clock::now();

            rotator_->rotate(q_raw, q_rot.data());
            double q_norm_sq = 0.0;
            for (std::size_t d = 0; d < padded_dim_; ++d) {
                q_norm_sq += static_cast<double>(q_rot[d]) * static_cast<double>(q_rot[d]);
            }

            // Route top-nprobe clusters identically for all modes.
            for (std::size_t c = 0; c < num_clusters_; ++c) {
                const float* c_rot = centroids_rot_.data() + c * padded_dim_;
                float score = 0.0f;
                if (metric_ == rabitqlib::METRIC_L2) {
                    score = rabitqlib::euclidean_sqr(q_rot.data(), c_rot, padded_dim_);
                } else {
                    score = 1.0f - rabitqlib::dot_product<float>(q_rot.data(), c_rot, padded_dim_);
                }
                probe_list[c] = {score, static_cast<std::uint32_t>(c)};
            }
            std::partial_sort(
                probe_list.begin(),
                probe_list.begin() + static_cast<std::ptrdiff_t>(eff_nprobe),
                probe_list.end());

            // Build ONE single shared RaBitQ-Library SplitBatchQuery LUT for ALL nprobe clusters!
            rabitqlib::SplitBatchQuery<float> query_wrapper(
                q_rot.data(), padded_dim_, 0, metric_, use_hacc);
            const float g_k1xsumq = query_wrapper.g_k1xsumq();

            heap_buf.clear();
            auto push_heap = [&](float d_val, std::uint32_t pid) {
                if (heap_buf.size() < k) {
                    heap_buf.emplace_back(d_val, pid);
                    std::push_heap(heap_buf.begin(), heap_buf.end());
                } else if (d_val < heap_buf.front().first) {
                    std::pop_heap(heap_buf.begin(), heap_buf.end());
                    heap_buf.back() = {d_val, pid};
                    std::push_heap(heap_buf.begin(), heap_buf.end());
                }
            };
            float dist_k = std::numeric_limits<float>::max();

            for (std::size_t p = 0; p < eff_nprobe; ++p) {
                const std::uint32_t cid = probe_list[p].second;
                const auto& cl = clusters_[cid];
                const std::size_t cnt = cl.ids.size();
                if (cnt == 0) continue;

                const float* c_rot = centroids_rot_.data() + static_cast<std::size_t>(cid) * padded_dim_;
                const double c_nsq = centroid_norm_sq_[cid];
                const double q_dot_c = static_cast<double>(
                    rabitqlib::dot_product<float>(q_rot.data(), c_rot, padded_dim_));
                const double q_minus_c_sq = std::max(0.0, q_norm_sq - 2.0 * q_dot_c + c_nsq);
                const double q_minus_c_norm = std::sqrt(q_minus_c_sq);

                const bool use_alpha_star =
                    (mode == AblationMode::AlphaStarLinear || mode == AblationMode::ConeRaBitQFull);
                const bool use_wilson =
                    (mode == AblationMode::SphericalWilsonOnly || mode == AblationMode::ConeRaBitQFull);

                const double alpha = (use_alpha_star && c_nsq > 1e-12) ? (q_dot_c / c_nsq) : 1.0;
                const double q_bias = q_dot_c - alpha * c_nsq;
                const double q_eff_norm = use_alpha_star
                                              ? std::sqrt(std::max(0.0, q_norm_sq - alpha * q_dot_c))
                                              : q_minus_c_norm;

                if (metric_ == rabitqlib::METRIC_L2) {
                    query_wrapper.set_g_add(static_cast<float>(q_minus_c_norm));
                } else {
                    query_wrapper.set_g_add(
                        static_cast<float>(q_minus_c_norm), static_cast<float>(q_dot_c));
                }

                const std::size_t num_batches =
                    (cnt + rabitqlib::fastscan::kBatchSize - 1u) / rabitqlib::fastscan::kBatchSize;

                for (std::size_t b = 0; b < num_batches; ++b) {
                    const std::size_t start = b * rabitqlib::fastscan::kBatchSize;
                    const std::size_t bsz =
                        std::min(rabitqlib::fastscan::kBatchSize, cnt - start);
                    const char* b_ptr = cl.batch_storage.data() + b * b_bytes;

                    rabitqlib::split_batch_estdist(
                        b_ptr, query_wrapper, padded_dim_,
                        est_dists.data(), lower_bounds.data(), ip_x0_qr.data(), use_hacc);

                    for (std::size_t j = 0; j < bsz; ++j) {
                        const std::size_t slot = start + j;
                        float lb = 0.0f;

                        if (mode == AblationMode::BaselineOrig1p9) {
                            lb = lower_bounds[j];
                        } else {
                            // Fast float32 Stage-1.1 linear pre-filter (0 sqrt!).
                            // By Theorem 1 subset dominance (lb_wilson >= lb_linear everywhere),
                            // any vector pruned by lb_linear >= dist_k is 100% mathematically
                            // guaranteed to be pruned by Spherical-Wilson as well.
                            const float s_i = cl.s_scale[slot];
                            const float q_est_raw = s_i * (ip_x0_qr[j] + g_k1xsumq);
                            const float est_res_dot = q_est_raw - static_cast<float>(alpha) * cl.c_est_raw[slot];
                            const float bias_term = static_cast<float>(alpha) * cl.bias_x_c[slot] + static_cast<float>(q_bias);
                            const float res_norm = cl.res_norm[slot];
                            const float denom = res_norm * static_cast<float>(q_eff_norm);
                            const float w_f = cl.tan1[slot] * static_cast<float>(u_delta);

                            float ip_ub_lin = bias_term;
                            float rho_hat_f = 0.0f;
                            if (denom > 1e-12f) {
                                rho_hat_f = est_res_dot / denom;
                                const float rho_lin = std::min(1.0f, rho_hat_f + w_f);
                                ip_ub_lin = denom * rho_lin + bias_term;
                            }
                            if (metric_ == rabitqlib::METRIC_L2) {
                                const float d_lin =
                                    cl.x_norm_sq[slot] + static_cast<float>(q_norm_sq) - 2.0f * ip_ub_lin;
                                lb = d_lin > 0.0f ? d_lin : 0.0f;
                            } else {
                                lb = 1.0f - ip_ub_lin;
                            }

                            // Stage-1.2 exact Spherical-Wilson tightening ONLY on linear survivors (~5-12%)!
                            if (use_wilson && lb < dist_k && denom > 1e-12f) {
                                const double rho_ub = cone_rabitq::spherical_wilson_upper_bound(
                                    static_cast<double>(rho_hat_f), static_cast<double>(w_f));
                                const double ip_ub =
                                    static_cast<double>(denom) * rho_ub + static_cast<double>(bias_term);
                                if (metric_ == rabitqlib::METRIC_L2) {
                                    const double d_lb =
                                        static_cast<double>(cl.x_norm_sq[slot]) + q_norm_sq - 2.0 * ip_ub;
                                    lb = static_cast<float>(d_lb > 0.0 ? d_lb : 0.0);
                                } else {
                                    lb = static_cast<float>(1.0 - ip_ub);
                                }
                            }
                        }

                        if (lb < dist_k) {
                            ++total_reranks;
                            const float* x_raw = cl.raw_contiguous.data() + slot * dim_;
                            const float exact_d =
                                (metric_ == rabitqlib::METRIC_L2)
                                    ? rabitqlib::euclidean_sqr(q_raw, x_raw, dim_)
                                    : (1.0f - rabitqlib::dot_product<float>(q_raw, x_raw, dim_));
                            push_heap(exact_d, cl.ids[slot]);
                            if (heap_buf.size() == k) {
                                dist_k = heap_buf.front().first;
                            }
                        }
                    }
                    total_scanned += bsz;
                }
            }

            const auto t1 = std::chrono::steady_clock::now();
            latencies_ms.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());

            // Recall@k
            const std::uint32_t* gt_row = gt_ids + qi * gt_stride;
            for (const auto& [d_val, pid] : heap_buf) {
                (void)d_val;
                for (std::size_t g = 0; g < k; ++g) {
                    if (pid == gt_row[g]) {
                        ++total_hits;
                        break;
                    }
                }
            }

            // Optional separate diagnostic pass (excluded from QPS timing; capped at 100 queries for speed).
            if (measure_stage1_diagnostics && qi < 100u) {
                const bool use_alpha_star =
                    (mode == AblationMode::AlphaStarLinear || mode == AblationMode::ConeRaBitQFull);
                const bool use_wilson =
                    (mode == AblationMode::SphericalWilsonOnly || mode == AblationMode::ConeRaBitQFull);

                for (std::size_t p = 0; p < eff_nprobe; ++p) {
                    const std::uint32_t cid = probe_list[p].second;
                    const auto& cl = clusters_[cid];
                    const std::size_t cnt = cl.ids.size();
                    if (cnt == 0) continue;

                    const float* c_rot =
                        centroids_rot_.data() + static_cast<std::size_t>(cid) * padded_dim_;
                    const double c_nsq = centroid_norm_sq_[cid];
                    const double q_dot_c = static_cast<double>(
                        rabitqlib::dot_product<float>(q_rot.data(), c_rot, padded_dim_));
                    const bool is_out_of_cone = cone_rabitq::ivf_double_sided_degrades(q_dot_c, c_nsq);
                    ++total_probed_clusters;
                    if (is_out_of_cone) ++out_of_cone_clusters;

                    const double q_minus_c_norm =
                        std::sqrt(std::max(0.0, q_norm_sq - 2.0 * q_dot_c + c_nsq));
                    const double alpha = (use_alpha_star && c_nsq > 1e-12) ? (q_dot_c / c_nsq) : 1.0;
                    const double q_bias = q_dot_c - alpha * c_nsq;
                    const double q_eff_norm = use_alpha_star
                                                  ? std::sqrt(std::max(0.0, q_norm_sq - alpha * q_dot_c))
                                                  : q_minus_c_norm;

                    if (metric_ == rabitqlib::METRIC_L2) {
                        query_wrapper.set_g_add(static_cast<float>(q_minus_c_norm));
                    } else {
                        query_wrapper.set_g_add(
                            static_cast<float>(q_minus_c_norm), static_cast<float>(q_dot_c));
                    }

                    const std::size_t num_batches =
                        (cnt + rabitqlib::fastscan::kBatchSize - 1u) / rabitqlib::fastscan::kBatchSize;
                    for (std::size_t b = 0; b < num_batches; ++b) {
                        const std::size_t start = b * rabitqlib::fastscan::kBatchSize;
                        const std::size_t bsz =
                            std::min(rabitqlib::fastscan::kBatchSize, cnt - start);
                        rabitqlib::split_batch_estdist(
                            cl.batch_storage.data() + b * b_bytes, query_wrapper, padded_dim_,
                            est_dists.data(), lower_bounds.data(), ip_x0_qr.data(), use_hacc);

                        for (std::size_t j = 0; j < bsz; ++j) {
                            const std::size_t slot = start + j;
                            const float* x_raw = cl.raw_contiguous.data() + slot * dim_;
                            const double exact_d =
                                (metric_ == rabitqlib::METRIC_L2)
                                    ? static_cast<double>(rabitqlib::euclidean_sqr(q_raw, x_raw, dim_))
                                    : (1.0 - static_cast<double>(
                                                 rabitqlib::dot_product<float>(q_raw, x_raw, dim_)));

                            const double s_i = static_cast<double>(cl.s_scale[slot]);
                            const double q_est_raw =
                                s_i * (static_cast<double>(ip_x0_qr[j]) + static_cast<double>(g_k1xsumq));
                            const double est_res_dot =
                                q_est_raw - alpha * static_cast<double>(cl.c_est_raw[slot]);
                            const double bias_term =
                                alpha * static_cast<double>(cl.bias_x_c[slot]) + q_bias;
                            const double est_ip = est_res_dot + bias_term;
                            const double est_d =
                                (mode == AblationMode::BaselineOrig1p9)
                                    ? static_cast<double>(est_dists[j])
                                    : ((metric_ == rabitqlib::METRIC_L2)
                                           ? std::max(
                                                 0.0,
                                                 static_cast<double>(cl.x_norm_sq[slot]) +
                                                     q_norm_sq - 2.0 * est_ip)
                                           : (1.0 - est_ip));

                            const double err = est_d - exact_d;
                            sum_sq_err_all += err * err;
                            ++cnt_err_all;
                            if (is_out_of_cone) {
                                sum_sq_err_out += err * err;
                                ++cnt_err_out;
                            } else {
                                sum_sq_err_in += err * err;
                                ++cnt_err_in;
                            }

                            double lb = 0.0;
                            if (mode == AblationMode::BaselineOrig1p9) {
                                lb = static_cast<double>(lower_bounds[j]);
                            } else {
                                const double res_norm = static_cast<double>(cl.res_norm[slot]);
                                const double tan1 = static_cast<double>(cl.tan1[slot]);
                                const double denom = res_norm * q_eff_norm;
                                double ip_ub = bias_term;
                                if (denom > 1e-12) {
                                    const double rho_hat = est_res_dot / denom;
                                    const double w = tan1 * u_delta;
                                    const double rho_ub =
                                        use_wilson
                                            ? cone_rabitq::spherical_wilson_upper_bound(rho_hat, w)
                                            : std::min(1.0, rho_hat + w);
                                    ip_ub = denom * rho_ub + bias_term;
                                }
                                lb = (metric_ == rabitqlib::METRIC_L2)
                                         ? std::max(
                                               0.0,
                                               static_cast<double>(cl.x_norm_sq[slot]) +
                                                   q_norm_sq - 2.0 * ip_ub)
                                         : (1.0 - ip_ub);
                            }
                            ++lb_checks;
                            if (lb > exact_d + 1e-4) ++lb_violations;
                        }
                    }
                }
            }
        }

        QueryMetrics m{};
        m.recall_at_k = (n_queries > 0 && k > 0)
                            ? static_cast<double>(total_hits) / static_cast<double>(n_queries * k)
                            : 0.0;
        m.mean_reranks = n_queries > 0 ? static_cast<double>(total_reranks) / static_cast<double>(n_queries) : 0.0;
        m.mean_scanned = n_queries > 0 ? static_cast<double>(total_scanned) / static_cast<double>(n_queries) : 0.0;
        m.total_reranks = total_reranks;
        m.total_scanned = total_scanned;

        double total_ms = 0.0;
        for (double ms : latencies_ms) total_ms += ms;
        m.qps = total_ms > 0.0 ? (static_cast<double>(n_queries) * 1000.0 / total_ms) : 0.0;
        if (!latencies_ms.empty()) {
            std::sort(latencies_ms.begin(), latencies_ms.end());
            m.p50_ms = latencies_ms[latencies_ms.size() / 2u];
            m.p99_ms = latencies_ms[std::min(
                latencies_ms.size() - 1u,
                static_cast<std::size_t>(static_cast<double>(latencies_ms.size()) * 0.99))];
        }
        m.stage1_rmse_all = cnt_err_all > 0 ? std::sqrt(sum_sq_err_all / static_cast<double>(cnt_err_all)) : 0.0;
        m.stage1_rmse_in_cone = cnt_err_in > 0 ? std::sqrt(sum_sq_err_in / static_cast<double>(cnt_err_in)) : 0.0;
        m.stage1_rmse_out_of_cone = cnt_err_out > 0 ? std::sqrt(sum_sq_err_out / static_cast<double>(cnt_err_out)) : 0.0;
        m.out_of_cone_cluster_frac =
            total_probed_clusters > 0
                ? static_cast<double>(out_of_cone_clusters) / static_cast<double>(total_probed_clusters)
                : 0.0;
        m.lb_violation_rate =
            lb_checks > 0 ? static_cast<double>(lb_violations) / static_cast<double>(lb_checks) : 0.0;
        return m;
    }

private:
    struct ClusterData {
        std::vector<std::uint32_t> ids;
        std::vector<char> batch_storage;
        std::vector<float> raw_contiguous;
        std::vector<float> x_norm_sq;
        std::vector<float> res_norm;
        std::vector<float> bias_x_c;
        std::vector<float> c_est_raw;
        std::vector<float> s_scale;
        std::vector<float> tan1;
    };

    std::size_t dim_ = 0;
    std::size_t padded_dim_ = 0;
    std::size_t num_clusters_ = 0;
    rabitqlib::MetricType metric_ = rabitqlib::METRIC_L2;
    rabitqlib::RotatorType rot_type_ = rabitqlib::RotatorType::FhtKacRotator;
    std::uint32_t seed_ = cone_rabitq::kDefaultRotSeed;
    std::unique_ptr<rabitqlib::Rotator<float>> rotator_;

    const float* raw_data_ = nullptr;
    std::size_t n_points_ = 0;
    std::vector<float> centroids_raw_;
    std::vector<float> centroids_rot_;
    std::vector<double> centroid_norm_sq_;
    std::vector<ClusterData> clusters_;
};

} // namespace cone_rabitq::adapters
