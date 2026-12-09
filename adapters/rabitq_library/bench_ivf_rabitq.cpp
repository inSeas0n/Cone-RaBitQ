#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cone_rabitq_ivf_adapter.hpp"

namespace {

template <typename T>
std::vector<T> read_raw_bin(const std::string& path, std::size_t expected_elems) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open binary file: " + path);
    }
    std::vector<T> buf(expected_elems);
    in.read(
        reinterpret_cast<char*>(buf.data()),
        static_cast<std::streamsize>(expected_elems * sizeof(T)));
    if (!in) {
        throw std::runtime_error("Short read on binary file: " + path);
    }
    return buf;
}

std::vector<std::size_t> parse_csv_sizes(const std::string& s) {
    std::vector<std::size_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoull(tok));
    }
    return out;
}

std::vector<double> parse_csv_doubles(const std::string& s) {
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stod(tok));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string data_path;
    std::string query_path;
    std::string centroids_path;
    std::string assign_path;
    std::string gt_path;
    std::string metric_str = "l2";
    std::string nprobes_str = "20,50";
    std::string deltas_str = "0.01,0.001,0.0001";
    std::size_t n_points = 0;
    std::size_t n_queries = 0;
    std::size_t dim = 0;
    std::size_t n_clusters = 0;
    std::size_t gt_k = 100;
    std::size_t top_k = 10;
    bool diag = true;
    bool run_spherescan = false;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string flag = argv[i];
        std::string val = argv[i + 1];
        if (flag == "--data") data_path = val;
        else if (flag == "--queries") query_path = val;
        else if (flag == "--centroids") centroids_path = val;
        else if (flag == "--assign") assign_path = val;
        else if (flag == "--gt") gt_path = val;
        else if (flag == "--metric") metric_str = val;
        else if (flag == "--n") n_points = std::stoull(val);
        else if (flag == "--nq") n_queries = std::stoull(val);
        else if (flag == "--dim") dim = std::stoull(val);
        else if (flag == "--clusters") n_clusters = std::stoull(val);
        else if (flag == "--gt-k") gt_k = std::stoull(val);
        else if (flag == "--k") top_k = std::stoull(val);
        else if (flag == "--nprobes") nprobes_str = val;
        else if (flag == "--deltas") deltas_str = val;
        else if (flag == "--diag") diag = (val != "0" && val != "false");
        else if (flag == "--spherescan") run_spherescan = (val != "0" && val != "false");
    }

    if (data_path.empty() || query_path.empty() || centroids_path.empty() ||
        assign_path.empty() || gt_path.empty() || n_points == 0 || n_queries == 0 ||
        dim == 0 || n_clusters == 0) {
        std::cerr << "Usage: bench_ivf_rabitq --data <f32> --queries <f32> --centroids <f32> "
                     "--assign <u32> --gt <u32> --n N --nq NQ --dim D --clusters K "
                     "[--metric l2|ip] [--k 10] [--gt-k 100] [--nprobes 20,50] [--deltas 0.01,0.001]\n";
        return 2;
    }

    const auto metric =
        (metric_str == "ip" || metric_str == "cosine") ? rabitqlib::METRIC_IP : rabitqlib::METRIC_L2;
    const auto data = read_raw_bin<float>(data_path, n_points * dim);
    const auto queries = read_raw_bin<float>(query_path, n_queries * dim);
    const auto centroids = read_raw_bin<float>(centroids_path, n_clusters * dim);
    const auto assign = read_raw_bin<std::uint32_t>(assign_path, n_points);
    const auto gt = read_raw_bin<std::uint32_t>(gt_path, n_queries * gt_k);

    cone_rabitq::adapters::RaBitQLibraryIvfAdapter adapter(dim, n_clusters, metric);
    adapter.build(data.data(), n_points, centroids.data(), assign.data());

    const auto nprobes = parse_csv_sizes(nprobes_str);
    const auto deltas = parse_csv_doubles(deltas_str);

    const std::array<cone_rabitq::adapters::AblationMode, 5> modes = {
        cone_rabitq::adapters::AblationMode::BaselineOrig1p9,
        cone_rabitq::adapters::AblationMode::LinearMatchedDelta,
        cone_rabitq::adapters::AblationMode::SphericalWilsonOnly,
        cone_rabitq::adapters::AblationMode::AlphaStarLinear,
        cone_rabitq::adapters::AblationMode::ConeRaBitQFull,
    };

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n"
              << "  \"dim\": " << dim << ",\n"
              << "  \"padded_dim\": " << adapter.padded_dim() << ",\n"
              << "  \"n_points\": " << n_points << ",\n"
              << "  \"n_queries\": " << n_queries << ",\n"
              << "  \"n_clusters\": " << n_clusters << ",\n"
              << "  \"metric\": \"" << metric_str << "\",\n"
              << "  \"k\": " << top_k << ",\n"
              << "  \"results\": [\n";

    bool first = true;
    for (std::size_t nprobe : nprobes) {
        for (double delta : deltas) {
            for (auto mode : modes) {
                // BaselineOrig1p9 ignores delta; emit once on the first delta only.
                if (mode == cone_rabitq::adapters::AblationMode::BaselineOrig1p9 &&
                    delta != deltas.front()) {
                    continue;
                }
                // Warmup pass before median-of-3 timed passes to eliminate OS scheduler jitter.
                (void)adapter.evaluate(
                    queries.data(), std::min<std::size_t>(n_queries, 32u),
                    gt.data(), gt_k, top_k, nprobe, mode, delta, false, false);
                auto m = adapter.evaluate(
                    queries.data(), n_queries, gt.data(), gt_k, top_k, nprobe, mode, delta, diag, false);
                const auto r1 = adapter.evaluate(
                    queries.data(), n_queries, gt.data(), gt_k, top_k, nprobe, mode, delta, false, false);
                const auto r2 = adapter.evaluate(
                    queries.data(), n_queries, gt.data(), gt_k, top_k, nprobe, mode, delta, false, false);
                std::array<double, 3> qps_arr = {m.qps, r1.qps, r2.qps};
                std::array<double, 3> p50_arr = {m.p50_ms, r1.p50_ms, r2.p50_ms};
                std::array<double, 3> p99_arr = {m.p99_ms, r1.p99_ms, r2.p99_ms};
                std::sort(qps_arr.begin(), qps_arr.end());
                std::sort(p50_arr.begin(), p50_arr.end());
                std::sort(p99_arr.begin(), p99_arr.end());
                m.qps = qps_arr[1];
                m.p50_ms = p50_arr[1];
                m.p99_ms = p99_arr[1];
                if (!first) std::cout << ",\n";
                first = false;
                std::cout << "    {"
                          << "\"mode\": \"" << cone_rabitq::adapters::ablation_mode_name(mode) << "\", "
                          << "\"nprobe\": " << nprobe << ", "
                          << "\"delta\": " << delta << ", "
                          << "\"recall_at_k\": " << m.recall_at_k << ", "
                          << "\"mean_reranks\": " << m.mean_reranks << ", "
                          << "\"mean_scanned\": " << m.mean_scanned << ", "
                          << "\"qps\": " << m.qps << ", "
                          << "\"p50_ms\": " << m.p50_ms << ", "
                          << "\"p99_ms\": " << m.p99_ms << ", "
                          << "\"stage1_rmse_all\": " << m.stage1_rmse_all << ", "
                          << "\"stage1_rmse_in_cone\": " << m.stage1_rmse_in_cone << ", "
                          << "\"stage1_rmse_out_of_cone\": " << m.stage1_rmse_out_of_cone << ", "
                          << "\"out_of_cone_cluster_frac\": " << m.out_of_cone_cluster_frac << ", "
                          << "\"lb_violation_rate\": " << m.lb_violation_rate
                          << "}";
            }
        }
    }

    if (run_spherescan) {
        const std::array<cone_rabitq::SphereScanPreset, 4> ss_presets = {
            cone_rabitq::SphereScanPreset::D16_NR16,
            cone_rabitq::SphereScanPreset::D16_Remez,
            cone_rabitq::SphereScanPreset::D8_Lloyd,
            cone_rabitq::SphereScanPreset::D8_Remez,
        };
        for (auto preset : ss_presets) {
            cone_rabitq::adapters::SphereScanIvfAdapter ss_adapter(dim, n_clusters, metric, preset);
            ss_adapter.build(data.data(), n_points, centroids.data(), assign.data());
            for (std::size_t nprobe : nprobes) {
                for (double delta : deltas) {
                    (void)ss_adapter.evaluate(
                        queries.data(), std::min<std::size_t>(n_queries, 32u),
                        gt.data(), gt_k, top_k, nprobe, delta, false);
                    auto m = ss_adapter.evaluate(
                        queries.data(), n_queries, gt.data(), gt_k, top_k, nprobe, delta, diag);
                    const auto r1 = ss_adapter.evaluate(
                        queries.data(), n_queries, gt.data(), gt_k, top_k, nprobe, delta, false);
                    const auto r2 = ss_adapter.evaluate(
                        queries.data(), n_queries, gt.data(), gt_k, top_k, nprobe, delta, false);
                    std::array<double, 3> qps_arr = {m.qps, r1.qps, r2.qps};
                    std::array<double, 3> p50_arr = {m.p50_ms, r1.p50_ms, r2.p50_ms};
                    std::array<double, 3> p99_arr = {m.p99_ms, r1.p99_ms, r2.p99_ms};
                    std::sort(qps_arr.begin(), qps_arr.end());
                    std::sort(p50_arr.begin(), p50_arr.end());
                    std::sort(p99_arr.begin(), p99_arr.end());
                    m.qps = qps_arr[1];
                    m.p50_ms = p50_arr[1];
                    m.p99_ms = p99_arr[1];
                    if (!first) std::cout << ",\n";
                    first = false;
                    std::cout << "    {"
                              << "\"mode\": \"" << ss_adapter.preset_name() << "\", "
                              << "\"nprobe\": " << nprobe << ", "
                              << "\"delta\": " << delta << ", "
                              << "\"recall_at_k\": " << m.recall_at_k << ", "
                              << "\"mean_reranks\": " << m.mean_reranks << ", "
                              << "\"mean_scanned\": " << m.mean_scanned << ", "
                              << "\"qps\": " << m.qps << ", "
                              << "\"p50_ms\": " << m.p50_ms << ", "
                              << "\"p99_ms\": " << m.p99_ms << ", "
                              << "\"stage1_rmse_all\": " << m.stage1_rmse_all << ", "
                              << "\"stage1_rmse_in_cone\": " << m.stage1_rmse_in_cone << ", "
                              << "\"stage1_rmse_out_of_cone\": " << m.stage1_rmse_out_of_cone << ", "
                              << "\"out_of_cone_cluster_frac\": " << m.out_of_cone_cluster_frac << ", "
                              << "\"lb_violation_rate\": " << m.lb_violation_rate
                              << "}";
                }
            }
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
