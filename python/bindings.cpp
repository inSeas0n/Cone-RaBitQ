#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "cone_rabitq/cone_rabitq.hpp"

namespace nb = nanobind;
using namespace cone_rabitq;

namespace {

using F32Arr1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32Arr2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64Arr1D = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U8Arr1D = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I8Arr1D = nb::ndarray<const std::int8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Arr1D = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> vec_to_numpy_1d(std::vector<T> vec) {
    const std::size_t n = vec.size();
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap_vec->data(), 1, shape, owner);
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> vec_to_numpy_2d(
    std::vector<T> vec,
    std::size_t rows,
    std::size_t cols) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept {
        delete static_cast<std::vector<T>*>(p);
    });
    std::size_t shape[2] = {rows, cols};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(heap_vec->data(), 2, shape, owner);
}

nb::dict py_compute_alpha_star_projection(F32Arr1D query, F32Arr1D mean_vec) {
    std::span<const float> q_span(query.data(), query.shape(0));
    std::span<const float> m_span(mean_vec.data(), mean_vec.shape(0));
    auto proj = compute_alpha_star_projection(q_span, m_span);
    nb::dict out;
    out["q_proj"] = vec_to_numpy_1d(std::move(proj.q_proj));
    out["alpha_star"] = proj.meta.alpha_star;
    out["query_bias"] = proj.meta.query_bias;
    out["q_norm"] = proj.meta.q_norm;
    out["q_perp_norm"] = proj.meta.q_perp_norm;
    out["mu_norm_sq"] = proj.meta.mu_norm_sq;
    out["q_dot_mu"] = proj.meta.q_dot_mu;
    return out;
}

double py_pythagorean_split_gain(
    F64Arr1D weights,
    F32Arr2D sub_means,
    F32Arr1D parent_mean) {
    const std::size_t k = sub_means.shape(0);
    const std::size_t dims = sub_means.shape(1);
    if (weights.shape(0) != k) {
        throw std::invalid_argument("weights length must match sub_means.shape[0].");
    }
    if (parent_mean.shape(0) != dims) {
        throw std::invalid_argument("parent_mean length must match sub_means.shape[1].");
    }
    return pythagorean_split_gain(
        std::span<const double>(weights.data(), weights.shape(0)),
        std::span<const float>(sub_means.data(), k * dims),
        std::span<const float>(parent_mean.data(), dims),
        dims);
}

nb::dict py_encode_1bit_batch(
    F32Arr2D vectors,
    F32Arr1D mean_vec,
    const Rotator& rotator,
    bool bit_plane2) {
    const std::size_t n = vectors.shape(0);
    const std::size_t dims = vectors.shape(1);
    if (dims != rotator.dims()) {
        throw std::invalid_argument("vectors.shape[1] must match rotator.dims().");
    }
    std::span<const float> mean_span(mean_vec.data(), mean_vec.shape(0));
    const std::size_t d_eff = rotator.padded_dims();
    const std::size_t num_groups = d_eff / kGroupDims;
    const std::size_t num_blocks = (n + kBlockSize - 1u) / kBlockSize;
    const std::size_t padded_n = num_blocks * kBlockSize;

    std::vector<std::uint8_t> blocks(num_blocks * num_groups * 16u, 0u);
    std::vector<float> scales1(padded_n, 0.0f);
    std::vector<float> biases(padded_n, 0.0f);
    std::vector<float> res_norms(padded_n, 0.0f);
    std::vector<float> x_norm_sqs(padded_n, 0.0f);
    std::vector<float> tan1(padded_n, 100.0f);

    std::vector<std::uint8_t> plane1;
    std::vector<float> scales2;
    std::vector<float> tan2;
    if (bit_plane2) {
        if (num_groups % 2u != 0u) {
            throw std::invalid_argument("encode_1plus1 requires padded_dims to be a multiple of 8.");
        }
        plane1.assign(n * (num_groups / 2u), 0u);
        scales2.assign(padded_n, 0.0f);
        tan2.assign(padded_n, 100.0f);
    }

    for (std::size_t i = 0; i < n; ++i) {
        std::span<const float> row(vectors.data() + i * dims, dims);
        if (bit_plane2) {
            const auto e = encode_1plus1(row, mean_span, rotator);
            pack_nibbles_into_block(e.plane0.nibbles, i, num_groups, blocks);
            scales1[i] = e.plane0.scale1;
            biases[i] = e.plane0.bias;
            res_norms[i] = e.plane0.res_norm;
            x_norm_sqs[i] = e.plane0.x_norm_sq;
            tan1[i] = e.plane0.tan1;
            scales2[i] = e.scale2;
            tan2[i] = e.tan2;
            std::copy(
                e.plane1_packed.begin(),
                e.plane1_packed.end(),
                plane1.begin() + static_cast<std::ptrdiff_t>(i * (num_groups / 2u)));
        } else {
            const auto e = encode_1bit(row, mean_span, rotator);
            pack_nibbles_into_block(e.nibbles, i, num_groups, blocks);
            scales1[i] = e.scale1;
            biases[i] = e.bias;
            res_norms[i] = e.res_norm;
            x_norm_sqs[i] = e.x_norm_sq;
            tan1[i] = e.tan1;
        }
    }

    nb::dict out;
    out["count"] = n;
    out["padded_count"] = padded_n;
    out["num_blocks"] = num_blocks;
    out["num_groups"] = num_groups;
    out["padded_dims"] = d_eff;
    out["blocks"] = vec_to_numpy_1d(std::move(blocks));
    out["scales1"] = vec_to_numpy_1d(std::move(scales1));
    out["biases"] = vec_to_numpy_1d(std::move(biases));
    out["res_norms"] = vec_to_numpy_1d(std::move(res_norms));
    out["x_norm_sqs"] = vec_to_numpy_1d(std::move(x_norm_sqs));
    out["tan1"] = vec_to_numpy_1d(std::move(tan1));
    if (bit_plane2) {
        out["plane1"] = vec_to_numpy_1d(std::move(plane1));
        out["scales2"] = vec_to_numpy_1d(std::move(scales2));
        out["tan2"] = vec_to_numpy_1d(std::move(tan2));
    }
    return out;
}

nb::dict py_encode_extended_b(
    F32Arr1D vec,
    F32Arr1D mean_vec,
    const Rotator& rotator,
    std::uint8_t bits) {
    const auto enc = encode_extended_b(
        std::span<const float>(vec.data(), vec.shape(0)),
        std::span<const float>(mean_vec.data(), mean_vec.shape(0)),
        rotator,
        bits);
    nb::dict out;
    out["codes"] = vec_to_numpy_1d(enc.codes);
    out["bits"] = enc.bits;
    out["scale_b"] = enc.scale_b;
    out["bias"] = enc.bias;
    out["res_norm"] = enc.res_norm;
    out["x_norm_sq"] = enc.x_norm_sq;
    out["alignment_cb"] = enc.alignment_cb;
    out["tan_b"] = enc.tan_b;
    return out;
}

double py_score_extended_b_residual(
    U8Arr1D codes,
    std::uint8_t bits,
    float scale_b,
    F64Arr1D q_rot) {
    EncodedExtendedB enc{};
    enc.bits = bits;
    enc.scale_b = scale_b;
    enc.codes.assign(codes.data(), codes.data() + codes.shape(0));
    return score_extended_b_residual(
        enc, std::span<const double>(q_rot.data(), q_rot.shape(0)));
}

nb::dict py_build_lut6(F64Arr1D q_rot) {
    const std::size_t n = q_rot.shape(0);
    if (n % kGroupDims != 0) {
        throw std::invalid_argument("q_rot length must be a multiple of 4.");
    }
    const std::size_t num_groups = n / kGroupDims;
    std::vector<std::uint8_t> lut(num_groups * 16u, 0u);
    const auto meta = build_lut6(std::span<const double>(q_rot.data(), n), lut);
    nb::dict out;
    out["lut"] = vec_to_numpy_1d(std::move(lut));
    out["delta"] = meta.delta;
    out["lo_total"] = meta.lo_total;
    out["eta_lut_max"] = meta.eta_lut_max;
    out["is_zero"] = meta.is_zero;
    return out;
}

nb::ndarray<nb::numpy, float, nb::ndim<1>> py_score_blocks_impl(
    std::size_t num_blocks,
    std::size_t num_groups,
    U8Arr1D blocks,
    U8Arr1D lut,
    F32Arr1D scales,
    F32Arr1D biases,
    float delta,
    float lo_total,
    float query_bias,
    float bias_scale,
    bool force_scalar) {
    const std::size_t padded_n = num_blocks * kBlockSize;
    if (blocks.shape(0) < num_blocks * num_groups * 16u) {
        throw std::invalid_argument("blocks buffer too small.");
    }
    if (lut.shape(0) < num_groups * 16u) {
        throw std::invalid_argument("lut buffer too small.");
    }
    if (scales.shape(0) < padded_n || biases.shape(0) < padded_n) {
        throw std::invalid_argument("scales/biases buffer too small.");
    }
    std::vector<float> out(padded_n, 0.0f);
    if (force_scalar) {
        score_blocks_scalar(
            num_blocks, num_groups, blocks.data(), lut.data(),
            scales.data(), biases.data(), out.data(),
            delta, lo_total, query_bias, bias_scale);
    } else {
        score_blocks(
            num_blocks, num_groups, blocks.data(), lut.data(),
            scales.data(), biases.data(), out.data(),
            delta, lo_total, query_bias, bias_scale);
    }
    return vec_to_numpy_1d(std::move(out));
}

nb::ndarray<nb::numpy, float, nb::ndim<1>> py_score_plane1_candidates(
    I32Arr1D cand_indices,
    F32Arr1D cand_s1,
    std::size_t num_groups,
    U8Arr1D plane1,
    U8Arr1D lut,
    F32Arr1D scales1,
    F32Arr1D scales2,
    F32Arr1D biases,
    float delta,
    float lo_total,
    float query_bias,
    float bias_scale) {
    const std::size_t cand_count = cand_indices.shape(0);
    if (cand_s1.shape(0) < cand_count) {
        throw std::invalid_argument("cand_s1 shorter than cand_indices.");
    }
    std::vector<float> out(cand_count, 0.0f);
    score_plane1_candidates(
        cand_count, cand_indices.data(), cand_s1.data(), num_groups,
        plane1.data(), lut.data(), scales1.data(), scales2.data(), biases.data(),
        out.data(), delta, lo_total, query_bias, bias_scale);
    return vec_to_numpy_1d(std::move(out));
}

nb::dict py_spherescan_preset_info(SphereScanPreset preset) {
    const auto cb = get_spherescan_codebook(preset);
    nb::dict out;
    out["name"] = std::string(cb.name);
    out["block_dims"] = cb.block_dims;
    out["num_lines"] = cb.num_lines;
    out["bits_per_dim"] = std::log2(static_cast<double>(2u * cb.num_lines)) / static_cast<double>(cb.block_dims);
    out["use_kerdock_nr16_fwht"] = cb.use_kerdock_nr16_fwht;
    return out;
}

nb::dict py_encode_spherescan_batch(
    F32Arr2D vectors,
    F32Arr1D mean_vec,
    const Rotator& rotator,
    SphereScanPreset preset,
    bool pack_block32) {
    const std::size_t n = vectors.shape(0);
    const std::size_t dims = vectors.shape(1);
    if (dims != rotator.dims()) {
        throw std::invalid_argument("vectors.shape[1] must match rotator.dims().");
    }
    const auto cb = get_spherescan_codebook(preset);
    const std::size_t d_eff = rotator.padded_dims();
    const std::size_t num_subspaces = (d_eff + cb.block_dims - 1u) / cb.block_dims;
    const std::size_t blk_sz = pack_block32 ? kSphereScanBlockSize32 : kSphereScanBlockSize;
    const std::size_t num_blocks = (n + blk_sz - 1u) / blk_sz;
    const std::size_t padded_n = num_blocks * blk_sz;

    std::span<const float> mean_span(mean_vec.data(), mean_vec.shape(0));
    std::vector<float> mu_rot;
    if (mean_span.size() >= dims) {
        mu_rot = rotator.rotate(mean_span.subspan(0, dims));
    }

    std::vector<std::uint8_t> blocks(num_blocks * num_subspaces * blk_sz, 0u);
    std::vector<float> scales(padded_n, 0.0f);
    std::vector<float> biases(padded_n, 0.0f);
    std::vector<float> c_est_raw(padded_n, 0.0f);
    std::vector<float> res_norms(padded_n, 0.0f);
    std::vector<float> x_norm_sqs(padded_n, 0.0f);
    std::vector<float> alignments(padded_n, 0.0f);
    std::vector<float> tan_theta(padded_n, 100.0f);

    std::vector<float> res;
    std::vector<float> r_rot(d_eff, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        std::span<const float> row(vectors.data() + i * dims, dims);
        double x_sq = 0.0;
        double bias = 0.0;
        compute_residual(row, mean_span, res, x_sq, bias);
        const double r_sq = norm_sq_f64(res);
        const double r_norm = (r_sq > 0.0 && std::isfinite(r_sq)) ? std::sqrt(r_sq) : 0.0;
        if (r_norm > 0.0) {
            rotator.rotate_f32(res, r_rot);
        } else {
            std::fill(r_rot.begin(), r_rot.end(), 0.0f);
        }
        const auto enc = encode_spherescan_rotated(r_rot, x_sq, bias, r_norm, cb, mu_rot);
        if (pack_block32) {
            pack_spherescan_codes_into_block32(enc.codes, i, num_subspaces, blocks);
        } else {
            pack_spherescan_codes_into_block64(enc.codes, i, num_subspaces, blocks);
        }
        scales[i] = enc.scale;
        biases[i] = enc.bias;
        c_est_raw[i] = enc.c_est_raw;
        res_norms[i] = enc.res_norm;
        x_norm_sqs[i] = enc.x_norm_sq;
        alignments[i] = enc.alignment_c;
        tan_theta[i] = enc.tan_theta;
    }

    nb::dict out;
    out["count"] = n;
    out["padded_count"] = padded_n;
    out["num_blocks"] = num_blocks;
    out["num_subspaces"] = num_subspaces;
    out["block_dims"] = cb.block_dims;
    out["num_lines"] = cb.num_lines;
    out["block_size"] = blk_sz;
    out["padded_dims"] = d_eff;
    out["blocks"] = vec_to_numpy_1d(std::move(blocks));
    out["scales"] = vec_to_numpy_1d(std::move(scales));
    out["biases"] = vec_to_numpy_1d(std::move(biases));
    out["c_est_raw"] = vec_to_numpy_1d(std::move(c_est_raw));
    out["res_norms"] = vec_to_numpy_1d(std::move(res_norms));
    out["x_norm_sqs"] = vec_to_numpy_1d(std::move(x_norm_sqs));
    out["alignments"] = vec_to_numpy_1d(std::move(alignments));
    out["tan_theta"] = vec_to_numpy_1d(std::move(tan_theta));
    return out;
}

nb::dict py_build_spherescan_lut_f32(
    F32Arr1D q_rot,
    SphereScanPreset preset,
    SphereScanLutPrecision precision) {
    const auto cb = get_spherescan_codebook(preset);
    const std::size_t n = q_rot.shape(0);
    const std::size_t L = (n + cb.block_dims - 1u) / cb.block_dims;
    std::vector<std::int8_t> lut(L * 128u, 0);
    const auto meta = build_spherescan_lut(std::span<const float>(q_rot.data(), n), cb, lut, precision);
    nb::dict out;
    out["lut"] = vec_to_numpy_1d(std::move(lut));
    out["delta"] = meta.delta;
    out["eta_lut_max"] = meta.eta_lut_max;
    out["num_subspaces"] = meta.num_subspaces;
    out["num_lines"] = meta.num_lines;
    out["max_q"] = meta.max_q;
    out["is_zero"] = meta.is_zero;
    return out;
}

nb::dict py_build_spherescan_lut_f64(
    F64Arr1D q_rot,
    SphereScanPreset preset,
    SphereScanLutPrecision precision) {
    const auto cb = get_spherescan_codebook(preset);
    const std::size_t n = q_rot.shape(0);
    const std::size_t L = (n + cb.block_dims - 1u) / cb.block_dims;
    std::vector<std::int8_t> lut(L * 128u, 0);
    const auto meta = build_spherescan_lut(std::span<const double>(q_rot.data(), n), cb, lut, precision);
    nb::dict out;
    out["lut"] = vec_to_numpy_1d(std::move(lut));
    out["delta"] = meta.delta;
    out["eta_lut_max"] = meta.eta_lut_max;
    out["num_subspaces"] = meta.num_subspaces;
    out["num_lines"] = meta.num_lines;
    out["max_q"] = meta.max_q;
    out["is_zero"] = meta.is_zero;
    return out;
}

nb::ndarray<nb::numpy, float, nb::ndim<1>> py_score_spherescan_blocks_impl(
    std::size_t num_blocks,
    std::size_t num_subspaces,
    U8Arr1D blocks,
    I8Arr1D lut,
    F32Arr1D scales,
    F32Arr1D biases,
    float delta,
    float query_bias,
    float bias_scale,
    std::size_t num_lines,
    std::uint8_t max_q,
    bool force_scalar) {
    const std::size_t padded_n = num_blocks * kSphereScanBlockSize;
    if (blocks.shape(0) < num_blocks * num_subspaces * kSphereScanBlockSize) {
        throw std::invalid_argument("SphereScan blocks buffer too small.");
    }
    if (lut.shape(0) < num_subspaces * 128u) {
        throw std::invalid_argument("SphereScan lut buffer too small.");
    }
    if (scales.shape(0) < padded_n || biases.shape(0) < padded_n) {
        throw std::invalid_argument("SphereScan scales/biases buffer too small.");
    }
    std::vector<float> out(padded_n, 0.0f);
    if (force_scalar) {
        score_spherescan_blocks_scalar(
            num_blocks, num_subspaces, blocks.data(), lut.data(),
            scales.data(), biases.data(), out.data(),
            delta, query_bias, bias_scale);
    } else {
        score_spherescan_blocks(
            num_blocks, num_subspaces, blocks.data(), lut.data(),
            scales.data(), biases.data(), out.data(),
            delta, query_bias, bias_scale, num_lines, max_q);
    }
    return vec_to_numpy_1d(std::move(out));
}

nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>> py_score_spherescan_block32_raw_impl(
    U8Arr1D block_codes,
    I8Arr1D lut,
    std::size_t num_subspaces,
    std::size_t num_lines,
    std::uint8_t max_q,
    bool force_scalar) {
    if (block_codes.shape(0) < num_subspaces * kSphereScanBlockSize32) {
        throw std::invalid_argument("SphereScan block32 buffer too small.");
    }
    if (lut.shape(0) < num_subspaces * 128u) {
        throw std::invalid_argument("SphereScan lut buffer too small.");
    }
    std::vector<std::int32_t> out(kSphereScanBlockSize32, 0);
    if (force_scalar) {
        score_spherescan_block32_raw_scalar(block_codes.data(), lut.data(), num_subspaces, out.data());
    } else {
        score_spherescan_block32_raw(block_codes.data(), lut.data(), num_subspaces, out.data(), num_lines, max_q);
    }
    return vec_to_numpy_1d(std::move(out));
}

} // namespace

NB_MODULE(_cone_rabitq_ext, m) {
    m.doc() = "C++20 SIMD core for Cone-RaBitQ (spherical_wilson, cone_axis, rotators, quantizers, fastscan)";

    m.attr("DEFAULT_ROT_SEED") = kDefaultRotSeed;
    m.attr("BLOCK_SIZE") = kBlockSize;
    m.attr("SPHERESCAN_BLOCK_SIZE") = kSphereScanBlockSize;
    m.attr("SPHERESCAN_BLOCK_SIZE32") = kSphereScanBlockSize32;
    m.attr("GROUP_DIMS") = kGroupDims;
    m.attr("PLANE1_TAU_Z") = kPlane1TauZ;
    m.attr("WILSON_U_768_1E3") = kWilsonU768_1e3;
    m.attr("WILSON_U_768_1E4") = kWilsonU768_1e4;

    m.def("active_simd_backend", &active_simd_backend);

    nb::enum_<Metric>(m, "Metric")
        .value("Cosine", Metric::Cosine)
        .value("InnerProduct", Metric::InnerProduct)
        .value("L2", Metric::L2);

    nb::enum_<RotatorKind>(m, "RotatorKind")
        .value("Haar", RotatorKind::Haar)
        .value("PaddedFht", RotatorKind::PaddedFht)
        .value("Wht3Mix3", RotatorKind::Wht3Mix3)
        .value("KroneckerHadamard", RotatorKind::KroneckerHadamard);

    nb::enum_<SphereScanPreset>(m, "SphereScanPreset")
        .value("D16_NR16", SphereScanPreset::D16_NR16)
        .value("D16_NRLp", SphereScanPreset::D16_NRLp)
        .value("D16_Remez", SphereScanPreset::D16_Remez)
        .value("D8_Lloyd", SphereScanPreset::D8_Lloyd)
        .value("D8_Remez", SphereScanPreset::D8_Remez)
        .value("D12_Lloyd", SphereScanPreset::D12_Lloyd)
        .value("D24_Lloyd", SphereScanPreset::D24_Lloyd);

    nb::enum_<SphereScanLutPrecision>(m, "SphereScanLutPrecision")
        .value("Signed7Bit", SphereScanLutPrecision::Signed7Bit)
        .value("Signed8Bit", SphereScanLutPrecision::Signed8Bit);

    m.def("is_wht3_mix3_dim", &is_wht3_mix3_dim, nb::arg("dims"));
    m.def("is_kronecker_hadamard_dim", &is_kronecker_hadamard_dim, nb::arg("dims"));
    m.def("is_exact_flat_hadamard_dim", &is_exact_flat_hadamard_dim, nb::arg("dims"));
    m.def("next_kronecker_hadamard_dim", &next_kronecker_hadamard_dim, nb::arg("dims"));

    // Spherical-Wilson primitives
    m.def("compute_spherical_quantile_u", &compute_spherical_quantile_u,
          nb::arg("dims"), nb::arg("delta") = kWilsonDeltaDefault);
    m.def("compute_tan_from_alignment", &compute_tan_from_alignment, nb::arg("alignment_c"));
    m.def("compute_rabitq_1bit_tan", &compute_rabitq_1bit_tan,
          nb::arg("res_norm"), nb::arg("scale1"), nb::arg("dims"));
    m.def("recover_unit_residual_norm", &recover_unit_residual_norm,
          nb::arg("bias_x_mu"), nb::arg("mu_norm_sq"));
    m.def(
        "spherical_wilson_interval",
        [](double rho_hat, double w) {
            auto iv = spherical_wilson_interval(rho_hat, w);
            return std::make_tuple(iv.lower, iv.upper);
        },
        nb::arg("rho_hat"), nb::arg("w"));
    m.def("spherical_wilson_upper_bound", &spherical_wilson_upper_bound,
          nb::arg("rho_hat"), nb::arg("w"));
    m.def("spherical_wilson_upper_bound_with_lut_error",
          &spherical_wilson_upper_bound_with_lut_error,
          nb::arg("rho_hat_lut"), nb::arg("w"), nb::arg("eta_lut"));
    m.def("inner_product_upper_bound", &inner_product_upper_bound,
          nb::arg("est_res_dot_q_perp"), nb::arg("res_norm"), nb::arg("q_perp_norm"),
          nb::arg("tan_theta"), nb::arg("u_delta"), nb::arg("bias_term"),
          nb::arg("eta_lut_rho") = 0.0);
    m.def("l2_sq_lower_bound", &l2_sq_lower_bound,
          nb::arg("x_norm_sq"), nb::arg("q_norm_sq"), nb::arg("alpha_star"),
          nb::arg("bias_x_mu"), nb::arg("query_bias"), nb::arg("est_res_dot_q_perp"),
          nb::arg("res_norm"), nb::arg("q_perp_norm"), nb::arg("tan_theta"),
          nb::arg("u_delta"), nb::arg("eta_lut_rho") = 0.0);

    // Cone-axis primitives
    m.def("compute_alpha_star_projection", &py_compute_alpha_star_projection,
          nb::arg("query"), nb::arg("mean_vec"));
    m.def("reconstruct_inner_product", &reconstruct_inner_product,
          nb::arg("res_dot_q_proj"), nb::arg("alpha_star"),
          nb::arg("bias_x_mu"), nb::arg("query_bias") = 0.0);
    m.def("reconstruct_l2_sq", &reconstruct_l2_sq,
          nb::arg("x_norm_sq"), nb::arg("q_norm_sq"), nb::arg("res_dot_q_proj"),
          nb::arg("alpha_star"), nb::arg("bias_x_mu"), nb::arg("query_bias") = 0.0);
    m.def("factored_alpha_star_beta", &factored_alpha_star_beta,
          nb::arg("bias_x_mu"), nb::arg("quantized_res_dot_mu"));
    m.def("factored_residual_dot_q_perp", &factored_residual_dot_q_perp,
          nb::arg("quantized_res_dot_q"), nb::arg("alpha_star"),
          nb::arg("quantized_res_dot_mu"));
    m.def("reconstruct_factored_ip", &reconstruct_factored_ip,
          nb::arg("quantized_res_dot_q"), nb::arg("alpha_star"),
          nb::arg("beta_i"), nb::arg("query_bias") = 0.0);
    m.def("reconstruct_factored_l2_sq", &reconstruct_factored_l2_sq,
          nb::arg("x_norm_sq"), nb::arg("q_norm_sq"), nb::arg("quantized_res_dot_q"),
          nb::arg("alpha_star"), nb::arg("beta_i"), nb::arg("query_bias") = 0.0);
    m.def("ivf_double_sided_degrades", &ivf_double_sided_degrades,
          nb::arg("q_dot_mu"), nb::arg("mu_norm_sq"));
    m.def("pythagorean_split_gain", &py_pythagorean_split_gain,
          nb::arg("weights"), nb::arg("sub_means"), nb::arg("parent_mean"));

    // Rotator class
    nb::class_<Rotator>(m, "Rotator")
        .def(nb::init<std::size_t, RotatorKind, std::uint32_t>(),
             nb::arg("dims"), nb::arg("kind") = RotatorKind::PaddedFht,
             nb::arg("seed") = kDefaultRotSeed)
        .def_prop_ro("dims", &Rotator::dims)
        .def_prop_ro("padded_dims", &Rotator::padded_dims)
        .def_prop_ro("kind", &Rotator::kind)
        .def_prop_ro("seed", &Rotator::seed)
        .def_prop_ro("is_exact_flat_hadamard", &Rotator::is_exact_flat_hadamard)
        .def(
            "rotate",
            [](const Rotator& self, F32Arr1D vec) {
                return vec_to_numpy_1d(self.rotate(std::span<const float>(vec.data(), vec.shape(0))));
            },
            nb::arg("vec"))
        .def(
            "rotate_double",
            [](const Rotator& self, F32Arr1D vec) {
                return vec_to_numpy_1d(
                    self.rotate_double(std::span<const float>(vec.data(), vec.shape(0))));
            },
            nb::arg("vec"))
        .def("haar_matrix", [](const Rotator& self) {
            const auto mat = self.haar_matrix();
            if (mat.empty()) {
                return vec_to_numpy_2d(std::vector<double>{}, 0, 0);
            }
            const std::size_t n = self.padded_dims();
            return vec_to_numpy_2d(std::vector<double>(mat.begin(), mat.end()), n, n);
        });

    // Quantizers & FastScan
    m.def("encode_1bit_batch", &py_encode_1bit_batch,
          nb::arg("vectors"), nb::arg("mean_vec"), nb::arg("rotator"),
          nb::arg("bit_plane2") = false);
    m.def("encode_extended_b", &py_encode_extended_b,
          nb::arg("vec"), nb::arg("mean_vec"), nb::arg("rotator"), nb::arg("bits"));
    m.def("score_extended_b_residual", &py_score_extended_b_residual,
          nb::arg("codes"), nb::arg("bits"), nb::arg("scale_b"), nb::arg("q_rot"));
    m.def("build_lut6", &py_build_lut6, nb::arg("q_rot"));
    m.def(
        "score_blocks",
        [](std::size_t num_blocks, std::size_t num_groups, U8Arr1D blocks, U8Arr1D lut,
           F32Arr1D scales, F32Arr1D biases, float delta, float lo_total,
           float query_bias, float bias_scale) {
            return py_score_blocks_impl(
                num_blocks, num_groups, blocks, lut, scales, biases,
                delta, lo_total, query_bias, bias_scale, false);
        },
        nb::arg("num_blocks"), nb::arg("num_groups"), nb::arg("blocks"), nb::arg("lut"),
        nb::arg("scales"), nb::arg("biases"), nb::arg("delta"), nb::arg("lo_total"),
        nb::arg("query_bias") = 0.0f, nb::arg("bias_scale") = 1.0f);
    m.def(
        "score_blocks_scalar",
        [](std::size_t num_blocks, std::size_t num_groups, U8Arr1D blocks, U8Arr1D lut,
           F32Arr1D scales, F32Arr1D biases, float delta, float lo_total,
           float query_bias, float bias_scale) {
            return py_score_blocks_impl(
                num_blocks, num_groups, blocks, lut, scales, biases,
                delta, lo_total, query_bias, bias_scale, true);
        },
        nb::arg("num_blocks"), nb::arg("num_groups"), nb::arg("blocks"), nb::arg("lut"),
        nb::arg("scales"), nb::arg("biases"), nb::arg("delta"), nb::arg("lo_total"),
        nb::arg("query_bias") = 0.0f, nb::arg("bias_scale") = 1.0f);
    m.def("score_plane1_candidates", &py_score_plane1_candidates,
          nb::arg("cand_indices"), nb::arg("cand_s1"), nb::arg("num_groups"),
          nb::arg("plane1"), nb::arg("lut"), nb::arg("scales1"), nb::arg("scales2"),
          nb::arg("biases"), nb::arg("delta"), nb::arg("lo_total"),
          nb::arg("query_bias") = 0.0f, nb::arg("bias_scale") = 1.0f);

    // SphereScan (0.500 bpd 16D & 1.000 bpd 8D zero-decomposition-loss antipodal FastScan)
    m.def("spherescan_preset_info", &py_spherescan_preset_info, nb::arg("preset"));
    m.def("encode_spherescan_batch", &py_encode_spherescan_batch,
          nb::arg("vectors"), nb::arg("mean_vec"), nb::arg("rotator"),
          nb::arg("preset") = SphereScanPreset::D16_NR16,
          nb::arg("pack_block32") = false);
    m.def("build_spherescan_lut", &py_build_spherescan_lut_f32,
          nb::arg("q_rot"),
          nb::arg("preset") = SphereScanPreset::D16_NR16,
          nb::arg("precision") = SphereScanLutPrecision::Signed7Bit);
    m.def("build_spherescan_lut", &py_build_spherescan_lut_f64,
          nb::arg("q_rot"),
          nb::arg("preset") = SphereScanPreset::D16_NR16,
          nb::arg("precision") = SphereScanLutPrecision::Signed7Bit);
    m.def(
        "score_spherescan_blocks",
        [](std::size_t num_blocks, std::size_t num_subspaces, U8Arr1D blocks, I8Arr1D lut,
           F32Arr1D scales, F32Arr1D biases, float delta, float query_bias, float bias_scale,
           std::size_t num_lines, std::uint8_t max_q) {
            return py_score_spherescan_blocks_impl(
                num_blocks, num_subspaces, blocks, lut, scales, biases,
                delta, query_bias, bias_scale, num_lines, max_q, false);
        },
        nb::arg("num_blocks"), nb::arg("num_subspaces"), nb::arg("blocks"), nb::arg("lut"),
        nb::arg("scales"), nb::arg("biases"), nb::arg("delta"),
        nb::arg("query_bias") = 0.0f, nb::arg("bias_scale") = 1.0f,
        nb::arg("num_lines") = 128u, nb::arg("max_q") = 63u);
    m.def(
        "score_spherescan_blocks_scalar",
        [](std::size_t num_blocks, std::size_t num_subspaces, U8Arr1D blocks, I8Arr1D lut,
           F32Arr1D scales, F32Arr1D biases, float delta, float query_bias, float bias_scale) {
            return py_score_spherescan_blocks_impl(
                num_blocks, num_subspaces, blocks, lut, scales, biases,
                delta, query_bias, bias_scale, 128u, 63u, true);
        },
        nb::arg("num_blocks"), nb::arg("num_subspaces"), nb::arg("blocks"), nb::arg("lut"),
        nb::arg("scales"), nb::arg("biases"), nb::arg("delta"),
        nb::arg("query_bias") = 0.0f, nb::arg("bias_scale") = 1.0f);
    m.def(
        "score_spherescan_block32_raw",
        [](U8Arr1D block_codes, I8Arr1D lut, std::size_t num_subspaces,
           std::size_t num_lines, std::uint8_t max_q) {
            return py_score_spherescan_block32_raw_impl(
                block_codes, lut, num_subspaces, num_lines, max_q, false);
        },
        nb::arg("block_codes"), nb::arg("lut"), nb::arg("num_subspaces"),
        nb::arg("num_lines") = 128u, nb::arg("max_q") = 63u);
    m.def(
        "score_spherescan_block32_raw_scalar",
        [](U8Arr1D block_codes, I8Arr1D lut, std::size_t num_subspaces) {
            return py_score_spherescan_block32_raw_impl(
                block_codes, lut, num_subspaces, 128u, 63u, true);
        },
        nb::arg("block_codes"), nb::arg("lut"), nb::arg("num_subspaces"));
}
