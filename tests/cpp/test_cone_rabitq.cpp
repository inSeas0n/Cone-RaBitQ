#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "cone_rabitq/cone_rabitq.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
        ++g_failures;
    }
}

#define EXPECT(cond) check((cond), #cond, __LINE__)

std::vector<float> make_random_vec(std::mt19937_64& rng, std::size_t dims, bool normalize) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dims);
    double sq = 0.0;
    for (std::size_t i = 0; i < dims; ++i) {
        v[i] = dist(rng);
        sq += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    if (normalize && sq > 0.0) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (float& x : v) x *= inv;
    }
    return v;
}

void test_spherical_wilson() {
    using namespace cone_rabitq;
    EXPECT(std::abs(compute_spherical_quantile_u(768, 1e-3) - kWilsonU768_1e3) < 1e-12);
    EXPECT(std::abs(compute_spherical_quantile_u(768, 1e-4) - kWilsonU768_1e4) < 1e-12);

    const double u_3072 = compute_spherical_quantile_u(3072, 1e-4);
    EXPECT(u_3072 > 0.05 && u_3072 < 0.09);

    // Unity clamp above 1.0 (Theorem 1 wrong-branch downturn guard).
    EXPECT(spherical_wilson_upper_bound(1.005, 0.15) == 1.0);
    EXPECT(spherical_wilson_upper_bound(1.0, 0.15) == 1.0);

    // Strict monotonicity and LUT perturbation bound (Corollary 1).
    const double ub1 = spherical_wilson_upper_bound(0.45, 0.18);
    const double ub2 = spherical_wilson_upper_bound_with_lut_error(0.45, 0.18, 0.02);
    EXPECT(ub2 > ub1 && ub2 <= 1.0);

    // Interval subset dominance vs [shat - w, shat + w].
    const auto iv = spherical_wilson_interval(0.35, 0.22);
    EXPECT(iv.lower >= 0.35 - 0.22 - 1e-12);
    EXPECT(iv.upper <= 0.35 + 0.22 + 1e-12);
    EXPECT((iv.upper - iv.lower) < 2.0 * 0.22);

    // Zero-byte unit residual norm recovery.
    const double m_sq = 0.64;
    const double bias = 0.72;
    const double r_rec = recover_unit_residual_norm(bias, m_sq);
    EXPECT(std::abs(r_rec * r_rec - (1.0 - 2.0 * bias + m_sq)) < 1e-12);
}

void test_cone_axis_all_metrics() {
    using namespace cone_rabitq;
    std::mt19937_64 rng(20261206ull);
    constexpr std::size_t D = 768;

    auto mu = make_random_vec(rng, D, true);
    for (float& m : mu) m *= 0.81f;

    // Unnormalized query and data vector (general IP + L2 test).
    auto q = make_random_vec(rng, D, false);
    auto x = make_random_vec(rng, D, false);

    const auto proj = compute_alpha_star_projection(q, mu);
    const double dot_proj_mu = dot_f64(proj.q_proj, mu);
    EXPECT(std::abs(dot_proj_mu) < 1e-4);

    std::vector<float> res(D);
    for (std::size_t i = 0; i < D; ++i) res[i] = x[i] - mu[i];
    const double res_dot_qproj = dot_f64(res, proj.q_proj);
    const double bias = dot_f64(x, mu);
    const double exact_ip = dot_f64(x, q);
    const double rec_ip =
        reconstruct_inner_product(res_dot_qproj, proj.meta.alpha_star, bias, proj.meta.query_bias);
    EXPECT(std::abs(rec_ip - exact_ip) < 1e-3);

    const double exact_l2 = l2_sq_f64(x, q);
    const double rec_l2 = reconstruct_l2_sq(
        norm_sq_f64(x), norm_sq_f64(q), res_dot_qproj, proj.meta.alpha_star, bias, proj.meta.query_bias);
    EXPECT(std::abs(rec_l2 - exact_l2) < 1e-2);

    // Zero-LUT-rebuild shared-query factored alpha* exact algebraic equivalence.
    const double q_res_dot = dot_f64(res, q);
    const double mu_res_dot = dot_f64(res, mu);
    const double beta_i = factored_alpha_star_beta(bias, mu_res_dot);
    const double factored_res_perp = factored_residual_dot_q_perp(q_res_dot, proj.meta.alpha_star, mu_res_dot);
    EXPECT(std::abs(factored_res_perp - res_dot_qproj) < 1e-3);
    const double factored_ip = reconstruct_factored_ip(q_res_dot, proj.meta.alpha_star, beta_i, proj.meta.query_bias);
    EXPECT(std::abs(factored_ip - exact_ip) < 1e-3);
    const double factored_l2 = reconstruct_factored_l2_sq(
        norm_sq_f64(x), norm_sq_f64(q), q_res_dot, proj.meta.alpha_star, beta_i, proj.meta.query_bias);
    EXPECT(std::abs(factored_l2 - exact_l2) < 1e-2);

    // Out-of-cone IVF degradation check: q_dot_mu < 0.5 * ||mu||^2.
    EXPECT(ivf_double_sided_degrades(0.16, 0.64));
    EXPECT(!ivf_double_sided_degrades(0.45, 0.64));

    // Theorem 3 Pythagorean split gain.
    const std::vector<float> sub1 = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> sub2 = {-1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> sub_flat;
    sub_flat.insert(sub_flat.end(), sub1.begin(), sub1.end());
    sub_flat.insert(sub_flat.end(), sub2.begin(), sub2.end());
    const std::vector<float> parent = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<double> weights = {0.5, 0.5};
    const double gain = pythagorean_split_gain(weights, sub_flat, parent, 4);
    EXPECT(std::abs(gain - 1.0) < 1e-12);
}

void test_rotators_orthogonality() {
    using namespace cone_rabitq;
    std::mt19937_64 rng(777ull);

    // 1. Haar O(64) exact orthogonality P^T P = I.
    {
        Rotator haar(64, RotatorKind::Haar, kDefaultRotSeed);
        const auto mat = haar.haar_matrix();
        double max_err = 0.0;
        for (std::size_t i = 0; i < 64; ++i) {
            for (std::size_t j = 0; j < 64; ++j) {
                double dot = 0.0;
                for (std::size_t k = 0; k < 64; ++k) {
                    dot += mat[i * 64 + k] * mat[j * 64 + k];
                }
                const double target = (i == j) ? 1.0 : 0.0;
                max_err = std::max(max_err, std::abs(dot - target));
            }
        }
        EXPECT(max_err < 1e-12);
    }

    // 2. PaddedFht on non-power-of-two D = 960 (GIST-1M) preserves inner products.
    {
        Rotator fht(960, RotatorKind::PaddedFht, kDefaultRotSeed);
        EXPECT(fht.padded_dims() == 1024);
        auto x = make_random_vec(rng, 960, true);
        auto y = make_random_vec(rng, 960, true);
        auto rx = fht.rotate_double(x);
        auto ry = fht.rotate_double(y);
        double rot_dot = 0.0;
        for (std::size_t i = 0; i < fht.padded_dims(); ++i) rot_dot += rx[i] * ry[i];
        EXPECT(std::abs(rot_dot - dot_f64(x, y)) < 1e-12);
    }

    // 3. Wht3Mix3 across 384, 768, 1536, 3072 preserves inner products with zero padding.
    for (std::size_t d : {std::size_t{384}, std::size_t{768}, std::size_t{1536}, std::size_t{3072}}) {
        Rotator wht(d, RotatorKind::Wht3Mix3, kDefaultRotSeed);
        EXPECT(wht.padded_dims() == d);
        auto x = make_random_vec(rng, d, true);
        auto y = make_random_vec(rng, d, true);
        auto rx = wht.rotate_double(x);
        auto ry = wht.rotate_double(y);
        double rot_dot = 0.0;
        for (std::size_t i = 0; i < d; ++i) rot_dot += rx[i] * ry[i];
        EXPECT(std::abs(rot_dot - dot_f64(x, y)) < 1e-11);
    }
}

void test_quantizers_and_extended_b() {
    using namespace cone_rabitq;
    std::mt19937_64 rng(999ull);
    constexpr std::size_t D = 768;
    Rotator rot(D, RotatorKind::Wht3Mix3, kDefaultRotSeed);
    auto mu = make_random_vec(rng, D, true);
    for (float& m : mu) m *= 0.75f;
    auto x = make_random_vec(rng, D, true);
    auto q = make_random_vec(rng, D, true);

    const auto e1 = encode_1bit(x, mu, rot);
    const auto e1p1 = encode_1plus1(x, mu, rot);
    const auto eb1 = encode_extended_b(x, mu, rot, 1);
    const auto eb2 = encode_extended_b(x, mu, rot, 2);
    const auto eb4 = encode_extended_b(x, mu, rot, 4);
    const auto eb6 = encode_extended_b(x, mu, rot, 6);

    // 1-bit Extended RaBitQ must match encode_1bit exactly.
    EXPECT(std::abs(e1.scale1 - eb1.scale_b) < 1e-6f);
    EXPECT(std::abs(e1.alignment_c1 - eb1.alignment_cb) < 1e-6f);

    // Zero-byte tan1 recovery matches exact tan1.
    const double tan_rec = compute_rabitq_1bit_tan(e1.res_norm, e1.scale1, D);
    EXPECT(std::abs(tan_rec - e1.tan1) < 1e-4);

    // Strict alignment improvement and tangent shrinkage as bits increase.
    EXPECT(e1p1.alignment_c2 > e1.alignment_c1);
    EXPECT(e1p1.tan2 < e1.tan1);
    EXPECT(eb1.alignment_cb < eb2.alignment_cb);
    EXPECT(eb2.alignment_cb < eb4.alignment_cb);
    EXPECT(eb4.alignment_cb < eb6.alignment_cb);
    EXPECT(eb6.alignment_cb > 0.995f);

    // Extended B-bit reconstruction accuracy with alpha* projection.
    const auto proj = compute_alpha_star_projection(q, mu);
    const auto q_rot = rot.rotate_double(proj.q_proj);
    const double res_est_6 = score_extended_b_residual(eb6, q_rot);
    const double ip_est_6 = reconstruct_inner_product(
        res_est_6, proj.meta.alpha_star, eb6.bias, proj.meta.query_bias);
    const double ip_exact = dot_f64(x, q);
    EXPECT(std::abs(ip_est_6 - ip_exact) < 0.01);
}

void test_fastscan_simd_bit_exact_and_u16_overflow_safety() {
    using namespace cone_rabitq;
    std::mt19937_64 rng(424242ull);

    // Test 768d, 960d (padded 1024d), 3072d, and 4096d (max u16 sum = 64,512 > 32,767!).
    for (std::size_t dims : {std::size_t{768}, std::size_t{960}, std::size_t{3072}, std::size_t{4096}}) {
        const RotatorKind rk =
            is_wht3_mix3_dim(dims) ? RotatorKind::Wht3Mix3 : RotatorKind::PaddedFht;
        Rotator rot(dims, rk, kDefaultRotSeed);
        const std::size_t d_eff = rot.padded_dims();
        const std::size_t num_groups = d_eff / kGroupDims;

        constexpr std::size_t N = 96; // 3 full FastScan blocks
        constexpr std::size_t num_blocks = N / kBlockSize;

        auto mu = make_random_vec(rng, dims, true);
        for (float& m : mu) m *= 0.7f;

        std::vector<std::uint8_t> blocks(num_blocks * num_groups * 16u, 0);
        std::vector<float> scales(N, 0.0f);
        std::vector<float> biases(N, 0.0f);
        std::vector<float> scales2(N, 0.0f);
        std::vector<std::uint8_t> plane1(N * (num_groups / 2u), 0);

        for (std::size_t i = 0; i < N; ++i) {
            auto x = make_random_vec(rng, dims, true);
            const auto e = encode_1plus1(x, mu, rot);
            pack_nibbles_into_block(e.plane0.nibbles, i, num_groups, blocks);
            scales[i] = e.plane0.scale1;
            biases[i] = e.plane0.bias;
            scales2[i] = e.scale2;
            std::copy(
                e.plane1_packed.begin(),
                e.plane1_packed.end(),
                plane1.begin() + static_cast<std::ptrdiff_t>(i * (num_groups / 2u)));
        }

        auto q = make_random_vec(rng, dims, true);
        const auto proj = compute_alpha_star_projection(q, mu);
        const auto q_rot = rot.rotate_double(proj.q_proj);

        std::vector<std::uint8_t> lut(num_groups * 16u, 0);
        const auto lut_meta = build_lut6(q_rot, lut);
        EXPECT(!lut_meta.is_zero);

        std::vector<float> out_scalar(N, 0.0f);
        std::vector<float> out_simd(N, 0.0f);
        const float q_bias = static_cast<float>(proj.meta.query_bias);
        const float b_scale = static_cast<float>(proj.meta.alpha_star);

        score_blocks_scalar(
            num_blocks, num_groups, blocks.data(), lut.data(),
            scales.data(), biases.data(), out_scalar.data(),
            lut_meta.delta, lut_meta.lo_total, q_bias, b_scale);

        score_blocks(
            num_blocks, num_groups, blocks.data(), lut.data(),
            scales.data(), biases.data(), out_simd.data(),
            lut_meta.delta, lut_meta.lo_total, q_bias, b_scale);

        float max_diff = 0.0f;
        for (std::size_t i = 0; i < N; ++i) {
            max_diff = std::max(max_diff, std::abs(out_scalar[i] - out_simd[i]));
        }
        EXPECT(max_diff == 0.0f);

        // Explicitly stress max LUT6 entry = 63 across ALL 1024 groups at D = 4096 (sum = 64,512 > 32,767!)
        if (d_eff == 4096) {
            std::vector<std::uint8_t> max_lut(num_groups * 16u, 63u);
            std::vector<float> s_max(N, 0.0f);
            std::vector<float> d_max(N, 0.0f);
            score_blocks_scalar(
                num_blocks, num_groups, blocks.data(), max_lut.data(),
                scales.data(), biases.data(), s_max.data(),
                1.0f, 0.0f, 0.0f, 0.0f);
            score_blocks(
                num_blocks, num_groups, blocks.data(), max_lut.data(),
                scales.data(), biases.data(), d_max.data(),
                1.0f, 0.0f, 0.0f, 0.0f);
            for (std::size_t i = 0; i < N; ++i) {
                EXPECT(s_max[i] == d_max[i]);
                EXPECT(s_max[i] > 0.0f); // Would be negative if signed i16 overflowed!
            }
        }

        // Progressive 1+1 Plane-1 candidate refinement test.
        std::vector<std::int32_t> cand_idx = {0, 7, 19, 31, 48, 95};
        std::vector<float> cand_s1(cand_idx.size());
        for (std::size_t c = 0; c < cand_idx.size(); ++c) {
            cand_s1[c] = out_simd[static_cast<std::size_t>(cand_idx[c])];
        }
        std::vector<float> out_s2(cand_idx.size(), 0.0f);
        score_plane1_candidates(
            cand_idx.size(), cand_idx.data(), cand_s1.data(), num_groups,
            plane1.data(), lut.data(), scales.data(), scales2.data(), biases.data(),
            out_s2.data(), lut_meta.delta, lut_meta.lo_total, q_bias, b_scale);
        for (float v : out_s2) {
            EXPECT(std::isfinite(v));
        }
    }
}

} // namespace

int main() {
    std::cout << "Running Cone-RaBitQ C++20 unit tests (backend="
              << cone_rabitq::active_simd_backend() << ")\n";
    test_spherical_wilson();
    test_cone_axis_all_metrics();
    test_rotators_orthogonality();
    test_quantizers_and_extended_b();
    test_fastscan_simd_bit_exact_and_u16_overflow_safety();
    if (g_failures > 0) {
        std::cerr << g_failures << " assertion(s) failed.\n";
        return 1;
    }
    std::cout << "All C++20 tests PASSED (0 failures).\n";
    return 0;
}
