#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

    // H14b regression: spherical_wilson_interval soundness & monotonicity on
    // (-sqrt(1+w^2), -1) and (1, sqrt(1+w^2)), matching spherical_wilson_upper_bound.
    for (double w : {0.05, 0.15, 0.5, 1.0, 2.5}) {
        const double crit = std::sqrt(1.0 + w * w);
        const double mid_pos = 0.5 * (1.0 + crit);
        const auto iv_pos = spherical_wilson_interval(mid_pos, w);
        const auto iv_neg = spherical_wilson_interval(-mid_pos, w);
        EXPECT(iv_pos.upper == 1.0);
        EXPECT(iv_pos.lower <= 1.0 / crit + 1e-12);
        EXPECT(iv_neg.lower == -1.0);
        EXPECT(iv_neg.upper >= -1.0 / crit - 1e-12);
        EXPECT(std::abs(iv_neg.upper + iv_pos.lower) < 1e-12);
        double prev_lo = -2.0;
        double prev_hi = -2.0;
        for (int k = -200; k <= 200; ++k) {
            const double r = static_cast<double>(k) / 100.0;
            const auto cur = spherical_wilson_interval(r, w);
            EXPECT(cur.lower <= cur.upper + 1e-12);
            EXPECT(cur.lower >= prev_lo - 1e-12);
            EXPECT(cur.upper >= prev_hi - 1e-12);
            EXPECT(std::abs(cur.upper - spherical_wilson_upper_bound(r, w)) < 1e-12);
            prev_lo = cur.lower;
            prev_hi = cur.upper;
        }
    }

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

    // 4. KroneckerHadamard factorization, zero-padding, exact flatness, orthogonality, & edge cases.
    {
        EXPECT(!is_kronecker_hadamard_dim(0));
        EXPECT(!is_kronecker_hadamard_dim(1));
        EXPECT(!is_kronecker_hadamard_dim(3));
        EXPECT(is_kronecker_hadamard_dim(4));
        EXPECT(next_kronecker_hadamard_dim(0) == 4);
        EXPECT(next_kronecker_hadamard_dim(1) == 4);
        EXPECT(next_kronecker_hadamard_dim(3) == 4);
        EXPECT(next_kronecker_hadamard_dim(5) == 8);
        EXPECT(next_kronecker_hadamard_dim(12) == 12);
        EXPECT(next_kronecker_hadamard_dim(20) == 24);
        EXPECT(next_kronecker_hadamard_dim(36) == 40);
        EXPECT(next_kronecker_hadamard_dim(60) == 64);
        EXPECT(next_kronecker_hadamard_dim(100) == 120);
        EXPECT(next_kronecker_hadamard_dim(180) == 192);
        EXPECT(next_kronecker_hadamard_dim(300) == 320);
        EXPECT(next_kronecker_hadamard_dim(3584) == 3840);
        for (std::size_t d = 13u; d <= 512u; ++d) {
            const std::size_t p = next_kronecker_hadamard_dim(d);
            EXPECT(p >= d && (p % 8u == 0u) && is_kronecker_hadamard_dim(p));
        }

        // Overflow saturation guards (must never infinite-loop near SIZE_MAX).
        constexpr std::size_t kMaxPow2 =
            std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 1);
        EXPECT(next_power_of_two(kMaxPow2) == kMaxPow2);
        EXPECT(next_power_of_two(kMaxPow2 + 1u) == kMaxPow2);
        EXPECT(next_power_of_two(std::numeric_limits<std::size_t>::max()) == kMaxPow2);
        EXPECT(next_kronecker_hadamard_dim(kMaxPow2) == kMaxPow2);
        EXPECT(next_kronecker_hadamard_dim(kMaxPow2 + 1u) == kMaxPow2);
        EXPECT(next_kronecker_hadamard_dim(std::numeric_limits<std::size_t>::max()) == kMaxPow2);

        // Zero-padding exact flat Hadamard dimensions (all entries exact +-1/sqrt(D), <=12 or %8==0).
        EXPECT(is_kronecker_hadamard_dim(20) && is_exact_flat_hadamard_dim(20));
        for (std::size_t d : {std::size_t{12}, std::size_t{24}, std::size_t{48},
                              std::size_t{384}, std::size_t{400}, std::size_t{640},
                              std::size_t{768}, std::size_t{800}, std::size_t{960}, std::size_t{1152},
                              std::size_t{1280}, std::size_t{1536}, std::size_t{2560},
                              std::size_t{3072}, std::size_t{4096}, std::size_t{5120}}) {
            EXPECT(is_kronecker_hadamard_dim(d));
            EXPECT(is_exact_flat_hadamard_dim(d));
            Rotator kh(d, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
            EXPECT(kh.padded_dims() == d);
            EXPECT(kh.is_exact_flat_hadamard());
            auto x = make_random_vec(rng, d, true);
            auto y = make_random_vec(rng, d, true);
            auto rx = kh.rotate_double(x);
            auto ry = kh.rotate_double(y);
            double rot_dot = 0.0;
            for (std::size_t i = 0; i < d; ++i) rot_dot += rx[i] * ry[i];
            EXPECT(std::abs(rot_dot - dot_f64(x, y)) < 1e-11);
            // Exercise rotate_f32 (both stack path <= 4096 and heap path > 4096 at 5120).
            auto rx32 = kh.rotate(x);
            EXPECT(rx32.size() == d);
            EXPECT(std::abs(static_cast<double>(rx32[0]) - rx[0]) < 1e-5);
        }

        // Zero-padding GF(9) Conference dimensions (120 = H12 x C10, 200 = H20 x C10, 1000 = C10^3).
        EXPECT(is_kronecker_hadamard_dim(100) && !is_exact_flat_hadamard_dim(100));
        for (std::size_t d : {std::size_t{120}, std::size_t{200}, std::size_t{1000}}) {
            EXPECT(is_kronecker_hadamard_dim(d));
            EXPECT(!is_exact_flat_hadamard_dim(d));
            Rotator kh(d, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
            EXPECT(kh.padded_dims() == d);
            EXPECT(!kh.is_exact_flat_hadamard());
            auto x = make_random_vec(rng, d, true);
            auto y = make_random_vec(rng, d, true);
            auto rx = kh.rotate_double(x);
            auto ry = kh.rotate_double(y);
            double rot_dot = 0.0;
            for (std::size_t i = 0; i < d; ++i) rot_dot += rx[i] * ry[i];
            EXPECT(std::abs(rot_dot - dot_f64(x, y)) < 1e-11);
        }

        // Minimal-padding arbitrary non-smooth & 4-mod-8 dimensions (1, 3, 20, 100, 300, 700, 3584).
        for (std::size_t d : {std::size_t{1}, std::size_t{3}, std::size_t{20}, std::size_t{100},
                              std::size_t{300}, std::size_t{700}, std::size_t{3584}}) {
            Rotator kh(d, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
            EXPECT(kh.padded_dims() >= d);
            EXPECT(kh.padded_dims() == next_kronecker_hadamard_dim(d));
            auto x = make_random_vec(rng, d, true);
            auto y = make_random_vec(rng, d, true);
            auto rx = kh.rotate_double(x);
            auto ry = kh.rotate_double(y);
            double rot_dot = 0.0;
            for (std::size_t i = 0; i < kh.padded_dims(); ++i) rot_dot += rx[i] * ry[i];
            EXPECT(std::abs(rot_dot - dot_f64(x, y)) < 1e-11);
            if (d > 12u) {
                EXPECT(kh.padded_dims() % 8u == 0u);
                std::vector<float> zero_mu(d, 0.0f);
                const auto e1p1 = encode_1plus1(x, zero_mu, kh);
                EXPECT(e1p1.plane1_packed.size() == kh.padded_dims() / 8u);
            }
        }

        // Edge cases: zero vector, NaN/Inf sanitization, extreme float32 magnitudes (1e30, 1e-30), error paths.
        {
            Rotator kh768(768, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
            std::vector<float> zeros(768, 0.0f);
            auto rz = kh768.rotate_double(zeros);
            for (double v : rz) EXPECT(v == 0.0);

            std::vector<float> bad(768, 0.0f);
            bad[0] = std::numeric_limits<float>::quiet_NaN();
            bad[1] = std::numeric_limits<float>::infinity();
            bad[2] = -std::numeric_limits<float>::infinity();
            bad[3] = 1.0f;
            bad[4] = -0.0f;
            bad[5] = std::numeric_limits<float>::denorm_min();
            auto rb = kh768.rotate_double(bad);
            double b_sq = 0.0;
            for (double v : rb) {
                EXPECT(std::isfinite(v));
                b_sq += v * v;
            }
            EXPECT(std::abs(b_sq - 1.0) < 1e-11);

            std::vector<float> flt_max_vec(200, 0.0f);
            flt_max_vec[0] = std::numeric_limits<float>::max();
            flt_max_vec[1] = -std::numeric_limits<float>::min();
            Rotator kh200(200, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
            auto r_max = kh200.rotate_double(flt_max_vec);
            for (double v : r_max) EXPECT(std::isfinite(v));

            // Exercise rotate_f32 across all 3 buffer paths: <=512 stack, <=4096 stack, >4096 heap.
            auto r200_f32 = kh200.rotate(std::vector<float>(200, 0.25f));
            EXPECT(r200_f32.size() == 200u);
            for (float v : r200_f32) EXPECT(std::isfinite(v));

            std::vector<float> huge(768, 0.0f);
            huge[0] = 1e30f;
            const double huge_inv = 1.0 / static_cast<double>(huge[0]);
            auto rh = kh768.rotate_double(huge);
            double h_sq = 0.0;
            for (double v : rh) {
                EXPECT(std::isfinite(v));
                h_sq += (v * huge_inv) * (v * huge_inv);
            }
            EXPECT(std::abs(h_sq - 1.0) < 1e-11);

            std::vector<float> tiny(768, 0.0f);
            tiny[0] = 1e-30f;
            const double tiny_inv = 1.0 / static_cast<double>(tiny[0]);
            auto rt = kh768.rotate_double(tiny);
            double t_sq = 0.0;
            for (double v : rt) {
                EXPECT(std::isfinite(v));
                t_sq += (v * tiny_inv) * (v * tiny_inv);
            }
            EXPECT(std::abs(t_sq - 1.0) < 1e-11);

            bool threw_zero = false;
            try {
                Rotator bad_dim(0, RotatorKind::KroneckerHadamard);
            } catch (const std::invalid_argument&) {
                threw_zero = true;
            }
            EXPECT(threw_zero);
        }

        // Direct 0.0-ULP bit-exact (memcmp) check of packed H_20 (AVX-512 / AVX2 / SSE2 / scalar tail)
        // across stride == 1 (including 0, 180=AVX512+scalar, 260=AVX512+AVX2+scalar, 400=2*AVX512+AVX2),
        // stride == 2 (e.g. D=800), and stride == 4 (e.g. D=1600), with adversarial FMA/-0.0/subnormal
        // probes injected into EVERY chunk and specifically offsets 8, 9, 18, 19 (pack8x2/store8x2 lanes).
        for (std::size_t stride : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
            const std::size_t chunk = 20u * stride;
            const std::vector<std::size_t> num_chunks_list =
                (stride == 1u)
                    ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 20}
                    : std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 7, 20};
            for (std::size_t n_chunks : num_chunks_list) {
                const std::size_t total = n_chunks * chunk;
                std::vector<double> orig(total);
                std::normal_distribution<double> ddist(0.0, 1.0);
                for (std::size_t i = 0; i < total; ++i) orig[i] = ddist(rng);
                for (std::size_t c = 0; c < n_chunks; ++c) {
                    const std::size_t off = c * chunk;
                    orig[off + 0u * stride] = 1.0;
                    orig[off + 1u * stride] = (c % 2u == 0u ? 1.0 : -1.0) * (1.0 / 3.0);
                    orig[off + 2u * stride] = 1e-10 * static_cast<double>(c + 1u);
                    orig[off + 3u * stride] = 7.1234567e-12;
                    orig[off + 4u * stride] = -0.0;
                    orig[off + 5u * stride] = static_cast<double>(std::numeric_limits<float>::denorm_min());
                    orig[off + 8u * stride] = (c % 2u == 0u ? -1.0 : 1.0) * (1.0 / 3.0) + 1e-16 * static_cast<double>(c + 1u);
                    orig[off + 9u * stride] = std::numeric_limits<double>::denorm_min() * static_cast<double>(c + 1u);
                    orig[off + 10u * stride] = 0.3141592653589793;
                    orig[off + 11u * stride] = -2.718281828e-9;
                    orig[off + 18u * stride] = -0.0;
                    orig[off + 19u * stride] = 1.0 + 1e-15 * static_cast<double>(c + 1u);
                }
                for (bool do_scale : {false, true}) {
                    const double sc = 1.0 / (400.0 * std::sqrt(400.0));
                    std::vector<double> ref = orig;
                    for (std::size_t base = 0; base < total; base += chunk) {
                        for (std::size_t j = 0; j < stride; ++j) {
                            detail::apply_h20_paley2_slice<1>(ref.data() + base, stride, j, sc, do_scale);
                        }
                    }
                    std::vector<double> got = orig;
                    detail::apply_h20_paley2_strided(got.data(), total, stride, sc, do_scale);
                    EXPECT(total == 0u || std::memcmp(ref.data(), got.data(), total * sizeof(double)) == 0);
                }
            }
        }

        // Single-round flat coherence verification for H_12, H_20, H_20 x H_20 (400), H_12 x H_64, H_20 x H_12 x H_4.
        for (std::size_t d : {std::size_t{12}, std::size_t{20}, std::size_t{400},
                              std::size_t{768}, std::size_t{960}}) {
            const auto plan = factorize_kronecker_hadamard(d);
            EXPECT(plan.exact_flat_hadamard);
            std::vector<double> e(d, 0.0);
            e[0] = 1.0;
            if (plan.pow2 > 1u) {
                for (std::size_t b = 0; b < d; b += plan.pow2) {
                    detail::fwht_pow2_unnorm_inplace(e.data() + b, plan.pow2);
                }
            }
            std::size_t stride = plan.pow2;
            for (std::size_t t = 0; t < plan.k12; ++t) {
                detail::apply_h12_hsw_strided(e.data(), d, stride);
                stride *= 12u;
            }
            for (std::size_t t = 0; t < plan.k20; ++t) {
                detail::apply_h20_paley2_strided(e.data(), d, stride);
                stride *= 20u;
            }
            double norm_sq = static_cast<double>(plan.pow2);
            for (std::size_t t = 0; t < plan.k12; ++t) norm_sq *= 3.0;
            for (std::size_t t = 0; t < plan.k20; ++t) norm_sq *= 20.0;
            const double inv_norm = 1.0 / std::sqrt(norm_sq);
            const double expected_mag = 1.0 / std::sqrt(static_cast<double>(d));
            for (double v : e) {
                EXPECT(std::abs(std::abs(v * inv_norm) - expected_mag) < 1e-12);
            }
        }
    }

    // 3. Explicit u16/i32 overflow stress at D = 4096 (n_blk24_pad = 172 > 64 -> 3 u16-flush chunks)
    //    with saturated sex_lut == 255 for 3xGolay (W=9) and 4xGolay (W=21).
    {
        const std::size_t n_blk_pad = 172u; // covers D=4096 (171 blocks padded even to 172)
        const std::size_t stripe_bytes = (n_blk_pad / 2u) * 3u * kGolayBlockSize;
        std::vector<std::uint8_t> s1(stripe_bytes, 0xA5u);
        std::vector<std::uint8_t> s2(stripe_bytes, 0x5Au);
        std::vector<std::uint8_t> s3(stripe_bytes, 0x3Cu);
        std::vector<std::uint8_t> s4(stripe_bytes, 0xC3u);
        std::vector<std::uint8_t> max_lut(n_blk_pad * 4u * 64u, 255u);
        alignas(64) std::int32_t simd3[64], scal3[64], simd4[64], scal4[64];
        score_3xgolay_block64_raw(s1.data(), s2.data(), s3.data(), max_lut.data(), n_blk_pad, simd3);
        score_3xgolay_block64_raw_scalar(s1.data(), s2.data(), s3.data(), max_lut.data(), n_blk_pad, scal3);
        score_4xgolay_block64_raw(s1.data(), s2.data(), s3.data(), s4.data(), max_lut.data(), n_blk_pad, simd4);
        score_4xgolay_block64_raw_scalar(s1.data(), s2.data(), s3.data(), s4.data(), max_lut.data(), n_blk_pad, scal4);
        const std::int32_t exp3 = static_cast<std::int32_t>(9u * n_blk_pad * 4u * 255u);
        const std::int32_t exp4 = static_cast<std::int32_t>(21u * n_blk_pad * 4u * 255u);
        for (std::size_t v = 0; v < 64u; ++v) {
            EXPECT(simd3[v] == exp3 && scal3[v] == exp3);
            EXPECT(simd4[v] == exp4 && scal4[v] == exp4);
        }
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

    // Also verify KroneckerHadamard end-to-end 1+1 FastScan bit-exact parity at 200d, 400d, 768d, 960d, 1152d, 1280d.
    for (std::size_t dims : {std::size_t{200}, std::size_t{400}, std::size_t{768},
                             std::size_t{960}, std::size_t{1152}, std::size_t{1280}}) {
        Rotator rot(dims, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
        EXPECT(rot.padded_dims() == dims);
        const std::size_t num_groups = dims / kGroupDims;
        constexpr std::size_t N = 64;
        constexpr std::size_t num_blocks = N / kBlockSize;
        auto mu = make_random_vec(rng, dims, true);
        for (float& m : mu) m *= 0.7f;
        std::vector<std::uint8_t> blocks(num_blocks * num_groups * 16u, 0);
        std::vector<float> scales(N, 0.0f);
        std::vector<float> biases(N, 0.0f);
        for (std::size_t i = 0; i < N; ++i) {
            auto x = make_random_vec(rng, dims, true);
            const auto e = encode_1plus1(x, mu, rot);
            pack_nibbles_into_block(e.plane0.nibbles, i, num_groups, blocks);
            scales[i] = e.plane0.scale1;
            biases[i] = e.plane0.bias;
        }
        auto q = make_random_vec(rng, dims, true);
        const auto proj = compute_alpha_star_projection(q, mu);
        const auto q_rot = rot.rotate_double(proj.q_proj);
        std::vector<std::uint8_t> lut(num_groups * 16u, 0);
        const auto lut_meta = build_lut6(q_rot, lut);
        std::vector<float> out_scalar(N, 0.0f);
        std::vector<float> out_simd(N, 0.0f);
        score_blocks_scalar(
            num_blocks, num_groups, blocks.data(), lut.data(),
            scales.data(), biases.data(), out_scalar.data(),
            lut_meta.delta, lut_meta.lo_total,
            static_cast<float>(proj.meta.query_bias),
            static_cast<float>(proj.meta.alpha_star));
        score_blocks(
            num_blocks, num_groups, blocks.data(), lut.data(),
            scales.data(), biases.data(), out_simd.data(),
            lut_meta.delta, lut_meta.lo_total,
            static_cast<float>(proj.meta.query_bias),
            static_cast<float>(proj.meta.alpha_star));
        for (std::size_t i = 0; i < N; ++i) {
            EXPECT(out_scalar[i] == out_simd[i]);
        }
    }
}

void test_spherescan_all_presets_and_overflow_safety() {
    using namespace cone_rabitq;
    std::mt19937_64 rng(20261208ull);

        // 1. Verify Kerdock K(4) NR16 8-coset transpose-free FWHT + fused 2x AVX-512F
        //    match SoA GEMV exactly and satisfy max_{i != j} |<c_i, c_j>| == 0.25 with exact unit norms.
    {
        const auto cb_nr = get_spherescan_codebook(SphereScanPreset::D16_NR16);
        EXPECT(cb_nr.use_kerdock_nr16_fwht);
        for (int trial = 0; trial < 20; ++trial) {
            auto v16_a = make_random_vec(rng, 16u, false);
            auto v16_b = make_random_vec(rng, 16u, false);
            alignas(64) float dots_fwht_a[128];
            alignas(64) float dots_fwht_b[128];
            alignas(64) float dots_2x_a[128];
            alignas(64) float dots_2x_b[128];
            detail::kerdock_nr16_dots_x4(v16_a.data(), dots_fwht_a);
            detail::kerdock_nr16_dots_x4(v16_b.data(), dots_fwht_b);
            detail::kerdock_nr16_dots_x4_2x(v16_a.data(), v16_b.data(), dots_2x_a, dots_2x_b);
            float max_err = 0.0f;
            for (std::size_t k = 0; k < 128u; ++k) {
                EXPECT(std::memcmp(&dots_fwht_a[k], &dots_2x_a[k], sizeof(float)) == 0);
                EXPECT(std::memcmp(&dots_fwht_b[k], &dots_2x_b[k], sizeof(float)) == 0);
                double ref_a = 0.0;
                double ref_b = 0.0;
                for (std::size_t c = 0; c < 16u; ++c) {
                    const double lc = static_cast<double>(cb_nr.lines_soa[c * 128u + k]);
                    ref_a += static_cast<double>(v16_a[c]) * lc;
                    ref_b += static_cast<double>(v16_b[c]) * lc;
                }
                max_err = std::max(max_err, std::abs(dots_fwht_a[k] * 0.25f - static_cast<float>(ref_a)));
                max_err = std::max(max_err, std::abs(dots_fwht_b[k] * 0.25f - static_cast<float>(ref_b)));
            }
            EXPECT(max_err < 1e-5f);
        }
        // Adversarial raw IEEE-754 sign-bit / subnormal / wide-exponent parity check for NR16 FWHT vs 2x
        {
            alignas(64) float adv_a[16] = {
                -0.0f, 0.0f, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                1.0f / 3.0f, -1.0f / 7.0f, 1e-10f, -1e-10f,
                1e6f, -1e6f, 0.25f, -0.5f, 0.0f, -0.0f, 3.1415926f, -2.7182818f};
            alignas(64) float adv_b[16] = {
                0.0f, -0.0f, -1e-10f, 1e-10f,
                -1.0f / 3.0f, 1.0f / 7.0f, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                -0.0f, 0.0f, 1e-30f, -1e-30f, 42.0f, -42.0f, -0.0f, 0.0f};
            alignas(64) float fa[128], fb[128], f2a[128], f2b[128];
            detail::kerdock_nr16_dots_x4(adv_a, fa);
            detail::kerdock_nr16_dots_x4(adv_b, fb);
            detail::kerdock_nr16_dots_x4_2x(adv_a, adv_b, f2a, f2b);
            EXPECT(std::memcmp(fa, f2a, sizeof(fa)) == 0);
            EXPECT(std::memcmp(fb, f2b, sizeof(fb)) == 0);
        }
        // Check unit norms & coherence 0.25 of NR16 table.
        float max_coh = 0.0f;
        for (std::size_t i = 0; i < 128u; ++i) {
            double n2 = 0.0;
            for (std::size_t c = 0; c < 16u; ++c) {
                const double vc = cb_nr.lines_soa[c * 128u + i];
                n2 += vc * vc;
            }
            EXPECT(std::abs(n2 - 1.0) < 1e-12);
            for (std::size_t j = i + 1u; j < 128u; ++j) {
                double dot = 0.0;
                for (std::size_t c = 0; c < 16u; ++c) {
                    dot += static_cast<double>(cb_nr.lines_soa[c * 128u + i]) *
                           static_cast<double>(cb_nr.lines_soa[c * 128u + j]);
                }
                max_coh = std::max(max_coh, static_cast<float>(std::abs(dot)));
            }
        }
        EXPECT(std::abs(max_coh - 0.25f) < 1e-6f);
    }

    // 2. Test all 7 presets (including D12_Lloyd & D24_Lloyd) across Signed7Bit & Signed8Bit on multiple dims
    //    including 200d (partial pad), 960d (zero-padding multiple of 8, 12, 16, 24), 1536d, and 4096d (overflow check!).
    const std::array<SphereScanPreset, 7> presets = {
        SphereScanPreset::D16_NR16,
        SphereScanPreset::D16_NRLp,
        SphereScanPreset::D16_Remez,
        SphereScanPreset::D8_Lloyd,
        SphereScanPreset::D8_Remez,
        SphereScanPreset::D12_Lloyd,
        SphereScanPreset::D24_Lloyd,
    };

    // Verify exact unit norms across ALL 7 built-in SphereScan presets (including D12_Lloyd & D24_Lloyd).
    for (SphereScanPreset preset : presets) {
        const auto cb = get_spherescan_codebook(preset);
        EXPECT(cb.num_lines == 128u);
        for (std::size_t k = 0; k < cb.num_lines; ++k) {
            double n2 = 0.0;
            for (std::size_t c = 0; c < cb.block_dims; ++c) {
                const double vc = static_cast<double>(cb.lines_soa[c * cb.num_lines + k]);
                n2 += vc * vc;
            }
            EXPECT(std::abs(n2 - 1.0) < 1e-6);
        }
    }

    for (std::size_t dims : {std::size_t{200}, std::size_t{960}, std::size_t{1536}, std::size_t{4096}}) {
        Rotator rot(dims, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
        const std::size_t d_eff = rot.padded_dims();
        constexpr std::size_t N = 128; // 2 full 64-vector SphereScan blocks
        constexpr std::size_t num_blocks = N / kSphereScanBlockSize;

        auto mu = make_random_vec(rng, dims, true);
        for (float& m : mu) m *= 0.72f;
        const auto mu_rot = rot.rotate(mu);

        std::vector<std::vector<float>> xs(N);
        for (std::size_t i = 0; i < N; ++i) xs[i] = make_random_vec(rng, dims, true);
        auto q = make_random_vec(rng, dims, true);
        const auto proj = compute_alpha_star_projection(q, mu);
        const auto q_rot_proj = rot.rotate(proj.q_proj);
        const auto q_rot_raw = rot.rotate(q);

        for (SphereScanPreset preset : presets) {
            const auto cb = get_spherescan_codebook(preset);
            const std::size_t L = (d_eff + cb.block_dims - 1u) / cb.block_dims;
            std::vector<std::uint8_t> blocks(num_blocks * L * kSphereScanBlockSize, 0u);
            std::vector<float> scales(N, 0.0f);
            std::vector<float> biases(N, 0.0f);
            std::vector<float> c_est_raw(N, 0.0f);

            double mean_align = 0.0;
            for (std::size_t i = 0; i < N; ++i) {
                const auto enc = encode_spherescan(xs[i], mu, rot, cb, mu_rot);
                EXPECT(enc.codes.size() == L);
                const float min_align = (cb.block_dims == 24u) ? 0.42f : 0.50f;
                EXPECT(enc.alignment_c > min_align && enc.alignment_c <= 1.0f);
                EXPECT(enc.tan_theta > 0.0f && enc.tan_theta < 5.0f);
                pack_spherescan_codes_into_block64(enc.codes, i, L, blocks);
                scales[i] = enc.scale;
                biases[i] = enc.bias;
                c_est_raw[i] = enc.c_est_raw;
                mean_align += static_cast<double>(enc.alignment_c);
            }
            mean_align /= static_cast<double>(N);
            if (cb.block_dims == 8u && dims >= 960u) {
                EXPECT(mean_align > 0.815); // Strictly above 1-bit RaBitQ (~0.798)!
            } else if (cb.block_dims == 12u && dims >= 960u) {
                EXPECT(mean_align > 0.715); // 0.667 bpd 12D spherical Lloyd-Max!
            } else if (cb.block_dims == 24u && dims >= 960u) {
                EXPECT(mean_align > 0.530); // 0.333 bpd 24D spherical Lloyd-Max!
            }

            for (SphereScanLutPrecision prec :
                 {SphereScanLutPrecision::Signed7Bit, SphereScanLutPrecision::Signed8Bit}) {
                std::vector<std::int8_t> lut(L * 128u, 0);
                const auto meta = build_spherescan_lut(q_rot_proj, cb, lut, prec);
                EXPECT(!meta.is_zero);
                EXPECT(meta.num_subspaces == L);
                EXPECT(meta.eta_lut_max > 0.0f);

                std::vector<float> out_scalar(N, 0.0f);
                std::vector<float> out_simd(N, 0.0f);
                const float q_bias = static_cast<float>(proj.meta.query_bias);
                const float b_scale = static_cast<float>(proj.meta.alpha_star);

                score_spherescan_blocks_scalar(
                    num_blocks, L, blocks.data(), lut.data(),
                    scales.data(), biases.data(), out_scalar.data(),
                    meta.delta, q_bias, b_scale);
                score_spherescan_blocks(
                    num_blocks, L, blocks.data(), lut.data(),
                    scales.data(), biases.data(), out_simd.data(),
                    meta.delta, q_bias, b_scale, cb.num_lines, meta.max_q);

                for (std::size_t i = 0; i < N; ++i) {
                    EXPECT(out_scalar[i] == out_simd[i]);
                }

                // Also verify zero-LUT-rebuild factored alpha* equivalence using raw query LUT!
                if (dims == 1536u && prec == SphereScanLutPrecision::Signed7Bit) {
                    std::vector<std::int8_t> lut_raw(L * 128u, 0);
                    const auto meta_raw = build_spherescan_lut(q_rot_raw, cb, lut_raw, prec);
                    alignas(64) std::int32_t raw_sums[64];
                    score_spherescan_block64_raw(
                        blocks.data(), lut_raw.data(), L, raw_sums, cb.num_lines, meta_raw.max_q);
                    double mae = 0.0;
                    for (std::size_t i = 0; i < 64u; ++i) {
                        const double est_q = static_cast<double>(scales[i]) *
                                             static_cast<double>(meta_raw.delta) *
                                             static_cast<double>(raw_sums[i]);
                        const double est_res_perp = est_q - proj.meta.alpha_star * static_cast<double>(c_est_raw[i]);
                        const double est_ip = reconstruct_inner_product(
                            est_res_perp, proj.meta.alpha_star, biases[i], proj.meta.query_bias);
                        mae += std::abs(est_ip - dot_f64(xs[i], q));
                    }
                    mae /= 64.0;
                    const double max_mae = (cb.block_dims == 24u) ? 0.055 : 0.04;
                    EXPECT(mae < max_mae);
                }

                // Explicit int16-flush overflow stress at D = 4096 (L = 512 at 8D -> 512 * 127 = 65,024 > 32,767!)
                if (dims == 4096u && cb.block_dims == 8u) {
                    const std::int8_t extreme = static_cast<std::int8_t>(meta.max_q);
                    std::vector<std::int8_t> max_lut(L * 128u, extreme);
                    std::vector<std::uint8_t> zero_codes(L * kSphereScanBlockSize, 0u);
                    alignas(64) std::int32_t ref_i32[64];
                    alignas(64) std::int32_t simd_i32[64];
                    score_spherescan_block64_raw_scalar(zero_codes.data(), max_lut.data(), L, ref_i32);
                    score_spherescan_block64_raw(
                        zero_codes.data(), max_lut.data(), L, simd_i32, cb.num_lines, meta.max_q);
                    const std::int32_t expected_sum = static_cast<std::int32_t>(L) * static_cast<std::int32_t>(extreme);
                    for (std::size_t v = 0; v < 64u; ++v) {
                        EXPECT(ref_i32[v] == expected_sum);
                        EXPECT(simd_i32[v] == expected_sum);
                    }
                }
            }
        }
    }

    // 3. Also test VPERMB path (num_lines <= 64) bit-exact parity.
    {
        const auto cb8 = get_spherescan_codebook(SphereScanPreset::D8_Lloyd);
        SphereScanCodebookView cb64{"D8_Sub64", 8u, 64u, cb8.lines_soa, false};
        const std::size_t L = 33u; // odd L to exercise both pair_i8 and tail loop!
        std::vector<std::uint8_t> block(L * 64u);
        std::vector<std::int8_t> lut(L * 128u, 0);
        for (std::size_t i = 0; i < block.size(); ++i) {
            block[i] = static_cast<std::uint8_t>(((rng() & 1u) << 7) | (rng() & 63u));
        }
        for (std::size_t g = 0; g < L; ++g) {
            for (std::size_t k = 0; k < 64u; ++k) {
                lut[g * 128u + k] = static_cast<std::int8_t>(static_cast<int>(rng() % 127u) - 63);
            }
        }
        alignas(64) std::int32_t ref64[64];
        alignas(64) std::int32_t simd64[64];
        score_spherescan_block64_raw_scalar(block.data(), lut.data(), L, ref64);
        score_spherescan_block64_raw(block.data(), lut.data(), L, simd64, cb64.num_lines, 63u);
        for (std::size_t v = 0; v < 64u; ++v) {
            EXPECT(ref64[v] == simd64[v]);
        }
    }

    // 4. Test 32-vector block (`kSphereScanBlockSize32`) bit-exact parity across odd L, 7-bit, 8-bit, and L=512 overflow.
    for (std::size_t L : {std::size_t{25u}, std::size_t{96u}, std::size_t{512u}}) {
        std::vector<std::uint8_t> blk32(L * kSphereScanBlockSize32);
        std::vector<std::int8_t> lut(L * 128u);
        for (std::size_t i = 0; i < blk32.size(); ++i) {
            blk32[i] = static_cast<std::uint8_t>(rng() & 0xFFu);
        }
        for (std::uint8_t max_q : {std::uint8_t{63u}, std::uint8_t{127u}}) {
            for (std::size_t i = 0; i < lut.size(); ++i) {
                lut[i] = (L == 512u)
                             ? static_cast<std::int8_t>(max_q)
                             : static_cast<std::int8_t>(static_cast<int>(rng() % (2u * max_q + 1u)) - static_cast<int>(max_q));
            }
            if (L == 512u) std::fill(blk32.begin(), blk32.end(), std::uint8_t{0u});
            alignas(64) std::int32_t ref32[32];
            alignas(64) std::int32_t simd32[32];
            score_spherescan_block32_raw_scalar(blk32.data(), lut.data(), L, ref32);
            score_spherescan_block32_raw(blk32.data(), lut.data(), L, simd32, 128u, max_q);
            for (std::size_t v = 0; v < 32u; ++v) {
                EXPECT(ref32[v] == simd32[v]);
                if (L == 512u) {
                    EXPECT(simd32[v] == static_cast<std::int32_t>(L) * static_cast<std::int32_t>(max_q));
                }
            }
        }
    }

    // 5. H14a regression: custom SphereScan codebook with block_dims > 64 and partial tail
    //    must heap-allocate pad buffer safely (zero stack buffer overflow) in both
    //    encode_spherescan_rotated() and build_spherescan_lut().
    {
        constexpr std::size_t kBigBlockDims = 80u;
        constexpr std::size_t kLines = 16u;
        constexpr std::size_t kVecDims = 100u; // L = 2, tail rem = 20 < 80
        std::vector<float> lines_soa(kBigBlockDims * kLines, 0.0f);
        for (std::size_t k = 0; k < kLines; ++k) {
            lines_soa[k * kLines + k] = 1.0f; // unit basis e_k in R^80
        }
        SphereScanCodebookView big_cb{"Custom80D", kBigBlockDims, kLines, lines_soa.data(), false};
        std::vector<float> r_rot(kVecDims, 0.0f);
        r_rot[5] = 0.8f;       // subspace 0 -> line 5 (+1)
        r_rot[80 + 11] = -0.6f; // subspace 1 tail -> line 11 (-1)
        const auto enc = encode_spherescan_rotated(r_rot, 1.0, 0.0, 1.0, big_cb);
        EXPECT(enc.codes.size() == 2u);
        EXPECT(enc.codes[0] == static_cast<std::uint8_t>(5u));
        EXPECT(enc.codes[1] == static_cast<std::uint8_t>(0x80u | 11u));
        EXPECT(enc.scale > 0.0f && std::isfinite(enc.scale));

        std::vector<std::int8_t> lut(2u * 128u, 0);
        const auto meta = build_spherescan_lut(r_rot, big_cb, lut, SphereScanLutPrecision::Signed7Bit);
        EXPECT(!meta.is_zero);
        EXPECT(meta.num_subspaces == 2u);
        EXPECT(lut[5] == 63);
        EXPECT(lut[128 + 11] < 0);
    }

    // 6. Test block32 VPERMB pair_i8 fast path (num_lines <= 64, odd L) and
    //    sign-baked lut256 row scorer (`expand_spherescan_lut256` + `score_spherescan_row_lut256`).
    {
        const std::size_t L = 33u;
        std::vector<std::uint8_t> blk32(L * kSphereScanBlockSize32);
        std::vector<std::int8_t> lut128(L * 128u, 0);
        for (std::size_t i = 0; i < blk32.size(); ++i) {
            blk32[i] = static_cast<std::uint8_t>(((rng() & 1u) << 7) | (rng() & 63u));
        }
        for (std::size_t g = 0; g < L; ++g) {
            for (std::size_t k = 0; k < 64u; ++k) {
                lut128[g * 128u + k] = static_cast<std::int8_t>(static_cast<int>(rng() % 127u) - 63);
            }
        }
        alignas(64) std::int32_t ref32[32];
        alignas(64) std::int32_t simd32[32];
        score_spherescan_block32_raw_scalar(blk32.data(), lut128.data(), L, ref32);
        score_spherescan_block32_raw(blk32.data(), lut128.data(), L, simd32, 64u, 63u);
        for (std::size_t v = 0; v < 32u; ++v) {
            EXPECT(ref32[v] == simd32[v]);
        }

        // Verify expand_spherescan_lut256 + score_spherescan_row_lut256 across Signed7Bit & Signed8Bit.
        for (std::uint8_t mq : {std::uint8_t{63u}, std::uint8_t{127u}}) {
            std::vector<std::int8_t> l128(L * 128u);
            for (std::size_t i = 0; i < l128.size(); ++i) {
                l128[i] = static_cast<std::int8_t>(static_cast<int>(rng() % (2u * mq + 1u)) - static_cast<int>(mq));
            }
            std::vector<std::int8_t> l256(L * 256u, 0);
            expand_spherescan_lut256(l128.data(), L, l256.data());
            std::vector<std::uint8_t> row(L);
            for (std::size_t g = 0; g < L; ++g) {
                row[g] = static_cast<std::uint8_t>(rng() & 0xFFu);
            }
            std::int32_t ref_row = 0;
            for (std::size_t g = 0; g < L; ++g) {
                const std::uint8_t c = row[g];
                const std::int32_t val = static_cast<std::int32_t>(l128[(g << 7) + (c & 0x7Fu)]);
                ref_row += (c & 0x80u) ? -val : val;
            }
            const std::int32_t fast_row = score_spherescan_row_lut256(row.data(), l256.data(), L);
            EXPECT(ref_row == fast_row);
        }
    }

    // 7. Test arbitrary non-128 line counts (K=120 like E8Q-FS/Remez and odd K=37)
    //    for bit-exact dots + LUT build + zero-padded unused tail slots.
    std::uniform_real_distribution<float> dist_f(-1.0f, 1.0f);
    for (std::size_t K_test : {std::size_t{120u}, std::size_t{37u}}) {
        const std::size_t bd = 8u;
        const std::size_t L = 12u;
        std::vector<float> soa(bd * K_test);
        for (std::size_t k = 0; k < K_test; ++k) {
            double nsq = 0.0;
            std::array<float, 8> v{};
            for (std::size_t c = 0; c < bd; ++c) {
                v[c] = dist_f(rng);
                nsq += static_cast<double>(v[c]) * static_cast<double>(v[c]);
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(nsq));
            for (std::size_t c = 0; c < bd; ++c) {
                soa[c * K_test + k] = v[c] * inv;
            }
        }
        SphereScanCodebookView cb_k{"TestArbitraryK", bd, K_test, soa.data(), false};
        std::vector<float> q(L * bd);
        for (float& x : q) x = dist_f(rng);

        // Reference scalar dots + LUT build
        std::vector<float> raw_ref(L * K_test, 0.0f);
        float ref_max_abs = 0.0f;
        for (std::size_t g = 0; g < L; ++g) {
            for (std::size_t c = 0; c < bd; ++c) {
                const float qv = q[g * bd + c];
                for (std::size_t k = 0; k < K_test; ++k) {
                    raw_ref[g * K_test + k] += qv * soa[c * K_test + k];
                }
            }
            for (std::size_t k = 0; k < K_test; ++k) {
                ref_max_abs = std::max(ref_max_abs, std::abs(raw_ref[g * K_test + k]));
            }
        }
        std::vector<float> dots_simd(K_test, -99.0f);
        detail::spherescan_subspace_dots(q.data(), cb_k, dots_simd.data());
        for (std::size_t k = 0; k < K_test; ++k) {
            EXPECT(dots_simd[k] == raw_ref[k]);
        }

        std::vector<std::int8_t> lut_simd(L * 128u, static_cast<std::int8_t>(77));
        const auto meta = build_spherescan_lut(q, cb_k, lut_simd, SphereScanLutPrecision::Signed7Bit);
        EXPECT(!meta.is_zero);
        EXPECT(meta.num_lines == K_test);
        const float inv_ref = static_cast<float>(63.0 / static_cast<double>(ref_max_abs));
        for (std::size_t g = 0; g < L; ++g) {
            for (std::size_t k = 0; k < K_test; ++k) {
                const int qi = static_cast<int>(std::lrintf(raw_ref[g * K_test + k] * inv_ref));
                const auto exp_q = static_cast<std::int8_t>(std::clamp(qi, -63, 63));
                EXPECT(lut_simd[(g << 7) + k] == exp_q);
            }
            for (std::size_t k = K_test; k < 128u; ++k) {
                EXPECT(lut_simd[(g << 7) + k] == 0);
            }
        }
    }

    // 3. Explicit u16/i32 overflow stress at D = 4096 (n_blk24_pad = 172 > 64 -> 3 u16-flush chunks)
    //    with saturated sex_lut == 255 for 3xGolay (W=9) and 4xGolay (W=21).
    {
        const std::size_t n_blk_pad = 172u; // covers D=4096 (171 blocks padded even to 172)
        const std::size_t stripe_bytes = (n_blk_pad / 2u) * 3u * kGolayBlockSize;
        std::vector<std::uint8_t> s1(stripe_bytes, 0xA5u);
        std::vector<std::uint8_t> s2(stripe_bytes, 0x5Au);
        std::vector<std::uint8_t> s3(stripe_bytes, 0x3Cu);
        std::vector<std::uint8_t> s4(stripe_bytes, 0xC3u);
        std::vector<std::uint8_t> max_lut(n_blk_pad * 4u * 64u, 255u);
        alignas(64) std::int32_t simd3[64], scal3[64], simd4[64], scal4[64];
        score_3xgolay_block64_raw(s1.data(), s2.data(), s3.data(), max_lut.data(), n_blk_pad, simd3);
        score_3xgolay_block64_raw_scalar(s1.data(), s2.data(), s3.data(), max_lut.data(), n_blk_pad, scal3);
        score_4xgolay_block64_raw(s1.data(), s2.data(), s3.data(), s4.data(), max_lut.data(), n_blk_pad, simd4);
        score_4xgolay_block64_raw_scalar(s1.data(), s2.data(), s3.data(), s4.data(), max_lut.data(), n_blk_pad, scal4);
        const std::int32_t exp3 = static_cast<std::int32_t>(9u * n_blk_pad * 4u * 255u);
        const std::int32_t exp4 = static_cast<std::int32_t>(21u * n_blk_pad * 4u * 255u);
        for (std::size_t v = 0; v < 64u; ++v) {
            EXPECT(simd3[v] == exp3 && scal3[v] == exp3);
            EXPECT(simd4[v] == exp4 && scal4[v] == exp4);
        }
    }
}

void test_golay_leech_all_presets_bit_exact_and_progressive() {
    using namespace cone_rabitq;
    const auto& tb = golay_tables();

    // 1. Verify exact weight enumerators of [24, 8, 8] and G24 [24, 12, 8] + 5-value norm lattice.
    std::array<int, 25> w8{};
    for (std::size_t m = 0; m < 256u; ++m) {
        w8[detail::popcount24(tb.g8_bits[m])]++;
    }
    EXPECT(w8[0] == 1 && w8[8] == 39 && w8[12] == 176 && w8[16] == 39 && w8[24] == 1);

    std::array<int, 25> w24{};
    for (std::size_t m = 0; m < 4096u; ++m) {
        w24[tb.g24_wt[m]]++;
    }
    EXPECT(w24[0] == 1 && w24[8] == 759 && w24[12] == 2576 && w24[16] == 759 && w24[24] == 1);

    for (std::uint16_t m1 = 0; m1 < 4096u; m1 += 17u) {
        for (std::uint16_t m2 = 0; m2 < 4096u; m2 += 131u) {
            const std::uint32_t ns = twogolay_block_norm_sq(m1, m2);
            EXPECT(ns == 24u || ns == 216u || ns == 312u || ns == 408u || ns == 600u);
        }
    }

    // Verify exact closed-form 3xGolay (4,3,2) and 4xGolay (8,6,4,3) block squared norms
    // against direct coordinate sums and unconditional >= 24 odd-coordinate lower bound.
    for (std::uint16_t m1 = 0; m1 < 4096u; m1 += 571u) {
        for (std::uint16_t m2 = 0; m2 < 4096u; m2 += 733u) {
            for (std::uint16_t m3 = 0; m3 < 4096u; m3 += 1021u) {
                const std::uint32_t cw1 = tb.g24_bits[m1];
                const std::uint32_t cw2 = tb.g24_bits[m2];
                const std::uint32_t cw3 = tb.g24_bits[m3];
                std::uint32_t exact3 = 0;
                for (int j = 0; j < 24; ++j) {
                    const int c1 = ((cw1 >> j) & 1u) ? -1 : 1;
                    const int c2 = ((cw2 >> j) & 1u) ? -1 : 1;
                    const int c3 = ((cw3 >> j) & 1u) ? -1 : 1;
                    const int v = 4 * c1 + 3 * c2 + 2 * c3;
                    EXPECT((v & 1) != 0);
                    exact3 += static_cast<std::uint32_t>(v * v);
                }
                const std::uint32_t cf3 = threegolay_block_norm_sq(m1, m2, m3);
                EXPECT(cf3 == exact3 && cf3 >= 24u && cf3 <= 1944u);

                const std::uint16_t m4 = static_cast<std::uint16_t>((m1 ^ m2 ^ m3 ^ 0x5A5u) & 0xFFFu);
                const std::uint32_t cw4 = tb.g24_bits[m4];
                std::uint32_t exact4 = 0;
                for (int j = 0; j < 24; ++j) {
                    const int c1 = ((cw1 >> j) & 1u) ? -1 : 1;
                    const int c2 = ((cw2 >> j) & 1u) ? -1 : 1;
                    const int c3 = ((cw3 >> j) & 1u) ? -1 : 1;
                    const int c4 = ((cw4 >> j) & 1u) ? -1 : 1;
                    const int v = 8 * c1 + 6 * c2 + 4 * c3 + 3 * c4;
                    EXPECT((v & 1) != 0);
                    exact4 += static_cast<std::uint32_t>(v * v);
                }
                const std::uint32_t cf4 = fourgolay_block_norm_sq(m1, m2, m3, m4);
                EXPECT(cf4 == exact4 && cf4 >= 24u && cf4 <= 10584u);
            }
        }
    }

    // 2. Test exact-24D (D=768, D=1536) and padded non-24D (D=200) across ALL 9 presets!
    std::mt19937 rng(20261214u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (std::size_t D : {std::size_t{200u}, std::size_t{768u}, std::size_t{1536u}}) {
        const std::size_t N = 135u; // non-multiple of 64 -> tests partial tail stripe too!
        std::vector<float> mu(D, 0.0f);
        for (std::size_t d = 0; d < D; ++d) mu[d] = 0.25f * nd(rng);
        std::vector<float> vecs(N * D, 0.0f);
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t d = 0; d < D; ++d) {
                vecs[i * D + d] = mu[d] + nd(rng);
            }
        }
        std::vector<float> q_raw(D, 0.0f);
        for (std::size_t d = 0; d < D; ++d) q_raw[d] = mu[d] + nd(rng);

        Rotator rot(D, RotatorKind::KroneckerHadamard, kDefaultRotSeed);
        std::vector<float> q_rot(rot.padded_dims(), 0.0f);
        rot.rotate_f32(q_raw, q_rot);

        const auto alpha_meta = compute_alpha_star_projection(q_raw, mu);

        for (auto preset : {
                 GolayLeechPreset::GolayG8_033b,
                 GolayLeechPreset::GolayG24_050b,
                 GolayLeechPreset::LeechShape3_075b,
                 GolayLeechPreset::TwoGolay_100b,
                 GolayLeechPreset::ProgressiveTwoGolay,
                 GolayLeechPreset::ThreeGolay_150b,
                 GolayLeechPreset::FourGolay_200b,
                 GolayLeechPreset::ProgressiveThreeGolay,
                 GolayLeechPreset::ProgressiveFourGolay,
             }) {
            const auto batch = encode_golay_leech_batch(vecs, N, mu, rot, preset, false);
            EXPECT(batch.num_vectors == N);

            std::vector<std::uint8_t> sex_lut(batch.n_blk24_pad * 4u * 64u, 0);
            std::vector<std::uint8_t> spk_lut(
                preset == GolayLeechPreset::LeechShape3_075b ? batch.n_blk24_pad * 64u : 0u, 0);

            float delta = 0.0f;
            float lo_total = 0.0f;
            float eta_lut = 0.0f;
            if (preset == GolayLeechPreset::LeechShape3_075b) {
                const auto m = build_leech_shape3_lut(q_rot, batch.n_blk24_pad, sex_lut, spk_lut);
                EXPECT(!m.is_zero);
                delta = m.delta;
                lo_total = m.lo_total;
                eta_lut = m.eta_lut_max;
            } else {
                const auto m = build_golay_sextet_lut(q_rot, batch.n_blk24_pad, sex_lut, 255u);
                EXPECT(!m.is_zero);
                delta = m.delta;
                lo_total = m.lo_total;
                eta_lut = static_cast<float>(golay_primary_weight_sum(preset)) * m.eta_lut_max;
            }

            std::vector<float> scores_simd(N, 0.0f);
            std::vector<float> scores_scalar(N, 0.0f);
            std::vector<std::int32_t> raw_simd(N, 0);
            std::vector<std::int32_t> raw_scalar(N, 0);
            score_golay_leech_batch(
                batch, sex_lut, spk_lut, delta, lo_total,
                static_cast<float>(-alpha_meta.meta.alpha_star), 0.0f,
                scores_simd, raw_simd, false);
            score_golay_leech_batch(
                batch, sex_lut, spk_lut, delta, lo_total,
                static_cast<float>(-alpha_meta.meta.alpha_star), 0.0f,
                scores_scalar, raw_scalar, true);

            // Bit-exact integer & float parity between AVX-512+GFNI+VBMI and portable scalar!
            for (std::size_t i = 0; i < N; ++i) {
                EXPECT(raw_simd[i] == raw_scalar[i]);
                EXPECT(scores_simd[i] == scores_scalar[i]);
                EXPECT(batch.alignment_c[i] > 0.3f && batch.alignment_c[i] <= 1.0f);
            }

            // Check exact mean alignment expectations on D >= 768
            if (D >= 768u) {
                double mean_c = 0.0;
                for (std::size_t i = 0; i < N; ++i) mean_c += batch.alignment_c[i];
                mean_c /= static_cast<double>(N);
                if (preset == GolayLeechPreset::GolayG8_033b) EXPECT(mean_c > 0.52);
                if (preset == GolayLeechPreset::GolayG24_050b) EXPECT(mean_c > 0.64);
                if (preset == GolayLeechPreset::LeechShape3_075b) EXPECT(mean_c > 0.73);
                if (preset == GolayLeechPreset::TwoGolay_100b) EXPECT(mean_c > 0.80);
                if (preset == GolayLeechPreset::ThreeGolay_150b) EXPECT(mean_c > 0.89);
                if (preset == GolayLeechPreset::FourGolay_200b) EXPECT(mean_c > 0.935);
            }

            // Check Progressive Stage-2 bit-exact parity against full 2x/3x/4xGolay!
            if (is_progressive_golay_preset(preset)) {
                const GolayLeechPreset full_preset =
                    (preset == GolayLeechPreset::ProgressiveTwoGolay)
                        ? GolayLeechPreset::TwoGolay_100b
                        : (preset == GolayLeechPreset::ProgressiveThreeGolay)
                              ? GolayLeechPreset::ThreeGolay_150b
                              : GolayLeechPreset::FourGolay_200b;
                const auto full_b = encode_golay_leech_batch(
                    vecs, N, mu, rot, full_preset, false);
                std::vector<float> full_scores(N, 0.0f);
                std::vector<std::int32_t> full_raw(N, 0);
                score_golay_leech_batch(
                    full_b, sex_lut, {}, delta, lo_total,
                    static_cast<float>(-alpha_meta.meta.alpha_star), 0.0f,
                    full_scores, full_raw, false);

                const std::size_t row_bytes = (batch.n_blk24_pad / 2u) * 3u;
                for (std::size_t i = 0; i < N; ++i) {
                    const double s2 = score_progressive_golay_stage2_candidate(
                        batch, i, raw_simd[i], sex_lut, delta, lo_total, alpha_meta.meta.alpha_star);
                    EXPECT(static_cast<float>(s2) == full_scores[i]);
                    if (preset == GolayLeechPreset::ProgressiveThreeGolay) {
                        const std::uint8_t* ptr = batch.codes_row_m2.data() + i * 2u * row_bytes;
                        const std::int32_t a2 = score_g24_row_raw(ptr, sex_lut.data(), batch.n_blk24_pad);
                        const std::int32_t a3 = score_g24_row_raw(ptr + row_bytes, sex_lut.data(), batch.n_blk24_pad);
                        EXPECT(4 * raw_simd[i] + 3 * a2 + 2 * a3 == full_raw[i]);
                    } else if (preset == GolayLeechPreset::ProgressiveFourGolay) {
                        const std::uint8_t* ptr = batch.codes_row_m2.data() + i * 3u * row_bytes;
                        const std::int32_t a2 = score_g24_row_raw(ptr, sex_lut.data(), batch.n_blk24_pad);
                        const std::int32_t a3 = score_g24_row_raw(ptr + row_bytes, sex_lut.data(), batch.n_blk24_pad);
                        const std::int32_t a4 = score_g24_row_raw(ptr + 2u * row_bytes, sex_lut.data(), batch.n_blk24_pad);
                        EXPECT(8 * raw_simd[i] + 6 * a2 + 4 * a3 + 3 * a4 == full_raw[i]);
                    }
                }
            }

            // Deterministic Corollary-1 LUT quantization bound check on every vector:
            // verify row scorer matches striped raw integer AND exact inner product error <= eta_lut!
            if (preset == GolayLeechPreset::GolayG8_033b) {
                std::vector<std::uint8_t> row_buf(batch.n_blk24_pad);
                for (std::size_t i = 0; i < std::min<std::size_t>(N, 20u); ++i) {
                    const std::size_t grp = i >> 6;
                    const std::size_t lane = i & 63u;
                    for (std::size_t b = 0; b < batch.n_blk24_pad; ++b) {
                        row_buf[b] = batch.codes_stripe[(grp * batch.n_blk24_pad + b) * 64u + lane];
                    }
                    EXPECT(score_g8_row_raw(row_buf.data(), sex_lut.data(), batch.n_blk24_pad) == raw_simd[i]);
                    // Exact dot check against Corollary-1 eta_lut
                    double ex = 0.0;
                    for (std::size_t b = 0; b < batch.n_blk24; ++b) {
                        const std::uint32_t cw = tb.g8_bits[row_buf[b]];
                        for (std::size_t j = 0; j < 24u; ++j) {
                            const std::size_t idx = 24u * b + j;
                            if (idx < q_rot.size()) {
                                ex += ((cw >> j) & 1u ? -1.0 : 1.0) * static_cast<double>(q_rot[idx]);
                            }
                        }
                    }
                    const double approx = static_cast<double>(lo_total) +
                                          static_cast<double>(delta) * static_cast<double>(raw_simd[i]);
                    EXPECT(std::abs(ex - approx) <= static_cast<double>(eta_lut) + 1e-5);
                }
            }
        }
    }

    // 3. Explicit u16/i32 overflow stress at D = 4096 (n_blk24_pad = 172 > 64 -> 3 u16-flush chunks)
    //    with saturated sex_lut == 255 for 3xGolay (W=9) and 4xGolay (W=21).
    {
        const std::size_t n_blk_pad = 172u; // covers D=4096 (171 blocks padded even to 172)
        const std::size_t stripe_bytes = (n_blk_pad / 2u) * 3u * kGolayBlockSize;
        std::vector<std::uint8_t> s1(stripe_bytes, 0xA5u);
        std::vector<std::uint8_t> s2(stripe_bytes, 0x5Au);
        std::vector<std::uint8_t> s3(stripe_bytes, 0x3Cu);
        std::vector<std::uint8_t> s4(stripe_bytes, 0xC3u);
        std::vector<std::uint8_t> max_lut(n_blk_pad * 4u * 64u, 255u);
        alignas(64) std::int32_t simd3[64], scal3[64], simd4[64], scal4[64];
        score_3xgolay_block64_raw(s1.data(), s2.data(), s3.data(), max_lut.data(), n_blk_pad, simd3);
        score_3xgolay_block64_raw_scalar(s1.data(), s2.data(), s3.data(), max_lut.data(), n_blk_pad, scal3);
        score_4xgolay_block64_raw(s1.data(), s2.data(), s3.data(), s4.data(), max_lut.data(), n_blk_pad, simd4);
        score_4xgolay_block64_raw_scalar(s1.data(), s2.data(), s3.data(), s4.data(), max_lut.data(), n_blk_pad, scal4);
        const std::int32_t exp3 = static_cast<std::int32_t>(9u * n_blk_pad * 4u * 255u);
        const std::int32_t exp4 = static_cast<std::int32_t>(21u * n_blk_pad * 4u * 255u);
        for (std::size_t v = 0; v < 64u; ++v) {
            EXPECT(simd3[v] == exp3 && scal3[v] == exp3);
            EXPECT(simd4[v] == exp4 && scal4[v] == exp4);
        }
    }
}

} // namespace

int main() {
    std::cout << "Running Cone-RaBitQ C++20 unit tests (backend="
              << cone_rabitq::active_simd_backend()
              << ", golay=" << cone_rabitq::active_golay_simd_backend() << ")\n";
    test_spherical_wilson();
    test_cone_axis_all_metrics();
    test_rotators_orthogonality();
    test_quantizers_and_extended_b();
    test_fastscan_simd_bit_exact_and_u16_overflow_safety();
    test_spherescan_all_presets_and_overflow_safety();
    test_golay_leech_all_presets_bit_exact_and_progressive();
    if (g_failures > 0) {
        std::cerr << g_failures << " assertion(s) failed.\n";
        return 1;
    }
    std::cout << "All C++20 tests PASSED (0 failures).\n";
    return 0;
}
