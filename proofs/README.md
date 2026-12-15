# Cone-RaBitQ Formal Certificates (`proofs/`)

Machine-checked mathematical proofs backing every theorem and corollary in **Cone-RaBitQ**, verified deterministically with zero external network or Mathlib cache dependencies.

## Verification Pillars

1. **Lean 4 (`Init`/`Std`-only kernel proofs + negative soundness gate):**
   - `lean/ConeRaBitQProof.lean` — proves:
     - **Theorem 1** (`radicand_nonneg`, `strict_width_dominance`, `wilson_upper_lt_one_off_unity`, `multibit_tan_sq_strict_monotone` for general $B \ge 1$ unit codebooks),
     - **Theorem 2** (`alpha_star_global_opt`, `alpha_star_dominates_all`, `ivf_phase_transition_iff`, arbitrary-dimension $D$-coordinate `bilinear_alpha_star_exact` and `l2_alpha_star_exact`),
     - **Theorem 3** (`pythagorean_subcone_variance_identity`),
     - **Corollary 1** (`wilson_upper_monotone_int` and `wilson_lut_perturbation_sound`),
     - **Kronecker-Hadamard Butterflies & `Mix3` Spectral Leak** (12 kernel theorems):
       - 52-add Half-Skew-Williamson $H_{12}$ (`h12_hsw_orthogonality`, `h12_hsw_inner_product`, `h12_hsw_flat_and_block_balanced` — all 144 entries $\pm 1$ and exact $(4, 4, 4)$ block-energy balance, and `h12_zero_block_leak` — exact $\lambda_2 = 0$ single-round equalization),
       - 51-op $`\mathbb{F}_9`$ $`C_{10}`$ conference core (`c10_gf9_orthogonality`, `c10_gf9_symmetric`, `c10_gf9_conference_entries`),
       - 142-op Paley-II $`\mathbb{F}_9`$ $`H_{20}`$ butterfly (`h20_paley2_orthogonality`, `h20_paley2_flat_entries` — all 400 entries $\pm 1$),
       - `Wht3Mix3` spectral leak (`mix3_orthogonality`, `wht3_mix3_leak_eigenvalue` — exact $-1/3$ energy Markov eigenvalue, and `wht3_mix3_two_round_anisotropy` — $11/27$ vs. $8/27$ 2-round anisotropy).
   - `lean/ConeRaBitQNeg.lean` — drops an essential hypothesis (`hg : 0 < g`) and **must fail compilation** with a non-zero exit code, proving the Lean verification harness is non-vacuous.
   - `lean/AsymmetricLatticeProof.lean` — proves **22 kernel theorems** (zero Mathlib, zero `sorryAx`, `#print axioms` audited) covering:
     - **Asymmetric Order-Margin & Inverted Gain** (`order_margin_eq_l1_sub_gain`, `minGain_drop_zero_doc`),
     - **Block-Max WAND & Lazy Exclusion Safety** (`bmw_order_margin_upper_bound`, `bmw_negation_safe_ub`),
     - **Thermometer Bit-Slice Exactness** (`thermometer_order_margin_exact`, `thermometer_exclusion_exact` for arbitrary depth $L \in \mathbb{N}$),
     - **Contrapositive Dual-Closed Belnap Lattice (`HBL1`)** (`contrapositive_belnap_closure_consistent`, `belnap_exact_match_zero_iff`, `belnap_contradiction_strictly_beats_unknown`, `belnap_strict_asymmetry`),
     - **Fixed-Weight Order-Margin $T_0$ Quasi-Metric & Counterexample** (`fixed_weight_order_margin_nonneg`, `fixed_weight_order_margin_self_zero`, `fixed_weight_order_margin_t0_separation`, `fixed_weight_order_margin_quasimetric`, and verified negative counterexample `query_l1_norm_breaks_triangle_ineq` at $`x=(0,1), y=(1,2), z=(2,0)`$),
     - **Quantization Lipschitz Sandwich** (`order_margin_quant_lipschitz`),
     - **SiftMax Lemma 4.1 Propagation & Cone-RaBitQ $`\alpha^{\ast}`$ Dominance** (`cauchy_schwarz_list`, `siftmax_prop_cauchy_schwarz_int`, `siftmax_prop_monotone_int`, `alpha_star_dominates_siftmax_shrinkage`),
     - **Joint 4-Channel BnB Pruning & Bloom-Cone Pigeonhole** (`joint_bnb_prune_sound`, `bloom_andnot_pigeonhole_lb`).
   - `lean/AsymmetricLatticeNeg.lean` — paired mandatory failing negative gate dropping 3 independent essential hypotheses (`d <= u` in BMW, `0 <= we` in joint BnB, and `T & F = 0` disjointness in Belnap); all 3 **must fail compilation** with non-zero exit code.
   - `lean/GolayLeechConeProof.lean` — proves **15 kernel theorems** for **Theorem 4 (`v3.0.0`)** (zero Mathlib, zero `sorryAx`, `#print axioms` audited) covering:
     - **Extended Binary Golay $`\mathcal{G}_{24}`$ & Leech $`\Lambda_{24}`$ Norm Geometry** (`g24_weights_in_allowed_set`, `twogolay_norm_sq_exact`, `twogolay_norm_sq_five_values` proving $`\|3\mathbf{c}(m_1)+2\mathbf{c}(m_2)\|^2 \in \{24,216,312,408,600\}`$, `leech_shape3_norm_sq_exact` proving exact squared norm $32$, `leech_shape3_inner_split`),
     - **6-Coordinate Sextet LUT & Zero-Overflow Accumulation** (`sextet_lut_sum_exact`, `twogolay_shared_lut_exact`, `twogolay_lut_error_bound`, `leech_lut_error_bound`, `u16_64blk_q255_no_overflow` proving $256 \times 255 = 65{,}280 \le 65{,}535$),
     - **Progressive Split-Slab `2xGolay` & Bonferroni Soundness** (`progressive_stage2_equals_full_twogolay`, `progressive_bonferroni_union_bound`, `progressive_wilson_soundness`, `twogolay_alpha_optimal_minimizer`, `g8_subcode_doubly_even`).
   - `lean/GolayLeechConeNeg.lean` — paired mandatory failing negative gate dropping 3 independent essential hypotheses (invalid `2xGolay` weight outside $`\mathcal{G}_{24}`$, dropped LUT error margin $`\eta_{\mathrm{sex}}`$, and violated Bonferroni budget); all 3 **must fail compilation** with non-zero exit code.
   - Every positive theorem across all 3 Lean files (**61 total**) executes `#print axioms` and asserts zero `sorryAx` and zero custom axioms (`0 Lean.ofReduceBool`).

2. **Factored Z3 `QF_NRA` Real-Arithmetic Proofs (`<= 5` coupled nonlinear vars/check):**
   - Self-normalized quadratic containment, automatic $[-1, 1]$ clamping, strict subset/half-width dominance, exact boundary tangency (`sat` witnesses at $\hat{s} = \pm w$), strict one-sided monotonicity, unity-branch downturn, LUT perturbation propagation, general unnormalized $`\alpha^{\ast}`$ global optimality, IVF phase transition, Pythagorean variance reduction, 3-block Gaussian kurtosis minimization ($`9\sum p_k^2 \ge 3`$ with equality iff $`p_0 = p_1 = p_2 = \tfrac{1}{3}`$), real-valued asymmetric order-margin, SiftMax Lemma 4.1 envelope, $`\alpha^{\ast}`$ shrinkage dominance, joint 4-channel BnB pruning monotonicity, and (`v3.0.0`) real-valued `2xGolay` shared-LUT Progressive Stage-2 equivalence, `5 * eta_sex` error sandwich, `sat` sharpness witness, and SymPy variance drop ($`> 63\%`$).

3. **SymPy + SciPy Analytic Identities:**
   - Exact regularized incomplete Beta spherical tail vs. numerical quadrature, exact sub-Gaussian $c_0 = \tfrac{1}{2}$ moment domination, Gautschi–Mills–Beta upper bound, Student-$`t_{D-2}`$ quantile equivalence across $`D \in \{128, 256, 384, 512, 768, 960, 1536, 3072\}`$, exact 2-bit Gaussian Lloyd–Max optimality ($\tau_z = 0.98159883$), symbolic Jacobians of the 52-add $H_{12}$, 51-op $C_{10}$, and 142-op $H_{20}$ butterflies, exact 2-round ($83/27$) vs. 3-round ($731/243$) `Mix3` excess kurtosis identities, SiftMax expected query-factor variance ratio $`(1+\|c\|^2)/(1-1/d)`$, and Bloom-cone average-case FPR $(1 - e^{-h s_d / m})^h$.

## Epistemic Boundary

| Verification Tier | Scope & What Is Certified | Tooling |
| :--- | :--- | :--- |
| **1. Kernel-Checked Algebraic & Combinatorial Proofs** | Exact homogenized integer / arbitrary-dimension `List` / `Nat` theorems: Spherical–Wilson quadratic containment & monotonicity, $`\alpha^{\ast}`$ optimality & reconstruction, Pythagorean variance split, $`H_{12}`$/$`C_{10}`$/$`H_{20}`$/`Mix3` butterflies, asymmetric order-margin gain & thermometer bit-slice exactness, BMW/negation safety, Belnap dual-closure consistency & asymmetry, $T_0$ quasi-metric + L1-normalized counterexample, quantization Lipschitz bound, SiftMax Cauchy–Schwarz propagation & $`\alpha^{\ast}`$ dominance, joint 4-channel BnB pruning, Bloom pigeonhole bound. | Lean 4.36.0 (`Init`/`Std`-only, `#print axioms`, paired `*_Neg.lean` gates) |
| **2. Analytic & Real-Arithmetic Bridges** | Real-valued `QF_NRA` equivalences, spherical Beta / Student-$`t_{D-2}`$ tail coverage ($1 - \delta$), Gaussian Lloyd–Max optimality, expected query-factor variance ratio, Bloom average-case FPR & Ribbon $\sim 1.03\times$ space overhead. | Z3 `QF_NRA`, SymPy, SciPy |
| **3. Empirical & Extraction Bridges (Outside Formal Proofs)** | Finite-sample `KroneckerHadamard` vs. Haar tail calibration, real-corpus IVF/HNSW/RAG recall-vs-latency trade-offs, and semantic predicate extraction fidelity on LIMIT / ExcluIR / NevIR / BEIR / Hippo DEV benchmarks. | Reproducible benchmark suites (`bench/`, `adapters/`, Hippo scout harnesses) |

## Running Locally

```powershell
uv run pytest proofs/ -q
```
