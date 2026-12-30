import ConeRaBitQ

/-!
# Cone-RaBitQ Palomar Challenge & Exhaustive Axiom Audit (`Challenge.lean`)

Single-import Pure-`Init` Lean 4.36.0 Palomar entry point pinning all 112 public theorems
(96 preserved v3.0.0 + 16 constructive v3.1.0 with 0 `Classical.choice`) across
`ConeRaBitQProof`, `AsymmetricLatticeProof`, and `GolayLeechConeProof` via
`#guard_msgs (whitespace := lax) in #print axioms` (strictly `<= {propext, Classical.choice, Quot.sound}`,
0 Mathlib, 0 `sorryAx`, 0 `native_decide`, 0 `Lean.ofReduceBool`, 0 `Lean.trustCompiler`).
-/

namespace ConeRaBitQ.Challenge

/-- info: 'int_sq_nonneg' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms int_sq_nonneg

/-- info: 'int_sq_pos_of_ne_zero' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms int_sq_pos_of_ne_zero

/-- info: 'int_nonneg_of_pos_mul_nonneg' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms int_nonneg_of_pos_mul_nonneg

/-- info: 'int_le_of_sq_le_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms int_le_of_sq_le_nonneg

/-- info: 'discriminant_nonneg_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms discriminant_nonneg_identity

/-- info: 'radicand_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms radicand_nonneg

/-- info: 'strict_width_dominance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms strict_width_dominance

/-- info: 'wilson_upper_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wilson_upper_identity

/-- info: 'wilson_upper_lt_one_off_unity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wilson_upper_lt_one_off_unity

/-- info: 'multibit_tan_sq_strict_monotone' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms multibit_tan_sq_strict_monotone

/-- info: 'alpha_star_global_opt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms alpha_star_global_opt

/-- info: 'alpha_star_dominates_all' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms alpha_star_dominates_all

/-- info: 'ivf_phase_transition_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ivf_phase_transition_iff

/-- info: 'resDotProj_expand' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms resDotProj_expand

/-- info: 'distSqXQ_expand' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms distSqXQ_expand

/-- info: 'bilinear_alpha_star_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms bilinear_alpha_star_exact

/-- info: 'l2_alpha_star_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms l2_alpha_star_exact

/-- info: 'sumSqDiff_shift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms sumSqDiff_shift

/-- info: 'pythagorean_subcone_variance_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms pythagorean_subcone_variance_identity

/-- info: 'wilson_gs_le_Rr' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wilson_gs_le_Rr

/-- info: 'wilson_upper_monotone_int' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wilson_upper_monotone_int

/-- info: 'wilson_lut_perturbation_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wilson_lut_perturbation_sound

/-- info: 'h12_hsw_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h12_hsw_orthogonality

/-- info: 'h12_hsw_linear' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h12_hsw_linear

/-- info: 'dot12_polar' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms dot12_polar

/-- info: 'h12_hsw_inner_product' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h12_hsw_inner_product

/-- info: 'h12_hsw_flat_and_block_balanced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h12_hsw_flat_and_block_balanced

/-- info: 'mix3_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms mix3_orthogonality

/-- info: 'wht3_mix3_leak_eigenvalue' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wht3_mix3_leak_eigenvalue

/-- info: 'wht3_mix3_two_round_anisotropy' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms wht3_mix3_two_round_anisotropy

/-- info: 'h12_zero_block_leak' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h12_zero_block_leak

/-- info: 'c10_gf9_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms c10_gf9_orthogonality

/-- info: 'c10_gf9_symmetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms c10_gf9_symmetric

/-- info: 'dot10_add_sub_identities' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms dot10_add_sub_identities

/-- info: 'c10_gf9_conference_entries' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms c10_gf9_conference_entries

/-- info: 'h20_paley2_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h20_paley2_orthogonality

/-- info: 'h20_paley2_flat_entries' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h20_paley2_flat_entries

/-- info: 'int_sq_pos_of_pos' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms int_sq_pos_of_pos

/-- info: 'int_le_of_mul_le_mul_pos' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms int_le_of_mul_le_mul_pos

/-- info: 'posPart_nonneg' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms posPart_nonneg

/-- info: 'posPart_sub_eq_sub_min' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms posPart_sub_eq_sub_min

/-- info: 'order_margin_eq_l1_sub_gain' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms order_margin_eq_l1_sub_gain

/-- info: 'minGain_drop_zero_doc' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms minGain_drop_zero_doc

/-- info: 'bmw_order_margin_upper_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms bmw_order_margin_upper_bound

/-- info: 'exclPenalty_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms exclPenalty_nonneg

/-- info: 'bmw_negation_safe_ub' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms bmw_negation_safe_ub

/-- info: 'thermOrderSum_clamped' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms thermOrderSum_clamped

/-- info: 'thermometer_order_margin_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms thermometer_order_margin_exact

/-- info: 'thermExclSum_clamped' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms thermExclSum_clamped

/-- info: 'thermometer_exclusion_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms thermometer_exclusion_exact

/-- info: 'contrapositive_belnap_closure_consistent' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms contrapositive_belnap_closure_consistent

/-- info: 'belnap_exact_match_zero_iff' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms belnap_exact_match_zero_iff

/-- info: 'belnap_contradiction_strictly_beats_unknown' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms belnap_contradiction_strictly_beats_unknown

/-- info: 'belnap_strict_asymmetry' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms belnap_strict_asymmetry

/-- info: 'fixed_weight_order_margin_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms fixed_weight_order_margin_nonneg

/-- info: 'fixed_weight_order_margin_self_zero' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms fixed_weight_order_margin_self_zero

/-- info: 'allWeightsPos_imp_nonneg' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms allWeightsPos_imp_nonneg

/-- info: 'allWeightsPos_imp_swap_nonneg' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms allWeightsPos_imp_swap_nonneg

/-- info: 'fixed_weight_order_margin_t0_separation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms fixed_weight_order_margin_t0_separation

/-- info: 'posPart_triangle' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms posPart_triangle

/-- info: 'fixed_weight_order_margin_quasimetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms fixed_weight_order_margin_quasimetric

/-- info: 'query_l1_norm_breaks_triangle_ineq' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms query_l1_norm_breaks_triangle_ineq

/-- info: 'order_margin_quant_lipschitz_coord' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms order_margin_quant_lipschitz_coord

/-- info: 'order_margin_quant_lipschitz' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms order_margin_quant_lipschitz

/-- info: 'normSqL_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms normSqL_nonneg

/-- info: 'quadForm_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms quadForm_nonneg

/-- info: 'quadForm_expand' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms quadForm_expand

/-- info: 'cauchy_schwarz_list' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms cauchy_schwarz_list

/-- info: 'orthPairs_identities' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms orthPairs_identities

/-- info: 'siftmax_prop_cauchy_schwarz_int' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms siftmax_prop_cauchy_schwarz_int

/-- info: 'siftmax_slope_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms siftmax_slope_nonneg

/-- info: 'siftmax_prop_monotone_int' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms siftmax_prop_monotone_int

/-- info: 'alpha_star_dominates_siftmax_shrinkage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms alpha_star_dominates_siftmax_shrinkage

/-- info: 'joint_bnb_prune_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms joint_bnb_prune_sound

/-- info: 'bloom_andnot_pigeonhole_lb' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms bloom_andnot_pigeonhole_lb

/-- info: 'ConeRaBitQ.GolayLeech.g8_weight_enumerator_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.g8_weight_enumerator_exact

/-- info: 'ConeRaBitQ.GolayLeech.g24_basis_doubly_even_and_self_orthogonal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.g24_basis_doubly_even_and_self_orthogonal

/-- info: 'ConeRaBitQ.GolayLeech.gfni_g8_sextet_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.gfni_g8_sextet_exact

/-- info: 'ConeRaBitQ.GolayLeech.gfni_g24_sextet_basis_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.gfni_g24_sextet_basis_exact

/-- info: 'ConeRaBitQ.GolayLeech.sumInt_congr' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.sumInt_congr

/-- info: 'ConeRaBitQ.GolayLeech.sumInt_const' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.sumInt_const

/-- info: 'ConeRaBitQ.GolayLeech.sumInt_update' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.sumInt_update

/-- info: 'ConeRaBitQ.GolayLeech.pm1_sq_eq_one' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.pm1_sq_eq_one

/-- info: 'ConeRaBitQ.GolayLeech.leech_shape3_const_norm_sq_32' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.leech_shape3_const_norm_sq_32

/-- info: 'ConeRaBitQ.GolayLeech.leech_shape3_linear_dot_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.leech_shape3_linear_dot_exact

/-- info: 'ConeRaBitQ.GolayLeech.twogolay_five_value_norm_lattice' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.twogolay_five_value_norm_lattice

/-- info: 'ConeRaBitQ.GolayLeech.listDot_zeros_left' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.listDot_zeros_left

/-- info: 'ConeRaBitQ.GolayLeech.listDot_append_same_len' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.listDot_append_same_len

/-- info: 'ConeRaBitQ.GolayLeech.zero_pad_dot_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.zero_pad_dot_invariant

/-- info: 'ConeRaBitQ.GolayLeech.zero_pad_norm_sq_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.zero_pad_norm_sq_invariant

/-- info: 'ConeRaBitQ.GolayLeech.shared_lut_twogolay_error_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.shared_lut_twogolay_error_bound

/-- info: 'ConeRaBitQ.GolayLeech.leech_dual_scale_lut_error_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.leech_dual_scale_lut_error_bound

/-- info: 'ConeRaBitQ.GolayLeech.progressive_two_stage_prune_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_two_stage_prune_sound

/-- info: 'ConeRaBitQ.GolayLeech.progressive_alignment_strict_tan_dominance' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_alignment_strict_tan_dominance

/-- info: 'ConeRaBitQ.GolayLeech.progressive_stage2_tighter_linear_ub' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_stage2_tighter_linear_ub

/-- info: 'ConeRaBitQ.GolayLeech.progressive_union_bound_error_budget' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_union_bound_error_budget

/-- info: 'ConeRaBitQ.GolayLeech.sumInt_le_sumInt' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.sumInt_le_sumInt

/-- info: 'ConeRaBitQ.GolayLeech.threegolay_odd_coord_nonzero' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.threegolay_odd_coord_nonzero

/-- info: 'ConeRaBitQ.GolayLeech.threegolay_norm_sq_bounds' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.threegolay_norm_sq_bounds

/-- info: 'ConeRaBitQ.GolayLeech.threegolay_block_norm_sq_formula' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.threegolay_block_norm_sq_formula

/-- info: 'ConeRaBitQ.GolayLeech.fourgolay_odd_coord_nonzero' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.fourgolay_odd_coord_nonzero

/-- info: 'ConeRaBitQ.GolayLeech.fourgolay_norm_sq_bounds' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.fourgolay_norm_sq_bounds

/-- info: 'ConeRaBitQ.GolayLeech.fourgolay_layer_nesting_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.fourgolay_layer_nesting_exact

/-- info: 'ConeRaBitQ.GolayLeech.shared_lut_threegolay_error_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.shared_lut_threegolay_error_bound

/-- info: 'ConeRaBitQ.GolayLeech.shared_lut_fourgolay_error_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.shared_lut_fourgolay_error_bound

/-- info: 'ConeRaBitQ.GolayLeech.u16_chunk32_no_overflow' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.u16_chunk32_no_overflow

/-- info: 'ConeRaBitQ.GolayLeech.i32_multilayer_no_overflow' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.i32_multilayer_no_overflow

/-- info: 'ConeRaBitQ.GolayLeech.unbiased_rescale_radial_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.unbiased_rescale_radial_exact

/-- info: 'ConeRaBitQ.GolayLeech.multilayer_estimator_lut_perturbation' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.multilayer_estimator_lut_perturbation

/-- info: 'ConeRaBitQ.GolayLeech.progressive_multilayer_prune_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_multilayer_prune_sound

/-- info: 'ConeRaBitQ.GolayLeech.progressive_multilayer_union_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_multilayer_union_bound

/-- info: 'ConeRaBitQ.GolayLeech.progressive_multilayer_strict_tan_chain' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_multilayer_strict_tan_chain

end ConeRaBitQ.Challenge
