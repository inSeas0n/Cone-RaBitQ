/-
  Mandatory Failing Negative Soundness Gate for `GolayLeechConeProof.lean`.

  Drops essential hypotheses in three independent theorems — MUST fail Lean 4.36.0
  compilation with non-zero exit code to prove our verification gate is non-vacuous.
-/

namespace ConeRaBitQ.GolayLeechNeg

-- Negative Control 1: Attempting to tighten shared-LUT 2xGolay error from 5*eta to 4*eta must fail!
theorem bad_shared_lut_4eta (a1 a1_hat a2 a2_hat eta : Int)
    (h1lo : -eta ≤ a1_hat - a1) (h1hi : a1_hat - a1 ≤ eta)
    (h2lo : -eta ≤ a2_hat - a2) (h2hi : a2_hat - a2 ≤ eta) :
    (3 * a1_hat + 2 * a2_hat) - (3 * a1 + 2 * a2) ≤ 4 * eta := by
  omega

-- Negative Control 2: Dropping `d in {0, 8, 12, 16, 24}` breaks `24 <= 600 - 24*d`!
theorem bad_twogolay_norm_pos_without_g24_weights (d : Int) (hd : 0 ≤ d) :
    24 ≤ 9 * 24 + 4 * 24 + 12 * (24 - 2 * d) := by
  omega

-- Negative Control 3: Dropping `c1 < c12` breaks strict tangent dominance!
theorem bad_progressive_tan_without_strict_align (c1 c12 M : Int)
    (hc1 : 0 < c1) (hM : 0 < M) :
    (M * M - c12 * c12) * (c1 * c1) < (M * M - c1 * c1) * (c12 * c12) := by
  omega

end ConeRaBitQ.GolayLeechNeg
