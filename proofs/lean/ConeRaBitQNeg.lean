/-
  Mandatory Negative Soundness Gate paired with `ConeRaBitQProof.lean`.

  Drops `hg : 0 < g` from `strict_width_dominance` (false at g = 0, shat = 0).
  Lean 4 MUST reject this file with a non-zero exit code.
-/

theorem strict_width_dominance_false (R shat g : Int) (hR : 0 < R) :
    R * R * (R * R + g * g - shat * shat) < (R * R + g * g) * (R * R + g * g) := by
  omega
