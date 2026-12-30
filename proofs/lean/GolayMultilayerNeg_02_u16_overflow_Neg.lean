/-
  Mandatory Failing Negative Control 02 (Cone-RaBitQ v3.1.0 u16/i32 Overflow Guard).

  Violates the chunk-32 pair bound (`n_pairs <= 33` yields `8 * 33 * 255 = 67320 > 65535`).
  MUST fail `lake env lean` (`rc != 0`).
-/

namespace ConeRaBitQ.GolayMultilayerNeg02

theorem bad_u16_chunk33_overflows (n_pairs b : Nat) (hn : n_pairs ≤ 33) (hb : b ≤ 255) :
    8 * n_pairs * b ≤ 65535 := by
  omega

end ConeRaBitQ.GolayMultilayerNeg02
