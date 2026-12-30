/-
  Mandatory Failing Negative Control 03 (Cone-RaBitQ v3.1.0 Progressive Union Bound).

  Drops the Bonferroni budget split (`d1 + d2 <= delta`, replacing with `d1 + d2 <= 2 * delta`).
  MUST fail `lake env lean` (`rc != 0`).
-/

namespace ConeRaBitQ.GolayMultilayerNeg03

theorem bad_progressive_union_without_bonferroni (fail1 fail2 d1 d2 delta : Int)
    (h1 : fail1 ≤ d1) (h2 : fail2 ≤ d2) (hb : d1 + d2 ≤ 2 * delta) :
    fail1 + fail2 ≤ delta := by
  omega

end ConeRaBitQ.GolayMultilayerNeg03
