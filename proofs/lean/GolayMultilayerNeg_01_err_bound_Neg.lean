/-
  Mandatory Failing Negative Control 01 (Cone-RaBitQ v3.1.0 Multi-Layer Shared LUT).

  Attempts to tighten the shared-LUT `3xGolay` (`W_3 = 9`) and `4xGolay` (`W_4 = 21`)
  error composition bounds to `8 * eta` and `20 * eta`. MUST fail `lake env lean` (`rc != 0`).
-/

namespace ConeRaBitQ.GolayMultilayerNeg01

theorem bad_shared_lut_threegolay_8eta (a1 a1_hat a2 a2_hat a3 a3_hat eta : Int)
    (h1lo : -eta ≤ a1_hat - a1) (h1hi : a1_hat - a1 ≤ eta)
    (h2lo : -eta ≤ a2_hat - a2) (h2hi : a2_hat - a2 ≤ eta)
    (h3lo : -eta ≤ a3_hat - a3) (h3hi : a3_hat - a3 ≤ eta) :
    (4 * a1_hat + 3 * a2_hat + 2 * a3_hat) - (4 * a1 + 3 * a2 + 2 * a3) ≤ 8 * eta := by
  omega

theorem bad_shared_lut_fourgolay_20eta (a1 a1_hat a2 a2_hat a3 a3_hat a4 a4_hat eta : Int)
    (h1lo : -eta ≤ a1_hat - a1) (h1hi : a1_hat - a1 ≤ eta)
    (h2lo : -eta ≤ a2_hat - a2) (h2hi : a2_hat - a2 ≤ eta)
    (h3lo : -eta ≤ a3_hat - a3) (h3hi : a3_hat - a3 ≤ eta)
    (h4lo : -eta ≤ a4_hat - a4) (h4hi : a4_hat - a4 ≤ eta) :
    (8 * a1_hat + 6 * a2_hat + 4 * a3_hat + 3 * a4_hat) -
    (8 * a1 + 6 * a2 + 4 * a3 + 3 * a4) ≤ 20 * eta := by
  omega

end ConeRaBitQ.GolayMultilayerNeg01
