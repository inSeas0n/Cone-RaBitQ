import ConeRaBitQ

/-!
# The Theorems of Cone-RaBitQ, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.36.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Prop`).
- Each theorem `example` restates all 28 curated headline theorems across all three core proof
  modules (`ConeRaBitQProof`, `AsymmetricLatticeProof`, and `GolayLeechConeProof`) with their
  full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`3` zero-axiom,
  `1` `[propext]`, `4` `[propext, Quot.sound]`, `20` `[propext, Classical.choice, Quot.sound]`;
  `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms).
-/

namespace ConeRaBitQ.Challenge

/-! ## Section 1: Core Cone-RaBitQ Theorems (T1-T3, Corollary 1, Kronecker-Hadamard & Mix3) -/

section CoreConeRaBitQ

/-! ### Core Definitions (Definitional Unfolding Checks) -/

example : dotXQ [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    dotXQ ((x, q, u) :: rest) = x * q + dotXQ rest := rfl

example : dotXMu [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    dotXMu ((x, q, u) :: rest) = x * u + dotXMu rest := rfl

example : dotQMu [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    dotQMu ((x, q, u) :: rest) = q * u + dotQMu rest := rfl

example : normSqX [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    normSqX ((x, q, u) :: rest) = x * x + normSqX rest := rfl

example : normSqQ [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    normSqQ ((x, q, u) :: rest) = q * q + normSqQ rest := rfl

example : normSqMu [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    normSqMu ((x, q, u) :: rest) = u * u + normSqMu rest := rfl

example : distSqXQ [] = 0 := rfl
example (x q u : Int) (rest : List (Int × Int × Int)) :
    distSqXQ ((x, q, u) :: rest) = (x - q) * (x - q) + distSqXQ rest := rfl

example (M P : Int) : resDotProj M P [] = 0 := rfl
example (M P x q u : Int) (rest : List (Int × Int × Int)) :
    resDotProj M P ((x, q, u) :: rest) =
      (x - u) * (M * q - P * u) + resDotProj M P rest := rfl

example : listSum [] = 0 := rfl
example (x : Int) (rest : List Int) : listSum (x :: rest) = x + listSum rest := rfl

example (c : Int) : sumSqDiff c [] = 0 := rfl
example (c x : Int) (rest : List Int) :
    sumSqDiff c (x :: rest) = (x - c) * (x - c) + sumSqDiff c rest := rfl

example (a : Vec12) : normSq12 a = dot12 a a := rfl
example (a : Vec10) : normSq10 a = dot10 a a := rfl

example (a b : Vec10) :
    h20Paley2 a b =
      (add10 (c10Gf9 (add10 a b)) (sub10 a b), sub10 (c10Gf9 (sub10 a b)) (add10 a b)) := rfl

example (v : Vec3) :
    mix3Hom3 v =
      ⟨2 * (v.x0 + v.x1 + v.x2) - 3 * v.x0,
       2 * (v.x0 + v.x1 + v.x2) - 3 * v.x1,
       2 * (v.x0 + v.x1 + v.x2) - 3 * v.x2⟩ := rfl

/-! ### Core Cone-RaBitQ Headline Theorems -/

example (R s shat g : Int)
    (hR : 0 < R) (hg : 0 < g)
    (hquad : R * R * ((shat - s) * (shat - s)) ≤ g * g * (R * R - s * s)) :
    shat * shat ≤ R * R + g * g :=
  radicand_nonneg R s shat g hR hg hquad

example (R shat g : Int) (hR : 0 < R) (hg : 0 < g) :
    R * R * (R * R + g * g - shat * shat) < (R * R + g * g) * (R * R + g * g) :=
  strict_width_dominance R shat g hR hg

example (Q2 M P a b : Int) :
    M * (b * b * Q2 - 2 * a * b * P + a * a * M)
      = b * b * (M * Q2 - P * P) + (a * M - b * P) * (a * M - b * P) :=
  alpha_star_global_opt Q2 M P a b

example (Q2 M P : Int) :
    (Q2 - 2 * P + M < Q2) ↔ (M < 2 * P) :=
  ivf_phase_transition_iff Q2 M P

example (xs : List (Int × Int × Int)) :
    normSqMu xs * distSqXQ xs =
      normSqMu xs * normSqX xs + normSqMu xs * normSqQ xs
        - 2 * dotQMu xs * dotXMu xs
        - 2 * resDotProj (normSqMu xs) (dotQMu xs) xs :=
  l2_alpha_star_exact xs

example (xs : List Int) (m c : Int)
    (hmean : listSum xs = (Int.ofNat xs.length) * m) :
    sumSqDiff c xs = sumSqDiff m xs + (Int.ofNat xs.length) * ((m - c) * (m - c)) :=
  pythagorean_subcone_variance_identity xs m c hmean

example (R g shat s_lut eta r_hat r_hi : Int)
    (hR : 0 < R) (hg : 0 < g)
    (hpert : shat ≤ s_lut + eta) (hcap : s_lut + eta ≤ R)
    (hrh : 0 ≤ r_hat) (hrhi : 0 ≤ r_hi)
    (hrh_eq : r_hat * r_hat = R * R + g * g - shat * shat)
    (hrhi_eq : r_hi * r_hi = R * R + g * g - (s_lut + eta) * (s_lut + eta)) :
    R * shat + g * r_hat ≤ R * (s_lut + eta) + g * r_hi :=
  wilson_lut_perturbation_sound R g shat s_lut eta r_hat r_hi
    hR hg hpert hcap hrh hrhi hrh_eq hrhi_eq

example (v : Vec12) :
    normSq12 (h12Hsw2 v) = 12 * normSq12 v :=
  h12_hsw_orthogonality v

example :
    let r1 := mix3EnergyStep 1 0 0
    let r2 := mix3EnergyStep r1.1 r1.2.1 r1.2.2
    r2.1 = 33 ∧ r2.2.1 = 24 ∧ r2.2.2 = 24 ∧ r2.1 + r2.2.1 + r2.2.2 = 81 :=
  wht3_mix3_two_round_anisotropy

example (a b : Vec10) :
    let res := h20Paley2 a b
    normSq10 res.1 + normSq10 res.2 = 20 * (normSq10 a + normSq10 b) :=
  h20_paley2_orthogonality a b

end CoreConeRaBitQ

/-! ## Section 2: Asymmetric Sparse Order-Lattice, Belnap `HBL1`, SiftMax & Joint BnB -/

section AsymmetricLattice

/-! ### Asymmetric Lattice Definitions (Definitional Unfolding Checks) -/

example (x : Int) : posPart x = if 0 < x then x else 0 := rfl
example (a b : Int) : minInt a b = if a ≤ b then a else b := rfl

example : orderMargin [] = 0 := rfl
example (q d : Int) (tl : List (Int × Int)) :
    orderMargin ((q, d) :: tl) = posPart (q - d) + orderMargin tl := rfl

example : l1Query [] = 0 := rfl
example (q d : Int) (tl : List (Int × Int)) :
    l1Query ((q, d) :: tl) = q + l1Query tl := rfl

example : minGain [] = 0 := rfl
example (q d : Int) (tl : List (Int × Int)) :
    minGain ((q, d) :: tl) = minInt q d + minGain tl := rfl

example : allBlockBounded [] = True := rfl
example (q d u : Int) (tl : List (Int × Int × Int)) :
    allBlockBounded ((q, d, u) :: tl) = ((0 ≤ q ∧ 0 ≤ d ∧ d ≤ u) ∧ allBlockBounded tl) := rfl

example : docMinGain [] = 0 := rfl
example (q d u : Int) (tl : List (Int × Int × Int)) :
    docMinGain ((q, d, u) :: tl) = minInt q d + docMinGain tl := rfl

example : blockMaxGain [] = 0 := rfl
example (q d u : Int) (tl : List (Int × Int × Int)) :
    blockMaxGain ((q, d, u) :: tl) = minInt q u + blockMaxGain tl := rfl

example : exclPenalty [] = 0 := rfl
example (tau d : Int) (tl : List (Int × Int)) :
    exclPenalty ((tau, d) :: tl) = posPart (d - tau) + exclPenalty tl := rfl

example (q d : Int) : thermOrderSum 0 q d = 0 := rfl
example (k : Nat) (q d : Int) :
    thermOrderSum (k + 1) q d =
      (if Int.ofNat (k + 1) ≤ q ∧ d < Int.ofNat (k + 1) then 1 else 0) + thermOrderSum k q d := rfl

example (T F : Nat → Bool) :
    belnapConsistent T F = (∀ p : Nat, ¬ (T p = true ∧ F p = true)) := rfl

example (a b : Nat) (T : Nat → Bool) (p : Nat) :
    belnapStepT a b T p = (T p || (decide (p = b) && T a)) := rfl

example (a b : Nat) (F : Nat → Bool) (p : Nat) :
    belnapStepF a b F p = (F p || (decide (p = a) && F b)) := rfl

example : allQuadsWeightNonneg [] = True := rfl
example (w x y z : Int) (tl : List (Int × Int × Int × Int)) :
    allQuadsWeightNonneg ((w, x, y, z) :: tl) = (0 ≤ w ∧ allQuadsWeightNonneg tl) := rfl

example : wOrderDistXY [] = 0 := rfl
example (w x y z : Int) (tl : List (Int × Int × Int × Int)) :
    wOrderDistXY ((w, x, y, z) :: tl) = w * posPart (x - y) + wOrderDistXY tl := rfl

example : wOrderDistYZ [] = 0 := rfl
example (w x y z : Int) (tl : List (Int × Int × Int × Int)) :
    wOrderDistYZ ((w, x, y, z) :: tl) = w * posPart (y - z) + wOrderDistYZ tl := rfl

example : wOrderDistXZ [] = 0 := rfl
example (w x y z : Int) (tl : List (Int × Int × Int × Int)) :
    wOrderDistXZ ((w, x, y, z) :: tl) = w * posPart (x - z) + wOrderDistXZ tl := rfl

example (eps_q eps_d : Int) : allQuantBounded eps_q eps_d [] = True := rfl
example : exactOrderSum [] = 0 := rfl
example : quantOrderSum [] = 0 := rfl

example : dotQiQm [] = 0 := rfl
example : dotQiV [] = 0 := rfl
example : dotQmV [] = 0 := rfl
example : normSqQi [] = 0 := rfl
example : normSqQm [] = 0 := rfl
example : normSqV [] = 0 := rfl

example (h : Int) : bloomPredValid h [] = True := rfl
example : sumMissBits [] = 0 := rfl
example : countMissingPreds [] = 0 := rfl

/-! ### Asymmetric Lattice Headline Theorems -/

example (xs : List (Int × Int)) :
    orderMargin xs = l1Query xs - minGain xs :=
  order_margin_eq_l1_sub_gain xs

example
    (xs : List (Int × Int × Int))
    (es : List (Int × Int))
    (lamNeg : Int)
    (hb : allBlockBounded xs)
    (hlam : 0 ≤ lamNeg) :
    docMinGain xs - lamNeg * exclPenalty es ≤ blockMaxGain xs :=
  bmw_negation_safe_ub xs es lamNeg hb hlam

example
    (L : Nat) (q d : Int)
    (hq0 : 0 ≤ q) (hqL : q ≤ Int.ofNat L)
    (hd0 : 0 ≤ d) (hdL : d ≤ Int.ofNat L) :
    thermOrderSum L q d = posPart (q - d) :=
  thermometer_order_margin_exact L q d hq0 hqL hd0 hdL

example
    (a b : Nat) (T F : Nat → Bool)
    (hcons : belnapConsistent T F)
    (hcompat : ¬ (T a = true ∧ F b = true)) :
    let T' := belnapStepT a b T
    let F' := belnapStepF a b F
    belnapConsistent T' F' ∧
    (T' a = true → T' b = true) ∧
    (F' b = true → F' a = true) ∧
    (∀ p, T p = true → T' p = true) ∧
    (∀ p, F p = true → F' p = true) :=
  contrapositive_belnap_closure_consistent a b T F hcons hcompat

example (xs : List (Int × Int × Int × Int)) (h : allQuadsWeightNonneg xs) :
    wOrderDistXZ xs ≤ wOrderDistXY xs + wOrderDistYZ xs :=
  fixed_weight_order_margin_quasimetric xs h

example :
    let xy : List (Int × Int) := [(0, 1), (1, 2)]
    let yz : List (Int × Int) := [(1, 2), (2, 0)]
    let xz : List (Int × Int) := [(0, 2), (1, 0)]
    let normX := l1Query xy
    let normY := l1Query yz
    0 < normX ∧ 0 < normY ∧
    orderMargin xy * normY + orderMargin yz * normX < orderMargin xz * normY :=
  query_l1_norm_breaks_triangle_ineq

example (eps_q eps_d : Int) (heq : 0 ≤ eps_q) (hed : 0 ≤ eps_d)
    (xs : List (Int × Int × Int × Int)) (hb : allQuantBounded eps_q eps_d xs) :
    exactOrderSum xs - quantOrderSum xs ≤ (Int.ofNat xs.length) * (eps_q + eps_d) ∧
    quantOrderSum xs - exactOrderSum xs ≤ (Int.ofNat xs.length) * (eps_q + eps_d) :=
  order_margin_quant_lipschitz eps_q eps_d heq hed xs hb

example
    (xs : List (Int × Int × Int)) (R : Int)
    (hR : 0 < R)
    (hqi : normSqQi xs = R)
    (hqm : normSqQm xs = R)
    (hv : normSqV xs = R) :
    let theta := dotQiQm xs
    let s := dotQiV xs
    let s_qm := dotQmV xs
    (R * s_qm - theta * s) * (R * s_qm - theta * s)
      ≤ (R * R - theta * theta) * (R * R - s * s) :=
  siftmax_prop_cauchy_schwarz_int xs R hR hqi hqm hv

example
    (ws we wx wm S_sym U_sym E_asym L_e X_excl L_x M_maxsim U_maxsim tau_K : Int)
    (hws : 0 ≤ ws) (hwe : 0 ≤ we) (hwx : 0 ≤ wx) (hwm : 0 ≤ wm)
    (hS : S_sym ≤ U_sym) (hE : L_e ≤ E_asym) (hX : L_x ≤ X_excl) (hM : M_maxsim ≤ U_maxsim) :
    let S_joint := ws * S_sym - we * E_asym - wx * X_excl + wm * M_maxsim
    let U_joint := ws * U_sym - we * L_e - wx * L_x + wm * U_maxsim
    S_joint ≤ U_joint ∧ (U_joint < tau_K → S_joint < tau_K) :=
  joint_bnb_prune_sound ws we wx wm S_sym U_sym E_asym L_e X_excl L_x M_maxsim U_maxsim tau_K
    hws hwe hwx hwm hS hE hX hM

example (h : Int) (hh : 0 ≤ h)
    (ps : List (Bool × Int)) (M_miss : Int)
    (hval : bloomPredValid h ps)
    (hcov : M_miss ≤ sumMissBits ps) :
    M_miss ≤ h * countMissingPreds ps :=
  bloom_andnot_pigeonhole_lb h hh ps M_miss hval hcov

end AsymmetricLattice

/-! ## Section 3: Theorem 4 (`v3.0.0`) — Algebraic 24D GFNI-Golay/Leech & Progressive `2xGolay` -/

section GolayLeech
open ConeRaBitQ.GolayLeech

/-! ### Golay-Leech Definitions (Definitional Unfolding Checks) -/

example (f : Nat → Int) : sumInt 0 f = 0 := rfl
example (n : Nat) (f : Nat → Int) : sumInt (n + 1) f = sumInt n f + f n := rfl

example (ys : List Int) : listDot [] ys = 0 := rfl
example (x : Int) (xs : List Int) : listDot (x :: xs) [] = 0 := rfl
example (x : Int) (xs : List Int) (y : Int) (ys : List Int) :
    listDot (x :: xs) (y :: ys) = x * y + listDot xs ys := rfl

example : listZeros 0 = [] := rfl
example (n : Nat) : listZeros (n + 1) = 0 :: listZeros n := rfl

example : g24Rows.size = 12 := rfl

/-! ### Golay-Leech Headline Theorems -/

example : checkG24BasisDoublyEven = true :=
  g24_basis_doubly_even_and_self_orthogonal

example (c : Nat → Int) (hc : ∀ i, i < 24 → c i = 1 ∨ c i = -1)
    (k : Nat) (hk : k < 24) :
    sumInt 24 (fun i =>
      let vi := if i = k then -3 * c i else c i
      vi * vi) = 32 :=
  leech_shape3_const_norm_sq_32 c hc k hk

example (c q : Nat → Int) (k : Nat) (hk : k < 24) :
    sumInt 24 (fun i => (if i = k then -3 * c i else c i) * q i) =
    sumInt 24 (fun i => c i * q i) - 4 * c k * q k :=
  leech_shape3_linear_dot_exact c q k hk

example (d : Int)
    (hd : d = 0 ∨ d = 8 ∨ d = 12 ∨ d = 16 ∨ d = 24) :
    let normSq := 9 * 24 + 4 * 24 + 12 * (24 - 2 * d)
    (normSq = 600 ∨ normSq = 408 ∨ normSq = 312 ∨ normSq = 216 ∨ normSq = 24) ∧
    24 ≤ normSq :=
  twogolay_five_value_norm_lattice d hd

example (r q : List Int) (hlen : r.length = q.length) (k : Nat) :
    listDot (r ++ listZeros k) (q ++ listZeros k) = listDot r q :=
  zero_pad_dot_invariant r q hlen k

example (a1 a1_hat a2 a2_hat eta : Int)
    (h1lo : -eta ≤ a1_hat - a1) (h1hi : a1_hat - a1 ≤ eta)
    (h2lo : -eta ≤ a2_hat - a2) (h2hi : a2_hat - a2 ≤ eta) :
    -(5 * eta) ≤ (3 * a1_hat + 2 * a2_hat) - (3 * a1 + 2 * a2) ∧
    (3 * a1_hat + 2 * a2_hat) - (3 * a1 + 2 * a2) ≤ 5 * eta :=
  shared_lut_twogolay_error_bound a1 a1_hat a2 a2_hat eta h1lo h1hi h2lo h2hi

example (s_true u1 u2 tau : Int)
    (hu1 : s_true ≤ u1) (hu2 : s_true ≤ u2) (htop : tau ≤ s_true) :
    tau ≤ u1 ∧ tau ≤ u2 :=
  progressive_two_stage_prune_sound s_true u1 u2 tau hu1 hu2 htop

example (c1 c12 M : Int)
    (hc1 : 0 < c1) (hlt : c1 < c12) (hM : 0 < M) :
    (M * M - c12 * c12) * (c1 * c1) < (M * M - c1 * c1) * (c12 * c12) :=
  progressive_alignment_strict_tan_dominance c1 c12 M hc1 hlt hM

end GolayLeech

/-! ## Exact Axiom Audit (Fails Build on Any `sorryAx`, `native_decide`, or Custom Axiom) -/

/-- info: 'radicand_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms radicand_nonneg

/-- info: 'strict_width_dominance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms strict_width_dominance

/-- info: 'alpha_star_global_opt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms alpha_star_global_opt

/-- info: 'ivf_phase_transition_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ivf_phase_transition_iff

/-- info: 'l2_alpha_star_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms l2_alpha_star_exact

/-- info: 'pythagorean_subcone_variance_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms pythagorean_subcone_variance_identity

/-- info: 'wilson_lut_perturbation_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms wilson_lut_perturbation_sound

/-- info: 'h12_hsw_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h12_hsw_orthogonality

/-- info: 'wht3_mix3_two_round_anisotropy' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms wht3_mix3_two_round_anisotropy

/-- info: 'h20_paley2_orthogonality' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms h20_paley2_orthogonality

/-- info: 'order_margin_eq_l1_sub_gain' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms order_margin_eq_l1_sub_gain

/-- info: 'bmw_negation_safe_ub' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms bmw_negation_safe_ub

/-- info: 'thermometer_order_margin_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms thermometer_order_margin_exact

/-- info: 'contrapositive_belnap_closure_consistent' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms contrapositive_belnap_closure_consistent

/-- info: 'fixed_weight_order_margin_quasimetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms fixed_weight_order_margin_quasimetric

/-- info: 'query_l1_norm_breaks_triangle_ineq' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms query_l1_norm_breaks_triangle_ineq

/-- info: 'order_margin_quant_lipschitz' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms order_margin_quant_lipschitz

/-- info: 'siftmax_prop_cauchy_schwarz_int' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms siftmax_prop_cauchy_schwarz_int

/-- info: 'joint_bnb_prune_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms joint_bnb_prune_sound

/-- info: 'bloom_andnot_pigeonhole_lb' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms bloom_andnot_pigeonhole_lb

/-- info: 'ConeRaBitQ.GolayLeech.g24_basis_doubly_even_and_self_orthogonal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.g24_basis_doubly_even_and_self_orthogonal

/-- info: 'ConeRaBitQ.GolayLeech.leech_shape3_const_norm_sq_32' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.leech_shape3_const_norm_sq_32

/-- info: 'ConeRaBitQ.GolayLeech.leech_shape3_linear_dot_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.leech_shape3_linear_dot_exact

/-- info: 'ConeRaBitQ.GolayLeech.twogolay_five_value_norm_lattice' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.twogolay_five_value_norm_lattice

/-- info: 'ConeRaBitQ.GolayLeech.zero_pad_dot_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.zero_pad_dot_invariant

/-- info: 'ConeRaBitQ.GolayLeech.shared_lut_twogolay_error_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.shared_lut_twogolay_error_bound

/-- info: 'ConeRaBitQ.GolayLeech.progressive_two_stage_prune_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_two_stage_prune_sound

/-- info: 'ConeRaBitQ.GolayLeech.progressive_alignment_strict_tan_dominance' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ConeRaBitQ.GolayLeech.progressive_alignment_strict_tan_dominance

end ConeRaBitQ.Challenge
