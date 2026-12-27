/-
  Asymmetric Sparse Order-Lattice, Contrapositive Belnap Closure, SiftMax Propagation
  & Joint Branch-and-Bound Formal Kernel Certificates (Lean 4.36.0, Init/Std-only).

  Zero Mathlib dependency, zero `sorryAx`, explicit `#print axioms` audit on every
  headline theorem. Paired with `AsymmetricLatticeNeg.lean` as a mandatory failing
  negative soundness gate.

  Covers:
    1. Asymmetric Order-Margin & Inverted-Index Gain Equivalence:
         - `order_margin_eq_l1_sub_gain` (arbitrary dimension `List (Int × Int)`)
         - `minGain_drop_zero_doc` (missing postings `d_j = 0` contribute exact 0)
    2. Block-Max WAND & Non-Negative Exclusion Upper-Bound Soundness:
         - `bmw_order_margin_upper_bound`
         - `bmw_negation_safe_ub`
    3. Thermometer Bit-Slice Exactness (Arbitrary Quantization Depth `L : Nat`):
         - `thermometer_order_margin_exact`
         - `thermometer_exclusion_exact`
    4. Contrapositive Dual-Closed Belnap 4-Valued Bit-Lattice (`HBL1`):
         - `contrapositive_belnap_closure_consistent` (`T_A <= T_B`, `F_B <= F_A`, `T & F = 0`)
         - `belnap_exact_match_zero_iff`
         - `belnap_contradiction_strictly_beats_unknown`
         - `belnap_strict_asymmetry`
    5. Fixed-Weight Order-Margin T_0 Quasi-Metric & L1-Normalized Counterexample:
         - `fixed_weight_order_margin_nonneg`
         - `fixed_weight_order_margin_t0_separation`
         - `fixed_weight_order_margin_quasimetric` (exact triangle inequality)
         - `query_l1_norm_breaks_triangle_ineq` (witness: `x=(0,1), y=(1,2), z=(2,0) => 1 > 2/3`)
    6. Quantized Asymmetric Order-Margin Lipschitz Sandwich Bound:
         - `order_margin_quant_lipschitz` (coordinate-wise & arbitrary-length list sum)
    7. SiftMax Safe Query Propagation & Cone-RaBitQ alpha* Dominance:
         - `cauchy_schwarz_list` (arbitrary dimension)
         - `siftmax_prop_cauchy_schwarz_int` (exact arbitrary-dimension orthogonal projection bound)
         - `siftmax_prop_monotone_int` (safe upper envelope monotonicity on `s <= u <= theta <= R`)
         - `alpha_star_dominates_siftmax_shrinkage` (`||q_perp||^2 <= ||q||^2 < ||q||^2 + ||c||^2`)
    8. Joint 4-Channel Stage-1 Branch-and-Bound Pruning Soundness:
         - `joint_bnb_prune_sound`
    9. Deterministic Bloom-Cone Missing-Bit Pigeonhole Lower Bound:
         - `bloom_andnot_pigeonhole_lb`
-/

-- ============================================================================
-- 0. Elementary Integer Arithmetic & Core Operators (Init-only)
-- ============================================================================

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : x ≤ 0 := by omega
    exact Int.mul_nonneg_of_nonpos_of_nonpos h' h'

theorem int_sq_pos_of_pos (x : Int) (hx : 0 < x) : 0 < x * x :=
  Int.mul_pos hx hx

private theorem int_nonneg_of_pos_mul_nonneg (a b : Int) (ha : 0 < a) (hab : 0 ≤ a * b) : 0 ≤ b := by
  by_cases h : 0 ≤ b
  · exact h
  · have hlt : b < 0 := by omega
    have hneg : a * b < 0 := Int.mul_neg_of_pos_of_neg ha hlt
    omega

theorem int_le_of_mul_le_mul_pos {k a b : Int} (hk : 0 < k) (h : k * a ≤ k * b) : a ≤ b := by
  have hdiff : 0 ≤ k * (b - a) := by
    have hid : k * (b - a) = k * b - k * a := by grind
    omega
  have hge := int_nonneg_of_pos_mul_nonneg k (b - a) hk hdiff
  omega

private theorem int_le_of_sq_le_nonneg (a b : Int) (hb : 0 ≤ b) (hsq : a * a ≤ b * b) : a ≤ b := by
  by_cases h : a ≤ b
  · exact h
  · have hgt : b < a := by omega
    have hsum : 0 < a + b := by omega
    have hdiff : 0 < a - b := by omega
    have hprod : 0 < (a + b) * (a - b) := Int.mul_pos hsum hdiff
    have hid : (a + b) * (a - b) = a * a - b * b := by grind
    omega

/-- Positive part `max(0, x)` over `Int`. -/
def posPart (x : Int) : Int :=
  if 0 < x then x else 0

/-- Minimum `min(a, b)` over `Int`. -/
def minInt (a b : Int) : Int :=
  if a ≤ b then a else b

theorem posPart_nonneg (x : Int) : 0 ≤ posPart x := by
  unfold posPart
  split <;> omega

theorem posPart_sub_eq_sub_min (q d : Int) :
    posPart (q - d) = q - minInt q d := by
  unfold posPart minInt
  split <;> split <;> omega

-- ============================================================================
-- 1. Asymmetric Order-Margin & Inverted-Index Gain Equivalence
-- ============================================================================

def allNonnegPair : List (Int × Int) → Prop
  | [] => True
  | (q, d) :: tl => (0 ≤ q ∧ 0 ≤ d) ∧ allNonnegPair tl

def orderMargin : List (Int × Int) → Int
  | [] => 0
  | (q, d) :: tl => posPart (q - d) + orderMargin tl

def l1Query : List (Int × Int) → Int
  | [] => 0
  | (q, _) :: tl => q + l1Query tl

def minGain : List (Int × Int) → Int
  | [] => 0
  | (q, d) :: tl => minInt q d + minGain tl

/-- Exact arbitrary-dimension inverted-index gain equivalence:
    `E(q, d) = sum_j max(0, q_j - d_j) = ||q||_1 - sum_j min(q_j, d_j)`. -/
theorem order_margin_eq_l1_sub_gain : ∀ (xs : List (Int × Int)),
    orderMargin xs = l1Query xs - minGain xs
  | [] => by simp [orderMargin, l1Query, minGain]
  | (q, d) :: tl => by
      have ih := order_margin_eq_l1_sub_gain tl
      have hcoord := posPart_sub_eq_sub_min q d
      simp only [orderMargin, l1Query, minGain]
      omega

/-- Exact zero-doc sparsity invariance: filtering out absent postings (`d_j = 0`)
    preserves `minGain` identically whenever `q_j >= 0, d_j >= 0`. -/
theorem minGain_drop_zero_doc : ∀ (xs : List (Int × Int)),
    allNonnegPair xs →
    minGain (xs.filter (fun p => decide (p.2 ≠ 0))) = minGain xs
  | [], _ => by simp [minGain]
  | (q, d) :: tl, ⟨⟨hq, hd⟩, htl⟩ => by
      have ih := minGain_drop_zero_doc tl htl
      by_cases hz : d = 0
      · subst hz
        have hfilt : ((q, (0 : Int)) :: tl).filter (fun p => decide (p.2 ≠ 0))
                   = tl.filter (fun p => decide (p.2 ≠ 0)) := by
          simp [List.filter]
        rw [hfilt, ih]
        simp only [minGain, minInt]
        split <;> omega
      · have hfilt : ((q, d) :: tl).filter (fun p => decide (p.2 ≠ 0))
                   = (q, d) :: tl.filter (fun p => decide (p.2 ≠ 0)) := by
          simp [List.filter, hz]
        rw [hfilt]
        simp only [minGain]
        rw [ih]

-- ============================================================================
-- 2. Block-Max WAND & Non-Negative Exclusion Upper-Bound Soundness
-- ============================================================================

/-- Triples `(q_j, d_j, u_j)` where `u_j = max_{d in B} d_j` is the block-max bound. -/
def allBlockBounded : List (Int × Int × Int) → Prop
  | [] => True
  | (q, d, u) :: tl => (0 ≤ q ∧ 0 ≤ d ∧ d ≤ u) ∧ allBlockBounded tl

def docMinGain : List (Int × Int × Int) → Int
  | [] => 0
  | (q, d, _) :: tl => minInt q d + docMinGain tl

def blockMaxGain : List (Int × Int × Int) → Int
  | [] => 0
  | (q, _, u) :: tl => minInt q u + blockMaxGain tl

/-- Block-Max WAND order-margin soundness: if `d_j <= u_j` on block `B`, then
    `sum_j min(q_j, d_j) <= sum_j min(q_j, u_j)`. -/
theorem bmw_order_margin_upper_bound : ∀ (xs : List (Int × Int × Int)),
    allBlockBounded xs → docMinGain xs ≤ blockMaxGain xs
  | [], _ => by simp [docMinGain, blockMaxGain]
  | (q, d, u) :: tl, ⟨⟨_, _, hdu⟩, htl⟩ => by
      have ih := bmw_order_margin_upper_bound tl htl
      simp only [docMinGain, blockMaxGain, minInt]
      split <;> split <;> omega

/-- Explicit exclusion penalty `X(q^-, d) = sum_k max(0, d_k - tau_k)`. -/
def exclPenalty : List (Int × Int) → Int
  | [] => 0
  | (tau, d) :: tl => posPart (d - tau) + exclPenalty tl

theorem exclPenalty_nonneg : ∀ (es : List (Int × Int)), 0 ≤ exclPenalty es
  | [] => by simp [exclPenalty]
  | (tau, d) :: tl => by
      simp only [exclPenalty]
      have h1 := posPart_nonneg (d - tau)
      have h2 := exclPenalty_nonneg tl
      omega

/-- Lazy exclusion safety: omitting `q^-` preserves a certified upper bound on
    `G(q^+, d) - lamNeg * X(q^-, d)` whenever `lamNeg >= 0`. -/
theorem bmw_negation_safe_ub
    (xs : List (Int × Int × Int))
    (es : List (Int × Int))
    (lamNeg : Int)
    (hb : allBlockBounded xs)
    (hlam : 0 ≤ lamNeg) :
    docMinGain xs - lamNeg * exclPenalty es ≤ blockMaxGain xs := by
  have hbmw := bmw_order_margin_upper_bound xs hb
  have hex := exclPenalty_nonneg es
  have hprod : 0 ≤ lamNeg * exclPenalty es := Int.mul_nonneg hlam hex
  omega

-- ============================================================================
-- 3. Thermometer Bit-Slice Exactness (Arbitrary Quantization Depth `L : Nat`)
-- ============================================================================

/-- Vertical thermometer order-margin sum: `sum_{l=1..L} I[l <= q ∧ d < l]`. -/
def thermOrderSum : Nat → Int → Int → Int
  | 0, _, _ => 0
  | k + 1, q, d =>
      let ell : Int := Int.ofNat (k + 1)
      (if ell ≤ q ∧ d < ell then 1 else 0) + thermOrderSum k q d

/-- Vertical thermometer exclusion sum: `sum_{l=1..L} I[tau < l ∧ l <= d]`. -/
def thermExclSum : Nat → Int → Int → Int
  | 0, _, _ => 0
  | k + 1, tau, d =>
      let ell : Int := Int.ofNat (k + 1)
      (if tau < ell ∧ ell ≤ d then 1 else 0) + thermExclSum k tau d

theorem thermOrderSum_clamped (L : Nat) (q d : Int) (hq0 : 0 ≤ q) (hd0 : 0 ≤ d) :
    thermOrderSum L q d = posPart (minInt q (Int.ofNat L) - minInt d (Int.ofNat L)) := by
  induction L with
  | zero =>
      simp only [thermOrderSum, minInt, posPart]
      have hz : Int.ofNat 0 = 0 := rfl
      rw [hz]
      repeat (first | split | omega)
  | succ k ih =>
      simp only [thermOrderSum]
      rw [ih]
      have hsucc : Int.ofNat (k + 1) = Int.ofNat k + 1 := by simp
      unfold minInt posPart
      repeat (first | split | omega)

/-- Exact thermometer bit-slice equivalence for asymmetric order-margin at ANY depth `L`:
    for `0 <= q, d <= L`, `sum_{l=1..L} I[l <= q ∧ d < l] = max(0, q - d)`. -/
theorem thermometer_order_margin_exact
    (L : Nat) (q d : Int)
    (hq0 : 0 ≤ q) (hqL : q ≤ Int.ofNat L)
    (hd0 : 0 ≤ d) (hdL : d ≤ Int.ofNat L) :
    thermOrderSum L q d = posPart (q - d) := by
  rw [thermOrderSum_clamped L q d hq0 hd0]
  unfold minInt posPart
  repeat (first | split | omega)

theorem thermExclSum_clamped (L : Nat) (tau d : Int) (ht0 : 0 ≤ tau) (hd0 : 0 ≤ d) :
    thermExclSum L tau d = posPart (minInt d (Int.ofNat L) - minInt tau (Int.ofNat L)) := by
  induction L with
  | zero =>
      simp only [thermExclSum, minInt, posPart]
      have hz : Int.ofNat 0 = 0 := rfl
      rw [hz]
      repeat (first | split | omega)
  | succ k ih =>
      simp only [thermExclSum]
      rw [ih]
      have hsucc : Int.ofNat (k + 1) = Int.ofNat k + 1 := by simp
      unfold minInt posPart
      repeat (first | split | omega)

/-- Exact thermometer bit-slice equivalence for explicit exclusion at ANY depth `L`:
    for `0 <= tau, d <= L`, `sum_{l=1..L} I[tau < l ∧ l <= d] = max(0, d - tau)`. -/
theorem thermometer_exclusion_exact
    (L : Nat) (tau d : Int)
    (ht0 : 0 ≤ tau) (htL : tau ≤ Int.ofNat L)
    (hd0 : 0 ≤ d) (hdL : d ≤ Int.ofNat L) :
    thermExclSum L tau d = posPart (d - tau) := by
  rw [thermExclSum_clamped L tau d ht0 hd0]
  unfold minInt posPart
  repeat (first | split | omega)

-- ============================================================================
-- 4. Contrapositive Dual-Closed Belnap 4-Valued Bit-Lattice (`HBL1`)
-- ============================================================================

/-- Belnap consistency invariant (`T & F == 0`): no predicate is both True and False. -/
def belnapConsistent (T F : Nat → Bool) : Prop :=
  ∀ p : Nat, ¬ (T p = true ∧ F p = true)

/-- Single contrapositive dual-closure step for implication `a => b`:
    propagates `T(a) -> T(b)` (modus ponens) and `F(b) -> F(a)` (modus tollens). -/
def belnapStepT (a b : Nat) (T : Nat → Bool) (p : Nat) : Bool :=
  T p || (decide (p = b) && T a)

def belnapStepF (a b : Nat) (F : Nat → Bool) (p : Nat) : Bool :=
  F p || (decide (p = a) && F b)

/-- **Contrapositive Belnap Dual-Closure Consistency Theorem:**
    Starting from any consistent Belnap state (`T & F = 0`) that does not already
    refute `a => b` (`¬(T a ∧ F b)`), applying the dual closure step `(T', F')`:
      (1) preserves `T' & F' = 0` (`belnapConsistent T' F'`),
      (2) enforces modus ponens (`T' a = true -> T' b = true`),
      (3) enforces modus tollens (`F' b = true -> F' a = true`), and
      (4) monotonically extends `(T, F)`. -/
theorem contrapositive_belnap_closure_consistent
    (a b : Nat) (T F : Nat → Bool)
    (hcons : belnapConsistent T F)
    (hcompat : ¬ (T a = true ∧ F b = true)) :
    let T' := belnapStepT a b T
    let F' := belnapStepF a b F
    belnapConsistent T' F' ∧
    (T' a = true → T' b = true) ∧
    (F' b = true → F' a = true) ∧
    (∀ p, T p = true → T' p = true) ∧
    (∀ p, F p = true → F' p = true) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro p ⟨hTp, hFp⟩
    simp only [belnapStepT, belnapStepF, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hTp hFp
    rcases hTp with hTp | ⟨rfl, hTa⟩
    · rcases hFp with hFp | ⟨rfl, hFb⟩
      · exact hcons p ⟨hTp, hFp⟩
      · exact hcompat ⟨hTp, hFb⟩
    · rcases hFp with hFp | ⟨hab, hFb⟩
      · exact hcompat ⟨hTa, hFp⟩
      · exact hcompat ⟨hTa, hFb⟩
  · intro hTa
    simp only [belnapStepT, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hTa ⊢
    rcases hTa with hTa | ⟨_, hTa⟩
    · exact Or.inr ⟨trivial, hTa⟩
    · exact Or.inr ⟨trivial, hTa⟩
  · intro hFb
    simp only [belnapStepF, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hFb ⊢
    rcases hFb with hFb | ⟨_, hFb⟩
    · exact Or.inr ⟨trivial, hFb⟩
    · exact Or.inr ⟨trivial, hFb⟩
  · intro p hTp
    simp [belnapStepT, hTp]
  · intro p hFp
    simp [belnapStepF, hFp]

/-- Exact `HBL1` per-predicate Belnap asymmetric penalty:
    `E_belnap = I[qT ∧ ¬dT] + I[qF ∧ ¬dF] + 2 * (I[qT ∧ dF] + I[qF ∧ dT])`. -/
def belnapErrorBit (qT qF dT dF : Bool) : Int :=
  (if qT && !dT then 1 else 0) +
  (if qF && !dF then 1 else 0) +
  2 * ((if qT && dF then 1 else 0) + (if qF && dT then 1 else 0))

/-- Under disjoint Belnap states (`¬(dT ∧ dF)`), `belnapErrorBit = 0` iff
    the document entails every required true and required false predicate. -/
theorem belnap_exact_match_zero_iff (qT qF dT dF : Bool)
    (hd : ¬ (dT = true ∧ dF = true)) :
    belnapErrorBit qT qF dT dF = 0 ↔
      ((qT = true → dT = true) ∧ (qF = true → dF = true)) := by
  cases qT <;> cases qF <;> cases dT <;> cases dF <;> simp [belnapErrorBit] at hd ⊢

/-- Contradiction (`dF = true, dT = false`, penalty = 3) strictly exceeds unknown
    (`dT = false, dF = false`, penalty = 1) when query requires `qT = true, qF = false`. -/
theorem belnap_contradiction_strictly_beats_unknown :
    belnapErrorBit true false false false < belnapErrorBit true false false true := by
  decide

/-- Strict asymmetry of Belnap entailment: `A = (T={0,1})` entails `B = (T={0})` with error 0,
    whereas `B` fails to entail `A` with error 1 > 0. -/
theorem belnap_strict_asymmetry :
    belnapErrorBit true false true false + belnapErrorBit false false true false = 0 ∧
    0 < belnapErrorBit true false true false + belnapErrorBit true false false false := by
  decide

-- ============================================================================
-- 5. Fixed-Weight Order-Margin T_0 Quasi-Metric & L1-Normalized Counterexample
-- ============================================================================

/-- Weighted asymmetric order-margin `sum_j w_j * max(0, x_j - y_j)` over `(w, x, y)` triples. -/
def wOrderDist : List (Int × Int × Int) → Int
  | [] => 0
  | (w, x, y) :: tl => w * posPart (x - y) + wOrderDist tl

def allWeightsNonneg : List (Int × Int × Int) → Prop
  | [] => True
  | (w, _, _) :: tl => 0 ≤ w ∧ allWeightsNonneg tl

def allWeightsPos : List (Int × Int × Int) → Prop
  | [] => True
  | (w, _, _) :: tl => 0 < w ∧ allWeightsPos tl

def swapXY : List (Int × Int × Int) → List (Int × Int × Int)
  | [] => []
  | (w, x, y) :: tl => (w, y, x) :: swapXY tl

def allCoordsEq : List (Int × Int × Int) → Prop
  | [] => True
  | (_, x, y) :: tl => x = y ∧ allCoordsEq tl

theorem fixed_weight_order_margin_nonneg : ∀ (xs : List (Int × Int × Int)),
    allWeightsNonneg xs → 0 ≤ wOrderDist xs
  | [], _ => by simp [wOrderDist]
  | (w, x, y) :: tl, ⟨hw, htl⟩ => by
      simp only [wOrderDist]
      have h1 := Int.mul_nonneg hw (posPart_nonneg (x - y))
      have h2 := fixed_weight_order_margin_nonneg tl htl
      omega

theorem fixed_weight_order_margin_self_zero : ∀ (xs : List (Int × Int × Int)),
    allCoordsEq xs → wOrderDist xs = 0
  | [], _ => by simp [wOrderDist]
  | (w, x, y) :: tl, ⟨hxy, htl⟩ => by
      subst hxy
      have ih := fixed_weight_order_margin_self_zero tl htl
      simp [wOrderDist, posPart, ih]

theorem allWeightsPos_imp_nonneg : ∀ (xs : List (Int × Int × Int)),
    allWeightsPos xs → allWeightsNonneg xs
  | [], _ => trivial
  | (_, _, _) :: tl, ⟨hw, htl⟩ => ⟨Int.le_of_lt hw, allWeightsPos_imp_nonneg tl htl⟩

theorem allWeightsPos_imp_swap_nonneg : ∀ (xs : List (Int × Int × Int)),
    allWeightsPos xs → allWeightsNonneg (swapXY xs)
  | [], _ => trivial
  | (_, _, _) :: tl, ⟨hw, htl⟩ => ⟨Int.le_of_lt hw, allWeightsPos_imp_swap_nonneg tl htl⟩

/-- Exact `T_0` quasi-metric separation: for strictly positive fixed weights `w_j > 0`,
    `d(x, y) = 0 ∧ d(y, x) = 0` implies `x_j = y_j` on every coordinate. -/
theorem fixed_weight_order_margin_t0_separation : ∀ (xs : List (Int × Int × Int)),
    allWeightsPos xs →
    wOrderDist xs = 0 →
    wOrderDist (swapXY xs) = 0 →
    allCoordsEq xs
  | [], _, _, _ => trivial
  | (w, x, y) :: tl, ⟨hw, htl⟩, hxy0, hyx0 => by
      have htl_nn := allWeightsPos_imp_nonneg tl htl
      have htl_swap_nn := allWeightsPos_imp_swap_nonneg tl htl
      simp only [wOrderDist, swapXY] at hxy0 hyx0
      have h1 := Int.mul_nonneg (Int.le_of_lt hw) (posPart_nonneg (x - y))
      have h2 := fixed_weight_order_margin_nonneg tl htl_nn
      have h3 := Int.mul_nonneg (Int.le_of_lt hw) (posPart_nonneg (y - x))
      have h4 := fixed_weight_order_margin_nonneg (swapXY tl) htl_swap_nn
      have hp1 : w * posPart (x - y) = 0 := by omega
      have hp2 : w * posPart (y - x) = 0 := by omega
      have htl1 : wOrderDist tl = 0 := by omega
      have htl2 : wOrderDist (swapXY tl) = 0 := by omega
      have hpos1 : posPart (x - y) = 0 := by
        have hle := int_nonneg_of_pos_mul_nonneg w (-posPart (x - y)) hw (by grind)
        have hge := posPart_nonneg (x - y)
        omega
      have hpos2 : posPart (y - x) = 0 := by
        have hle := int_nonneg_of_pos_mul_nonneg w (-posPart (y - x)) hw (by grind)
        have hge := posPart_nonneg (y - x)
        omega
      have hxy : x = y := by
        unfold posPart at hpos1 hpos2
        split at hpos1 <;> split at hpos2 <;> omega
      exact ⟨hxy, fixed_weight_order_margin_t0_separation tl htl htl1 htl2⟩

def allQuadsWeightNonneg : List (Int × Int × Int × Int) → Prop
  | [] => True
  | (w, _, _, _) :: tl => 0 ≤ w ∧ allQuadsWeightNonneg tl

def wOrderDistXY : List (Int × Int × Int × Int) → Int
  | [] => 0
  | (w, x, y, _) :: tl => w * posPart (x - y) + wOrderDistXY tl

def wOrderDistYZ : List (Int × Int × Int × Int) → Int
  | [] => 0
  | (w, _, y, z) :: tl => w * posPart (y - z) + wOrderDistYZ tl

def wOrderDistXZ : List (Int × Int × Int × Int) → Int
  | [] => 0
  | (w, x, _, z) :: tl => w * posPart (x - z) + wOrderDistXZ tl

theorem posPart_triangle (x y z : Int) :
    posPart (x - z) ≤ posPart (x - y) + posPart (y - z) := by
  unfold posPart
  split <;> split <;> split <;> omega

/-- **Fixed-Weight Order-Margin Quasi-Metric Triangle Inequality (Arbitrary Dim):**
    For fixed weights `w_j >= 0`, `d_w(x, z) <= d_w(x, y) + d_w(y, z)`. -/
theorem fixed_weight_order_margin_quasimetric : ∀ (xs : List (Int × Int × Int × Int)),
    allQuadsWeightNonneg xs →
    wOrderDistXZ xs ≤ wOrderDistXY xs + wOrderDistYZ xs
  | [], _ => by simp [wOrderDistXY, wOrderDistYZ, wOrderDistXZ]
  | (w, x, y, z) :: tl, ⟨hw, htl⟩ => by
      have ih := fixed_weight_order_margin_quasimetric tl htl
      have htri := posPart_triangle x y z
      have hdiff : 0 ≤ (posPart (x - y) + posPart (y - z)) - posPart (x - z) := by omega
      have hmul : 0 ≤ w * ((posPart (x - y) + posPart (y - z)) - posPart (x - z)) :=
        Int.mul_nonneg hw hdiff
      have hid : w * ((posPart (x - y) + posPart (y - z)) - posPart (x - z))
               = w * posPart (x - y) + w * posPart (y - z) - w * posPart (x - z) := by grind
      simp only [wOrderDistXY, wOrderDistYZ, wOrderDistXZ]
      omega

/-- **Verified Negative Counterexample:** Query-L1-normalized order-margin
    `d_norm(a, b) = E(a, b) / ||a||_1` BREAKS the triangle inequality!
    Witness `x = (0, 1), y = (1, 2), z = (2, 0)` evaluated directly on `orderMargin`/`l1Query`:
      `d_norm(x, y) = 0/1 = 0`, `d_norm(y, z) = 2/3`, `d_norm(x, z) = 1/1 = 1 > 0 + 2/3`. -/
theorem query_l1_norm_breaks_triangle_ineq :
    let xy : List (Int × Int) := [(0, 1), (1, 2)]
    let yz : List (Int × Int) := [(1, 2), (2, 0)]
    let xz : List (Int × Int) := [(0, 2), (1, 0)]
    let normX := l1Query xy
    let normY := l1Query yz
    0 < normX ∧ 0 < normY ∧
    orderMargin xy * normY + orderMargin yz * normX < orderMargin xz * normY := by
  decide

-- ============================================================================
-- 6. Quantized Asymmetric Order-Margin Lipschitz Sandwich Bound
-- ============================================================================

/-- Coordinate-wise 1-Lipschitz quantization sandwich:
    `|q - Q| <= eps_q ∧ |d - D| <= eps_d ==> |max(0, q - d) - max(0, Q - D)| <= eps_q + eps_d`. -/
theorem order_margin_quant_lipschitz_coord (q d Q D eps_q eps_d : Int)
    (heq : 0 ≤ eps_q) (hed : 0 ≤ eps_d)
    (hq1 : q - Q ≤ eps_q) (hq2 : Q - q ≤ eps_q)
    (hd1 : d - D ≤ eps_d) (hd2 : D - d ≤ eps_d) :
    posPart (q - d) - posPart (Q - D) ≤ eps_q + eps_d ∧
    posPart (Q - D) - posPart (q - d) ≤ eps_q + eps_d := by
  unfold posPart
  split <;> split <;> omega

def allQuantBounded (eps_q eps_d : Int) : List (Int × Int × Int × Int) → Prop
  | [] => True
  | (q, d, Q, D) :: tl =>
      (q - Q ≤ eps_q ∧ Q - q ≤ eps_q ∧ d - D ≤ eps_d ∧ D - d ≤ eps_d) ∧
      allQuantBounded eps_q eps_d tl

def exactOrderSum : List (Int × Int × Int × Int) → Int
  | [] => 0
  | (q, d, _, _) :: tl => posPart (q - d) + exactOrderSum tl

def quantOrderSum : List (Int × Int × Int × Int) → Int
  | [] => 0
  | (_, _, Q, D) :: tl => posPart (Q - D) + quantOrderSum tl

/-- Arbitrary-dimension quantized order-margin sandwich bound:
    `|E(q, d) - E(Q, D)| <= |supp(q)| * (eps_q + eps_d)`. -/
theorem order_margin_quant_lipschitz (eps_q eps_d : Int)
    (heq : 0 ≤ eps_q) (hed : 0 ≤ eps_d) :
    ∀ (xs : List (Int × Int × Int × Int)),
      allQuantBounded eps_q eps_d xs →
      exactOrderSum xs - quantOrderSum xs ≤ (Int.ofNat xs.length) * (eps_q + eps_d) ∧
      quantOrderSum xs - exactOrderSum xs ≤ (Int.ofNat xs.length) * (eps_q + eps_d)
  | [], _ => by simp [exactOrderSum, quantOrderSum]
  | (q, d, Q, D) :: tl, ⟨⟨hq1, hq2, hd1, hd2⟩, htl⟩ => by
      have ih := order_margin_quant_lipschitz eps_q eps_d heq hed tl htl
      have hc := order_margin_quant_lipschitz_coord q d Q D eps_q eps_d heq hed hq1 hq2 hd1 hd2
      have hlen : Int.ofNat ((q, d, Q, D) :: tl).length = Int.ofNat tl.length + 1 := by
        simp [List.length_cons]
      simp only [exactOrderSum, quantOrderSum]
      rw [hlen]
      constructor <;> grind

-- ============================================================================
-- 7. SiftMax Safe Query Propagation & Cone-RaBitQ alpha* Dominance
-- ============================================================================

def dotPair : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: tl => a * b + dotPair tl

def normSqL : List (Int × Int) → Int
  | [] => 0
  | (a, _) :: tl => a * a + normSqL tl

def normSqR : List (Int × Int) → Int
  | [] => 0
  | (_, b) :: tl => b * b + normSqR tl

theorem normSqL_nonneg : ∀ xs : List (Int × Int), 0 ≤ normSqL xs
  | [] => by simp [normSqL]
  | (a, _) :: tl => by
      simp only [normSqL]
      have h1 := int_sq_nonneg a
      have h2 := normSqL_nonneg tl
      omega

def quadForm (t s : Int) : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: tl => (t * a - s * b) * (t * a - s * b) + quadForm t s tl

theorem quadForm_nonneg (t s : Int) : ∀ xs : List (Int × Int), 0 ≤ quadForm t s xs
  | [] => by simp [quadForm]
  | (a, b) :: tl => by
      simp only [quadForm]
      have h1 := int_sq_nonneg (t * a - s * b)
      have h2 := quadForm_nonneg t s tl
      omega

theorem quadForm_expand (t s : Int) : ∀ xs : List (Int × Int),
    quadForm t s xs = t * t * normSqL xs - 2 * t * s * dotPair xs + s * s * normSqR xs
  | [] => by simp [quadForm, normSqL, normSqR, dotPair]
  | (a, b) :: tl => by
      simp only [quadForm, normSqL, normSqR, dotPair]
      have ih := quadForm_expand t s tl
      grind

/-- Arbitrary-dimension integer Cauchy-Schwarz inequality: `<a, b>^2 <= ||a||^2 * ||b||^2`. -/
theorem cauchy_schwarz_list (xs : List (Int × Int)) :
    dotPair xs * dotPair xs ≤ normSqL xs * normSqR xs := by
  by_cases hL : normSqL xs = 0
  · have hdot0 : dotPair xs = 0 := by
      induction xs with
      | nil => simp [dotPair]
      | cons hd tl ih =>
          rcases hd with ⟨a, b⟩
          simp only [normSqL] at hL
          have ha2 := int_sq_nonneg a
          have htl := normSqL_nonneg tl
          have ha0 : a * a = 0 := by omega
          have htl0 : normSqL tl = 0 := by omega
          have ha_eq : a = 0 := by
            by_cases hz : a = 0
            · exact hz
            · have hpos : 0 < a * a := by
                by_cases hp : 0 < a
                · exact Int.mul_pos hp hp
                · have hn : a < 0 := by omega
                  exact Int.mul_pos_of_neg_of_neg hn hn
              omega
          have hdtl := ih htl0
          simp [dotPair, ha_eq, hdtl]
    rw [hdot0, hL]
    omega
  · have hLge := normSqL_nonneg xs
    have hLpos : 0 < normSqL xs := by omega
    have hq := quadForm_nonneg (dotPair xs) (normSqL xs) xs
    rw [quadForm_expand] at hq
    have hid :
        dotPair xs * dotPair xs * normSqL xs - 2 * dotPair xs * normSqL xs * dotPair xs +
          normSqL xs * normSqL xs * normSqR xs
        = normSqL xs * (normSqL xs * normSqR xs - dotPair xs * dotPair xs) := by
      grind
    rw [hid] at hq
    have hle : normSqL xs * 0 ≤ normSqL xs * (normSqL xs * normSqR xs - dotPair xs * dotPair xs) := by
      omega
    have hnonneg := int_le_of_mul_le_mul_pos hLpos hle
    omega

-- Coordinate-wise projections for arbitrary-dimension SiftMax Lemma 4.1 over `(qi, qm, v)` triples
def dotQiQm : List (Int × Int × Int) → Int
  | [] => 0
  | (qi, qm, _) :: tl => qi * qm + dotQiQm tl

def dotQiV : List (Int × Int × Int) → Int
  | [] => 0
  | (qi, _, v) :: tl => qi * v + dotQiV tl

def dotQmV : List (Int × Int × Int) → Int
  | [] => 0
  | (_, qm, v) :: tl => qm * v + dotQmV tl

def normSqQi : List (Int × Int × Int) → Int
  | [] => 0
  | (qi, _, _) :: tl => qi * qi + normSqQi tl

def normSqQm : List (Int × Int × Int) → Int
  | [] => 0
  | (_, qm, _) :: tl => qm * qm + normSqQm tl

def normSqV : List (Int × Int × Int) → Int
  | [] => 0
  | (_, _, v) :: tl => v * v + normSqV tl

/-- Orthogonal residual pair `(R * q_m - theta * q_i, R * v - s * q_i)` per coordinate. -/
def orthPairs (R theta s : Int) : List (Int × Int × Int) → List (Int × Int)
  | [] => []
  | (qi, qm, v) :: tl => (R * qm - theta * qi, R * v - s * qi) :: orthPairs R theta s tl

theorem orthPairs_identities (R theta s : Int) : ∀ (xs : List (Int × Int × Int)),
    normSqL (orthPairs R theta s xs) =
      R * R * normSqQm xs - 2 * R * theta * dotQiQm xs + theta * theta * normSqQi xs ∧
    normSqR (orthPairs R theta s xs) =
      R * R * normSqV xs - 2 * R * s * dotQiV xs + s * s * normSqQi xs ∧
    dotPair (orthPairs R theta s xs) =
      R * R * dotQmV xs - R * s * dotQiQm xs - R * theta * dotQiV xs + theta * s * normSqQi xs
  | [] => by simp [orthPairs, normSqL, normSqR, dotPair, normSqQi, normSqQm, normSqV, dotQiQm, dotQiV, dotQmV]
  | (qi, qm, v) :: tl => by
      have ih := orthPairs_identities R theta s tl
      simp only [orthPairs, normSqL, normSqR, dotPair, normSqQi, normSqQm, normSqV, dotQiQm, dotQiV, dotQmV]
      refine ⟨?_, ?_, ?_⟩ <;> grind

/-- **SiftMax Lemma 4.1 Orthogonal Cauchy-Schwarz Bound (Arbitrary Dimension):**
    For equal-norm vectors `||q_i||^2 = ||q_m||^2 = ||v||^2 = R > 0` with `theta = <q_i, q_m>`,
    `s = <q_i, v>`, `s_qm = <q_m, v>`:
        `(R * s_qm - theta * s)^2 <= (R^2 - theta^2) * (R^2 - s^2)`. -/
theorem siftmax_prop_cauchy_schwarz_int
    (xs : List (Int × Int × Int)) (R : Int)
    (hR : 0 < R)
    (hqi : normSqQi xs = R)
    (hqm : normSqQm xs = R)
    (hv : normSqV xs = R) :
    let theta := dotQiQm xs
    let s := dotQiV xs
    let s_qm := dotQmV xs
    (R * s_qm - theta * s) * (R * s_qm - theta * s)
      ≤ (R * R - theta * theta) * (R * R - s * s) := by
  have hcs := cauchy_schwarz_list (orthPairs R (dotQiQm xs) (dotQiV xs) xs)
  have hids := orthPairs_identities R (dotQiQm xs) (dotQiV xs) xs
  have hL : normSqL (orthPairs R (dotQiQm xs) (dotQiV xs) xs)
          = R * (R * R - dotQiQm xs * dotQiQm xs) := by
    rw [hids.1, hqi, hqm]; grind
  have hR' : normSqR (orthPairs R (dotQiQm xs) (dotQiV xs) xs)
           = R * (R * R - dotQiV xs * dotQiV xs) := by
    rw [hids.2.1, hqi, hv]; grind
  have hD : dotPair (orthPairs R (dotQiQm xs) (dotQiV xs) xs)
          = R * (R * dotQmV xs - dotQiQm xs * dotQiV xs) := by
    rw [hids.2.2, hqi]; grind
  rw [hL, hR', hD] at hcs
  have hR2 : 0 < R * R := int_sq_pos_of_pos R hR
  have hrew :
      (R * R) * ((R * dotQmV xs - dotQiQm xs * dotQiV xs) * (R * dotQmV xs - dotQiQm xs * dotQiV xs))
      ≤ (R * R) * ((R * R - dotQiQm xs * dotQiQm xs) * (R * R - dotQiV xs * dotQiV xs)) := by
    grind
  exact int_le_of_mul_le_mul_pos hR2 hrew

theorem siftmax_slope_nonneg (R theta s r : Int)
    (hR : 0 < R) (hlo : -R ≤ s) (hle : s ≤ theta) (hthi : theta ≤ R)
    (hr : 0 ≤ r)
    (hreq : r * r = (R * R - theta * theta) * (R * R - s * s)) :
    (R * R - theta * theta) * s ≤ theta * r := by
  have hRt : 0 ≤ R * R - theta * theta := by
    have h1 : 0 ≤ R - theta := by omega
    have h2 : 0 ≤ R + theta := by omega
    have hprod := Int.mul_nonneg h1 h2
    have hid : (R - theta) * (R + theta) = R * R - theta * theta := by grind
    omega
  by_cases hth0 : 0 ≤ theta
  · by_cases hs0 : s ≤ 0
    · have h1 : (R * R - theta * theta) * s ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos hRt hs0
      have h2 : 0 ≤ theta * r := Int.mul_nonneg hth0 hr
      omega
    · have htr_nn : 0 ≤ theta * r := Int.mul_nonneg hth0 hr
      have hdiff : (theta * r) * (theta * r) - ((R * R - theta * theta) * s) * ((R * R - theta * theta) * s)
                 = (R * R - theta * theta) * (R * R) * ((theta - s) * (theta + s)) := by
        have : theta * theta * (r * r) = theta * theta * ((R * R - theta * theta) * (R * R - s * s)) := by
          rw [hreq]
        grind
      have hprod : 0 ≤ (R * R - theta * theta) * (R * R) * ((theta - s) * (theta + s)) := by
        apply Int.mul_nonneg (Int.mul_nonneg hRt (Int.le_of_lt (int_sq_pos_of_pos R hR)))
        apply Int.mul_nonneg <;> omega
      exact int_le_of_sq_le_nonneg _ _ htr_nn (by omega)
  · -- theta < 0 and s <= theta < 0: both sides <= 0, so compare squared magnitudes (`(-theta*r)^2 <= (-(R^2-theta^2)*s)^2`).
    have hneg_rhs_nn : 0 ≤ -((R * R - theta * theta) * s) := by
      have hsneg : s ≤ 0 := by omega
      have h1 := Int.mul_nonpos_of_nonneg_of_nonpos hRt hsneg
      omega
    have hdiff : (-((R * R - theta * theta) * s)) * (-((R * R - theta * theta) * s))
               - (-(theta * r)) * (-(theta * r))
               = (R * R - theta * theta) * (R * R) * ((theta - s) * (-(theta + s))) := by
      have : theta * theta * (r * r) = theta * theta * ((R * R - theta * theta) * (R * R - s * s)) := by
        rw [hreq]
      grind
    have hprod : 0 ≤ (R * R - theta * theta) * (R * R) * ((theta - s) * (-(theta + s))) := by
      apply Int.mul_nonneg (Int.mul_nonneg hRt (Int.le_of_lt (int_sq_pos_of_pos R hR)))
      apply Int.mul_nonneg <;> omega
    have hle_neg := int_le_of_sq_le_nonneg (-(theta * r)) (-((R * R - theta * theta) * s)) hneg_rhs_nn (by omega)
    omega

/-- **SiftMax Lemma 4.1 Safe Envelope Monotonicity:**
    On `-R <= s <= u <= theta <= R`, the propagated bound `f(s) = theta*s + sqrt((R^2-theta^2)(R^2-s^2))`
    is non-decreasing, so `theta * s + r_s <= theta * u + r_u`. -/
theorem siftmax_prop_monotone_int (R theta s u rs ru : Int)
    (hR : 0 < R) (hlo : -R ≤ s) (hsu : s ≤ u) (hut : u ≤ theta) (hthi : theta ≤ R)
    (hrs : 0 ≤ rs) (hru : 0 ≤ ru)
    (hrs_eq : rs * rs = (R * R - theta * theta) * (R * R - s * s))
    (hru_eq : ru * ru = (R * R - theta * theta) * (R * R - u * u)) :
    theta * s + rs ≤ theta * u + ru := by
  have h1 := siftmax_slope_nonneg R theta s rs hR hlo (by omega) hthi hrs hrs_eq
  have h2 := siftmax_slope_nonneg R theta u ru hR (by omega) hut hthi hru hru_eq
  by_cases hsum : rs + ru = 0
  · have h10 : rs = 0 := by omega
    have h20 : ru = 0 := by omega
    subst h10; subst h20
    by_cases hst : s = u
    · subst hst; omega
    · -- Since `rs = ru = 0` and `s < u`, we must have `R^2 - theta^2 = 0`, so `theta = R` (since `s < u <= theta` and `-R <= s` prevents `theta = -R`).
      have hth_eq : theta = R := by
        have hRu : 0 < R * R - u * u ∨ u = R ∨ u = -R := by
          by_cases huR : u = R
          · exact Or.inr (Or.inl huR)
          · by_cases hunR : u = -R
            · exact Or.inr (Or.inr hunR)
            · left
              have h1' : 0 < R - u := by omega
              have h2' : 0 < R + u := by omega
              have hp := Int.mul_pos h1' h2'
              have hid : (R - u) * (R + u) = R * R - u * u := by grind
              omega
        rcases hRu with hpos | huR | hunR
        · have hzero : (R * R - theta * theta) * (R * R - u * u) = 0 := by omega
          have hRt0 : R * R - theta * theta = 0 := by
            have hle := int_nonneg_of_pos_mul_nonneg (R * R - u * u) (-(R * R - theta * theta)) hpos (by grind)
            have hge := int_nonneg_of_pos_mul_nonneg (R * R - u * u) (R * R - theta * theta) hpos (by grind)
            omega
          have hprod : (R - theta) * (R + theta) = 0 := by grind
          by_cases htR : theta = R
          · exact htR
          · have hgt : 0 < R - theta := by omega
            have hsum_pos : 0 < R + theta := by omega
            have := Int.mul_pos hgt hsum_pos
            omega
        · omega
        · omega
      subst hth_eq
      have hmul := Int.mul_nonneg (Int.le_of_lt hR) (show 0 ≤ u - s by omega)
      grind
  · have hsum_pos : 0 < rs + ru := by omega
    have hbound : (R * R - theta * theta) * (s + u) ≤ theta * (rs + ru) := by grind
    have hstep : 0 ≤ (u - s) * (theta * (rs + ru) - (R * R - theta * theta) * (s + u)) :=
      Int.mul_nonneg (by omega) (by omega)
    have hdiff_r : rs * rs - ru * ru = (R * R - theta * theta) * (u * u - s * s) := by grind
    have hfac : (rs + ru) * (theta * (u - s) - (rs - ru))
              = (u - s) * (theta * (rs + ru) - (R * R - theta * theta) * (s + u)) := by
      have hr : (rs + ru) * (rs - ru) = rs * rs - ru * ru := by grind
      have hs : (u - s) * (s + u) = u * u - s * s := by grind
      grind
    have hprod_nn : 0 ≤ (rs + ru) * (theta * (u - s) - (rs - ru)) := by
      rw [hfac]; exact hstep
    have hfin := int_nonneg_of_pos_mul_nonneg _ _ hsum_pos hprod_nn
    grind

/-- **Cone-RaBitQ alpha* Dominance Over SiftMax Eq. (9-10) Centroid Shrinkage:**
    Under Cone-RaBitQ's `alpha* = <q, c> / ||c||^2`, the homogenized query factor
    `M * ||q_perp||^2 = M * Q2 - P^2` satisfies `||q_perp||^2 <= ||q||^2 < ||q||^2 + ||c||^2`
    strictly whenever `M = ||c||^2 > 0`, eliminating SiftMax's fixed-`alpha=1` centroid-shrinkage penalty. -/
theorem alpha_star_dominates_siftmax_shrinkage (Q2 M P : Int) (hM : 0 < M) :
    M * Q2 - P * P ≤ M * Q2 ∧ M * Q2 < M * (Q2 + M) := by
  have hP2 : 0 ≤ P * P := int_sq_nonneg P
  have hM2 : 0 < M * M := int_sq_pos_of_pos M hM
  have hid : M * (Q2 + M) = M * Q2 + M * M := by grind
  omega

-- ============================================================================
-- 8. Joint 4-Channel Stage-1 Branch-and-Bound Pruning Soundness
-- ============================================================================

/-- **Joint 4-Channel Certified Pruning Monotonicity:**
    For non-negative weights `ws, we, wx, wm >= 0` and certified bounds
    `S_sym <= U_sym`, `L_e <= E_asym`, `L_x <= X_excl`, `M_maxsim <= U_maxsim`:
      (1) `S_joint <= U_joint`, and
      (2) `U_joint < tau_K ==> S_joint < tau_K` (zero false pruning of top-K winners). -/
theorem joint_bnb_prune_sound
    (ws we wx wm S_sym U_sym E_asym L_e X_excl L_x M_maxsim U_maxsim tau_K : Int)
    (hws : 0 ≤ ws) (hwe : 0 ≤ we) (hwx : 0 ≤ wx) (hwm : 0 ≤ wm)
    (hS : S_sym ≤ U_sym) (hE : L_e ≤ E_asym) (hX : L_x ≤ X_excl) (hM : M_maxsim ≤ U_maxsim) :
    let S_joint := ws * S_sym - we * E_asym - wx * X_excl + wm * M_maxsim
    let U_joint := ws * U_sym - we * L_e - wx * L_x + wm * U_maxsim
    S_joint ≤ U_joint ∧ (U_joint < tau_K → S_joint < tau_K) := by
  have h1 : 0 ≤ ws * (U_sym - S_sym) := Int.mul_nonneg hws (by omega)
  have h2 : 0 ≤ we * (E_asym - L_e) := Int.mul_nonneg hwe (by omega)
  have h3 : 0 ≤ wx * (X_excl - L_x) := Int.mul_nonneg hwx (by omega)
  have h4 : 0 ≤ wm * (U_maxsim - M_maxsim) := Int.mul_nonneg hwm (by omega)
  have hle :
      ws * S_sym - we * E_asym - wx * X_excl + wm * M_maxsim ≤
      ws * U_sym - we * L_e - wx * L_x + wm * U_maxsim := by
    have hid :
        (ws * U_sym - we * L_e - wx * L_x + wm * U_maxsim) -
        (ws * S_sym - we * E_asym - wx * X_excl + wm * M_maxsim)
        = ws * (U_sym - S_sym) + we * (E_asym - L_e) + wx * (X_excl - L_x) + wm * (U_maxsim - M_maxsim) := by
      grind
    omega
  exact ⟨hle, fun hlt => by omega⟩

-- ============================================================================
-- 9. Deterministic Bloom-Cone Missing-Bit Pigeonhole Lower Bound
-- ============================================================================

/-- Each query predicate entry `(presentInDoc, missingBitCount)` contributes 0 missing bits
    if `presentInDoc = true` (since `H(j) subseteq B(d)`) and at most `h` missing bits if absent. -/
def bloomPredValid (h : Int) : List (Bool × Int) → Prop
  | [] => True
  | (present, missBits) :: tl =>
      (if present then missBits = 0 else 0 ≤ missBits ∧ missBits ≤ h) ∧
      bloomPredValid h tl

def sumMissBits : List (Bool × Int) → Int
  | [] => 0
  | (_, mb) :: tl => mb + sumMissBits tl

def countMissingPreds : List (Bool × Int) → Int
  | [] => 0
  | (present, _) :: tl => (if present then 0 else 1) + countMissingPreds tl

/-- **Deterministic Bloom-Cone Pigeonhole Bound:**
    If each predicate sets at most `h >= 0` hash bits and every present predicate has all its
    bits set in `B(d)` (0 false negatives), then any observed missing-bit count `M_miss`
    satisfies `M_miss <= sumMissBits <= h * |supp(q^+) \ supp(d)|`. -/
theorem bloom_andnot_pigeonhole_lb (h : Int) (hh : 0 ≤ h) :
    ∀ (ps : List (Bool × Int)) (M_miss : Int),
      bloomPredValid h ps →
      M_miss ≤ sumMissBits ps →
      M_miss ≤ h * countMissingPreds ps
  | [], M_miss, _, hcov => by
      simp [sumMissBits, countMissingPreds] at hcov ⊢
      exact hcov
  | (present, mb) :: tl, M_miss, ⟨hhead, htl⟩, hcov => by
      have ih := bloom_andnot_pigeonhole_lb h hh tl (sumMissBits tl) htl (by omega)
      simp only [sumMissBits, countMissingPreds] at hcov ⊢
      cases present
      · simp only [Bool.false_eq_true, ↓reduceIte] at hhead ⊢
        have hid : h * (1 + countMissingPreds tl) = h + h * countMissingPreds tl := by grind
        omega
      · simp only [↓reduceIte] at hhead ⊢
        have hid : h * (0 + countMissingPreds tl) = h * countMissingPreds tl := by grind
        omega

-- ============================================================================
-- Mandatory Axiom Audit (ZERO sorryAx, ZERO custom axioms!)
-- ============================================================================
#print axioms order_margin_eq_l1_sub_gain
#print axioms minGain_drop_zero_doc
#print axioms bmw_order_margin_upper_bound
#print axioms bmw_negation_safe_ub
#print axioms thermometer_order_margin_exact
#print axioms thermometer_exclusion_exact
#print axioms contrapositive_belnap_closure_consistent
#print axioms belnap_exact_match_zero_iff
#print axioms belnap_contradiction_strictly_beats_unknown
#print axioms belnap_strict_asymmetry
#print axioms fixed_weight_order_margin_nonneg
#print axioms fixed_weight_order_margin_self_zero
#print axioms fixed_weight_order_margin_t0_separation
#print axioms fixed_weight_order_margin_quasimetric
#print axioms query_l1_norm_breaks_triangle_ineq
#print axioms order_margin_quant_lipschitz
#print axioms cauchy_schwarz_list
#print axioms siftmax_prop_cauchy_schwarz_int
#print axioms siftmax_prop_monotone_int
#print axioms alpha_star_dominates_siftmax_shrinkage
#print axioms joint_bnb_prune_sound
#print axioms bloom_andnot_pigeonhole_lb
