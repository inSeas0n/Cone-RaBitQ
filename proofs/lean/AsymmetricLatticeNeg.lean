/-
  Mandatory Negative Soundness Gate paired with `AsymmetricLatticeProof.lean`.

  Drops one essential hypothesis from each of three core theorems:
    1. `bmw_neg_drop_bound`: drops `d <= u` from Block-Max WAND upper bound
       (false at `q = 2, d = 2, u = 1`: `min(2, 2) = 2 > 1 = min(2, 1)`).
    2. `joint_bnb_neg_drop_we_nonneg`: drops `0 <= we` from Joint 4-channel BnB pruning
       (false at `we = -1, L_e = 0, E_asym = 1`: `-we * E_asym = +1 > 0 = -we * L_e`).
    3. `belnap_neg_drop_disjoint`: drops `¬(dT = true ∧ dF = true)` from Belnap zero-error iff
       (false at `qT = true, qF = false, dT = true, dF = true`: entails `qT`, yet error = 2 != 0).

  Lean 4 MUST reject ALL THREE theorems with a non-zero exit code.
-/

def minIntNeg (a b : Int) : Int :=
  if a ≤ b then a else b

theorem bmw_neg_drop_bound (q d u : Int) (hq : 0 ≤ q) (hd : 0 ≤ d) :
    minIntNeg q d ≤ minIntNeg q u := by
  unfold minIntNeg
  split <;> split <;> omega

theorem joint_bnb_neg_drop_we_nonneg
    (ws we wx wm S_sym U_sym E_asym L_e X_excl L_x M_maxsim U_maxsim : Int)
    (hws : 0 ≤ ws) (hwx : 0 ≤ wx) (hwm : 0 ≤ wm)
    (hS : S_sym ≤ U_sym) (hE : L_e ≤ E_asym) (hX : L_x ≤ X_excl) (hM : M_maxsim ≤ U_maxsim) :
    ws * S_sym - we * E_asym - wx * X_excl + wm * M_maxsim ≤
    ws * U_sym - we * L_e - wx * L_x + wm * U_maxsim := by
  omega

def belnapErrorBitNeg (qT qF dT dF : Bool) : Int :=
  (if qT && !dT then 1 else 0) +
  (if qF && !dF then 1 else 0) +
  2 * ((if qT && dF then 1 else 0) + (if qF && dT then 1 else 0))

theorem belnap_neg_drop_disjoint (qT qF dT dF : Bool) :
    belnapErrorBitNeg qT qF dT dF = 0 ↔
      ((qT = true → dT = true) ∧ (qF = true → dF = true)) := by
  cases qT <;> cases qF <;> cases dT <;> cases dF <;> simp [belnapErrorBitNeg]
