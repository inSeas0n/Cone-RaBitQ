/-
  Mandatory Hard-Negative Soundness Control for `Armv9GolaySme2Proof.lean`.
  MUST FAIL Lean elaboration (non-zero exit): forgetting the 8 zero-padding XNOR bits
  (`- 32` instead of `- 40`) yields `24 = 32` at `u = 0, v = 0`.
-/

namespace Armv9GolaySme2Neg

def bipolarBit (u v : Nat) : Int := if u % 2 == v % 2 then 1 else -1
def xnorBitVal (u v : Nat) : Int := if u % 2 == v % 2 then 1 else 0

def bipolarDot : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | k + 1, u, v => bipolarBit u v + bipolarDot k (u / 2) (v / 2)

def xnorPop : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | k + 1, u, v => xnorBitVal u v + xnorPop k (u / 2) (v / 2)

/-- Deliberately false theorem: missing 8-bit zero-padding bias (`- 32` instead of `- 40`). -/
theorem neg_false_bmopa_missing_pad_bias :
    bipolarDot 24 0 0 = 2 * xnorPop 32 0 0 - 32 := by
  decide

end Armv9GolaySme2Neg
