/-
  Cone-RaBitQ Formal Kernel Certificates (Lean 4, Init/Std-only).

  Zero Mathlib dependency, zero `sorryAx`, explicit `#print axioms` audit on every
  headline theorem. Paired with `ConeRaBitQNeg.lean` as a mandatory failing negative
  soundness gate.

  Covers:
    * Theorem 1 (General Unit-Codebook Spherical-Wilson Bound, B >= 1):
        - `radicand_nonneg`
        - `strict_width_dominance`
        - `wilson_upper_lt_one_off_unity`
        - `multibit_tan_sq_strict_monotone`
    * Theorem 2 (Cone-Axis alpha* Projection Across Cosine, IP/MIPS & General L2):
        - `alpha_star_global_opt`
        - `alpha_star_dominates_all`
        - `ivf_phase_transition_iff`
        - `bilinear_alpha_star_exact` (arbitrary dimension D in Nat)
        - `l2_alpha_star_exact` (arbitrary dimension D in Nat)
    * Theorem 3 (Pythagorean Sub-Cone Variance Decomposition):
        - `pythagorean_subcone_variance_identity` (arbitrary sample count)
    * Corollary 1 (Monotone FastScan B_L-Bit LUT Perturbation Propagation):
        - `wilson_upper_monotone_int`
        - `wilson_lut_perturbation_sound`
-/

-- ============================================================================
-- Helper arithmetic lemmas (core Init only)
-- ============================================================================

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : x ≤ 0 := by omega
    exact Int.mul_nonneg_of_nonpos_of_nonpos h' h'

theorem int_sq_pos_of_ne_zero (x : Int) (hne : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact Int.mul_pos h h
  · have hlt : x < 0 := by omega
    exact Int.mul_pos_of_neg_of_neg hlt hlt

theorem int_nonneg_of_pos_mul_nonneg (a b : Int) (ha : 0 < a) (hab : 0 ≤ a * b) : 0 ≤ b := by
  by_cases h : 0 ≤ b
  · exact h
  · have hlt : b < 0 := by omega
    have hneg : a * b < 0 := Int.mul_neg_of_pos_of_neg ha hlt
    omega

theorem int_le_of_sq_le_nonneg (a b : Int) (hb : 0 ≤ b) (hsq : a * a ≤ b * b) : a ≤ b := by
  by_cases h : a ≤ b
  · exact h
  · have hgt : b < a := by omega
    have hsum : 0 < a + b := by omega
    have hdiff : 0 < a - b := by omega
    have hprod : 0 < (a + b) * (a - b) := Int.mul_pos hsum hdiff
    have hid : (a + b) * (a - b) = a * a - b * b := by grind
    omega

-- ============================================================================
-- Theorem 1: General Unit-Codebook Spherical-Wilson Bound (1-bit, 1+1, B-bit)
-- ============================================================================

theorem discriminant_nonneg_identity (R s shat g : Int) :
    g * g * (R * R + g * g - shat * shat) * (R * R) =
    ((R * R + g * g) * s - R * R * shat) * ((R * R + g * g) * s - R * R * shat) +
      (R * R + g * g) * (g * g * (R * R - s * s) - R * R * ((shat - s) * (shat - s))) := by
  grind

theorem radicand_nonneg (R s shat g : Int)
    (hR : 0 < R) (hg : 0 < g)
    (hquad : R * R * ((shat - s) * (shat - s)) ≤ g * g * (R * R - s * s)) :
    shat * shat ≤ R * R + g * g := by
  have hid := discriminant_nonneg_identity R s shat g
  have hsq : 0 ≤ ((R * R + g * g) * s - R * R * shat) * ((R * R + g * g) * s - R * R * shat) :=
    int_sq_nonneg _
  have hRg : 0 < R * R + g * g := by
    have h1 : 0 < R * R := Int.mul_pos hR hR
    have h2 : 0 < g * g := Int.mul_pos hg hg
    omega
  have hterm : 0 ≤ (R * R + g * g) * (g * g * (R * R - s * s) - R * R * ((shat - s) * (shat - s))) := by
    apply Int.mul_nonneg (Int.le_of_lt hRg)
    omega
  have hlhs : 0 ≤ g * g * (R * R + g * g - shat * shat) * (R * R) := by
    omega
  have hpos : 0 < g * g * (R * R) := Int.mul_pos (Int.mul_pos hg hg) (Int.mul_pos hR hR)
  have hrew : g * g * (R * R + g * g - shat * shat) * (R * R)
            = (g * g * (R * R)) * (R * R + g * g - shat * shat) := by grind
  rw [hrew] at hlhs
  have hge := int_nonneg_of_pos_mul_nonneg _ _ hpos hlhs
  omega

theorem strict_width_dominance (R shat g : Int) (hR : 0 < R) (hg : 0 < g) :
    R * R * (R * R + g * g - shat * shat) < (R * R + g * g) * (R * R + g * g) := by
  have hdiff : (R * R + g * g) * (R * R + g * g) - R * R * (R * R + g * g - shat * shat)
             = g * g * (R * R + g * g) + (R * shat) * (R * shat) := by grind
  have h1 : 0 < g * g := Int.mul_pos hg hg
  have h2 : 0 < R * R + g * g := by
    have : 0 < R * R := Int.mul_pos hR hR
    omega
  have h3 : 0 < g * g * (R * R + g * g) := Int.mul_pos h1 h2
  have h4 : 0 ≤ (R * shat) * (R * shat) := int_sq_nonneg _
  omega

theorem wilson_upper_identity (R shat g : Int) :
    (R * R + g * g - R * shat) * (R * R + g * g - R * shat)
      - g * g * (R * R + g * g - shat * shat)
    = (R * R + g * g) * ((shat - R) * (shat - R)) := by
  grind

theorem wilson_upper_lt_one_off_unity (R shat g : Int)
    (hR : 0 < R) (hg : 0 < g) (hne : shat ≠ R) :
    g * g * (R * R + g * g - shat * shat)
      < (R * R + g * g - R * shat) * (R * R + g * g - R * shat) := by
  have hid := wilson_upper_identity R shat g
  have hRg : 0 < R * R + g * g := by
    have h1 : 0 < R * R := Int.mul_pos hR hR
    have h2 : 0 < g * g := Int.mul_pos hg hg
    omega
  have hdiff_ne : shat - R ≠ 0 := by omega
  have hsq : 0 < (shat - R) * (shat - R) := int_sq_pos_of_ne_zero (shat - R) hdiff_ne
  have hprod : 0 < (R * R + g * g) * ((shat - R) * (shat - R)) := Int.mul_pos hRg hsq
  omega

/-- Higher multi-bit codebook alignment cB > c1 > 0 strictly shrinks tan^2(theta) = (R^2 - c^2)/c^2. -/
theorem multibit_tan_sq_strict_monotone (R c1 cB : Int)
    (hR : 0 < R) (hc1 : 0 < c1) (hlt : c1 < cB) :
    (R * R - cB * cB) * (c1 * c1) < (R * R - c1 * c1) * (cB * cB) := by
  have hid : (R * R - c1 * c1) * (cB * cB) - (R * R - cB * cB) * (c1 * c1)
           = R * R * ((cB - c1) * (cB + c1)) := by grind
  have hR2 : 0 < R * R := Int.mul_pos hR hR
  have hdiff : 0 < cB - c1 := by omega
  have hsum : 0 < cB + c1 := by omega
  have hprod : 0 < R * R * ((cB - c1) * (cB + c1)) := Int.mul_pos hR2 (Int.mul_pos hdiff hsum)
  omega

-- ============================================================================
-- Theorem 2: Cone-Axis alpha* Projection (Cosine, IP/MIPS & General L2)
-- ============================================================================

/-- Exact rational-alpha identity for arbitrary unnormalized query norm^2 Q2,
    centroid norm^2 M > 0, inner product P = <q, mu>, and rational alpha = a / b. -/
theorem alpha_star_global_opt (Q2 M P a b : Int) :
    M * (b * b * Q2 - 2 * a * b * P + a * a * M)
      = b * b * (M * Q2 - P * P) + (a * M - b * P) * (a * M - b * P) := by
  grind

theorem alpha_star_dominates_all (Q2 M P a b : Int) :
    b * b * (M * Q2 - P * P) ≤ M * (b * b * Q2 - 2 * a * b * P + a * a * M) := by
  rw [alpha_star_global_opt]
  have h := int_sq_nonneg (a * M - b * P)
  omega

/-- Exact IVF double-sided (alpha=1) vs single-sided (alpha=0) degradation threshold:
    ||q - mu||^2 < ||q||^2  <=>  ||mu||^2 < 2 * <q, mu>. -/
theorem ivf_phase_transition_iff (Q2 M P : Int) :
    (Q2 - 2 * P + M < Q2) ↔ (M < 2 * P) := by
  omega

-- Arbitrary-dimension D coordinate-wise bilinear and L2 alpha* identities

def dotXQ : List (Int × Int × Int) → Int
  | [] => 0
  | (x, q, _) :: rest => x * q + dotXQ rest

def dotXMu : List (Int × Int × Int) → Int
  | [] => 0
  | (x, _, u) :: rest => x * u + dotXMu rest

def dotQMu : List (Int × Int × Int) → Int
  | [] => 0
  | (_, q, u) :: rest => q * u + dotQMu rest

def normSqX : List (Int × Int × Int) → Int
  | [] => 0
  | (x, _, _) :: rest => x * x + normSqX rest

def normSqQ : List (Int × Int × Int) → Int
  | [] => 0
  | (_, q, _) :: rest => q * q + normSqQ rest

def normSqMu : List (Int × Int × Int) → Int
  | [] => 0
  | (_, _, u) :: rest => u * u + normSqMu rest

def distSqXQ : List (Int × Int × Int) → Int
  | [] => 0
  | (x, q, _) :: rest => (x - q) * (x - q) + distSqXQ rest

/-- Homogenized residual inner product: M * <x - mu, q - (P/M) * mu>. -/
def resDotProj (M P : Int) : List (Int × Int × Int) → Int
  | [] => 0
  | (x, q, u) :: rest => (x - u) * (M * q - P * u) + resDotProj M P rest

theorem resDotProj_expand (M P : Int) : ∀ (xs : List (Int × Int × Int)),
    resDotProj M P xs =
      M * dotXQ xs - P * dotXMu xs - M * dotQMu xs + P * normSqMu xs
  | [] => by simp [resDotProj, dotXQ, dotXMu, dotQMu, normSqMu]
  | (x, q, u) :: rest => by
      have ih := resDotProj_expand M P rest
      simp only [resDotProj, dotXQ, dotXMu, dotQMu, normSqMu]
      grind

theorem distSqXQ_expand : ∀ (xs : List (Int × Int × Int)),
    distSqXQ xs = normSqX xs + normSqQ xs - 2 * dotXQ xs
  | [] => by simp [distSqXQ, normSqX, normSqQ, dotXQ]
  | (x, q, u) :: rest => by
      have ih := distSqXQ_expand rest
      simp only [distSqXQ, normSqX, normSqQ, dotXQ]
      grind

/-- Exact arbitrary-dimension D bilinear reconstruction for alpha* = <q, mu> / ||mu||^2. -/
theorem bilinear_alpha_star_exact (xs : List (Int × Int × Int)) :
    normSqMu xs * dotXQ xs =
      resDotProj (normSqMu xs) (dotQMu xs) xs + dotQMu xs * dotXMu xs := by
  have h := resDotProj_expand (normSqMu xs) (dotQMu xs) xs
  grind

/-- Exact arbitrary-dimension D unnormalized L2 reconstruction for alpha* = <q, mu> / ||mu||^2. -/
theorem l2_alpha_star_exact (xs : List (Int × Int × Int)) :
    normSqMu xs * distSqXQ xs =
      normSqMu xs * normSqX xs + normSqMu xs * normSqQ xs
        - 2 * dotQMu xs * dotXMu xs
        - 2 * resDotProj (normSqMu xs) (dotQMu xs) xs := by
  have hd := distSqXQ_expand xs
  have hb := bilinear_alpha_star_exact xs
  grind

-- ============================================================================
-- Theorem 3: Pythagorean Sub-Cone Variance Decomposition
-- ============================================================================

def listSum : List Int → Int
  | [] => 0
  | x :: rest => x + listSum rest

def sumSqDiff (c : Int) : List Int → Int
  | [] => 0
  | x :: rest => (x - c) * (x - c) + sumSqDiff c rest

theorem sumSqDiff_shift (m c : Int) : ∀ (xs : List Int),
    sumSqDiff c xs =
      sumSqDiff m xs
        + 2 * (m - c) * (listSum xs - (Int.ofNat xs.length) * m)
        + (Int.ofNat xs.length) * ((m - c) * (m - c))
  | [] => by simp [sumSqDiff, listSum]
  | x :: rest => by
      have ih := sumSqDiff_shift m c rest
      have hlen : Int.ofNat (x :: rest).length = Int.ofNat rest.length + 1 := by
        simp [List.length_cons]
      simp only [sumSqDiff, listSum]
      rw [hlen]
      grind

/-- Exact Pythagorean variance gain for any sub-cone with exact mean m (sum = n * m):
    sum_i (x_i - c)^2 = sum_i (x_i - m)^2 + n * (m - c)^2. -/
theorem pythagorean_subcone_variance_identity (xs : List Int) (m c : Int)
    (hmean : listSum xs = (Int.ofNat xs.length) * m) :
    sumSqDiff c xs = sumSqDiff m xs + (Int.ofNat xs.length) * ((m - c) * (m - c)) := by
  have h := sumSqDiff_shift m c xs
  rw [hmean] at h
  grind

-- ============================================================================
-- Corollary 1: Monotone Spherical-Wilson Upper Bound & LUT Perturbation
-- ============================================================================

theorem wilson_gs_le_Rr (R g s r : Int)
    (hR : 0 < R) (hg : 0 < g) (hs : s ≤ R) (hr : 0 ≤ r)
    (hreq : r * r = R * R + g * g - s * s) :
    g * s ≤ R * r := by
  by_cases hneg : s ≤ 0
  · have h1 : g * s ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt hg) hneg
    have h2 : 0 ≤ R * r := Int.mul_nonneg (Int.le_of_lt hR) hr
    omega
  · have hpos : 0 < s := by omega
    have hRr_nonneg : 0 ≤ R * r := Int.mul_nonneg (Int.le_of_lt hR) hr
    have hdiff : (R * r) * (R * r) - (g * s) * (g * s)
               = (R * R + g * g) * ((R - s) * (R + s)) := by
      have : R * R * (r * r) = R * R * (R * R + g * g - s * s) := by rw [hreq]
      grind
    have hRg : 0 < R * R + g * g := by
      have h1 : 0 < R * R := Int.mul_pos hR hR
      have h2 : 0 < g * g := Int.mul_pos hg hg
      omega
    have hprod : 0 ≤ (R * R + g * g) * ((R - s) * (R + s)) := by
      apply Int.mul_nonneg (Int.le_of_lt hRg)
      apply Int.mul_nonneg <;> omega
    exact int_le_of_sq_le_nonneg (g * s) (R * r) hRr_nonneg (by omega)

/-- Monotonicity of the homogenized Spherical-Wilson upper numerator R*s + g*r on [-sqrt(R^2+g^2), R]. -/
theorem wilson_upper_monotone_int (R g s1 s2 r1 r2 : Int)
    (hR : 0 < R) (hg : 0 < g)
    (hle : s1 ≤ s2) (hs2 : s2 ≤ R)
    (hr1 : 0 ≤ r1) (hr2 : 0 ≤ r2)
    (hr1_eq : r1 * r1 = R * R + g * g - s1 * s1)
    (hr2_eq : r2 * r2 = R * R + g * g - s2 * s2) :
    R * s1 + g * r1 ≤ R * s2 + g * r2 := by
  have hs1 : s1 ≤ R := by omega
  have h1 := wilson_gs_le_Rr R g s1 r1 hR hg hs1 hr1 hr1_eq
  have h2 := wilson_gs_le_Rr R g s2 r2 hR hg hs2 hr2 hr2_eq
  by_cases hsum : r1 + r2 = 0
  · have h10 : r1 = 0 := by omega
    have h20 : r2 = 0 := by omega
    subst h10; subst h20
    have hmul : 0 ≤ R * (s2 - s1) := Int.mul_nonneg (Int.le_of_lt hR) (by omega)
    grind
  · have hsum_pos : 0 < r1 + r2 := by omega
    have hbound : g * (s1 + s2) ≤ R * (r1 + r2) := by grind
    have hstep : 0 ≤ (s2 - s1) * (R * (r1 + r2) - g * (s1 + s2)) :=
      Int.mul_nonneg (by omega) (by omega)
    have hdiff_r : r1 * r1 - r2 * r2 = s2 * s2 - s1 * s1 := by omega
    have hfac : (r1 + r2) * (R * (s2 - s1) - g * (r1 - r2))
              = (s2 - s1) * (R * (r1 + r2) - g * (s1 + s2)) := by
      have hr : (r1 + r2) * (r1 - r2) = r1 * r1 - r2 * r2 := by grind
      have hs : (s2 - s1) * (s1 + s2) = s2 * s2 - s1 * s1 := by grind
      grind
    have hprod_nonneg : 0 ≤ (r1 + r2) * (R * (s2 - s1) - g * (r1 - r2)) := by
      rw [hfac]; exact hstep
    have hfin := int_nonneg_of_pos_mul_nonneg _ _ hsum_pos hprod_nonneg
    grind

/-- Corollary 1: Any additive LUT quantization perturbation |s_lut - shat| <= eta
    propagates monotonically into a sound upper bound at s_hi = s_lut + eta (when s_hi <= R). -/
theorem wilson_lut_perturbation_sound (R g shat s_lut eta r_hat r_hi : Int)
    (hR : 0 < R) (hg : 0 < g)
    (hpert : shat ≤ s_lut + eta) (hcap : s_lut + eta ≤ R)
    (hrh : 0 ≤ r_hat) (hrhi : 0 ≤ r_hi)
    (hrh_eq : r_hat * r_hat = R * R + g * g - shat * shat)
    (hrhi_eq : r_hi * r_hi = R * R + g * g - (s_lut + eta) * (s_lut + eta)) :
    R * shat + g * r_hat ≤ R * (s_lut + eta) + g * r_hi :=
  wilson_upper_monotone_int R g shat (s_lut + eta) r_hat r_hi hR hg hpert hcap hrh hrhi hrh_eq hrhi_eq

-- Mandatory axiom audit (must print zero sorryAx / zero custom axioms)
#print axioms radicand_nonneg
#print axioms strict_width_dominance
#print axioms wilson_upper_lt_one_off_unity
#print axioms multibit_tan_sq_strict_monotone
#print axioms alpha_star_dominates_all
#print axioms ivf_phase_transition_iff
#print axioms bilinear_alpha_star_exact
#print axioms l2_alpha_star_exact
#print axioms pythagorean_subcone_variance_identity
#print axioms wilson_upper_monotone_int
#print axioms wilson_lut_perturbation_sound
