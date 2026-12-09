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
    * Zero-Padding Kronecker-Hadamard Butterflies & Mix3 Spectral Leak Certificates:
        - `h12_hsw_orthogonality` (52-add Half-Skew-Williamson H_12 exact norm preservation)
        - `h12_hsw_inner_product` (exact inner-product preservation of 52-add H_12)
        - `h12_hsw_flat_and_block_balanced` (all 144 H_12 entries +-1 & exact (4,4,4) block energy)
        - `mix3_orthogonality`, `wht3_mix3_leak_eigenvalue`, & `wht3_mix3_two_round_anisotropy` (derived from mix3Hom3: -1/3 eigenvalue & 11/27 vs 8/27 leak)
        - `h12_zero_block_leak` (derived directly from h12Hsw2 basis columns: lambda_2 = 0 on Round 1)
        - `c10_gf9_orthogonality`, `c10_gf9_symmetric`, & `c10_gf9_conference_entries` (51-op GF(9) C_10)
        - `h20_paley2_orthogonality` & `h20_paley2_flat_entries` (142-op Paley-II GF(9) H_20, all 400 entries +-1)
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

-- ============================================================================
-- Zero-Padding Kronecker-Hadamard Butterflies & Mix3 Spectral Leak Certificates
-- ============================================================================

/-- 12-dimensional integer vector for exact kernel verification of the 52-add H_12 butterfly. -/
structure Vec12 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  x6 : Int
  x7 : Int
  x8 : Int
  x9 : Int
  x10 : Int
  x11 : Int

def dot12 (a b : Vec12) : Int :=
  a.x0 * b.x0 + a.x1 * b.x1 + a.x2 * b.x2 + a.x3 * b.x3 +
  a.x4 * b.x4 + a.x5 * b.x5 + a.x6 * b.x6 + a.x7 * b.x7 +
  a.x8 * b.x8 + a.x9 * b.x9 + a.x10 * b.x10 + a.x11 * b.x11

def normSq12 (a : Vec12) : Int := dot12 a a

def add12 (a b : Vec12) : Vec12 :=
  ⟨a.x0 + b.x0, a.x1 + b.x1, a.x2 + b.x2, a.x3 + b.x3,
   a.x4 + b.x4, a.x5 + b.x5, a.x6 + b.x6, a.x7 + b.x7,
   a.x8 + b.x8, a.x9 + b.x9, a.x10 + b.x10, a.x11 + b.x11⟩

/-- Homogenized 52-add Half-Skew-Williamson H_12 butterfly (= 2 * HSW(v) = H_12^{perm} * v). -/
def h12Hsw2 (v : Vec12) : Vec12 :=
  let sx0 := v.x0 + v.x4 + v.x8
  let sx1 := v.x1 + v.x5 + v.x9
  let sx2 := v.x2 + v.x6 + v.x10
  let sx3 := v.x3 + v.x7 + v.x11
  let a0 := sx0 + sx1
  let a1 := sx0 - sx1
  let b0 := sx2 + sx3
  let b1 := sx2 - sx3
  let w0 := a0 + b0
  let w1 := -(a1 + b1)
  let w2 := b1 - a1
  let w3 := b0 - a0
  ⟨w0 - 2 * (v.x1 + v.x2 + v.x3),
   w1 + 2 * (v.x0 + v.x2 - v.x3),
   w2 + 2 * (v.x0 - v.x1 + v.x3),
   w3 + 2 * (v.x0 + v.x1 - v.x2),
   w0 - 2 * (v.x5 + v.x6 + v.x7),
   w1 + 2 * (v.x4 + v.x6 - v.x7),
   w2 + 2 * (v.x4 - v.x5 + v.x7),
   w3 + 2 * (v.x4 + v.x5 - v.x6),
   w0 - 2 * (v.x9 + v.x10 + v.x11),
   w1 + 2 * (v.x8 + v.x10 - v.x11),
   w2 + 2 * (v.x8 - v.x9 + v.x11),
   w3 + 2 * (v.x8 + v.x9 - v.x10)⟩

/-- Exact norm preservation of the 52-add Half-Skew-Williamson H_12 butterfly:
    ||2 * HSW(v)||^2 = 12 * ||v||^2 for all v in Z^12. -/
theorem h12_hsw_orthogonality (v : Vec12) :
    normSq12 (h12Hsw2 v) = 12 * normSq12 v := by
  cases v
  dsimp only [normSq12, dot12, h12Hsw2]
  grind

theorem h12_hsw_linear (a b : Vec12) :
    h12Hsw2 (add12 a b) = add12 (h12Hsw2 a) (h12Hsw2 b) := by
  cases a; cases b
  dsimp only [h12Hsw2, add12]
  congr 1 <;> grind

theorem dot12_polar (a b : Vec12) :
    normSq12 (add12 a b) = normSq12 a + normSq12 b + 2 * dot12 a b := by
  cases a; cases b
  dsimp only [normSq12, dot12, add12]
  grind

/-- Exact inner-product preservation of the 52-add Half-Skew-Williamson H_12 butterfly:
    <2 * HSW(a), 2 * HSW(b)> = 12 * <a, b> for all a, b in Z^12. -/
theorem h12_hsw_inner_product (a b : Vec12) :
    dot12 (h12Hsw2 a) (h12Hsw2 b) = 12 * dot12 a b := by
  have hlin := h12_hsw_linear a b
  have hsum := h12_hsw_orthogonality (add12 a b)
  rw [hlin] at hsum
  have hp1 := dot12_polar (h12Hsw2 a) (h12Hsw2 b)
  have hp2 := dot12_polar a b
  have ha := h12_hsw_orthogonality a
  have hb := h12_hsw_orthogonality b
  omega

def basis12 (j : Fin 12) : Vec12 :=
  match j.val with
  | 0  => ⟨1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 1  => ⟨0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 2  => ⟨0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 3  => ⟨0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 4  => ⟨0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0⟩
  | 5  => ⟨0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0⟩
  | 6  => ⟨0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0⟩
  | 7  => ⟨0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0⟩
  | 8  => ⟨0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0⟩
  | 9  => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0⟩
  | 10 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0⟩
  | _  => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1⟩

def allUnitSq12 (v : Vec12) : Prop :=
  v.x0 * v.x0 = 1 ∧ v.x1 * v.x1 = 1 ∧ v.x2 * v.x2 = 1 ∧ v.x3 * v.x3 = 1 ∧
  v.x4 * v.x4 = 1 ∧ v.x5 * v.x5 = 1 ∧ v.x6 * v.x6 = 1 ∧ v.x7 * v.x7 = 1 ∧
  v.x8 * v.x8 = 1 ∧ v.x9 * v.x9 = 1 ∧ v.x10 * v.x10 = 1 ∧ v.x11 * v.x11 = 1

def blockEnergies12 (v : Vec12) : Int × Int × Int :=
  (v.x0 * v.x0 + v.x1 * v.x1 + v.x2 * v.x2 + v.x3 * v.x3,
   v.x4 * v.x4 + v.x5 * v.x5 + v.x6 * v.x6 + v.x7 * v.x7,
   v.x8 * v.x8 + v.x9 * v.x9 + v.x10 * v.x10 + v.x11 * v.x11)

/-- Exact flatness (all 144 entries +-1) and exact (4, 4, 4) single-round 3-block energy
    balance proved directly on every canonical basis column of `h12Hsw2`. -/
theorem h12_hsw_flat_and_block_balanced (j : Fin 12) :
    allUnitSq12 (h12Hsw2 (basis12 j)) ∧ blockEnergies12 (h12Hsw2 (basis12 j)) = (4, 4, 4) := by
  rcases j with ⟨k, hk⟩
  match k with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 =>
    simp [basis12, h12Hsw2, allUnitSq12, blockEnergies12]
  | n + 12 => omega

/-- 3-dimensional integer vector for exact kernel derivation of Mix3 spectral leak. -/
structure Vec3 where
  x0 : Int
  x1 : Int
  x2 : Int

def normSq3 (v : Vec3) : Int := v.x0 * v.x0 + v.x1 * v.x1 + v.x2 * v.x2

/-- Homogenized 3x3 Householder Mix3 = 3 * ((2/3) J_3 - I_3). -/
def mix3Hom3 (v : Vec3) : Vec3 :=
  let s := 2 * (v.x0 + v.x1 + v.x2)
  ⟨s - 3 * v.x0, s - 3 * v.x1, s - 3 * v.x2⟩

theorem mix3_orthogonality (v : Vec3) : normSq3 (mix3Hom3 v) = 9 * normSq3 v := by
  cases v
  dsimp only [normSq3, mix3Hom3]
  grind

def mix3EnergyStep (e0 e1 e2 : Int) : Int × Int × Int :=
  let c0 := mix3Hom3 ⟨1, 0, 0⟩
  let c1 := mix3Hom3 ⟨0, 1, 0⟩
  let c2 := mix3Hom3 ⟨0, 0, 1⟩
  (c0.x0 * c0.x0 * e0 + c1.x0 * c1.x0 * e1 + c2.x0 * c2.x0 * e2,
   c0.x1 * c0.x1 * e0 + c1.x1 * c1.x1 * e1 + c2.x1 * c2.x1 * e2,
   c0.x2 * c0.x2 * e0 + c1.x2 * c1.x2 * e1 + c2.x2 * c2.x2 * e2)

/-- Exact (-1/3) spectral eigenvalue of WHT3+Mix3's 3x3 Householder energy Markov matrix
    derived directly from `mix3Hom3`: deviations 3*e_k - E contract by -1/3 per Mix3 round. -/
theorem wht3_mix3_leak_eigenvalue (e0 e1 e2 : Int) :
    let E := e0 + e1 + e2
    let step := mix3EnergyStep e0 e1 e2
    let e0' := step.1
    let e1' := step.2.1
    let e2' := step.2.2
    (3 * e0' - 9 * E = -3 * (3 * e0 - E)) ∧
    (3 * e1' - 9 * E = -3 * (3 * e1 - E)) ∧
    (3 * e2' - 9 * E = -3 * (3 * e2 - E)) ∧
    (e0' + e1' + e2' = 9 * E) := by
  dsimp only [mix3EnergyStep, mix3Hom3]
  grind

theorem wht3_mix3_two_round_anisotropy :
    let r1 := mix3EnergyStep 1 0 0
    let r2 := mix3EnergyStep r1.1 r1.2.1 r1.2.2
    r2.1 = 33 ∧ r2.2.1 = 24 ∧ r2.2.2 = 24 ∧ r2.1 + r2.2.1 + r2.2.2 = 81 := by
  decide

/-- Block-energy transfer step of `h12Hsw2` summed directly over the 4 canonical basis columns
    of each input block (total weight 4 * 12 = 48). -/
def h12BlockEnergyStep (e0 e1 e2 : Int) : Int × Int × Int :=
  let sumBlk (b0 b1 b2 b3 : Vec12) : Int × Int × Int :=
    let t0 := blockEnergies12 (h12Hsw2 b0)
    let t1 := blockEnergies12 (h12Hsw2 b1)
    let t2 := blockEnergies12 (h12Hsw2 b2)
    let t3 := blockEnergies12 (h12Hsw2 b3)
    (t0.1 + t1.1 + t2.1 + t3.1,
     t0.2.1 + t1.2.1 + t2.2.1 + t3.2.1,
     t0.2.2 + t1.2.2 + t2.2.2 + t3.2.2)
  let c0 := sumBlk (basis12 ⟨0, by decide⟩) (basis12 ⟨1, by decide⟩)
                   (basis12 ⟨2, by decide⟩) (basis12 ⟨3, by decide⟩)
  let c1 := sumBlk (basis12 ⟨4, by decide⟩) (basis12 ⟨5, by decide⟩)
                   (basis12 ⟨6, by decide⟩) (basis12 ⟨7, by decide⟩)
  let c2 := sumBlk (basis12 ⟨8, by decide⟩) (basis12 ⟨9, by decide⟩)
                   (basis12 ⟨10, by decide⟩) (basis12 ⟨11, by decide⟩)
  (c0.1 * e0 + c1.1 * e1 + c2.1 * e2,
   c0.2.1 * e0 + c1.2.1 * e1 + c2.2.1 * e2,
   c0.2.2 * e0 + c1.2.2 * e1 + c2.2.2 * e2)

/-- Exact lambda_2 = 0 single-round 3-block energy balance derived directly from `h12Hsw2`:
    collapses arbitrary input block energies (e0, e1, e2) to exact (1/3, 1/3, 1/3) on Round 1. -/
theorem h12_zero_block_leak (e0 e1 e2 : Int) :
    let E := e0 + e1 + e2
    let step := h12BlockEnergyStep e0 e1 e2
    (3 * step.1 - 48 * E = 0) ∧
    (3 * step.2.1 - 48 * E = 0) ∧
    (3 * step.2.2 - 48 * E = 0) ∧
    (step.1 + step.2.1 + step.2.2 = 48 * E) := by
  dsimp only [h12BlockEnergyStep, basis12, h12Hsw2, blockEnergies12]
  grind

/-- 10-dimensional integer vector for exact kernel verification of GF(9) C_10 and Paley-II H_20. -/
structure Vec10 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  x6 : Int
  x7 : Int
  x8 : Int
  x9 : Int

def dot10 (a b : Vec10) : Int :=
  a.x0 * b.x0 + a.x1 * b.x1 + a.x2 * b.x2 + a.x3 * b.x3 + a.x4 * b.x4 +
  a.x5 * b.x5 + a.x6 * b.x6 + a.x7 * b.x7 + a.x8 * b.x8 + a.x9 * b.x9

def normSq10 (a : Vec10) : Int := dot10 a a

def add10 (a b : Vec10) : Vec10 :=
  ⟨a.x0 + b.x0, a.x1 + b.x1, a.x2 + b.x2, a.x3 + b.x3, a.x4 + b.x4,
   a.x5 + b.x5, a.x6 + b.x6, a.x7 + b.x7, a.x8 + b.x8, a.x9 + b.x9⟩

def sub10 (a b : Vec10) : Vec10 :=
  ⟨a.x0 - b.x0, a.x1 - b.x1, a.x2 - b.x2, a.x3 - b.x3, a.x4 - b.x4,
   a.x5 - b.x5, a.x6 - b.x6, a.x7 - b.x7, a.x8 - b.x8, a.x9 - b.x9⟩

/-- 51-op (42 adds/subs + 9 muls-by-3) GF(9) = F_3 x F_3 Kronecker-factored C_10 conference butterfly. -/
def c10Gf9 (v : Vec10) : Vec10 :=
  let r0 := v.x1 + v.x2 + v.x3
  let r1 := v.x4 + v.x5 + v.x6
  let r2 := v.x7 + v.x8 + v.x9
  let s9 := r0 + r1 + r2
  let c0 := v.x1 + v.x4 + v.x7
  let c1 := v.x2 + v.x5 + v.x8
  let c2 := v.x3 + v.x6 + v.x9
  let t0 := v.x0 - s9
  let p0 := t0 + 2 * r0
  let p1 := t0 + 2 * r1
  let p2 := t0 + 2 * r2
  let q0 := 2 * c0
  let q1 := 2 * c1
  let q2 := 2 * c2
  ⟨s9,
   p0 + q0 - 3 * v.x1, p0 + q1 - 3 * v.x2, p0 + q2 - 3 * v.x3,
   p1 + q0 - 3 * v.x4, p1 + q1 - 3 * v.x5, p1 + q2 - 3 * v.x6,
   p2 + q0 - 3 * v.x7, p2 + q1 - 3 * v.x8, p2 + q2 - 3 * v.x9⟩

/-- Exact norm preservation of the 51-op (42 adds/subs + 9 muls-by-3) GF(9) C_10 conference butterfly:
    ||C_10(v)||^2 = 9 * ||v||^2 for all v in Z^10. -/
theorem c10_gf9_orthogonality (v : Vec10) :
    normSq10 (c10Gf9 v) = 9 * normSq10 v := by
  cases v
  dsimp only [normSq10, dot10, c10Gf9]
  grind

/-- Exact symmetry of C_10: <C_10(a), b> = <a, C_10(b)> for all a, b in Z^10. -/
theorem c10_gf9_symmetric (a b : Vec10) :
    dot10 (c10Gf9 a) b = dot10 a (c10Gf9 b) := by
  cases a; cases b
  dsimp only [dot10, c10Gf9]
  grind

theorem dot10_add_sub_identities (u w : Vec10) :
    normSq10 (add10 u w) = normSq10 u + normSq10 w + 2 * dot10 u w ∧
    normSq10 (sub10 u w) = normSq10 u + normSq10 w - 2 * dot10 u w := by
  cases u; cases w
  dsimp only [normSq10, dot10, add10, sub10]
  constructor <;> grind

def zero10 : Vec10 := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

def basis10 (j : Fin 10) : Vec10 :=
  match j.val with
  | 0 => ⟨1, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 1 => ⟨0, 1, 0, 0, 0, 0, 0, 0, 0, 0⟩
  | 2 => ⟨0, 0, 1, 0, 0, 0, 0, 0, 0, 0⟩
  | 3 => ⟨0, 0, 0, 1, 0, 0, 0, 0, 0, 0⟩
  | 4 => ⟨0, 0, 0, 0, 1, 0, 0, 0, 0, 0⟩
  | 5 => ⟨0, 0, 0, 0, 0, 1, 0, 0, 0, 0⟩
  | 6 => ⟨0, 0, 0, 0, 0, 0, 1, 0, 0, 0⟩
  | 7 => ⟨0, 0, 0, 0, 0, 0, 0, 1, 0, 0⟩
  | 8 => ⟨0, 0, 0, 0, 0, 0, 0, 0, 1, 0⟩
  | _ => ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 1⟩

def get10 (v : Vec10) (i : Fin 10) : Int :=
  match i.val with
  | 0 => v.x0
  | 1 => v.x1
  | 2 => v.x2
  | 3 => v.x3
  | 4 => v.x4
  | 5 => v.x5
  | 6 => v.x6
  | 7 => v.x7
  | 8 => v.x8
  | _ => v.x9

def allUnitSq10 (v : Vec10) : Prop :=
  v.x0 * v.x0 = 1 ∧ v.x1 * v.x1 = 1 ∧ v.x2 * v.x2 = 1 ∧ v.x3 * v.x3 = 1 ∧ v.x4 * v.x4 = 1 ∧
  v.x5 * v.x5 = 1 ∧ v.x6 * v.x6 = 1 ∧ v.x7 * v.x7 = 1 ∧ v.x8 * v.x8 = 1 ∧ v.x9 * v.x9 = 1

/-- Exact conference-matrix entry structure of `c10Gf9`: diagonal entries = 0, off-diagonal entries = +-1. -/
theorem c10_gf9_conference_entries (i j : Fin 10) :
    let val := get10 (c10Gf9 (basis10 j)) i
    (i = j → val = 0) ∧ (i ≠ j → val * val = 1) := by
  revert i j
  decide

/-- 142-op (124 adds/subs + 18 muls-by-3) Paley-II GF(9) H_20 butterfly. -/
def h20Paley2 (a b : Vec10) : Vec10 × Vec10 :=
  let u := add10 a b
  let w := sub10 a b
  (add10 (c10Gf9 u) w, sub10 (c10Gf9 w) u)

/-- Exact norm preservation of the 142-op Paley-II GF(9) H_20 butterfly:
    H_20(a, b) = (C_10(a+b) + (a-b), C_10(a-b) - (a+b)) satisfies
    ||H_20(a, b)||^2 = 20 * (||a||^2 + ||b||^2) for all a, b in Z^10. -/
theorem h20_paley2_orthogonality (a b : Vec10) :
    let res := h20Paley2 a b
    normSq10 res.1 + normSq10 res.2 = 20 * (normSq10 a + normSq10 b) := by
  dsimp only [h20Paley2]
  have h1 := (dot10_add_sub_identities (c10Gf9 (add10 a b)) (sub10 a b)).1
  have h2 := (dot10_add_sub_identities (c10Gf9 (sub10 a b)) (add10 a b)).2
  have h3 := dot10_add_sub_identities a b
  have ho1 := c10_gf9_orthogonality (add10 a b)
  have ho2 := c10_gf9_orthogonality (sub10 a b)
  have hsym := c10_gf9_symmetric (add10 a b) (sub10 a b)
  have hcomm : dot10 (add10 a b) (c10Gf9 (sub10 a b)) = dot10 (c10Gf9 (sub10 a b)) (add10 a b) := by
    cases a; cases b; dsimp only [dot10, add10, sub10, c10Gf9]; grind
  omega

/-- Exact Hadamard flatness of `h20Paley2`: all 400 matrix entries satisfy entry^2 = 1 (+-1/sqrt(20)). -/
theorem h20_paley2_flat_entries (j : Fin 20) :
    let res :=
      if h : j.val < 10 then
        h20Paley2 (basis10 ⟨j.val, h⟩) zero10
      else
        h20Paley2 zero10 (basis10 ⟨j.val - 10, by omega⟩)
    allUnitSq10 res.1 ∧ allUnitSq10 res.2 := by
  rcases j with ⟨k, hk⟩
  match k with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9
  | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 =>
    simp [h20Paley2, basis10, zero10, add10, sub10, c10Gf9, allUnitSq10]
  | n + 20 => omega

-- Mandatory axiom audit (must print zero sorryAx / zero custom axioms)
#print axioms radicand_nonneg
#print axioms strict_width_dominance
#print axioms wilson_upper_lt_one_off_unity
#print axioms multibit_tan_sq_strict_monotone
#print axioms alpha_star_global_opt
#print axioms alpha_star_dominates_all
#print axioms ivf_phase_transition_iff
#print axioms bilinear_alpha_star_exact
#print axioms l2_alpha_star_exact
#print axioms pythagorean_subcone_variance_identity
#print axioms wilson_upper_monotone_int
#print axioms wilson_lut_perturbation_sound
#print axioms h12_hsw_orthogonality
#print axioms h12_hsw_inner_product
#print axioms h12_hsw_flat_and_block_balanced
#print axioms mix3_orthogonality
#print axioms wht3_mix3_leak_eigenvalue
#print axioms wht3_mix3_two_round_anisotropy
#print axioms h12_zero_block_leak
#print axioms c10_gf9_orthogonality
#print axioms c10_gf9_symmetric
#print axioms c10_gf9_conference_entries
#print axioms h20_paley2_orthogonality
#print axioms h20_paley2_flat_entries
