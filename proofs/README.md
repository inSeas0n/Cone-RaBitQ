# Cone-RaBitQ Formal Certificates (`proofs/`)

Machine-checked mathematical proofs backing every theorem and corollary in **Cone-RaBitQ**, verified deterministically with zero external network or Mathlib cache dependencies.

## Verification Pillars

1. **Lean 4 (`Init`/`Std`-only kernel proofs + negative soundness gate):**
   - `lean/ConeRaBitQProof.lean` — proves:
     - **Theorem 1** (`radicand_nonneg`, `strict_width_dominance`, `wilson_upper_lt_one_off_unity`, `multibit_tan_sq_strict_monotone` for general $B \ge 1$ unit codebooks),
     - **Theorem 2** (`alpha_star_global_opt`, `alpha_star_dominates_all`, `ivf_phase_transition_iff`, arbitrary-dimension $D$-coordinate `bilinear_alpha_star_exact` and `l2_alpha_star_exact`),
     - **Theorem 3** (`pythagorean_subcone_variance_identity`),
     - **Corollary 1** (`wilson_upper_monotone_int` and `wilson_lut_perturbation_sound`).
   - `lean/ConeRaBitQNeg.lean` — drops an essential hypothesis (`hg : 0 < g`) and **must fail compilation** with a non-zero exit code, proving the Lean verification harness is non-vacuous.
   - Every positive theorem executes `#print axioms` and asserts zero `sorryAx` and zero custom axioms.

2. **Factored Z3 `QF_NRA` Real-Arithmetic Proofs (`<= 5` coupled nonlinear vars/check):**
   - Self-normalized quadratic containment, automatic $[-1, 1]$ clamping, strict subset/half-width dominance, exact boundary tangency (`sat` witnesses at $\hat{s} = \pm w$), strict one-sided monotonicity, unity-branch downturn, LUT perturbation propagation, general unnormalized $\alpha^*$ global optimality, IVF phase transition, and Pythagorean variance reduction.

3. **SymPy + SciPy Analytic Identities:**
   - Exact regularized incomplete Beta spherical tail vs. numerical quadrature, exact sub-Gaussian $c_0 = \tfrac{1}{2}$ moment domination, Gautschi–Mills–Beta upper bound, Student-$t_{D-2}$ quantile equivalence across $D \in \{128, 256, 384, 512, 768, 960, 1536, 3072\}$, and exact 2-bit Gaussian Lloyd–Max optimality ($\tau_z = 0.98159883$).

## Running Locally

```powershell
uv run pytest proofs/ -q
```
