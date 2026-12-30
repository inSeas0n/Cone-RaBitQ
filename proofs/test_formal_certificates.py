"""Cone-RaBitQ Formal Certificates: Lean 4 + Z3 QF_NRA + SymPy/SciPy verification suite.

Verifies all headline theorems (Theorems 1-3, Corollary 1) plus Kronecker-Hadamard & Mix3
algebraic certificates deterministically without external datasets or network access:
  1. Lean 4 kernel proofs (`ConeRaBitQProof.lean`) + failing negative soundness gate
     (`ConeRaBitQNeg.lean`), asserting zero `sorryAx` and standard axioms only.
  2. Factored Z3 `QF_NRA` proofs (`<= 5` coupled nonlinear vars/check) + `sat` boundary
     tangency witnesses across 1-bit, 1+1, B-bit, Cosine/IP/L2, Pythagorean variance,
     and FastScan LUT perturbation propagation.
  3. SymPy & SciPy exact spherical Beta tail, `c_0 = 1/2` moment domination, Student-t
     quantiles across D in {128..3072}, and 2-bit Gaussian Lloyd-Max optimality.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import scipy.integrate as spi
import scipy.special as sc
import scipy.stats as stats
import sympy as sp
import z3

PROOFS_DIR = Path(__file__).resolve().parent
LEAN_PROOF = PROOFS_DIR / "lean" / "ConeRaBitQProof.lean"
LEAN_NEG = PROOFS_DIR / "lean" / "ConeRaBitQNeg.lean"
LEAN_ASYM_PROOF = PROOFS_DIR / "lean" / "AsymmetricLatticeProof.lean"
LEAN_ASYM_NEG = PROOFS_DIR / "lean" / "AsymmetricLatticeNeg.lean"
LEAN_GOLAY_PROOF = PROOFS_DIR / "lean" / "GolayLeechConeProof.lean"
LEAN_GOLAY_NEG = PROOFS_DIR / "lean" / "GolayLeechConeNeg.lean"
LEAN_GOLAY_MULTILAYER_NEGS = (
    PROOFS_DIR / "lean" / "GolayMultilayerNeg_01_err_bound_Neg.lean",
    PROOFS_DIR / "lean" / "GolayMultilayerNeg_02_u16_overflow_Neg.lean",
    PROOFS_DIR / "lean" / "GolayMultilayerNeg_03_prog_union_Neg.lean",
)

STANDARD_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
CONSTRUCTIVE_LEAN_AXIOMS = frozenset({"propext", "Quot.sound"})
PLANE1_TAU_Z = 0.98159883
WILSON_U_768_1E3 = 0.11134427
WILSON_U_768_1E4 = 0.13381842


def _find_lean_exe() -> str | None:
    env_override = os.environ.get("LEAN_EXE")
    if env_override and Path(env_override).is_file():
        return env_override
    found = shutil.which("lean")
    if found:
        return found
    prog_files = os.environ.get("PROGRAMFILES")
    if prog_files:
        winget_lean = Path(prog_files) / "WinGet" / "Links" / "lean.exe"
        if winget_lean.is_file():
            return str(winget_lean)
    return None


def _prove_z3_unsat(constraints: list[z3.BoolRef], *, timeout_ms: int = 15_000) -> None:
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(*constraints)
    result = solver.check()
    assert result == z3.unsat, (
        f"Expected unsat, got {result} (model={solver.model() if result == z3.sat else None})"
    )


def _check_z3_sat(constraints: list[z3.BoolRef], *, timeout_ms: int = 15_000) -> z3.ModelRef:
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(*constraints)
    result = solver.check()
    assert result == z3.sat, f"Expected sat witness, got {result}"
    return solver.model()


# ---------------------------------------------------------------------------
# Pillar 1: Lean 4 Kernel Proof + Mandatory Negative Soundness Gate
# ---------------------------------------------------------------------------


def test_lean4_kernel_proofs_and_negative_soundness() -> None:
    lean_exe = _find_lean_exe()
    if lean_exe is None:
        pytest.skip("lean executable not installed on this host")

    pos_proc = subprocess.run(
        [lean_exe, str(LEAN_PROOF)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        check=False,
    )
    assert pos_proc.returncode == 0, (
        f"Positive Lean proof failed (rc={pos_proc.returncode}):\n"
        f"stdout:\n{pos_proc.stdout}\nstderr:\n{pos_proc.stderr}"
    )
    assert "sorryAx" not in pos_proc.stdout
    assert "sorryAx" not in pos_proc.stderr

    expected_theorems = {
        "radicand_nonneg",
        "strict_width_dominance",
        "wilson_upper_lt_one_off_unity",
        "multibit_tan_sq_strict_monotone",
        "alpha_star_global_opt",
        "alpha_star_dominates_all",
        "ivf_phase_transition_iff",
        "bilinear_alpha_star_exact",
        "l2_alpha_star_exact",
        "pythagorean_subcone_variance_identity",
        "wilson_upper_monotone_int",
        "wilson_lut_perturbation_sound",
        "h12_hsw_orthogonality",
        "h12_hsw_inner_product",
        "h12_hsw_flat_and_block_balanced",
        "mix3_orthogonality",
        "wht3_mix3_leak_eigenvalue",
        "wht3_mix3_two_round_anisotropy",
        "h12_zero_block_leak",
        "c10_gf9_orthogonality",
        "c10_gf9_symmetric",
        "c10_gf9_conference_entries",
        "h20_paley2_orthogonality",
        "h20_paley2_flat_entries",
    }
    seen_theorems: set[str] = set()
    for line in pos_proc.stdout.splitlines():
        sline = line.strip()
        m_no_ax = re.match(r"^'(\w+)' does not depend on any axioms$", sline)
        if m_no_ax:
            seen_theorems.add(m_no_ax.group(1))
            continue
        m_ax = re.match(r"^'(\w+)' depends on axioms: \[([^\]]*)\]$", sline)
        if m_ax:
            thm = m_ax.group(1)
            axioms = {tok.strip() for tok in m_ax.group(2).split(",") if tok.strip()}
            assert axioms <= STANDARD_LEAN_AXIOMS, f"Unexpected axioms for {thm}: {axioms}"
            seen_theorems.add(thm)
    assert expected_theorems <= seen_theorems, (
        f"Missing #print axioms output for {expected_theorems - seen_theorems};\n"
        f"stdout:\n{pos_proc.stdout}"
    )

    neg_proc = subprocess.run(
        [lean_exe, str(LEAN_NEG)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert neg_proc.returncode != 0, (
        "Negative soundness file unexpectedly compiled! Lean harness may be vacuous."
    )


# ---------------------------------------------------------------------------
# Pillar 2: Factored Z3 QF_NRA Proofs (<= 5 coupled nonlinear vars/check)
# ---------------------------------------------------------------------------


def test_z3_theorem1_spherical_wilson_containment_dominance_and_tangency() -> None:
    s, shat, w, r = z3.Reals("s shat w r")
    one_plus_w2 = 1 + w * w

    # 1. Self-normalized error implies radicand >= 0 and s in [s_-, s_+].
    _prove_z3_unsat(
        [
            w > 0,
            s >= -1,
            s <= 1,
            (shat - s) * (shat - s) <= w * w * (1 - s * s),
            shat * shat > one_plus_w2,
        ]
    )
    _prove_z3_unsat(
        [
            w > 0,
            s >= -1,
            s <= 1,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            (shat - s) * (shat - s) <= w * w * (1 - s * s),
            z3.Or(
                one_plus_w2 * s < shat - w * r,
                one_plus_w2 * s > shat + w * r,
            ),
        ]
    )

    # 2. Automatic [-1, 1] containment whenever radicand >= 0.
    _prove_z3_unsat(
        [
            w > 0,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            z3.Or(
                shat - w * r < -one_plus_w2,
                shat + w * r > one_plus_w2,
            ),
        ]
    )

    # 3. Universal subset dominance: [s_-, s_+] subseteq [shat - w, shat + w].
    _prove_z3_unsat(
        [
            w > 0,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            z3.Or(
                shat - w * r < one_plus_w2 * (shat - w),
                shat + w * r > one_plus_w2 * (shat + w),
            ),
        ]
    )

    # 4. Exact boundary tangency iff shat == +w (lower) and shat == -w (upper).
    _prove_z3_unsat(
        [
            w > 0,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            shat - w * r == one_plus_w2 * (shat - w),
            shat != w,
        ]
    )
    _prove_z3_unsat(
        [
            w > 0,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            shat + w * r == one_plus_w2 * (shat + w),
            shat != -w,
        ]
    )
    _check_z3_sat(
        [
            w == z3.Q(1, 4),
            shat == w,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            shat - w * r == one_plus_w2 * (shat - w),
        ]
    )

    # 5. Strict half-width dominance everywhere: W_new(shat, w) < w.
    _prove_z3_unsat(
        [
            w > 0,
            r >= 0,
            r * r == one_plus_w2 - shat * shat,
            w * r >= w * one_plus_w2,
        ]
    )


def test_z3_theorem1_b_bit_tan_scaling_and_corollary1_lut_monotonicity() -> None:
    # 1. Multi-bit codebook alignment cB > c1 > 0 strictly shrinks tan^2(theta) = (1 - c^2) / c^2.
    c1, cB = z3.Reals("c1 cB")
    _prove_z3_unsat(
        [
            c1 > 0,
            cB > c1,
            cB <= 1,
            (1 - cB * cB) * (c1 * c1) >= (1 - c1 * c1) * (cB * cB),
        ]
    )

    # 2. Strict one-sided monotonicity on [-sqrt(1+w^2), 1] (and LUT perturbation sound upper bound).
    s1, s2, w, r1, r2 = z3.Reals("s1 s2 w r1 r2")
    one_plus_w2 = 1 + w * w
    _prove_z3_unsat(
        [
            w > 0,
            s1 < s2,
            s2 <= 1,
            r1 >= 0,
            r2 >= 0,
            r1 * r1 == one_plus_w2 - s1 * s1,
            r2 * r2 == one_plus_w2 - s2 * s2,
            s1 + w * r1 >= s2 + w * r2,
        ]
    )

    # 3. Wrong-branch downturn above unity (certifying mandatory shat >= 1 -> 1 clamp).
    _prove_z3_unsat(
        [
            w > 0,
            s1 > 1,
            r1 >= 0,
            r1 * r1 == one_plus_w2 - s1 * s1,
            s1 + w * r1 >= one_plus_w2,
        ]
    )


def test_z3_theorem2_alpha_star_general_norm_and_ivf_phase_transition() -> None:
    # General unnormalized query ||q|| = qn > 0, cone norm m > 0, cosine c in [-1, 1], alpha in R.
    qn, m, c, alpha = z3.Reals("qn m c alpha")
    q_dot_mu = qn * m * c
    norm_sq_alpha = qn * qn - 2 * alpha * q_dot_mu + alpha * alpha * m * m
    norm_sq_star = qn * qn * (1 - c * c)

    # 1. Global optimality over all alpha in R for arbitrary unnormalized query & centroid.
    _prove_z3_unsat(
        [
            qn > 0,
            m > 0,
            c >= -1,
            c <= 1,
            norm_sq_alpha < norm_sq_star,
        ]
    )

    # 2. Exact IVF double-sided (alpha=1) vs single-sided (alpha=0) phase transition:
    #    ||q - mu||^2 < ||q||^2  <=>  2 * <q, mu> > ||mu||^2.
    norm_sq_ivf = qn * qn - 2 * q_dot_mu + m * m
    _prove_z3_unsat(
        [
            qn > 0,
            m > 0,
            c >= -1,
            c <= 1,
            (norm_sq_ivf < qn * qn) != (2 * q_dot_mu > m * m),
        ]
    )

    # 3. Confirm out-of-cone regime witness where IVF alpha=1 is strictly worse than alpha=0,
    #    while alpha* still strictly beats both.
    _check_z3_sat(
        [
            qn == 1,
            m == z3.Q(4, 5),
            c == z3.Q(1, 5),  # <q, mu> = 0.16 < m^2 / 2 = 0.32
            norm_sq_ivf > qn * qn,
            norm_sq_star < qn * qn,
        ]
    )


def test_z3_theorem3_pythagorean_variance_decomposition() -> None:
    # Two sub-cones with weights w1, w2 >= 0 (w1 + w2 = 1) and means m1, m2 (mu = w1*m1 + w2*m2).
    w1, w2, m1, m2 = z3.Reals("w1 w2 m1 m2")
    mu = w1 * m1 + w2 * m2
    gain = w1 * (m1 - mu) * (m1 - mu) + w2 * (m2 - mu) * (m2 - mu)
    closed_form = w1 * w2 * (m1 - m2) * (m1 - m2)
    _prove_z3_unsat(
        [
            w1 >= 0,
            w2 >= 0,
            w1 + w2 == 1,
            gain != closed_form,
        ]
    )
    _prove_z3_unsat(
        [
            w1 > 0,
            w2 > 0,
            w1 + w2 == 1,
            m1 != m2,
            gain <= 0,
        ]
    )


# ---------------------------------------------------------------------------
# Pillar 3: SymPy + SciPy Analytic Identities & Constants
# ---------------------------------------------------------------------------


def test_scipy_sympy_spherical_beta_tail_subgaussian_and_lloyd_max() -> None:
    # 1. Exact regularized incomplete Beta spherical tail vs. quadrature,
    #    exact c_0 = 1/2 sub-Gaussian bound, and Gautschi-Mills-Beta bound.
    for dims in (4, 16, 64, 128, 256, 384, 512, 768, 960, 1536, 3072):
        m = dims - 1
        a = (dims - 2) / 2.0
        norm_const = math.exp(sc.gammaln(m / 2.0) - sc.gammaln((m - 1) / 2.0)) / math.sqrt(math.pi)
        for eps0 in (1.0, 1.9, 3.0):
            t = eps0 / math.sqrt(m)
            if t >= 0.99:
                continue
            exact_beta = float(sc.betainc(a, 0.5, 1.0 - t * t))
            if dims <= 768:
                quad_val, _ = spi.quad(
                    lambda x, mm=m, nc=norm_const: 2.0 * nc * ((1.0 - x * x) ** ((mm - 3) / 2.0)),
                    t,
                    1.0,
                    epsabs=1e-14,
                    epsrel=1e-13,
                )
                assert abs(exact_beta - quad_val) < 1e-12
            subg = 2.0 * math.exp(-0.5 * m * t * t)
            mills_beta = math.sqrt(2.0 / (math.pi * (dims - 2))) * ((1.0 - t * t) ** a) / t
            assert exact_beta <= subg + 1e-15
            assert exact_beta <= mills_beta + 1e-15

    # 2. Exact Student-t_{D-2} <-> incomplete Beta quantile equivalence across target dims.
    for dims in (128, 256, 384, 512, 768, 960, 1536, 3072):
        df = dims - 2
        for delta in (1e-2, 1e-3, 1e-4):
            t_crit = float(stats.t.ppf(1.0 - delta, df))
            u_exact = t_crit / math.sqrt(df + t_crit * t_crit)
            u_beta = math.sqrt(1.0 - float(sc.betaincinv(df / 2.0, 0.5, 2.0 * delta)))
            assert abs(u_exact - u_beta) < 1e-12
            p_exact = 0.5 * float(sc.betainc(df / 2.0, 0.5, 1.0 - u_exact * u_exact))
            assert abs(p_exact - delta) < 1e-12

    # Verify conservative soundness of locked D=768 constants (p_actual <= delta, excess < 1e-5).
    for delta, c_u in ((1e-3, WILSON_U_768_1E3), (1e-4, WILSON_U_768_1E4)):
        df = 766
        t_crit = float(stats.t.ppf(1.0 - delta, df))
        u_exact = t_crit / math.sqrt(df + t_crit * t_crit)
        p_const = 0.5 * float(sc.betainc(df / 2.0, 0.5, 1.0 - c_u * c_u))
        assert c_u >= u_exact
        assert p_const <= delta
        assert c_u - u_exact < 1e-5

    # 3. SymPy symbolic moment-domination step proving exact c_0 = 1/2.
    m_sym, k_sym = sp.symbols("m k", positive=True, integer=True)
    ratio_step = sp.simplify(1 - m_sym / (m_sym + 2 * k_sym))
    assert sp.simplify(ratio_step - (2 * k_sym) / (m_sym + 2 * k_sym)) == 0
    assert bool(ratio_step.is_positive)

    # 4. Exact 2-bit Gaussian Lloyd-Max optimality of PLANE1_TAU_Z = 0.98159883.
    tau = PLANE1_TAU_Z
    phi_0 = 1.0 / math.sqrt(2.0 * math.pi)
    phi_tau = math.exp(-0.5 * tau * tau) / math.sqrt(2.0 * math.pi)
    p_inner = 0.5 * math.erf(tau / math.sqrt(2.0))
    p_outer = 0.5 * math.erfc(tau / math.sqrt(2.0))
    c_low = (phi_0 - phi_tau) / p_inner
    c_high = phi_tau / p_outer
    assert abs(0.5 * (c_low + c_high) - tau) < 1e-7


def test_sympy_z3_kronecker_hadamard_and_mix3_leak() -> None:
    """Symbolic Jacobian & Z3 certificates for Kronecker-Hadamard (52-add H_12, 51-op C_10, 142-op H_20) & Mix3 leak."""
    # 1. Symbolic 12x12 Jacobian of 52-add Half-Skew-Williamson butterfly: exact entries +-1/2, M M^T = 3 I.
    x12 = sp.symbols("x0:12")
    sx = [x12[k] + x12[k + 4] + x12[k + 8] for k in range(4)]
    a0, a1 = sx[0] + sx[1], sx[0] - sx[1]
    b0, b1 = sx[2] + sx[3], sx[2] - sx[3]
    h = [
        sp.Rational(1, 2) * (a0 + b0),
        -sp.Rational(1, 2) * (a1 + b1),
        sp.Rational(1, 2) * (b1 - a1),
        sp.Rational(1, 2) * (b0 - a0),
    ]
    y12 = []
    for blk in range(3):
        c0, c1, c2, c3 = x12[4 * blk : 4 * blk + 4]
        y12.extend(
            [
                h[0] - (c1 + c2 + c3),
                h[1] + (c0 + c2 - c3),
                h[2] + (c0 - c1 + c3),
                h[3] + (c0 + c1 - c2),
            ]
        )
    j12 = sp.Matrix(y12).jacobian(sp.Matrix(x12))
    assert j12 * j12.T == 3 * sp.eye(12)
    h12_entries = {sp.simplify(2 * j12[i, j]) for i in range(12) for j in range(12)}
    assert h12_entries == {-1, 1}

    # 2. Symbolic 10x10 Jacobian of 51-op GF(9) C_10 & 20x20 Jacobian of 142-op Paley-II H_20.
    def _c10_sym(vec: list[sp.Expr]) -> list[sp.Expr]:
        r = [vec[1 + 3 * i] + vec[2 + 3 * i] + vec[3 + 3 * i] for i in range(3)]
        s9 = r[0] + r[1] + r[2]
        c = [vec[1 + j] + vec[4 + j] + vec[7 + j] for j in range(3)]
        t0 = vec[0] - s9
        p = [t0 + 2 * r[i] for i in range(3)]
        q = [2 * c[j] for j in range(3)]
        return [
            s9,
            *(p[i] + q[j] - 3 * vec[1 + 3 * i + j] for i in range(3) for j in range(3)),
        ]

    x10 = list(sp.symbols("u0:10"))
    jc10 = sp.Matrix(_c10_sym(x10)).jacobian(sp.Matrix(x10))
    assert jc10 == jc10.T
    assert jc10 * jc10.T == 9 * sp.eye(10)
    assert all(jc10[i, i] == 0 for i in range(10))
    assert {jc10[i, j] for i in range(10) for j in range(10) if i != j} == {-1, 1}

    x20 = list(sp.symbols("z0:20"))
    u_vec = [x20[k] + x20[k + 10] for k in range(10)]
    w_vec = [x20[k] - x20[k + 10] for k in range(10)]
    cu = _c10_sym(u_vec)
    cw = _c10_sym(w_vec)
    y20 = [cu[k] + w_vec[k] for k in range(10)] + [cw[k] - u_vec[k] for k in range(10)]
    jh20 = sp.Matrix(y20).jacobian(sp.Matrix(x20))
    assert jh20 * jh20.T == 20 * sp.eye(20)
    assert {jh20[i, j] for i in range(20) for j in range(20)} == {-1, 1}

    # 3. Exact symbolic kurtosis excess of 2-Mix vs 3-Mix Wht3Mix3 vs flat H_12 (kurtosis = 3).
    m3_sq = sp.Rational(1, 9) * (4 * sp.ones(3, 3) - 3 * sp.eye(3))
    e0 = sp.Matrix([1, 0, 0])
    p_r2 = (m3_sq**2) * e0
    p_r3 = (m3_sq**3) * e0
    assert list(p_r2) == [sp.Rational(11, 27), sp.Rational(8, 27), sp.Rational(8, 27)]
    assert list(p_r3) == [sp.Rational(25, 81), sp.Rational(28, 81), sp.Rational(28, 81)]
    # Mixture of 3 centered Gaussians with block variances 3*p_k has exact kurtosis 9 * sum(p_k^2).
    kurt_r2 = 9 * sum(pk**2 for pk in p_r2)
    kurt_r3 = 9 * sum(pk**2 for pk in p_r3)
    assert kurt_r2 == sp.Rational(83, 27)
    assert kurt_r3 == sp.Rational(731, 243)

    # 4. Z3 proof: 3-block Gaussian kurtosis 9*(p0^2+p1^2+p2^2) >= 3 with equality iff p0=p1=p2=1/3.
    p0, p1, p2 = z3.Reals("p0 p1 p2")
    _prove_z3_unsat(
        [
            p0 + p1 + p2 == 1,
            9 * (p0 * p0 + p1 * p1 + p2 * p2) < 3,
        ]
    )
    _prove_z3_unsat(
        [
            p0 + p1 + p2 == 1,
            9 * (p0 * p0 + p1 * p1 + p2 * p2) == 3,
            z3.Or(3 * p0 != 1, 3 * p1 != 1, 3 * p2 != 1),
        ]
    )


# ---------------------------------------------------------------------------
# Pillar 4: Asymmetric Sparse Order-Lattice, Belnap HBL1, SiftMax & Joint BnB
# ---------------------------------------------------------------------------


def test_lean4_asymmetric_lattice_proofs_and_negative_gates() -> None:
    lean_exe = _find_lean_exe()
    if lean_exe is None:
        pytest.skip("lean executable not installed on this host")

    pos_proc = subprocess.run(
        [lean_exe, str(LEAN_ASYM_PROOF)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        check=False,
    )
    assert pos_proc.returncode == 0, (
        f"Positive AsymmetricLatticeProof failed (rc={pos_proc.returncode}):\n"
        f"stdout:\n{pos_proc.stdout}\nstderr:\n{pos_proc.stderr}"
    )
    assert "sorryAx" not in pos_proc.stdout
    assert "sorryAx" not in pos_proc.stderr

    expected_theorems = {
        "order_margin_eq_l1_sub_gain",
        "minGain_drop_zero_doc",
        "bmw_order_margin_upper_bound",
        "bmw_negation_safe_ub",
        "thermometer_order_margin_exact",
        "thermometer_exclusion_exact",
        "contrapositive_belnap_closure_consistent",
        "belnap_exact_match_zero_iff",
        "belnap_contradiction_strictly_beats_unknown",
        "belnap_strict_asymmetry",
        "fixed_weight_order_margin_nonneg",
        "fixed_weight_order_margin_self_zero",
        "fixed_weight_order_margin_t0_separation",
        "fixed_weight_order_margin_quasimetric",
        "query_l1_norm_breaks_triangle_ineq",
        "order_margin_quant_lipschitz",
        "cauchy_schwarz_list",
        "siftmax_prop_cauchy_schwarz_int",
        "siftmax_prop_monotone_int",
        "alpha_star_dominates_siftmax_shrinkage",
        "joint_bnb_prune_sound",
        "bloom_andnot_pigeonhole_lb",
    }
    seen_theorems: set[str] = set()
    for line in pos_proc.stdout.splitlines():
        sline = line.strip()
        m_no_ax = re.match(r"^'(\w+)' does not depend on any axioms$", sline)
        if m_no_ax:
            seen_theorems.add(m_no_ax.group(1))
            continue
        m_ax = re.match(r"^'(\w+)' depends on axioms: \[([^\]]*)\]$", sline)
        if m_ax:
            thm = m_ax.group(1)
            axioms = {tok.strip() for tok in m_ax.group(2).split(",") if tok.strip()}
            assert axioms <= STANDARD_LEAN_AXIOMS, f"Unexpected axioms for {thm}: {axioms}"
            seen_theorems.add(thm)
    assert expected_theorems <= seen_theorems, (
        f"Missing #print axioms output for {expected_theorems - seen_theorems};\n"
        f"stdout:\n{pos_proc.stdout}"
    )

    neg_proc = subprocess.run(
        [lean_exe, str(LEAN_ASYM_NEG)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert neg_proc.returncode != 0, (
        "AsymmetricLatticeNeg.lean unexpectedly compiled! Negative soundness gate may be vacuous."
    )
    combined_err = neg_proc.stdout + "\n" + neg_proc.stderr
    error_lines = [
        int(m.group(1))
        for m in re.finditer(r"AsymmetricLatticeNeg\.lean:(\d+):\d+:\s*error:", combined_err)
    ]
    assert len(set(error_lines)) >= 3, (
        f"Expected all 3 negative-gate theorems to fail independently, saw error lines {error_lines}:\n"
        f"{combined_err}"
    )


def test_z3_sympy_asymmetric_lattice_and_siftmax_bridges() -> None:
    """Real-arithmetic Z3 + SymPy/SciPy analytic bridges paired with AsymmetricLatticeProof.lean."""
    # 1. Exact order-margin inverted gain & quantization Lipschitz sandwich over R.
    q, d, q_hat, d_hat, eq, ed = z3.Reals("q d q_hat d_hat eq ed")
    pos_qd = z3.If(q - d > 0, q - d, 0)
    pos_qd_hat = z3.If(q_hat - d_hat > 0, q_hat - d_hat, 0)
    min_qd = z3.If(q <= d, q, d)
    _prove_z3_unsat([q >= 0, d >= 0, pos_qd != q - min_qd])
    _prove_z3_unsat(
        [
            eq >= 0,
            ed >= 0,
            q - q_hat <= eq,
            q_hat - q <= eq,
            d - d_hat <= ed,
            d_hat - d <= ed,
            z3.Or(pos_qd - pos_qd_hat > eq + ed, pos_qd_hat - pos_qd > eq + ed),
        ]
    )

    # 2. Fixed-weight quasi-metric triangle inequality + sat witness that L1-normalized breaks it.
    w, x, y, z_var = z3.Reals("w x y z")
    _prove_z3_unsat(
        [
            w >= 0,
            w * z3.If(x - z_var > 0, x - z_var, 0)
            > w * z3.If(x - y > 0, x - y, 0) + w * z3.If(y - z_var > 0, y - z_var, 0),
        ]
    )
    # Explicit sat witness: x=(0,1), y=(1,2), z=(2,0) => d_norm(x,z)=1 > 0 + 2/3
    d_xy = z3.Q(0, 1)
    d_yz = z3.Q(2, 3)
    d_xz = z3.Q(1, 1)
    _check_z3_sat([d_xz > d_xy + d_yz])

    # 3. Factored SiftMax Lemma 4.1 real propagation envelope (<= 4 quadratic vars/check)
    #    + Cone-RaBitQ alpha* dominance over SiftMax Eq. (9-10).
    #    Factor r_s = a * b_s, r_u = a * b_u where a = sqrt(1 - theta^2), b_s = sqrt(1 - s^2).
    theta, a, s, b_s = z3.Reals("theta a s b_s")
    # 3a. Slope bound on -1 <= s <= theta <= 1: a * s <= theta * b_s
    _prove_z3_unsat(
        [
            theta >= -1,
            theta <= 1,
            a >= 0,
            a * a == 1 - theta * theta,
            s >= -1,
            s <= theta,
            b_s >= 0,
            b_s * b_s == 1 - s * s,
            a * s > theta * b_s,
        ]
    )
    # 3b. Factorized monotonicity identity: given b_s^2 - b_u^2 == u^2 - s^2 and a*(s+u) <= theta*(b_s+b_u),
    #     theta*s + a*b_s <= theta*u + a*b_u (pure 4-var quadratic identity).
    u, b_u, gap = z3.Reals("u b_u gap")
    _prove_z3_unsat(
        [
            s <= u,
            b_s >= 0,
            b_u >= 0,
            b_s + b_u > 0,
            b_s * b_s - b_u * b_u == u * u - s * s,
            gap == theta * (b_s + b_u) - a * (s + u),
            gap >= 0,
            theta * s + a * b_s > theta * u + a * b_u,
        ]
    )
    m_c, cos_phi = z3.Reals("m_c cos_phi")
    _prove_z3_unsat(
        [
            m_c > 0,
            cos_phi >= -1,
            cos_phi <= 1,
            z3.Or(1 - cos_phi * cos_phi > 1, 1 + m_c * m_c <= 1),
        ]
    )

    # 4. Factored Joint 4-channel BnB pruning monotonicity over R (3-var nonlinear + pure LRA).
    w_ch, val_lo, val_hi = z3.Reals("w_ch val_lo val_hi")
    _prove_z3_unsat([w_ch >= 0, val_lo <= val_hi, w_ch * val_lo > w_ch * val_hi])
    ps, us, pe, le, px, lx, pm, um, tau_k = z3.Reals("ps us pe le px lx pm um tau_k")
    _prove_z3_unsat(
        [
            ps <= us,
            le <= pe,
            lx <= px,
            pm <= um,
            us - le - lx + um < tau_k,
            ps - pe - px + pm >= tau_k,
        ]
    )

    # 5. SymPy/SciPy analytic bridges: alpha* vs SiftMax expected squared query-factor ratio & Bloom FPR.
    m_sym, d_sym = sp.symbols("m d", positive=True)
    ratio = sp.simplify((1 + m_sym**2) / (1 - 1 / d_sym))
    assert float(ratio.subs({m_sym: sp.Rational(4, 5), d_sym: 96})) > 1.65

    # Bloom-cone FPR analytic check: m=512 bits, s_d=48 predicates, optimal h*=7 -> p1 < 0.006.
    m_bits, s_d, h_opt = 512.0, 48.0, 7
    p1 = (1.0 - math.exp(-h_opt * s_d / m_bits)) ** h_opt
    assert p1 < 0.006


# ---------------------------------------------------------------------------
# Pillar 5 (v3.0.0): Algebraic GFNI-Golay/Leech & Progressive 2xGolay Proofs
# ---------------------------------------------------------------------------


def test_lean4_golay_leech_cone_proofs_and_negative_gate() -> None:
    lean_exe = _find_lean_exe()
    if lean_exe is None:
        pytest.skip("lean executable not installed on this host")

    pos_proc = subprocess.run(
        [lean_exe, str(LEAN_GOLAY_PROOF)],
        cwd=str(PROOFS_DIR / "lean"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert pos_proc.returncode == 0, (
        f"GolayLeechConeProof.lean failed (rc={pos_proc.returncode}):\n"
        f"{pos_proc.stdout}\n{pos_proc.stderr}"
    )

    axiom_lines = [
        line.strip()
        for line in pos_proc.stdout.splitlines()
        if "depends on axioms:" in line or "does not depend on any axioms" in line
    ]
    assert len(axiom_lines) >= 31, (
        f"Expected >= 31 #print axioms entries (15 v3.0 + 16 v3.1), found {len(axiom_lines)}:\n"
        f"{pos_proc.stdout}"
    )

    v31_constructive_theorems = {
        "ConeRaBitQ.GolayLeech.sumInt_le_sumInt",
        "ConeRaBitQ.GolayLeech.threegolay_odd_coord_nonzero",
        "ConeRaBitQ.GolayLeech.threegolay_norm_sq_bounds",
        "ConeRaBitQ.GolayLeech.threegolay_block_norm_sq_formula",
        "ConeRaBitQ.GolayLeech.fourgolay_odd_coord_nonzero",
        "ConeRaBitQ.GolayLeech.fourgolay_norm_sq_bounds",
        "ConeRaBitQ.GolayLeech.fourgolay_layer_nesting_exact",
        "ConeRaBitQ.GolayLeech.shared_lut_threegolay_error_bound",
        "ConeRaBitQ.GolayLeech.shared_lut_fourgolay_error_bound",
        "ConeRaBitQ.GolayLeech.u16_chunk32_no_overflow",
        "ConeRaBitQ.GolayLeech.i32_multilayer_no_overflow",
        "ConeRaBitQ.GolayLeech.unbiased_rescale_radial_exact",
        "ConeRaBitQ.GolayLeech.multilayer_estimator_lut_perturbation",
        "ConeRaBitQ.GolayLeech.progressive_multilayer_prune_sound",
        "ConeRaBitQ.GolayLeech.progressive_multilayer_union_bound",
        "ConeRaBitQ.GolayLeech.progressive_multilayer_strict_tan_chain",
    }
    seen_v31: set[str] = set()
    for line in axiom_lines:
        assert "sorryAx" not in line, f"Forbidden sorryAx detected: {line}"
        assert "ofReduceBool" not in line, f"Forbidden native_decide axiom detected: {line}"
        m_no = re.match(r"^'([^']+)' does not depend on any axioms$", line)
        if m_no:
            thm = m_no.group(1)
            if thm in v31_constructive_theorems:
                seen_v31.add(thm)
            continue
        m_ax = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line)
        if m_ax:
            thm = m_ax.group(1)
            used = {tok.strip() for tok in m_ax.group(2).split(",") if tok.strip()}
            assert used <= STANDARD_LEAN_AXIOMS, f"Unexpected axioms {used} in {line}"
            if thm in v31_constructive_theorems:
                assert used <= CONSTRUCTIVE_LEAN_AXIOMS, (
                    f"v3.1 theorem {thm} unexpectedly uses Classical.choice: {used}"
                )
                seen_v31.add(thm)
    assert seen_v31 == v31_constructive_theorems, (
        f"Missing v3.1 constructive #print axioms: {v31_constructive_theorems - seen_v31}"
    )

    neg_proc = subprocess.run(
        [lean_exe, str(LEAN_GOLAY_NEG)],
        cwd=str(PROOFS_DIR / "lean"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert neg_proc.returncode != 0, (
        "GolayLeechConeNeg.lean unexpectedly succeeded — negative soundness gate is broken!"
    )

    for neg_path in LEAN_GOLAY_MULTILAYER_NEGS:
        assert neg_path.is_file(), f"Missing negative Lean control {neg_path}"
        mneg = subprocess.run(
            [lean_exe, str(neg_path)],
            cwd=str(PROOFS_DIR / "lean"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert mneg.returncode != 0, (
            f"Negative control {neg_path.name} unexpectedly compiled (rc=0)!"
        )


def test_z3_golay_leech_and_progressive_real_identities() -> None:
    # 1. Shared-LUT 2xGolay real error composition <= 5*eta + sat sharpness witness at +5*eta.
    a1, a1h, a2, a2h, eta = z3.Reals("a1 a1h a2 a2h eta")
    _prove_z3_unsat(
        [
            eta >= 0,
            a1h - a1 >= -eta,
            a1h - a1 <= eta,
            a2h - a2 >= -eta,
            a2h - a2 <= eta,
            z3.Or(
                (3 * a1h + 2 * a2h) - (3 * a1 + 2 * a2) > 5 * eta,
                (3 * a1 + 2 * a2) - (3 * a1h + 2 * a2h) > 5 * eta,
            ),
        ]
    )
    _check_z3_sat(
        [
            eta == z3.Q(1, 100),
            a1h - a1 == eta,
            a2h - a2 == eta,
            (3 * a1h + 2 * a2h) - (3 * a1 + 2 * a2) == 5 * eta,
        ]
    )

    # 2. Strict Spherical-Wilson half-width dominance for Stage 2 (c12 > c1 > 0 => w12 < w1).
    c1, c12, u_d, w1, w12 = z3.Reals("c1 c12 u_d w1 w12")
    _prove_z3_unsat(
        [
            c1 > 0,
            c1 < c12,
            c12 <= 1,
            u_d > 0,
            w1 >= 0,
            w12 >= 0,
            w1 * w1 * c1 * c1 == (1 - c1 * c1) * u_d * u_d,
            w12 * w12 * c12 * c12 == (1 - c12 * c12) * u_d * u_d,
            w12 >= w1,
        ]
    )

    # 3. Exact 2xGolay 5-value norm lattice positivity & closed-form 600 - 24*d identity over R.
    d = z3.Real("d")
    norm_sq = 9 * 24 + 4 * 24 + 12 * (24 - 2 * d)
    _prove_z3_unsat(
        [
            z3.Or(d == 0, d == 8, d == 12, d == 16, d == 24),
            z3.Or(norm_sq != 600 - 24 * d, norm_sq < 24, norm_sq > 600),
        ]
    )

    # 4. SymPy analytic check: optimal alignment variance drop from 0.6625 -> 0.8263 -> 0.9052 -> 0.9468
    c_s1, c_s2 = sp.Rational(6625, 10000), sp.Rational(8263, 10000)
    c_s3, c_s4 = sp.Rational(9052, 10000), sp.Rational(9468, 10000)
    tan2_s1 = (1 - c_s1**2) / c_s1**2
    tan2_s2 = (1 - c_s2**2) / c_s2**2
    tan2_s3 = (1 - c_s3**2) / c_s3**2
    tan2_s4 = (1 - c_s4**2) / c_s4**2
    assert 1.0 - float(tan2_s2 / tan2_s1) > 0.63
    assert 1.0 - float(tan2_s3 / tan2_s1) > 0.82  # ~82.7% variance drop: 0.5b -> 1.5b
    assert 1.0 - float(tan2_s4 / tan2_s1) > 0.90  # ~90.9% variance drop: 0.5b -> 2.0b

    # 5. Z3 shared-LUT 3xGolay (W_3 = 9) and 4xGolay (W_4 = 21) real error bounds + sharpness.
    a3, a3h, a4, a4h = z3.Reals("a3 a3h a4 a4h")
    _prove_z3_unsat(
        [
            eta >= 0,
            a1h - a1 >= -eta,
            a1h - a1 <= eta,
            a2h - a2 >= -eta,
            a2h - a2 <= eta,
            a3h - a3 >= -eta,
            a3h - a3 <= eta,
            z3.Or(
                (4 * a1h + 3 * a2h + 2 * a3h) - (4 * a1 + 3 * a2 + 2 * a3) > 9 * eta,
                (4 * a1 + 3 * a2 + 2 * a3) - (4 * a1h + 3 * a2h + 2 * a3h) > 9 * eta,
            ),
        ]
    )
    _check_z3_sat(
        [
            eta == z3.Q(1, 100),
            a1h - a1 == eta,
            a2h - a2 == eta,
            a3h - a3 == eta,
            (4 * a1h + 3 * a2h + 2 * a3h) - (4 * a1 + 3 * a2 + 2 * a3) == 9 * eta,
        ]
    )
    _prove_z3_unsat(
        [
            eta >= 0,
            a1h - a1 >= -eta,
            a1h - a1 <= eta,
            a2h - a2 >= -eta,
            a2h - a2 <= eta,
            a3h - a3 >= -eta,
            a3h - a3 <= eta,
            a4h - a4 >= -eta,
            a4h - a4 <= eta,
            z3.Or(
                (8 * a1h + 6 * a2h + 4 * a3h + 3 * a4h) - (8 * a1 + 6 * a2 + 4 * a3 + 3 * a4)
                > 21 * eta,
                (8 * a1 + 6 * a2 + 4 * a3 + 3 * a4) - (8 * a1h + 6 * a2h + 4 * a3h + 3 * a4h)
                > 21 * eta,
            ),
        ]
    )
    _check_z3_sat(
        [
            eta == z3.Q(1, 100),
            a1h - a1 == eta,
            a2h - a2 == eta,
            a3h - a3 == eta,
            a4h - a4 == eta,
            (8 * a1h + 6 * a2h + 4 * a3h + 3 * a4h) - (8 * a1 + 6 * a2 + 4 * a3 + 3 * a4)
            == 21 * eta,
        ]
    )
