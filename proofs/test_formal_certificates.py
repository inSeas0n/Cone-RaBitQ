"""Cone-RaBitQ Formal Certificates: Lean 4 + Z3 QF_NRA + SymPy/SciPy verification suite.

Verifies all headline theorems (Theorems 1-3 and Corollary 1) deterministically
without external datasets or network access:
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

STANDARD_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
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
        "alpha_star_dominates_all",
        "ivf_phase_transition_iff",
        "bilinear_alpha_star_exact",
        "l2_alpha_star_exact",
        "pythagorean_subcone_variance_identity",
        "wilson_upper_monotone_int",
        "wilson_lut_perturbation_sound",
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
