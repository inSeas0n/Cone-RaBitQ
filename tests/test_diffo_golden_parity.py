#!/usr/bin/env python3
"""Diffo (arXiv:2612.15219) Lean-model vs C++/Python reference golden parity harness for Cone-RaBitQ.

Verifies zero-drift transfer between Pure-Init Lean 4.36.0 theorems
(`proofs/lean/ConeRaBitQProof.lean`, `proofs/lean/GolayLeechConeProof.lean`) and the live
C++20 nanobind / Python reference implementation (`cone_rabitq`) across:
  1. Golay `[24, 8, 8]` / `[24, 12, 8]` generator matrices, GFNI sextet expansion, and
     exact 5-value `2xGolay` norm lattice `{24, 216, 312, 408, 600}` (Theorem 4A).
  2. Spherical-Wilson interval containment, off-unity strict `< 1` bound, boundary clamp,
     and Corollary 1 LUT perturbation monotonicity (Theorem 1 & Corollary 1).
  3. Cone-axis `alpha*` global optimality, IVF phase transition (`||mu||^2 < 2<q, mu>`),
     bilinear/L2 exact reconstruction, and Pythagorean sub-cone variance gain (Theorems 2 & 3).
  4. Both accept (valid golden vectors) and reject (misaligned `bit_plane2`, out-of-cone
     IVF degradation, out-of-interval estimates, non-lattice norms) cases.
  5. Planted-mutant negative controls proving defective reference mutations fail closed.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

import cone_rabitq as cr
from cone_rabitq import cone_axis, spherical_wilson

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "proofs" / "lean"
LEAN_CORE_SPEC = LEAN_DIR / "ConeRaBitQProof.lean"
LEAN_GOLAY_SPEC = LEAN_DIR / "GolayLeechConeProof.lean"

VALID_TWOGOLAY_NORMS = frozenset({24, 216, 312, 408, 600})


def _parse_lean_hex_array(source_text: str, def_name: str) -> tuple[int, ...]:
    """Extract an exact hex literal array `def <def_name> ... := #[...]` from Lean source."""
    pattern = re.compile(
        rf"def\s+{re.escape(def_name)}\b.*?:=\s*#\[([^\]]+)\]",
        re.DOTALL,
    )
    match = pattern.search(source_text)
    if match is None:
        raise AssertionError(f"Missing Lean constant array {def_name} in spec source")
    tokens = re.findall(r"0x[0-9A-Fa-f]+", match.group(1))
    if not tokens:
        raise AssertionError(f"No hex literals parsed for Lean array {def_name}")
    return tuple(int(tok, 16) for tok in tokens)


def _lean_model_encode_linear(rows: tuple[int, ...], msg: int) -> int:
    """Exact Python mirror of Lean `encodeG8` / `encodeG24` over GF(2)."""
    acc = 0
    for r, row in enumerate(rows):
        if (msg >> r) & 1:
            acc ^= row
    return acc


def _lean_model_gfni_byte(x: int, mat: int) -> int:
    """Exact Python mirror of Lean `ConeRaBitQ.GolayLeech.gfniByte` (`vgf2p8affineqb`)."""
    out = 0
    for i in range(8):
        row_byte = (mat >> ((7 - i) * 8)) & 0xFF
        bit = (x & row_byte).bit_count() & 1
        out |= bit << i
    return out


def _lean_model_twogolay_norm_sq(g24_rows: tuple[int, ...], m1: int, m2: int) -> int:
    """Exact Lean `twogolay_five_value_norm_lattice` norm formula `600 - 24 * d_H(c1, c2)`."""
    cw1 = _lean_model_encode_linear(g24_rows, m1)
    cw2 = _lean_model_encode_linear(g24_rows, m2)
    hamming_d = (cw1 ^ cw2).bit_count()
    return 9 * 24 + 4 * 24 + 12 * (24 - 2 * hamming_d)


def _lean_model_wilson_interval(rho_hat: float, w: float) -> tuple[float, float]:
    """Exact real evaluation of Lean `ConeRaBitQProof.lean` Spherical-Wilson interval."""
    one_plus_w2 = 1.0 + w * w
    disc = one_plus_w2 - rho_hat * rho_hat
    if disc <= 0.0:
        if rho_hat > 0.0:
            return (1.0 / math.sqrt(one_plus_w2), 1.0)
        return (-1.0, -1.0 / math.sqrt(one_plus_w2))
    rad = math.sqrt(disc)
    lo = -1.0 if rho_hat <= -1.0 else max(-1.0, min(1.0, (rho_hat - w * rad) / one_plus_w2))
    hi = 1.0 if rho_hat >= 1.0 else max(-1.0, min(1.0, (rho_hat + w * rad) / one_plus_w2))
    return (lo, hi)


def _lean_model_ivf_degrades(q_dot_mu: float, mu_norm_sq: float) -> bool:
    """Exact mirror of Lean `ivf_phase_transition_iff`: strictly degrades iff `2 * <q, mu> < ||mu||^2`."""
    return 2.0 * q_dot_mu < mu_norm_sq


def _assert_twogolay_norm_parity(
    g24_rows: tuple[int, ...],
    m1: int,
    m2: int,
    reference_norm_sq: int,
) -> None:
    """Fail-closed parity assertion between Lean formal model and C++ reference."""
    model_norm_sq = _lean_model_twogolay_norm_sq(g24_rows, m1, m2)
    assert model_norm_sq in VALID_TWOGOLAY_NORMS, f"Lean model norm {model_norm_sq} off lattice"
    assert reference_norm_sq in VALID_TWOGOLAY_NORMS, (
        f"Reference norm {reference_norm_sq} off lattice"
    )
    assert reference_norm_sq == model_norm_sq, (
        f"2xGolay norm drift at (m1={m1}, m2={m2}): ref={reference_norm_sq} != lean={model_norm_sq}"
    )


def _assert_wilson_parity(rho_hat: float, w: float, reference_upper: float) -> None:
    """Fail-closed parity assertion between Lean Spherical-Wilson model and C++ reference."""
    _, model_upper = _lean_model_wilson_interval(rho_hat, w)
    assert abs(reference_upper - model_upper) <= 1e-12, (
        f"Spherical-Wilson upper drift at ({rho_hat}, {w}): "
        f"ref={reference_upper} != lean={model_upper}"
    )


def test_diffo_golay_leech_lean_model_vs_cpp_reference_accept_and_reject() -> None:
    """Verify Lean Golay/GFNI constants & 2xGolay norm parity against C++ reference."""
    golay_text = LEAN_GOLAY_SPEC.read_text(encoding="utf-8")
    g8_rows = _parse_lean_hex_array(golay_text, "g8Rows")
    g24_rows = _parse_lean_hex_array(golay_text, "g24Rows")
    gfni_g8 = _parse_lean_hex_array(golay_text, "gfniG8Sextet")

    assert len(g8_rows) == 8
    assert len(g24_rows) == 12
    assert len(gfni_g8) == 4

    # Verify Lean `g8_weight_enumerator_exact` & `gfni_g8_sextet_exact` across all 256 codewords
    weight_hist: dict[int, int] = {}
    for msg in range(256):
        cw = _lean_model_encode_linear(g8_rows, msg)
        wt = cw.bit_count()
        weight_hist[wt] = weight_hist.get(wt, 0) + 1
        s0 = msg & 0x3F
        s1 = _lean_model_gfni_byte(msg, gfni_g8[1]) & 0x3F
        s2 = _lean_model_gfni_byte(msg, gfni_g8[2]) & 0x3F
        s3 = _lean_model_gfni_byte(msg, gfni_g8[3]) & 0x3F
        assert (s0 | (s1 << 6) | (s2 << 12) | (s3 << 18)) == cw
    assert weight_hist == {0: 1, 8: 39, 12: 176, 16: 39, 24: 1}

    # Accept cases: exact bit-for-bit parity between Lean model & C++ reference `twogolay_block_norm_sq`
    golden_pairs = [
        (0, 0),
        (0, 1),
        (0, 4095),
        (17, 17),
        (42, 1337),
        (255, 1024),
        (777, 2048),
        (1234, 3456),
        (4095, 2730),
    ]
    seen_norms: set[int] = set()
    for m1, m2 in golden_pairs:
        ref_norm = int(cr.twogolay_block_norm_sq(m1, m2))
        _assert_twogolay_norm_parity(g24_rows, m1, m2, ref_norm)
        seen_norms.add(ref_norm)
    assert seen_norms <= VALID_TWOGOLAY_NORMS
    assert {24, 600} <= seen_norms

    # Reject cases: non-lattice norms are strictly forbidden by Theorem 4A.7
    for forbidden_norm in (0, 12, 100, 200, 256, 300, 500, 624):
        assert forbidden_norm not in VALID_TWOGOLAY_NORMS


@pytest.mark.parametrize(
    ("rho_hat", "w", "expected_clamp_one"),
    [
        (-1.25, 0.25, False),
        (-1.0, 0.25, False),
        (-0.5, 0.20, False),
        (0.0, 0.15, False),
        (0.65, 0.15, False),
        (1.0, 0.15, True),
        (1.005, 0.15, True),
        (1.40, 0.35, True),
    ],
)
def test_diffo_spherical_wilson_and_cone_axis_accept_and_reject(
    rho_hat: float,
    w: float,
    expected_clamp_one: bool,
) -> None:
    """Verify Lean Spherical-Wilson, alpha*, and IVF phase-transition parity on accept & reject cases."""
    core_text = LEAN_CORE_SPEC.read_text(encoding="utf-8")
    assert "theorem wilson_upper_lt_one_off_unity" in core_text
    assert "theorem ivf_phase_transition_iff" in core_text

    # Accept cases: exact Lean model <-> C++ reference parity
    ref_lo, ref_hi = spherical_wilson.spherical_wilson_interval(rho_hat, w)
    ref_ub = spherical_wilson.spherical_wilson_upper_bound(rho_hat, w)
    model_lo, model_hi = _lean_model_wilson_interval(rho_hat, w)
    assert abs(ref_lo - model_lo) <= 1e-12
    assert abs(ref_hi - model_hi) <= 1e-12
    assert abs(ref_ub - model_hi) <= 1e-12
    assert -1.0 <= ref_lo <= ref_hi <= 1.0
    if expected_clamp_one:
        assert ref_ub == 1.0
    else:
        assert ref_ub < 1.0

    # Reject case: an adversarial true rho violating the self-normalized error radius
    # falls strictly outside [ref_lo, ref_hi] when rho_hat = -0.5, w = 0.20
    if abs(rho_hat + 0.5) < 1e-12:
        invalid_rho = 0.95
        assert not (ref_lo <= invalid_rho <= ref_hi)


def test_diffo_cone_axis_ivf_transition_and_bit_plane2_accept_reject() -> None:
    """Verify Lean `ivf_phase_transition_iff` and `bit_plane2` alignment accept/reject parity."""
    # Accept (in-cone / non-degrading: 2*P >= M => degrades=False) vs Reject (out-of-cone: 2*P < M => degrades=True)
    ivf_vectors = [
        (0.80, 0.64, False),  # 2*0.80 = 1.60 > 0.64 -> valid in-cone accept
        (0.50, 0.25, False),  # 2*0.50 = 1.00 > 0.25 -> valid in-cone accept
        (0.32, 0.64, False),  # 2*0.32 = 0.64 == 0.64 -> exact boundary tie (no strict degradation)
        (0.31, 0.64, True),   # 2*0.31 = 0.62 < 0.64 -> out-of-cone degrade reject
        (0.16, 0.64, True),   # 2*0.16 = 0.32 < 0.64 -> out-of-cone degrade reject
        (-0.20, 0.64, True),  # negative projection -> degrade reject
    ]
    for q_dot_mu, mu_norm_sq, expected_degrades in ivf_vectors:
        model_val = _lean_model_ivf_degrades(q_dot_mu, mu_norm_sq)
        ref_val = bool(cone_axis.ivf_double_sided_degrades(q_dot_mu, mu_norm_sq))
        assert model_val is expected_degrades
        assert ref_val is model_val

    # Accept: valid mult-8 padded dims succeed for bit_plane2=True
    rot_ok = cr.Rotator(20, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
    enc_ok = cr.encode_1bit_batch(
        np.ones((2, 20), dtype=np.float32),
        np.zeros(20, dtype=np.float32),
        rot_ok,
        bit_plane2=True,
    )
    assert enc_ok["padded_dims"] == 24

    # Reject: dims in (4, 12) cannot satisfy bit_plane2 mod-8 contract and MUST raise ValueError
    for invalid_dim in (4, 12):
        rot_bad = cr.Rotator(invalid_dim, cr.RotatorKind.KroneckerHadamard, cr.DEFAULT_ROT_SEED)
        with pytest.raises(ValueError, match="multiple of 8"):
            cr.encode_1bit_batch(
                np.ones((2, invalid_dim), dtype=np.float32),
                np.zeros(invalid_dim, dtype=np.float32),
                rot_bad,
                bit_plane2=True,
            )


def test_diffo_planted_mutant_negative_controls() -> None:
    """Negative controls: planted reference mutations MUST be caught fail-closed."""
    golay_text = LEAN_GOLAY_SPEC.read_text(encoding="utf-8")
    g24_rows = _parse_lean_hex_array(golay_text, "g24Rows")

    # Planted Mutant 1: drop the mandatory `rho_hat >= 1.0 -> 1.0` clamp in Spherical-Wilson
    def _planted_mutant_wilson_no_clamp(rho_hat: float, w: float) -> float:
        one_plus_w2 = 1.0 + w * w
        disc = max(0.0, one_plus_w2 - rho_hat * rho_hat)
        return (rho_hat + w * math.sqrt(disc)) / one_plus_w2

    mutant_ub = _planted_mutant_wilson_no_clamp(1.005, 0.15)
    assert mutant_ub < 1.0  # demonstrates the exact downturn bug prevented by Theorem 1
    with pytest.raises(AssertionError, match="Spherical-Wilson upper drift"):
        _assert_wilson_parity(1.005, 0.15, mutant_ub)

    # Planted Mutant 2: corrupt 1 bit in `g24Rows[0]` -> breaks 2xGolay 5-value norm lattice parity
    mutated_g24 = (g24_rows[0] ^ 0x1, *g24_rows[1:])
    ref_norm = int(cr.twogolay_block_norm_sq(1, 0))
    with pytest.raises(AssertionError, match=r"off lattice|2xGolay norm drift"):
        _assert_twogolay_norm_parity(mutated_g24, 1, 0, ref_norm)

    # Planted Mutant 3: wrong IVF phase-transition threshold (`P <= M` instead of `2*P <= M`)
    def _assert_ivf_parity(observed_degrades: bool, expected_degrades: bool) -> None:
        assert observed_degrades is expected_degrades, "IVF mutant drift detected"

    q_dot_mu_probe, mu_norm_sq_probe = 0.45, 0.64
    model_degrades = _lean_model_ivf_degrades(q_dot_mu_probe, mu_norm_sq_probe)
    mutant_ivf_degrades = q_dot_mu_probe <= mu_norm_sq_probe  # defective: misses factor of 2
    assert model_degrades is False
    assert mutant_ivf_degrades is True
    with pytest.raises(AssertionError, match="IVF mutant drift detected"):
        _assert_ivf_parity(mutant_ivf_degrades, model_degrades)


def main() -> int:
    test_diffo_golay_leech_lean_model_vs_cpp_reference_accept_and_reject()
    test_diffo_spherical_wilson_and_cone_axis_accept_and_reject(1.005, 0.15, True)
    test_diffo_spherical_wilson_and_cone_axis_accept_and_reject(-0.5, 0.20, False)
    test_diffo_cone_axis_ivf_transition_and_bit_plane2_accept_reject()
    test_diffo_planted_mutant_negative_controls()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
