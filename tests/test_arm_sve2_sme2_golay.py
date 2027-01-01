"""Verification gate for Cone-RaBitQ ARMv9.3 SVE2 + vqtbl4q + SME2 BMOPA backend & Lean 4.36.0 proofs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = ROOT / "proofs" / "lean"
RECEIPT = ROOT / "results" / "arm_sve2_sme2_tensor_g6.json"


def _find_lean() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    elan_lean = Path.home() / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")
    return str(elan_lean) if elan_lean.is_file() else None


def test_armv9_golay_sme2_lean_positive_and_hard_negative() -> None:
    lean_exe = _find_lean()
    assert lean_exe is not None, "lean executable not found"

    pos = subprocess.run(
        [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", "Armv9GolaySme2Proof.lean"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )
    assert pos.returncode == 0, f"Positive Lean proof failed:\n{pos.stdout}\n{pos.stderr}"
    assert "sorryAx" not in pos.stdout
    assert "bmopa_xnor32_golay24_exact" in pos.stdout

    neg = subprocess.run(
        [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", "Armv9GolaySme2Neg.lean"],
        cwd=LEAN_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    assert neg.returncode != 0, "Hard-negative Armv9GolaySme2Neg.lean MUST fail Lean elaboration"


def test_armv9_golay_backend_detection_header() -> None:
    hdr = (ROOT / "include" / "cone_rabitq" / "golay_leech.hpp").read_text(encoding="utf-8")
    assert "CONE_RABITQ_HAS_ARM_SVE2_SME2" in hdr
    assert 'return "arm_sve2_sme2";' in hdr


def test_armv9_golay_sme2_live_tensor_g6_receipt() -> None:
    assert RECEIPT.is_file(), f"Missing live Tensor G6 parity receipt: {RECEIPT}"
    data = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["cross_arch_parity"]["bext_100k_exact"] is True
    assert data["cross_arch_parity"]["vqtbl4q_100k_exact"] is True
    assert data["cross_arch_parity"]["bmopa_tile256_1536d_exact"] is True
    assert data["cross_arch_parity"]["bmopa_tile16x64_1536d_exact"] is True
    assert data["cross_arch_parity"]["golay4x_tile256_1536d_exact"] is True

    arm = data["fold_tensor_g6"]
    assert arm["arch"] == "aarch64"
    assert arm["online_cores"] >= 4
    assert arm["sme2_cores_verified"] >= 1
    assert arm["sme2_bmopa_active"] is True
    assert arm["bext_mismatches"] == 0
    assert arm["vqtbl4q_mismatches"] == 0
    assert arm["bmopa_tile_mismatches"] == 0
    assert arm["bmopa_tile16x64_mismatches"] == 0
    assert arm["golay4x_tile_mismatches"] == 0
    assert arm["multicore_mismatches"] == 0
    assert arm["bmopa_tile_speedup_vs_scalar"] >= 5.0
    assert arm["bmopa_tile16x64_speedup_vs_scalar"] >= 5.0
    assert arm["golay4x_speedup_vs_scalar"] >= 5.0
    assert arm["multicore_vqtbl4q_neon_mvps"]["tmax"] > arm["multicore_vqtbl4q_neon_mvps"]["t1"]
    het = arm["heterogeneous_fused_pipeline"]
    assert het["prime_sme2_threads"] == 1
    assert het["worker_sve2_neon_threads"] == 6
    assert het["mismatches"] == 0
    assert het["concurrent_bmopa_16x64_gops"] >= 4000.0
    assert het["concurrent_golay4x_gops"] >= 3500.0
    assert het["concurrent_bmopa_workers_fused_bext_vqtbl4q_mvps"] >= 500.0
