# Cone-RaBitQ — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Primary Verification:** Run `uv run pytest proofs/ tests/ -q` before committing changes.
- **Lean Kernel Gate (`leanprover/lean4:v4.36.0`):** Run `lean proofs/lean/ConeRaBitQProof.lean`; forbid `sorry`, `admit`, `native_decide`, and custom axioms.
- **Line Endings & Hygiene:** Keep tracked text files LF-only (`\n`) and verify `git diff --check`.
- **Zenodo Archival Safety:** Commit README/docs/SVG polish to `main` only; never mint a new release tag unless shipping a versioned scientific or code release.
- **Machine Index:** See `llms.txt` for epistemic tiers, exact paths, and DOI metadata.
