import ConeRaBitQProof
import AsymmetricLatticeProof
import GolayLeechConeProof

/-!
# Cone-RaBitQ Umbrella Library (`ConeRaBitQ.lean`)

Single-import umbrella module exporting all three positive Pure-`Init` Lean 4.36.0 proof modules:
- `ConeRaBitQProof` (Theorems 1-3, Corollary 1, Kronecker-Hadamard `H_12`/`C_10`/`H_20` butterflies & `Mix3` leak; 24 audited theorems)
- `AsymmetricLatticeProof` (Asymmetric order-margin, BMW/lazy exclusion, thermometer bit-slices, Belnap `HBL1`, `T_0` quasi-metric, quantization Lipschitz, SiftMax propagation, joint BnB, Bloom pigeonhole; 22 audited theorems)
- `GolayLeechConeProof` (`ConeRaBitQ.GolayLeech`, Theorem 4A-4D: `G_8`/`G_24`/GFNI, Leech Shape-3, `2xGolay` 5-value lattice, zero-padding invariance, shared-LUT bounds, progressive split-slab soundness; 15 audited theorems)

for minimal-import `Challenge.lean` verification and multi-kernel `lean4export` replay.
-/
