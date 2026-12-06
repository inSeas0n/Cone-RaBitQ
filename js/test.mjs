import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_ROT_SEED,
  WASM_SIMD_AVAILABLE,
  WILSON_U_768_1E3,
  WILSON_U_768_1E4,
  buildLut6,
  computeAlphaStarProjection,
  computeRabitq1BitTan,
  computeSphericalQuantileU,
  factoredAlphaStarBeta,
  factoredResidualDotQPerp,
  isWht3Mix3Dim,
  ivfDoubleSidedDegrades,
  pythagoreanSplitGain,
  reconstructFactoredIp,
  reconstructFactoredL2Sq,
  reconstructInnerProduct,
  reconstructL2Sq,
  recoverUnitResidualNorm,
  rotatePaddedFht,
  rotateWht3Mix3,
  scoreBlocksScalar,
  scoreBlocksWasm,
  sphericalWilsonInterval,
  sphericalWilsonUpperBound,
  sphericalWilsonUpperBoundWithLutError,
} from "./cone-rabitq-wasm.mjs";

function seededVec(dims, seed, normalize = true) {
  let s = seed >>> 0;
  const v = new Float32Array(dims);
  let sq = 0;
  for (let i = 0; i < dims; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const x = (s / 0xffffffff) * 2.0 - 1.0;
    v[i] = x;
    sq += x * x;
  }
  if (normalize && sq > 0) {
    const inv = 1.0 / Math.sqrt(sq);
    for (let i = 0; i < dims; i++) v[i] *= inv;
  }
  return v;
}

test("Spherical-Wilson bounds, unity clamp, and LUT perturbation", () => {
  assert.equal(computeSphericalQuantileU(768, 1e-3), WILSON_U_768_1E3);
  assert.equal(computeSphericalQuantileU(768, 1e-4), WILSON_U_768_1E4);
  assert.equal(sphericalWilsonUpperBound(1.005, 0.15), 1.0);
  const iv = sphericalWilsonInterval(0.35, 0.22);
  assert.ok(iv.lower >= 0.35 - 0.22 - 1e-12);
  assert.ok(iv.upper <= 0.35 + 0.22 + 1e-12);
  assert.ok(iv.upper - iv.lower < 2 * 0.22);
  assert.ok(
    sphericalWilsonUpperBoundWithLutError(0.4, 0.18, 0.02) >
      sphericalWilsonUpperBound(0.4, 0.18),
  );
  const rRec = recoverUnitResidualNorm(0.72, 0.64);
  assert.ok(Math.abs(rRec * rRec - (1.0 - 2.0 * 0.72 + 0.64)) < 1e-12);
  assert.ok(computeRabitq1BitTan(0.5, 0.0225, 768) > 0);
});

test("Cone-axis alpha* projection across unnormalized IP & L2 and Pythagorean split", () => {
  const mu = seededVec(768, 11, true);
  for (let i = 0; i < 768; i++) mu[i] *= 0.8;
  const q = seededVec(768, 22, false);
  const x = seededVec(768, 33, false);
  const proj = computeAlphaStarProjection(q, mu);

  let dotProjMu = 0;
  let resDotProj = 0;
  let bias = 0;
  let exactIp = 0;
  let xSq = 0;
  let qSq = 0;
  let exactL2 = 0;
  for (let i = 0; i < 768; i++) {
    dotProjMu += proj.qProj[i] * mu[i];
    resDotProj += (x[i] - mu[i]) * proj.qProj[i];
    bias += x[i] * mu[i];
    exactIp += x[i] * q[i];
    xSq += x[i] * x[i];
    qSq += q[i] * q[i];
    const d = x[i] - q[i];
    exactL2 += d * d;
  }
  assert.ok(Math.abs(dotProjMu) < 1e-4);
  assert.ok(
    Math.abs(reconstructInnerProduct(resDotProj, proj.alphaStar, bias, proj.queryBias) - exactIp) <
      1e-3,
  );
  assert.ok(
    Math.abs(reconstructL2Sq(xSq, qSq, resDotProj, proj.alphaStar, bias, proj.queryBias) - exactL2) <
      1e-2,
  );
  let resDotQ = 0;
  let resDotMu = 0;
  for (let i = 0; i < 768; i++) {
    resDotQ += (x[i] - mu[i]) * q[i];
    resDotMu += (x[i] - mu[i]) * mu[i];
  }
  const fBeta = factoredAlphaStarBeta(bias, resDotMu);
  assert.ok(Math.abs(factoredResidualDotQPerp(resDotQ, proj.alphaStar, resDotMu) - resDotProj) < 1e-3);
  assert.ok(Math.abs(reconstructFactoredIp(resDotQ, proj.alphaStar, fBeta, proj.queryBias) - exactIp) < 1e-3);
  assert.ok(
    Math.abs(reconstructFactoredL2Sq(xSq, qSq, resDotQ, proj.alphaStar, fBeta, proj.queryBias) - exactL2) <
      1e-2,
  );
  assert.equal(ivfDoubleSidedDegrades(0.16, 0.64), true);
  assert.equal(ivfDoubleSidedDegrades(0.45, 0.64), false);
  assert.ok(
    Math.abs(
      pythagoreanSplitGain(
        [0.5, 0.5],
        [Float32Array.from([1, 0]), Float32Array.from([-1, 0])],
        Float32Array.from([0, 0]),
      ) - 1.0,
    ) < 1e-12,
  );
});

test("Rotators preserve inner products & WASM SIMD128 FastScan is bit-exact up to D=4096", () => {
  assert.equal(WASM_SIMD_AVAILABLE, true);

  for (const dims of [768, 960, 3072, 4096]) {
    const x = seededVec(dims, 100 + dims, true);
    const y = seededVec(dims, 200 + dims, true);
    let exactDot = 0;
    for (let i = 0; i < dims; i++) exactDot += x[i] * y[i];

    const rx = isWht3Mix3Dim(dims) ? rotateWht3Mix3(x, undefined, DEFAULT_ROT_SEED) : rotatePaddedFht(x, null, DEFAULT_ROT_SEED);
    const ry = isWht3Mix3Dim(dims) ? rotateWht3Mix3(y, undefined, DEFAULT_ROT_SEED) : rotatePaddedFht(y, null, DEFAULT_ROT_SEED);
    let rotDot = 0;
    for (let i = 0; i < rx.length; i++) rotDot += rx[i] * ry[i];
    assert.ok(Math.abs(rotDot - exactDot) < 1e-11, `dim=${dims}`);

    const numGroups = rx.length / 4;
    const numBlocks = 2;
    const n = numBlocks * 32;
    const blocks = new Uint8Array(numBlocks * numGroups * 16);
    for (let i = 0; i < blocks.length; i++) blocks[i] = (i * 37 + 13) & 0xff;
    const scales = new Float32Array(n).fill(0.03125);
    const biases = new Float32Array(n).fill(0.25);
    const { lut, delta, loTotal } = buildLut6(ry);

    const ref = scoreBlocksScalar(
      numBlocks,
      numGroups,
      blocks,
      lut,
      scales,
      biases,
      new Float32Array(n),
      delta,
      loTotal,
      0.01,
      0.75,
    );
    const wasm = scoreBlocksWasm(
      numBlocks,
      numGroups,
      blocks,
      lut,
      scales,
      biases,
      delta,
      loTotal,
      0.01,
      0.75,
    );
    for (let i = 0; i < n; i++) {
      assert.equal(wasm[i], ref[i], `mismatch at dim=${dims} idx=${i}`);
    }

    // Explicit unsigned u16 overflow stress at D=4096 (max sum = 64,512 > 32,767).
    if (rx.length === 4096) {
      const maxLut = new Uint8Array(numGroups * 16).fill(63);
      const refMax = scoreBlocksScalar(
        numBlocks,
        numGroups,
        blocks,
        maxLut,
        scales,
        biases,
        new Float32Array(n),
        1.0,
        0.0,
        0.0,
        0.0,
      );
      const wasmMax = scoreBlocksWasm(
        numBlocks,
        numGroups,
        blocks,
        maxLut,
        scales,
        biases,
        1.0,
        0.0,
        0.0,
        0.0,
      );
      for (let i = 0; i < n; i++) {
        assert.equal(wasmMax[i], refMax[i]);
        assert.ok(wasmMax[i] > 0);
      }
    }
  }
});
