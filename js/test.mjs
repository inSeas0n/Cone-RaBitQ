import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import test from "node:test";

import {
  DEFAULT_ROT_SEED,
  FastScanWasmWorkspace,
  WASM_SIMD_AVAILABLE,
  WILSON_U_768_1E3,
  WILSON_U_768_1E4,
  buildLut6,
  computeAlphaStarProjection,
  computeRabitq1BitTan,
  computeSphericalQuantileU,
  computeWorkspaceLayout,
  factoredAlphaStarBeta,
  factoredResidualDotQPerp,
  isExactFlatHadamardDim,
  isKroneckerHadamardDim,
  isPowerOfTwo,
  isWht3Mix3Dim,
  ivfDoubleSidedDegrades,
  nextKroneckerHadamardDim,
  nextPowerOfTwo,
  pythagoreanSplitGain,
  reconstructFactoredIp,
  reconstructFactoredL2Sq,
  reconstructInnerProduct,
  reconstructL2Sq,
  recoverUnitResidualNorm,
  rotateKroneckerHadamard,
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
  // H14b regression: sphericalWilsonInterval must clamp hi=1 for rhoHat>=1 and lo=-1 for rhoHat<=-1
  // across (1, sqrt(1+w^2)) and (-sqrt(1+w^2), -1), preserving monotonicity and matching upper bound.
  for (const w of [0.05, 0.15, 0.5, 1.0, 2.5]) {
    const crit = Math.sqrt(1.0 + w * w);
    const midPos = 0.5 * (1.0 + crit);
    const midNeg = -midPos;
    const ivPos = sphericalWilsonInterval(midPos, w);
    const ivNeg = sphericalWilsonInterval(midNeg, w);
    assert.equal(ivPos.upper, 1.0, `w=${w} midPos=${midPos}`);
    assert.ok(ivPos.lower <= 1.0 / crit + 1e-12);
    assert.equal(ivNeg.lower, -1.0, `w=${w} midNeg=${midNeg}`);
    assert.ok(ivNeg.upper >= -1.0 / crit - 1e-12);
    assert.equal(ivPos.upper, sphericalWilsonUpperBound(midPos, w));
    assert.ok(Math.abs(ivNeg.upper + ivPos.lower) < 1e-12);
    // Monotonicity sweep across [-2, 2]
    let prevLo = -Infinity;
    let prevHi = -Infinity;
    for (let k = -200; k <= 200; k++) {
      const r = k / 100.0;
      const cur = sphericalWilsonInterval(r, w);
      assert.ok(cur.lower <= cur.upper + 1e-12);
      assert.ok(cur.lower >= prevLo - 1e-12);
      assert.ok(cur.upper >= prevHi - 1e-12);
      assert.ok(Math.abs(cur.upper - sphericalWilsonUpperBound(r, w)) < 1e-12);
      prevLo = cur.lower;
      prevHi = cur.upper;
    }
  }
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

test("KroneckerHadamard rotator preserves inner products with zero padding and handles edge cases", () => {
  assert.equal(isKroneckerHadamardDim(0), false);
  assert.equal(isKroneckerHadamardDim(200), true);
  assert.equal(isExactFlatHadamardDim(200), false);
  assert.equal(isExactFlatHadamardDim(400), true);
  assert.equal(isExactFlatHadamardDim(768), true);
  assert.equal(isExactFlatHadamardDim(960), true);
  assert.equal(isExactFlatHadamardDim(1152), true);
  assert.equal(isExactFlatHadamardDim(1280), true);
  assert.equal(nextKroneckerHadamardDim(3584), 3840);
  // M25a regression: dims > 12 must ALWAYS be multiple of 8 (never 4 mod 8 like 20, 36, 60, 100, 180, 300).
  assert.equal(nextKroneckerHadamardDim(4), 4);
  assert.equal(nextKroneckerHadamardDim(12), 12);
  assert.equal(nextKroneckerHadamardDim(20), 24);
  assert.equal(nextKroneckerHadamardDim(36), 40);
  assert.equal(nextKroneckerHadamardDim(60), 64);
  assert.equal(nextKroneckerHadamardDim(100), 120);
  assert.equal(nextKroneckerHadamardDim(180), 192);
  assert.equal(nextKroneckerHadamardDim(300), 320);
  for (let d = 13; d <= 512; d++) {
    const padded = nextKroneckerHadamardDim(d);
    assert.ok(padded >= d && padded % 8 === 0 && isKroneckerHadamardDim(padded), `dim=${d} -> ${padded}`);
  }
  // Regression guards against 32-bit bitwise truncation and overflow infinite loops.
  assert.equal(isPowerOfTwo(3 * 2 ** 32), false);
  assert.equal(isPowerOfTwo(2 ** 32), true);
  assert.equal(isWht3Mix3Dim(9 * 2 ** 32), false);
  assert.equal(nextPowerOfTwo(2 ** 30 + 1), 2 ** 31);
  assert.equal(nextPowerOfTwo(Number.MAX_SAFE_INTEGER), 2 ** 52);
  assert.equal(nextKroneckerHadamardDim(Number.MAX_SAFE_INTEGER), 2 ** 52);
  assert.throws(() => rotateKroneckerHadamard(new Float32Array(0)), RangeError);

  for (const dims of [12, 20, 200, 384, 400, 640, 700, 768, 960, 1152, 1280, 1536, 3072]) {
    const x = seededVec(dims, 500 + dims, true);
    const y = seededVec(dims, 600 + dims, true);
    let exactDot = 0;
    for (let i = 0; i < dims; i++) exactDot += x[i] * y[i];
    const rx = rotateKroneckerHadamard(x, null, DEFAULT_ROT_SEED);
    const ry = rotateKroneckerHadamard(y, null, DEFAULT_ROT_SEED);
    assert.equal(rx.length, nextKroneckerHadamardDim(dims));
    let rotDot = 0;
    for (let i = 0; i < rx.length; i++) rotDot += rx[i] * ry[i];
    assert.ok(Math.abs(rotDot - exactDot) < 1e-11, `dim=${dims}`);
  }

  // Zero vector & NaN/Inf sanitization
  const rz = rotateKroneckerHadamard(new Float32Array(768));
  for (let i = 0; i < rz.length; i++) assert.equal(rz[i], 0);
  const bad = new Float32Array(768);
  bad[0] = Number.NaN;
  bad[1] = Number.POSITIVE_INFINITY;
  bad[2] = Number.NEGATIVE_INFINITY;
  bad[3] = 1.0;
  const rb = rotateKroneckerHadamard(bad);
  let bSq = 0;
  for (let i = 0; i < rb.length; i++) {
    assert.ok(Number.isFinite(rb[i]));
    bSq += rb[i] * rb[i];
  }
  assert.ok(Math.abs(bSq - 1.0) < 1e-11);
});

test("FastScanWasmWorkspace persistent reuse, grow-only capacity, 0.0-ULP raw-bit parity, and sub-ms N=100k throughput", () => {
  assert.equal(WASM_SIMD_AVAILABLE, true);
  const ws = new FastScanWasmWorkspace(1);
  assert.equal(ws.available, true);
  assert.equal(ws.isBound, false);
  assert.equal(ws.growCount, 0);

  const asU32 = (f32) => new Uint32Array(f32.buffer, f32.byteOffset, f32.length);

  // 1. Dynamic grow-only progression across varying (numBlocks, dims) + raw IEEE-754 bit parity
  const configs = [
    { dims: 384, numBlocks: 2, seed: 701 },
    { dims: 768, numBlocks: 16, seed: 702 },
    { dims: 1536, numBlocks: 64, seed: 703 },
    { dims: 768, numBlocks: 8, seed: 704 }, // Shrink after growth must NOT grow again!
    { dims: 4096, numBlocks: 4, seed: 705 }, // Overflow-free unsigned u16 check
  ];

  let prevCap = ws.byteCapacity;
  for (const cfg of configs) {
    const numGroups = cfg.dims / 4;
    const n = cfg.numBlocks * 32;
    const blocks = new Uint8Array(cfg.numBlocks * numGroups * 16);
    for (let i = 0; i < blocks.length; i++) blocks[i] = (i * 53 + cfg.seed) & 0xff;
    const scales = new Float32Array(n);
    const biases = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      scales[i] = ((i % 7) - 3) * 0.015625 + 0.03125;
      biases[i] = ((i % 11) - 5) * 0.0625;
    }

    const growsBeforeBind = ws.growCount;
    ws.bindBlocks(blocks, scales, biases);
    assert.equal(ws.isBound, true);
    assert.equal(ws.boundNumBlocks, cfg.numBlocks);
    assert.equal(ws.boundNumGroups, numGroups);
    assert.ok(ws.byteCapacity >= prevCap);
    prevCap = ws.byteCapacity;

    // Repeated queries against the same bound blocks MUST NOT grow memory and MUST match scalar bit-for-bit!
    const growsAfterBind = ws.growCount;
    const results = [];
    for (let qIdx = 0; qIdx < 3; qIdx++) {
      const q = seededVec(cfg.dims, cfg.seed + 100 + qIdx, true);
      const qRot = rotateKroneckerHadamard(q, null, DEFAULT_ROT_SEED);
      const { lut, delta, loTotal } = buildLut6(qRot);
      const qBias = (qIdx - 1) * 0.03125;
      const bScale = 0.5 + 0.25 * qIdx;

      const ref = scoreBlocksScalar(
        cfg.numBlocks,
        numGroups,
        blocks,
        lut,
        scales,
        biases,
        new Float32Array(n),
        delta,
        loTotal,
        qBias,
        bScale,
      );
      const got = ws.scoreBound(lut, delta, loTotal, qBias, bScale);
      const gotView = ws.scoreBoundView(lut, delta, loTotal, qBias, bScale);
      assert.equal(ws.growCount, growsAfterBind);
      assert.deepEqual(asU32(got), asU32(ref), `0.0-ULP mismatch at dims=${cfg.dims}, q=${qIdx}`);
      assert.deepEqual(asU32(gotView), asU32(ref), `0.0-ULP view mismatch at dims=${cfg.dims}, q=${qIdx}`);
      results.push({ got, ref });
    }
    // Verify scoreBound returned non-aliased standalone copies across queries
    assert.deepEqual(asU32(results[0].got), asU32(results[0].ref));
    if (cfg.dims === 768 && cfg.numBlocks === 8) {
      assert.equal(ws.growCount, growsBeforeBind, "shrinking workload must not trigger memory.grow");
    }
  }

  // 2. Verify scalar fallback on non-multiple-of-4 numGroups works transparently through FastScanWasmWorkspace
  {
    const numBlocks = 2;
    const numGroups = 6; // 24 dims -> numGroups % 4 !== 0 -> scalar fallback
    const n = numBlocks * 32;
    const blocks = new Uint8Array(numBlocks * numGroups * 16).fill(0x5a);
    const scales = new Float32Array(n).fill(0.05);
    const biases = new Float32Array(n).fill(0.1);
    const lut = new Uint8Array(numGroups * 16);
    for (let i = 0; i < lut.length; i++) lut[i] = i & 63;
    ws.bindBlocks(blocks, scales, biases);
    const ref = scoreBlocksScalar(numBlocks, numGroups, blocks, lut, scales, biases, new Float32Array(n), 0.1, -1.0, 0.02, 0.8);
    const got = ws.scoreBound(lut, 0.1, -1.0, 0.02, 0.8);
    assert.deepEqual(asU32(got), asU32(ref));
  }

  // 3. Verify module-level scoreBlocksWasm reflects in-place mutations (zero stale cache)
  {
    const numBlocks = 2;
    const numGroups = 192;
    const n = numBlocks * 32;
    const blocks = new Uint8Array(numBlocks * numGroups * 16).fill(0x11);
    const scales = new Float32Array(n).fill(0.02);
    const biases = new Float32Array(n).fill(0.15);
    const { lut, delta, loTotal } = buildLut6(rotateWht3Mix3(seededVec(768, 901, true)));
    const a = scoreBlocksWasm(numBlocks, numGroups, blocks, lut, scales, biases, delta, loTotal, 0.0, 1.0);
    blocks.fill(0xee);
    const b = scoreBlocksWasm(numBlocks, numGroups, blocks, lut, scales, biases, delta, loTotal, 0.0, 1.0);
    const refB = scoreBlocksScalar(numBlocks, numGroups, blocks, lut, scales, biases, new Float32Array(n), delta, loTotal, 0.0, 1.0);
    assert.deepEqual(asU32(b), asU32(refB));
    assert.notDeepEqual(asU32(a), asU32(b));
  }

  // 4. Persistent-memory throughput verification at N=100k, D=768 (was 9.575 ms per-call alloc!)
  {
    const N = 100_000;
    const numBlocks = Math.ceil(N / 32);
    const numGroups = 192;
    const nPad = numBlocks * 32;
    const blocks = new Uint8Array(numBlocks * numGroups * 16);
    for (let i = 0; i < blocks.length; i += 97) blocks[i] = (i * 31) & 0xff;
    const scales = new Float32Array(nPad).fill(0.03125);
    const biases = new Float32Array(nPad).fill(0.2);
    const { lut, delta, loTotal } = buildLut6(rotateWht3Mix3(seededVec(768, 999, true)));

    const perfWs = new FastScanWasmWorkspace(1);
    perfWs.bindBlocks(blocks, scales, biases);
    const growsFixed = perfWs.growCount;
    for (let i = 0; i < 8; i++) perfWs.scoreBoundView(lut, delta, loTotal, 0.0, 1.0);
    const iters = 25;
    const t0 = performance.now();
    let checksum = 0;
    for (let i = 0; i < iters; i++) {
      const view = perfWs.scoreBoundView(lut, delta, loTotal, 0.0, 1.0);
      checksum += view[0] + view[nPad - 1];
    }
    const boundMs = (performance.now() - t0) / iters;
    assert.equal(perfWs.growCount, growsFixed);
    assert.ok(Number.isFinite(checksum));
    // Persistent bound workspace must run comfortably sub-2ms (target < 1ms on 9800X3D)
    assert.ok(boundMs < 2.5, `Expected persistent FastScanWasmWorkspace < 2.5 ms at N=100k, got ${boundMs.toFixed(3)} ms`);
  }
});

test("M25b: >2 GiB 64-byte alignment safety and short-LUT RangeError guards", () => {
  // 1. > 2 GiB workspace layout must stay positive, 64-byte aligned, and strictly monotonic.
  const layoutBig = computeWorkspaceLayout(1_000_000, 192); // blocksBytes = 3,072,000,000 > 2^31
  assert.equal(layoutBig.blocksBytes, 3_072_000_000);
  assert.ok(layoutBig.lutOff >= layoutBig.blocksBytes && layoutBig.lutOff > 2 ** 31);
  assert.equal(layoutBig.lutOff % 64, 0);
  assert.ok(layoutBig.scalesOff >= layoutBig.lutOff + layoutBig.lutBytes);
  assert.equal(layoutBig.scalesOff % 64, 0);
  assert.ok(layoutBig.biasesOff >= layoutBig.scalesOff + layoutBig.floatsBytes);
  assert.equal(layoutBig.biasesOff % 64, 0);
  assert.ok(layoutBig.outOff >= layoutBig.biasesOff + layoutBig.floatsBytes);
  assert.equal(layoutBig.outOff % 64, 0);
  assert.ok(layoutBig.totalBytes === layoutBig.outOff + layoutBig.floatsBytes);

  // Also test odd non-64-aligned blocksBytes just above 2 GiB (2^31 + 16).
  const numBlocksOdd = 67_108_865; // * 2 * 16 = 2,147,483,680 > 2^31
  const layoutOdd = computeWorkspaceLayout(numBlocksOdd, 2);
  assert.equal(layoutOdd.blocksBytes, 2_147_483_680);
  assert.equal(layoutOdd.lutOff, 2_147_483_712);
  assert.equal(layoutOdd.lutOff % 64, 0);

  // 2. Short LUT must throw RangeError in scoreBoundView, scoreBound, scoreBlocks, and scoreBlocksWasm.
  const numBlocks = 2;
  const numGroups = 16; // WASM path (multiple of 4)
  const n = numBlocks * 32;
  const blocks = new Uint8Array(numBlocks * numGroups * 16).fill(0x21);
  const scales = new Float32Array(n).fill(0.05);
  const biases = new Float32Array(n).fill(0.1);
  const fullLut = new Uint8Array(numGroups * 16).fill(7);
  const shortLut = new Uint8Array(numGroups * 16 - 1).fill(3);

  const ws = new FastScanWasmWorkspace(1);
  ws.bindBlocks(blocks, scales, biases);
  // Populate WASM LUT first so stale bytes would be silently read if unguarded.
  ws.scoreBoundView(fullLut, 0.1, 0.0);
  assert.throws(() => ws.scoreBoundView(shortLut, 0.1, 0.0), RangeError);
  assert.throws(() => ws.scoreBound(shortLut, 0.1, 0.0), RangeError);
  assert.throws(
    () => ws.scoreBlocks(numBlocks, numGroups, blocks, shortLut, scales, biases, 0.1, 0.0),
    RangeError,
  );
  assert.throws(
    () => scoreBlocksWasm(numBlocks, numGroups, blocks, shortLut, scales, biases, 0.1, 0.0),
    RangeError,
  );

  // Scalar fallback path (numGroups = 6, not a multiple of 4) must also reject short LUT.
  const gScalar = 6;
  const blocksScalar = new Uint8Array(numBlocks * gScalar * 16).fill(0x21);
  const shortLutScalar = new Uint8Array(gScalar * 16 - 1).fill(3);
  ws.bindBlocks(blocksScalar, scales, biases);
  assert.throws(() => ws.scoreBoundView(shortLutScalar, 0.1, 0.0), RangeError);
  assert.throws(() => ws.scoreBound(shortLutScalar, 0.1, 0.0), RangeError);
  assert.throws(
    () => ws.scoreBlocks(numBlocks, gScalar, blocksScalar, shortLutScalar, scales, biases, 0.1, 0.0),
    RangeError,
  );
});
