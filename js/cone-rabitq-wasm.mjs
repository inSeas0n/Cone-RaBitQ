/**
 * Cone-RaBitQ standalone JS / WASM SIMD128 reference implementation.
 *
 * Exports mechanism-first primitives matching the C++20 SIMD core bit-for-bit:
 *   - Spherical-Wilson bounds: computeSphericalQuantileU, sphericalWilsonInterval,
 *     sphericalWilsonUpperBound, sphericalWilsonUpperBoundWithLutError,
 *     computeRabitq1BitTan, recoverUnitResidualNorm, computeTanFromAlignment,
 *     innerProductUpperBound, l2SqLowerBound.
 *   - Cone-axis projection: computeAlphaStarProjection, reconstructInnerProduct,
 *     reconstructL2Sq, ivfDoubleSidedDegrades, pythagoreanSplitGain.
 *   - Rotators: rotateWht3Mix3 (3 * 2^k, bit-exact at D=768), rotatePaddedFht (arbitrary D).
 *   - FastScan LUT6 WASM SIMD128 (unsigned u16 accumulation, overflow-free up to D=4096)
 *     + Progressive 1+1 Bipolar Plane-1 candidate refinement.
 */

export const DEFAULT_ROT_SEED = 0x52425131; // "RBQ1"
export const BLOCK_SIZE = 32;
export const GROUP_DIMS = 4;
export const PLANE1_TAU_Z = 0.98159883;
export const WILSON_DELTA_DEFAULT = 1e-3;
export const WILSON_U_768_1E3 = 0.11134427;
export const WILSON_U_768_1E4 = 0.13381842;

const WASM_PAGE_BYTES = 65536;
const TWO_THIRDS = 2 / 3;

function encodeUleb128(value) {
  const bytes = [];
  let v = value >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    bytes.push(b);
  } while (v !== 0);
  return bytes;
}

function encodeSleb128(value) {
  const bytes = [];
  let v = value | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    bytes.push(b);
  }
  return bytes;
}

function encodeString(str) {
  const utf8 = Buffer.from(str, "utf8");
  return [...encodeUleb128(utf8.length), ...utf8];
}

function encodeSection(id, payload) {
  return [id, ...encodeUleb128(payload.length), ...payload];
}

function simdOp(opcode, ...immediates) {
  return [0xfd, ...encodeUleb128(opcode), ...immediates];
}

// ============================================================================
// Spherical-Wilson Primitives (Theorem 1 & Corollary 1)
// ============================================================================

export function computeSphericalQuantileU(dims, delta = WILSON_DELTA_DEFAULT) {
  const d = Math.max(4, Math.trunc(Number(dims) || 768));
  const p = Number(delta);
  if (!Number.isFinite(p) || p <= 0 || p >= 0.5) {
    return WILSON_U_768_1E3;
  }
  if (d === 768) {
    if (Math.abs(p - 1e-3) <= 1e-9) return WILSON_U_768_1E3;
    if (Math.abs(p - 1e-4) <= 1e-10) return WILSON_U_768_1E4;
  }
  let z;
  if (p < 0.02425) {
    const q = Math.sqrt(-2.0 * Math.log(p));
    const c1 = -7.784894002430293e-3;
    const c2 = -3.223964580411365e-1;
    const c3 = -2.400758277161838;
    const c4 = -2.549732539343734;
    const c5 = 4.374664141464968;
    const c6 = 2.938163982698783;
    const d1 = 7.784695709041462e-3;
    const d2 = 3.224671290700398e-1;
    const d3 = 2.445134137142996;
    const d4 = 3.754408661907416;
    z =
      -((((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
        ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0));
  } else {
    const r = 0.5 - p;
    const r2 = r * r;
    const a1 = -3.969683028665376e1;
    const a2 = 2.209460984245205e2;
    const a3 = -2.759285104469687e2;
    const a4 = 1.38357751867269e2;
    const a5 = -3.066479806614716e1;
    const a6 = 2.506628277459239;
    const b1 = -5.447609879822406e1;
    const b2 = 1.615858368580409e2;
    const b3 = -1.556989798598866e2;
    const b4 = 6.680131188771972e1;
    const b5 = -1.328068155288572e1;
    z =
      ((((((a1 * r2 + a2) * r2 + a3) * r2 + a4) * r2 + a5) * r2 + a6) * r) /
      (((((b1 * r2 + b2) * r2 + b3) * r2 + b4) * r2 + b5) * r2 + 1.0);
  }
  const df = d - 2;
  const z2 = z * z;
  const z3 = z2 * z;
  const z5 = z3 * z2;
  const tCrit = z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df);
  return tCrit / Math.sqrt(df + tCrit * tCrit);
}

export function computeTanFromAlignment(alignmentC) {
  if (!Number.isFinite(alignmentC) || alignmentC <= 1e-6) return 100.0;
  if (alignmentC >= 1.0) return 0.0;
  return Math.sqrt(Math.max(0.0, 1.0 - alignmentC * alignmentC)) / alignmentC;
}

export function computeRabitq1BitTan(resNorm, scale1, dims = 768) {
  if (!(resNorm > 0) || !(scale1 > 0) || !(dims > 0)) return 100.0;
  const c1 = resNorm / (Math.sqrt(dims) * scale1);
  return computeTanFromAlignment(c1);
}

export function recoverUnitResidualNorm(biasXMu, muNormSq) {
  const rSq = 1.0 - 2.0 * biasXMu + muNormSq;
  return rSq > 0.0 ? Math.sqrt(rSq) : 0.0;
}

export function sphericalWilsonInterval(rhoHat, w) {
  if (!Number.isFinite(rhoHat)) return { lower: -1.0, upper: 1.0 };
  if (!Number.isFinite(w) || w <= 0.0) {
    const c = Math.max(-1.0, Math.min(1.0, rhoHat));
    return { lower: c, upper: c };
  }
  const onePlusW2 = 1.0 + w * w;
  const disc = onePlusW2 - rhoHat * rhoHat;
  if (disc <= 0.0) {
    if (rhoHat > 0.0) return { lower: 1.0 / Math.sqrt(onePlusW2), upper: 1.0 };
    return { lower: -1.0, upper: -1.0 / Math.sqrt(onePlusW2) };
  }
  const rad = w * Math.sqrt(disc);
  return {
    lower: Math.max(-1.0, Math.min(1.0, (rhoHat - rad) / onePlusW2)),
    upper: Math.max(-1.0, Math.min(1.0, (rhoHat + rad) / onePlusW2)),
  };
}

export function sphericalWilsonUpperBound(rhoHat, w) {
  if (!Number.isFinite(rhoHat) || !Number.isFinite(w) || w <= 0.0) {
    return Number.isFinite(rhoHat) ? Math.max(-1.0, Math.min(1.0, rhoHat)) : 1.0;
  }
  if (rhoHat >= 1.0) return 1.0;
  const onePlusW2 = 1.0 + w * w;
  const disc = onePlusW2 - rhoHat * rhoHat;
  if (disc <= 0.0) {
    return rhoHat > 0.0 ? 1.0 : -1.0 / Math.sqrt(onePlusW2);
  }
  const ub = (rhoHat + w * Math.sqrt(disc)) / onePlusW2;
  return ub > 1.0 ? 1.0 : ub < -1.0 ? -1.0 : ub;
}

export function sphericalWilsonUpperBoundWithLutError(rhoHatLut, w, etaLut) {
  const safeEta = Number.isFinite(etaLut) && etaLut > 0.0 ? etaLut : 0.0;
  return sphericalWilsonUpperBound(rhoHatLut + safeEta, w);
}

export function innerProductUpperBound(
  estResDotQPerp,
  resNorm,
  qPerpNorm,
  tanTheta,
  uDelta,
  biasTerm,
  etaLutRho = 0.0,
) {
  const denom = resNorm * qPerpNorm;
  if (!(denom > 1e-12) || !Number.isFinite(estResDotQPerp)) return biasTerm;
  const rhoHat = estResDotQPerp / denom;
  const rhoUb = sphericalWilsonUpperBoundWithLutError(rhoHat, tanTheta * uDelta, etaLutRho);
  return denom * rhoUb + biasTerm;
}

export function l2SqLowerBound(
  xNormSq,
  qNormSq,
  alphaStar,
  biasXMu,
  queryBias,
  estResDotQPerp,
  resNorm,
  qPerpNorm,
  tanTheta,
  uDelta,
  etaLutRho = 0.0,
) {
  const biasTerm = alphaStar * biasXMu + queryBias;
  const ipUb = innerProductUpperBound(
    estResDotQPerp,
    resNorm,
    qPerpNorm,
    tanTheta,
    uDelta,
    biasTerm,
    etaLutRho,
  );
  const lb = xNormSq + qNormSq - 2.0 * ipUb;
  return lb > 0.0 ? lb : 0.0;
}

// ============================================================================
// Cone-Axis Projection & Pythagorean Split Gain (Theorems 2 & 3)
// ============================================================================

export function computeAlphaStarProjection(
  queryF32,
  meanVecF32,
  outProj = new Float32Array(Math.min(queryF32?.length ?? 0, meanVecF32?.length ?? 0)),
) {
  const dLen = Math.min(queryF32.length, meanVecF32.length, outProj.length);
  let dotQMu = 0.0;
  let muNormSq = 0.0;
  let qNormSq = 0.0;
  for (let d = 0; d < dLen; d++) {
    const q = Number.isFinite(queryF32[d]) ? queryF32[d] : 0.0;
    const m = Number.isFinite(meanVecF32[d]) ? meanVecF32[d] : 0.0;
    dotQMu += q * m;
    muNormSq += m * m;
    qNormSq += q * q;
  }
  const qNorm = Math.sqrt(qNormSq);
  if (!(muNormSq > 1e-12) || !Number.isFinite(dotQMu) || !Number.isFinite(muNormSq)) {
    for (let d = 0; d < dLen; d++) {
      outProj[d] = Number.isFinite(queryF32[d]) ? queryF32[d] : 0.0;
    }
    return {
      qProj: outProj,
      alphaStar: 0.0,
      queryBias: Number.isFinite(dotQMu) ? dotQMu : 0.0,
      qNorm,
      qPerpNorm: qNorm,
      muNormSq,
      qDotMu: dotQMu,
    };
  }
  const alphaStar = dotQMu / muNormSq;
  let qPerpSq = 0.0;
  for (let d = 0; d < dLen; d++) {
    const q = Number.isFinite(queryF32[d]) ? queryF32[d] : 0.0;
    const m = Number.isFinite(meanVecF32[d]) ? meanVecF32[d] : 0.0;
    const qp = Math.fround(q - alphaStar * m);
    outProj[d] = qp;
    qPerpSq += qp * qp;
  }
  return {
    qProj: outProj,
    alphaStar,
    queryBias: dotQMu - alphaStar * muNormSq,
    qNorm,
    qPerpNorm: Math.sqrt(qPerpSq),
    muNormSq,
    qDotMu: dotQMu,
  };
}

export function reconstructInnerProduct(resDotQProj, alphaStar, biasXMu, queryBias = 0.0) {
  return resDotQProj + alphaStar * biasXMu + queryBias;
}

export function reconstructL2Sq(xNormSq, qNormSq, resDotQProj, alphaStar, biasXMu, queryBias = 0.0) {
  const ip = reconstructInnerProduct(resDotQProj, alphaStar, biasXMu, queryBias);
  const d2 = xNormSq + qNormSq - 2.0 * ip;
  return d2 > 0.0 ? d2 : 0.0;
}

export function factoredAlphaStarBeta(biasXMu, quantizedResDotMu) {
  return biasXMu - quantizedResDotMu;
}

export function factoredResidualDotQPerp(quantizedResDotQ, alphaStar, quantizedResDotMu) {
  return quantizedResDotQ - alphaStar * quantizedResDotMu;
}

export function reconstructFactoredIp(quantizedResDotQ, alphaStar, betaI, queryBias = 0.0) {
  return quantizedResDotQ + alphaStar * betaI + queryBias;
}

export function reconstructFactoredL2Sq(
  xNormSq,
  qNormSq,
  quantizedResDotQ,
  alphaStar,
  betaI,
  queryBias = 0.0,
) {
  const ip = reconstructFactoredIp(quantizedResDotQ, alphaStar, betaI, queryBias);
  const d2 = xNormSq + qNormSq - 2.0 * ip;
  return d2 > 0.0 ? d2 : 0.0;
}

export function ivfDoubleSidedDegrades(qDotMu, muNormSq) {
  return 2.0 * qDotMu < muNormSq;
}

export function pythagoreanSplitGain(weights, subMeans, parentMean) {
  const k = weights.length;
  const dims = parentMean.length;
  if (k === 0 || dims === 0) return 0.0;
  let wSum = 0.0;
  for (let j = 0; j < k; j++) {
    if (Number.isFinite(weights[j]) && weights[j] > 0.0) wSum += weights[j];
  }
  if (!(wSum > 0.0)) return 0.0;
  let gain = 0.0;
  for (let j = 0; j < k; j++) {
    const w = weights[j];
    if (!Number.isFinite(w) || !(w > 0.0)) continue;
    const sub = subMeans[j];
    let sq = 0.0;
    for (let d = 0; d < dims; d++) {
      const diff = sub[d] - parentMean[d];
      sq += diff * diff;
    }
    gain += (w / wSum) * sq;
  }
  return gain;
}

// ============================================================================
// Orthogonal Rotators: WHT3+Mix3 (3 * 2^k) & PaddedFHT (arbitrary D)
// ============================================================================

export function isPowerOfTwo(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

export function nextPowerOfTwo(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

export function isWht3Mix3Dim(dims) {
  return Number.isInteger(dims) && dims >= 6 && dims % 3 === 0 && isPowerOfTwo(dims / 3);
}

export function generateRademacherSigns(count, seed = DEFAULT_ROT_SEED) {
  let s = seed >>> 0;
  const signs = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    s = (s + 0x9e3779b9) >>> 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    z = (z ^ (z >>> 16)) >>> 0;
    signs[i] = z & 1 ? 1.0 : -1.0;
  }
  return signs;
}

const signCache = new Map();
function getCachedSigns(count, seed) {
  const key = `${count}:${seed >>> 0}`;
  let signs = signCache.get(key);
  if (!signs) {
    signs = generateRademacherSigns(count, seed);
    if (signCache.size >= 32) {
      signCache.delete(signCache.keys().next().value);
    }
    signCache.set(key, signs);
  }
  return signs;
}

function fwhtPow2InPlace(buf, offset, n) {
  for (let h = 1; h < n; h <<= 1) {
    const step = h << 1;
    for (let i = 0; i < n; i += step) {
      const base = offset + i;
      for (let j = 0; j < h; j++) {
        const u = buf[base + j];
        const v = buf[base + j + h];
        buf[base + j] = u + v;
        buf[base + j + h] = u - v;
      }
    }
  }
  const invSqrt = 1.0 / Math.sqrt(n);
  for (let i = 0; i < n; i++) {
    buf[offset + i] *= invSqrt;
  }
}

function mix3InPlace(buf, blk) {
  for (let j = 0; j < blk; j++) {
    const a = buf[j];
    const b = buf[j + blk];
    const c = buf[j + 2 * blk];
    const s = TWO_THIRDS * (a + b + c);
    buf[j] = s - a;
    buf[j + blk] = s - b;
    buf[j + 2 * blk] = s - c;
  }
}

export function rotateWht3Mix3(vec, out = new Float64Array(vec.length), seed = DEFAULT_ROT_SEED) {
  const n = vec.length;
  if (!isWht3Mix3Dim(n)) {
    throw new RangeError(`WHT3+Mix3 requires dims = 3 * 2^k, got ${n}.`);
  }
  if (out.length < n) {
    throw new RangeError(`Output buffer length ${out.length} < ${n}.`);
  }
  const blk = n / 3;
  const signs = getCachedSigns(3 * n, seed);
  const scratch = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    scratch[i] = (Number.isFinite(v) ? v : 0.0) * signs[i];
  }
  fwhtPow2InPlace(scratch, 0, blk);
  fwhtPow2InPlace(scratch, blk, blk);
  fwhtPow2InPlace(scratch, 2 * blk, blk);

  for (let i = 0; i < n; i++) scratch[i] *= signs[n + i];
  fwhtPow2InPlace(scratch, 0, blk);
  fwhtPow2InPlace(scratch, blk, blk);
  fwhtPow2InPlace(scratch, 2 * blk, blk);
  mix3InPlace(scratch, blk);

  const s3 = 2 * n;
  for (let i = 0; i < n; i++) scratch[i] *= signs[s3 + i];
  fwhtPow2InPlace(scratch, 0, blk);
  fwhtPow2InPlace(scratch, blk, blk);
  fwhtPow2InPlace(scratch, 2 * blk, blk);
  mix3InPlace(scratch, blk);

  for (let i = 0; i < n; i++) out[i] = scratch[i];
  return out;
}

export function rotatePaddedFht(vec, out = null, seed = DEFAULT_ROT_SEED) {
  const dims = vec.length;
  const n = nextPowerOfTwo(Math.max(4, dims));
  const target = out ?? new Float64Array(n);
  if (target.length < n) {
    throw new RangeError(`Output buffer length ${target.length} < ${n}.`);
  }
  const signs = getCachedSigns(3 * n, seed);
  const scratch = new Float64Array(n);
  for (let i = 0; i < dims; i++) {
    const v = Number(vec[i]);
    scratch[i] = (Number.isFinite(v) ? v : 0.0) * signs[i];
  }
  fwhtPow2InPlace(scratch, 0, n);
  for (let r = 1; r < 3; r++) {
    const off = r * n;
    for (let i = 0; i < n; i++) scratch[i] *= signs[off + i];
    fwhtPow2InPlace(scratch, 0, n);
  }
  for (let i = 0; i < n; i++) target[i] = scratch[i];
  return target;
}

// ============================================================================
// LUT6 Construction & Dimension-General WASM SIMD128 FastScan (<= D=4096)
// ============================================================================

export function buildLut6(qRot, lutOut = null) {
  if (qRot.length % GROUP_DIMS !== 0) {
    throw new RangeError(`buildLut6 requires length multiple of 4, got ${qRot.length}.`);
  }
  const numGroups = qRot.length / GROUP_DIMS;
  const lut = lutOut ?? new Uint8Array(numGroups * 16);
  let hi = 0.0;
  for (let g = 0; g < numGroups; g++) {
    const b = g << 2;
    const a0 = qRot[b];
    const a1 = qRot[b + 1];
    const a2 = qRot[b + 2];
    const a3 = qRot[b + 3];
    const gMax =
      ((a0 < 0 ? -a0 : a0) + (a1 < 0 ? -a1 : a1)) +
      ((a2 < 0 ? -a2 : a2) + (a3 < 0 ? -a3 : a3));
    if (gMax > hi) hi = gMax;
  }
  if (!Number.isFinite(hi) || hi <= 1e-30) {
    lut.fill(0, 0, numGroups * 16);
    return { lut, delta: 0, loTotal: 0, etaLutMax: 0, isZero: true };
  }
  const lo = -hi;
  const delta = (hi - lo) / 63.0;
  const invDelta = 1.0 / delta;
  for (let g = 0; g < numGroups; g++) {
    const qb = g << 2;
    const a = qRot[qb];
    const b = qRot[qb + 1];
    const c = qRot[qb + 2];
    const d = qRot[qb + 3];
    const ab0 = -a - b;
    const ab1 = a - b;
    const ab2 = -a + b;
    const ab3 = a + b;
    const cd0 = -c - d - lo;
    const cd1 = c - d - lo;
    const cd2 = -c + d - lo;
    const cd3 = c + d - lo;
    const lb = g << 4;
    lut[lb] = Math.min(63, Math.max(0, Math.round((ab0 + cd0) * invDelta)));
    lut[lb + 1] = Math.min(63, Math.max(0, Math.round((ab1 + cd0) * invDelta)));
    lut[lb + 2] = Math.min(63, Math.max(0, Math.round((ab2 + cd0) * invDelta)));
    lut[lb + 3] = Math.min(63, Math.max(0, Math.round((ab3 + cd0) * invDelta)));
    lut[lb + 4] = Math.min(63, Math.max(0, Math.round((ab0 + cd1) * invDelta)));
    lut[lb + 5] = Math.min(63, Math.max(0, Math.round((ab1 + cd1) * invDelta)));
    lut[lb + 6] = Math.min(63, Math.max(0, Math.round((ab2 + cd1) * invDelta)));
    lut[lb + 7] = Math.min(63, Math.max(0, Math.round((ab3 + cd1) * invDelta)));
    lut[lb + 8] = Math.min(63, Math.max(0, Math.round((ab0 + cd2) * invDelta)));
    lut[lb + 9] = Math.min(63, Math.max(0, Math.round((ab1 + cd2) * invDelta)));
    lut[lb + 10] = Math.min(63, Math.max(0, Math.round((ab2 + cd2) * invDelta)));
    lut[lb + 11] = Math.min(63, Math.max(0, Math.round((ab3 + cd2) * invDelta)));
    lut[lb + 12] = Math.min(63, Math.max(0, Math.round((ab0 + cd3) * invDelta)));
    lut[lb + 13] = Math.min(63, Math.max(0, Math.round((ab1 + cd3) * invDelta)));
    lut[lb + 14] = Math.min(63, Math.max(0, Math.round((ab2 + cd3) * invDelta)));
    lut[lb + 15] = Math.min(63, Math.max(0, Math.round((ab3 + cd3) * invDelta)));
  }
  return {
    lut,
    delta: Math.fround(delta),
    loTotal: Math.fround(numGroups * lo),
    etaLutMax: Math.fround(0.5 * delta * numGroups),
    isZero: false,
  };
}

/**
 * Build dimension-general WASM SIMD128 module exporting:
 *   0: scoreBlocks(numBlocks, numGroups, blocksPtr, lutPtr, scalesPtr, biasesPtr, outPtr,
 *                  delta, loTotal, queryBias, biasScale) -> void
 *      Requires numGroups % 4 === 0 && numGroups <= 1024 (D <= 4096, unsigned u16 safe!).
 */
function buildFastScanWasmBytes() {
  const I32 = 0x7f;
  const F32 = 0x7d;
  const V128 = 0x7b;

  const typeSec = encodeSection(1, [
    1,
    0x60, 11, I32, I32, I32, I32, I32, I32, I32, F32, F32, F32, F32, 0,
  ]);
  const importSec = encodeSection(2, [
    1, ...encodeString("env"), ...encodeString("memory"), 0x02, 0x00, 0x00,
  ]);
  const funcSec = encodeSection(3, [1, 0]);
  const exportSec = encodeSection(7, [
    1, ...encodeString("scoreBlocks"), 0x00, 0,
  ]);

  // Params: 0=numBlocks, 1=numGroups, 2=blocksPtr, 3=lutPtr, 4=scalesPtr, 5=biasesPtr,
  //         6=outPtr, 7=delta, 8=loTotal, 9=queryBias, 10=biasScale
  // Locals: 11=bPtr(i32), 12=lPtr(i32), 13=endLPtr(i32), 14=blockBytes(i32),
  //         15=vMask0F, 16=vDelta, 17=vLoTotal, 18=vQueryBias, 19=vBiasScale, 20=vZero,
  //         21=accLoL, 22=accLoH, 23=accHiL, 24=accHiH,
  //         25=sumLo, 26=sumHi, 27=vCode, 28=vLut (14 x v128)
  const body = [];
  body.push(2, 4, I32, 14, V128);

  // if (numBlocks <= 0) return;
  body.push(0x20, 0, 0x41, 0, 0x4c, 0x04, 0x40, 0x0f, 0x0b);

  // blockBytes = numGroups << 4; endLPtr = lutPtr + blockBytes
  body.push(0x20, 1, 0x41, 4, 0x74, 0x22, 14);
  body.push(0x20, 3, 0x6a, 0x21, 13);

  // Hoist SIMD constants
  body.push(0x41, 0x0f, ...simdOp(0x0f), 0x21, 15); // vMask0F
  body.push(0x20, 7, ...simdOp(0x13), 0x21, 16);    // vDelta
  body.push(0x20, 8, ...simdOp(0x13), 0x21, 17);    // vLoTotal
  body.push(0x20, 9, ...simdOp(0x13), 0x21, 18);    // vQueryBias
  body.push(0x20, 10, ...simdOp(0x13), 0x21, 19);   // vBiasScale
  body.push(0x41, 0x00, ...simdOp(0x11), 0x21, 20); // vZero

  // Outer block loop
  body.push(0x03, 0x40);
  body.push(0x20, 20, 0x21, 21);
  body.push(0x20, 20, 0x21, 22);
  body.push(0x20, 20, 0x21, 23);
  body.push(0x20, 20, 0x21, 24);
  body.push(0x20, 2, 0x21, 11); // bPtr = blocksPtr
  body.push(0x20, 3, 0x21, 12); // lPtr = lutPtr

  // Inner loop: 4 groups (64 B) per super-group
  body.push(0x03, 0x40);
  for (let g = 0; g < 4; g++) {
    const off = g * 16;
    body.push(0x20, 11, ...simdOp(0x00, 4, ...encodeUleb128(off)), 0x21, 27);
    body.push(0x20, 12, ...simdOp(0x00, 4, ...encodeUleb128(off)), 0x21, 28);
    if (g === 0) {
      body.push(0x20, 28, 0x20, 27, 0x20, 15, ...simdOp(0x4e), ...simdOp(0x0e), 0x21, 25);
      body.push(
        0x20, 28,
        0x20, 27, 0x41, 4, ...simdOp(0x8d), 0x20, 15, ...simdOp(0x4e),
        ...simdOp(0x0e),
        0x21, 26,
      );
    } else {
      body.push(
        0x20, 25,
        0x20, 28, 0x20, 27, 0x20, 15, ...simdOp(0x4e), ...simdOp(0x0e),
        ...simdOp(0x6e),
        0x21, 25,
      );
      body.push(
        0x20, 26,
        0x20, 28,
        0x20, 27, 0x41, 4, ...simdOp(0x8d), 0x20, 15, ...simdOp(0x4e),
        ...simdOp(0x0e),
        ...simdOp(0x6e),
        0x21, 26,
      );
    }
  }
  // Unsigned u8 -> u16 widening into u16x8 accumulators (0x89 / 0x8a = i16x8.extend_low/high_i8x16_u)
  body.push(0x20, 21, 0x20, 25, ...simdOp(0x89), ...simdOp(0x8e), 0x21, 21);
  body.push(0x20, 22, 0x20, 25, ...simdOp(0x8a), ...simdOp(0x8e), 0x21, 22);
  body.push(0x20, 23, 0x20, 26, ...simdOp(0x89), ...simdOp(0x8e), 0x21, 23);
  body.push(0x20, 24, 0x20, 26, ...simdOp(0x8a), ...simdOp(0x8e), 0x21, 24);

  body.push(0x20, 11, 0x41, ...encodeSleb128(64), 0x6a, 0x21, 11);
  body.push(0x20, 12, 0x41, ...encodeSleb128(64), 0x6a, 0x22, 12);
  body.push(0x20, 13, 0x49, 0x0d, 0); // while lPtr < endLPtr
  body.push(0x0b);

  // Epilogue: unsigned u16 -> u32 -> f32 + exact IEEE-754 mul/add
  const accSpecs = [
    [21, 0],
    [22, 32],
    [23, 64],
    [24, 96],
  ];
  for (const [accLocal, baseByteOff] of accSpecs) {
    for (let half = 0; half < 2; half++) {
      const off = baseByteOff + half * 16;
      const extOp = half === 0 ? 0xa9 : 0xaa; // i32x4.extend_low/high_i16x8_u
      body.push(
        0x20, 6, // outPtr
        0x20, 4, ...simdOp(0x00, 4, ...encodeUleb128(off)), // scales
        0x20, 16, // vDelta
        0x20, accLocal, ...simdOp(extOp), ...simdOp(0xfb), // f32x4.convert_i32x4_u
        ...simdOp(0xe6), // vDelta * f
        0x20, 17, // vLoTotal
        ...simdOp(0xe4), // + vLoTotal
        ...simdOp(0xe6), // scales * inner
        0x20, 19, // vBiasScale
        0x20, 5, ...simdOp(0x00, 4, ...encodeUleb128(off)), // biases
        ...simdOp(0xe6), // vBiasScale * biases
        ...simdOp(0xe4), // + docBias
        0x20, 18, // vQueryBias
        ...simdOp(0xe4), // + queryBias
        ...simdOp(0x0b, 4, ...encodeUleb128(off)), // v128.store
      );
    }
  }

  // Advance pointers and decrement numBlocks
  body.push(0x20, 2, 0x20, 14, 0x6a, 0x21, 2); // blocksPtr += blockBytes
  body.push(0x20, 4, 0x41, ...encodeSleb128(128), 0x6a, 0x21, 4);
  body.push(0x20, 5, 0x41, ...encodeSleb128(128), 0x6a, 0x21, 5);
  body.push(0x20, 6, 0x41, ...encodeSleb128(128), 0x6a, 0x21, 6);
  body.push(0x20, 0, 0x41, 1, 0x6b, 0x22, 0, 0x0d, 0);
  body.push(0x0b, 0x0b);

  const codeSec = encodeSection(10, [1, ...encodeUleb128(body.length), ...body]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...exportSec,
    ...codeSec,
  ]);
}

let compiledFastScanModule = null;
try {
  compiledFastScanModule = new WebAssembly.Module(buildFastScanWasmBytes());
} catch {
  compiledFastScanModule = null;
}

export const WASM_SIMD_AVAILABLE = compiledFastScanModule !== null;

export function scoreBlocksScalar(
  numBlocks,
  numGroups,
  blocks,
  lut,
  scales,
  biases,
  out,
  delta,
  loTotal,
  queryBias = 0.0,
  biasScale = 1.0,
) {
  const fDelta = Math.fround(delta);
  const fLoTotal = Math.fround(loTotal);
  const fQueryBias = Math.fround(queryBias);
  const fBiasScale = Math.fround(biasScale);
  const blockBytes = numGroups * 16;
  for (let blk = 0; blk < numBlocks; blk++) {
    const bBase = blk * blockBytes;
    const vBase = blk * BLOCK_SIZE;
    for (let lane = 0; lane < 16; lane++) {
      let sumLo = 0;
      let sumHi = 0;
      for (let g = 0; g < numGroups; g++) {
        const packed = blocks[bBase + (g << 4) + lane];
        const lBase = g << 4;
        sumLo += lut[lBase + (packed & 0x0f)];
        sumHi += lut[lBase + (packed >>> 4)];
      }
      const loIdx = vBase + lane;
      const hiIdx = vBase + 16 + lane;
      const innerLo = Math.fround(Math.fround(fDelta * Math.fround(sumLo)) + fLoTotal);
      const innerHi = Math.fround(Math.fround(fDelta * Math.fround(sumHi)) + fLoTotal);
      const docBiasLo = Math.fround(fBiasScale * biases[loIdx]);
      const docBiasHi = Math.fround(fBiasScale * biases[hiIdx]);
      out[loIdx] = Math.fround(Math.fround(Math.fround(scales[loIdx] * innerLo) + docBiasLo) + fQueryBias);
      out[hiIdx] = Math.fround(Math.fround(Math.fround(scales[hiIdx] * innerHi) + docBiasHi) + fQueryBias);
    }
  }
  return out;
}

export function scoreBlocksWasm(
  numBlocks,
  numGroups,
  blocks,
  lut,
  scales,
  biases,
  delta,
  loTotal,
  queryBias = 0.0,
  biasScale = 1.0,
) {
  const paddedN = numBlocks * BLOCK_SIZE;
  const out = new Float32Array(paddedN);
  if (numBlocks <= 0) return out;
  if (!WASM_SIMD_AVAILABLE || numGroups % 4 !== 0 || numGroups > 1024) {
    return scoreBlocksScalar(
      numBlocks,
      numGroups,
      blocks,
      lut,
      scales,
      biases,
      out,
      delta,
      loTotal,
      queryBias,
      biasScale,
    );
  }
  const blocksBytes = numBlocks * numGroups * 16;
  const lutBytes = numGroups * 16;
  const floatsBytes = paddedN * 4;
  const blocksOff = 0;
  const lutOff = blocksOff + blocksBytes;
  const scalesOff = (lutOff + lutBytes + 15) & ~15;
  const biasesOff = scalesOff + floatsBytes;
  const outOff = biasesOff + floatsBytes;
  const totalBytes = outOff + floatsBytes;

  const pages = Math.max(1, Math.ceil(totalBytes / WASM_PAGE_BYTES));
  const memory = new WebAssembly.Memory({ initial: pages });
  const instance = new WebAssembly.Instance(compiledFastScanModule, { env: { memory } });
  const buf = memory.buffer;
  new Uint8Array(buf, blocksOff, blocksBytes).set(blocks.subarray(0, blocksBytes));
  new Uint8Array(buf, lutOff, lutBytes).set(lut.subarray(0, lutBytes));
  new Float32Array(buf, scalesOff, paddedN).set(scales.subarray(0, paddedN));
  new Float32Array(buf, biasesOff, paddedN).set(biases.subarray(0, paddedN));

  instance.exports.scoreBlocks(
    numBlocks,
    numGroups,
    blocksOff,
    lutOff,
    scalesOff,
    biasesOff,
    outOff,
    Math.fround(delta),
    Math.fround(loTotal),
    Math.fround(queryBias),
    Math.fround(biasScale),
  );
  out.set(new Float32Array(buf, outOff, paddedN));
  return out;
}

export function scorePlane1Candidates(
  candIndices,
  candS1,
  numGroups,
  plane1,
  lut,
  scales1,
  scales2,
  biases,
  delta,
  loTotal,
  queryBias = 0.0,
  biasScale = 1.0,
) {
  const n = candIndices.length;
  const out = new Float32Array(n);
  const fDelta = Math.fround(delta);
  const fLoTotal = Math.fround(loTotal);
  const fQueryBias = Math.fround(queryBias);
  const fBiasScale = Math.fround(biasScale);
  const rowBytes = numGroups >>> 1;
  for (let c = 0; c < n; c++) {
    const idx = candIndices[c];
    const s1 = scales1[idx];
    const s2 = scales2[idx];
    const docBias = Math.fround(fBiasScale * biases[idx]);
    if (s1 === 0 || s2 === 0) {
      out[c] = Math.fround(docBias + fQueryBias);
      continue;
    }
    const pBase = idx * rowBytes;
    let sum1 = 0;
    for (let p = 0; p < rowBytes; p++) {
      const byte = plane1[pBase + p];
      const lBase = p << 5;
      sum1 += lut[lBase + (byte & 0x0f)] + lut[lBase + 16 + (byte >>> 4)];
    }
    const inner1 = Math.fround(Math.fround(fDelta * Math.fround(sum1)) + fLoTotal);
    const inner0 = Math.fround(Math.fround(Math.fround(candS1[c] - fQueryBias) - docBias) / s1);
    const inner2 = Math.fround(Math.fround(2.0 * inner0) + inner1);
    out[c] = Math.fround(Math.fround(Math.fround(s2 * inner2) + docBias) + fQueryBias);
  }
  return out;
}
