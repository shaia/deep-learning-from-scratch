/**
 * Quantitative verification of every mathematical and algorithmic claim in Lesson 5.1 (ResNet):
 *  - BatchNorm 1D forward statistics (zero mean, unit variance, running stats, train vs eval)
 *  - BatchNorm 1D coupled backward vs central finite differences (< 1e-6) and zero-sum gradient property
 *  - Residual block y = x + F(x) forked backward (dx = dF_dx + dy) vs central finite differences (< 1e-6)
 *  - Gradient conditioning & shattering at depth (plain explosion/shattering vs residual highway)
 *  - Deep spirals degradation experiment (depth 16 / 34 layers: plain degrades, residual fits cleanly)
 *  - Option-(A) zero-pad shortcut, Option-(B) 1x1 projection param counts, GAP forward/backward, ResNet-20 count
 */

import { describe, expect, it } from 'vitest';
import { uniform } from '~/dl/perceptron';
import {
  BN_EPS,
  batchNorm1dBackward,
  batchNorm1dForward,
  buildTwins,
  createBnRunningStats,
  createResidualBlock,
  globalAvgPool2dBackward,
  globalAvgPool2dForward,
  gradientCorrelation,
  gradientRatio,
  layerCount,
  makeSpirals,
  packPoints,
  residualBlockBackward,
  residualBlockForward,
  resnetCifarParamCount,
  shortcutParamCount,
  zeroPadShortcutBackward,
  zeroPadShortcutForward,
} from '~/dl/residual';

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function maxAbsDiff(a: Float64Array, b: Float64Array): number {
  let mx = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

function centralDiff(fn: () => number, arr: Float64Array, eps = 1e-6): Float64Array {
  const grad = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const orig = arr[i];
    arr[i] = orig + eps;
    const fp = fn();
    arr[i] = orig - eps;
    const fm = fn();
    arr[i] = orig;
    grad[i] = (fp - fm) / (2 * eps);
  }
  return grad;
}

describe('Module 05 — ResNet & Batch Normalization (src/dl/residual.ts)', () => {
  it('BatchNorm 1D forward produces zero mean & unit variance (when γ=1, β=0) and updates running stats only in train mode', () => {
    const rand = uniform(42);
    const m = 16;
    const C = 4;
    const X = new Float64Array(m * C);
    for (let i = 0; i < X.length; i++) X[i] = 5 * (2 * rand() - 1) + 3;
    const gamma = new Float64Array(C).fill(1);
    const beta = new Float64Array(C);
    const stats = createBnRunningStats(C);

    const { Y, cache } = batchNorm1dForward(X, m, C, gamma, beta, stats, true, 1e-12, 0.1);
    for (let c = 0; c < C; c++) {
      let mean = 0;
      for (let i = 0; i < m; i++) mean += Y[i * C + c];
      mean /= m;
      let v = 0;
      for (let i = 0; i < m; i++) v += (Y[i * C + c] - mean) ** 2;
      v /= m;
      expect(mean).toBeCloseTo(0, 10);
      expect(v).toBeCloseTo(1, 8);
      // Running mean moved 10% toward batch mean from 0
      expect(stats.runningMean[c]).toBeCloseTo(0.1 * cache.mean[c], 12);
      const unbiasedVar = (cache.variance[c] * m) / (m - 1);
      expect(stats.runningVar[c]).toBeCloseTo(0.9 * 1.0 + 0.1 * unbiasedVar, 12);
    }

    // Eval mode uses running stats without mutating them
    const rmBefore = stats.runningMean.slice();
    const rvBefore = stats.runningVar.slice();
    const { Y: Yeval } = batchNorm1dForward(X, m, C, gamma, beta, stats, false, BN_EPS, 0.1);
    expect(maxAbsDiff(stats.runningMean, rmBefore)).toBe(0);
    expect(maxAbsDiff(stats.runningVar, rvBefore)).toBe(0);
    for (let c = 0; c < C; c++) {
      const expected0 = (X[c] - rmBefore[c]) / Math.sqrt(rvBefore[c] + BN_EPS);
      expect(Yeval[c]).toBeCloseTo(expected0, 12);
    }
  });

  it('BatchNorm 1D backward matches central finite differences to < 1e-6 (train and eval) and has zero-sum channel gradients', () => {
    const rand = uniform(105);
    const m = 6;
    const C = 3;
    const X = new Float64Array(m * C);
    const dY = new Float64Array(m * C);
    const gamma = new Float64Array(C);
    const beta = new Float64Array(C);
    for (let i = 0; i < X.length; i++) {
      X[i] = 2 * (2 * rand() - 1) + 0.5;
      dY[i] = 2 * rand() - 1;
    }
    for (let c = 0; c < C; c++) {
      gamma[c] = 0.7 + rand();
      beta[c] = 2 * rand() - 1;
    }

    // Training mode check
    const stats = createBnRunningStats(C);
    const { cache } = batchNorm1dForward(X, m, C, gamma, beta, stats, true);
    const { dX, dGamma, dBeta } = batchNorm1dBackward(dY, gamma, cache, true);

    const lossTrain = () => {
      const tmpStats = createBnRunningStats(C);
      return dot(batchNorm1dForward(X, m, C, gamma, beta, tmpStats, true).Y, dY);
    };
    expect(maxAbsDiff(dX, centralDiff(lossTrain, X))).toBeLessThan(1e-6);
    expect(maxAbsDiff(dGamma, centralDiff(lossTrain, gamma))).toBeLessThan(1e-6);
    expect(maxAbsDiff(dBeta, centralDiff(lossTrain, beta))).toBeLessThan(1e-6);

    // Every channel's training input gradient sums to 0 (shift invariance of BN)
    for (let c = 0; c < C; c++) {
      let sum = 0;
      for (let i = 0; i < m; i++) sum += dX[i * C + c];
      expect(Math.abs(sum)).toBeLessThan(1e-12);
    }

    // Eval mode check
    const { cache: evalCache } = batchNorm1dForward(X, m, C, gamma, beta, stats, false);
    const evalGrads = batchNorm1dBackward(dY, gamma, evalCache, false);
    const lossEval = () => dot(batchNorm1dForward(X, m, C, gamma, beta, stats, false).Y, dY);
    expect(maxAbsDiff(evalGrads.dX, centralDiff(lossEval, X))).toBeLessThan(1e-6);
    expect(maxAbsDiff(evalGrads.dGamma, centralDiff(lossEval, gamma))).toBeLessThan(1e-6);
    expect(maxAbsDiff(evalGrads.dBeta, centralDiff(lossEval, beta))).toBeLessThan(1e-6);
  });

  it('Residual block y = x + F(x) backward matches central finite differences to < 1e-6 and carries the exact +1 shortcut term', () => {
    const rand = uniform(303);
    const m = 5;
    const C = 4;
    const blk = createResidualBlock(C, rand);
    // Perturb gammas/betas away from 1/0 for full coverage
    for (let c = 0; c < C; c++) {
      blk.g1[c] = 0.8 + 0.4 * rand();
      blk.be1[c] = 0.3 * (2 * rand() - 1);
      blk.g2[c] = 0.8 + 0.4 * rand();
      blk.be2[c] = 0.3 * (2 * rand() - 1);
    }
    const X = new Float64Array(m * C);
    const dOut = new Float64Array(m * C);
    for (let i = 0; i < X.length; i++) {
      X[i] = 1.5 * (2 * rand() - 1);
      dOut[i] = 2 * rand() - 1;
    }

    // Pure additive block (postRelu = false): y = x + F(x), dx = dOut + dF_dx
    const opts = { residual: true, batchNorm: true, training: true, postRelu: false };
    const { cache } = residualBlockForward(X, m, blk, opts);
    const grads = residualBlockBackward(dOut, blk, cache, opts);

    // Exact +1 identity highway check: dX === dF_dx + dOut
    for (let j = 0; j < X.length; j++) {
      expect(grads.dSkip[j]).toBe(dOut[j]);
      expect(grads.dX[j]).toBeCloseTo(grads.dF_dx[j] + dOut[j], 12);
    }

    const lossFn = () => {
      const freshBlk = {
        ...blk,
        stats1: createBnRunningStats(C),
        stats2: createBnRunningStats(C),
      };
      return dot(residualBlockForward(X, m, freshBlk, opts).Y, dOut);
    };

    expect(maxAbsDiff(grads.dX, centralDiff(lossFn, X))).toBeLessThan(1e-6);
    expect(maxAbsDiff(grads.dW1, centralDiff(lossFn, blk.W1))).toBeLessThan(1e-6);
    expect(maxAbsDiff(grads.dg1, centralDiff(lossFn, blk.g1))).toBeLessThan(1e-6);
    expect(maxAbsDiff(grads.dbe1, centralDiff(lossFn, blk.be1))).toBeLessThan(1e-6);
    expect(maxAbsDiff(grads.dW2, centralDiff(lossFn, blk.W2))).toBeLessThan(1e-6);
    expect(maxAbsDiff(grads.dg2, centralDiff(lossFn, blk.g2))).toBeLessThan(1e-6);
    expect(maxAbsDiff(grads.dbe2, centralDiff(lossFn, blk.be2))).toBeLessThan(1e-6);

    // Zero-weight limit: when W2 = 0 and be2 = 0, F(x) = 0 so y = x and dx = dOut exactly
    const zeroBlk = createResidualBlock(C, uniform(99));
    zeroBlk.W2.fill(0);
    zeroBlk.be2.fill(0);
    const zFwd = residualBlockForward(X, m, zeroBlk, { residual: true, batchNorm: false, training: true, postRelu: false });
    expect(maxAbsDiff(zFwd.Y, X)).toBe(0);
    const zBwd = residualBlockBackward(dOut, zeroBlk, zFwd.cache, {
      residual: true,
      batchNorm: false,
      training: true,
      postRelu: false,
    });
    expect(maxAbsDiff(zBwd.dX, dOut)).toBe(0);
  });

  it('keeps gradient norms well-conditioned and less shattered at depth where plain networks explode and shatter', () => {
    const pts = makeSpirals(128, 2);
    const { X, labels } = packPoints(pts);

    const { plain, resid } = buildTwins(16, 4, true);
    expect(layerCount(16)).toBe(34);
    plain.computeGrads(X, labels);
    resid.computeGrads(X, labels);

    const ratioPlain = gradientRatio(plain.gradNorms);
    const ratioResid = gradientRatio(resid.gradNorms);
    // Plain 34-layer network with BN explodes gradients toward the input by > 100x; residual stays well-conditioned
    expect(ratioPlain).toBeGreaterThan(100);
    expect(ratioResid).toBeLessThan(30);
    expect(ratioPlain).toBeGreaterThan(ratioResid * 10);

    // Gradient shattering at depth 8 (18 layers): residual preserves higher spatial gradient correlation than plain
    const { plain: plain8, resid: resid8 } = buildTwins(8, 2, true);
    const corrPlain = gradientCorrelation(plain8.inputGradients(160).grads);
    const corrResid = gradientCorrelation(resid8.inputGradients(160).grads);
    expect(corrResid).toBeGreaterThan(corrPlain);
  });

  it('reproduces the degradation problem on 34-layer spirals: residual fits cleanly while plain degrades', () => {
    const pts = makeSpirals(128, 2);
    const { X, labels } = packPoints(pts);

    // At shallow depth (4 blocks = 10 layers), both plain and residual fit cleanly
    const shallow = buildTwins(4, 4, true);
    for (let s = 0; s < 200; s++) {
      shallow.plain.step(X, labels);
      shallow.resid.step(X, labels);
    }
    expect(shallow.plain.acc).toBeGreaterThanOrEqual(0.95);
    expect(shallow.resid.acc).toBeGreaterThanOrEqual(0.95);

    // At deep depth (16 blocks = 34 layers), plain degrades on training data while residual fits 100%
    const deep = buildTwins(16, 4, true);
    for (let s = 0; s < 200; s++) {
      deep.plain.step(X, labels);
      deep.resid.step(X, labels);
    }
    expect(deep.resid.acc).toBeGreaterThanOrEqual(0.99);
    expect(deep.resid.loss).toBeLessThan(0.01);
    expect(deep.plain.acc).toBeLessThan(0.75);
    expect(deep.plain.loss).toBeGreaterThan(deep.resid.loss * 50);
  });

  it('verifies Option-(A) zero-pad shortcut, Option-(B) param count, Global Average Pooling, and ResNet-20 param count', () => {
    // Shortcut parameter counts
    expect(shortcutParamCount(16, 32, 'A')).toBe(0);
    expect(shortcutParamCount(16, 32, 'B', false)).toBe(512);
    expect(shortcutParamCount(16, 32, 'B', true)).toBe(512 + 64);

    // Option-(A) zero-padding shortcut finite-difference check
    const rand = uniform(77);
    const N = 2;
    const cIn = 2;
    const H = 4;
    const W = 4;
    const cOut = 4;
    const stride = 2;
    const X = new Float64Array(N * cIn * H * W);
    for (let i = 0; i < X.length; i++) X[i] = 2 * rand() - 1;
    const Y = zeroPadShortcutForward(X, N, cIn, H, W, cOut, stride);
    expect(Y.length).toBe(N * cOut * 2 * 2);
    const dY = new Float64Array(Y.length);
    for (let i = 0; i < dY.length; i++) dY[i] = 2 * rand() - 1;
    const dX = zeroPadShortcutBackward(dY, N, cIn, H, W, cOut, stride);
    const numDX = centralDiff(() => dot(zeroPadShortcutForward(X, N, cIn, H, W, cOut, stride), dY), X);
    expect(maxAbsDiff(dX, numDX)).toBeLessThan(1e-8);

    // Global Average Pooling 2D finite-difference check
    const gapOut = globalAvgPool2dForward(X, N, cIn, H, W);
    expect(gapOut.length).toBe(N * cIn);
    const dGap = new Float64Array(gapOut.length);
    for (let i = 0; i < dGap.length; i++) dGap[i] = 2 * rand() - 1;
    const dGapX = globalAvgPool2dBackward(dGap, N, cIn, H, W);
    const numDGapX = centralDiff(() => dot(globalAvgPool2dForward(X, N, cIn, H, W), dGap), X);
    expect(maxAbsDiff(dGapX, numDGapX)).toBeLessThan(1e-8);

    // CIFAR-10 ResNet-20 exact parameter count: 20 weight layers, 269,722 total params, 650 head params
    const r20 = resnetCifarParamCount(3);
    expect(r20.layers).toBe(20);
    expect(r20.total).toBe(269722);
    expect(r20.headParams).toBe(650);

    // CIFAR-10 ResNet-56: 56 weight layers
    const r56 = resnetCifarParamCount(9);
    expect(r56.layers).toBe(56);
  });

  it('ToyResNet.clone() isolates all mutable state and continues training identically', () => {
    const pts = makeSpirals(128, 2);
    const { X, labels } = packPoints(pts);
    const { resid } = buildTwins(4, 4, true);
    for (let s = 0; s < 10; s++) resid.step(X, labels);

    const snap = resid.clone();
    const snapLogitsBefore = snap.logitsFor(X, labels.length);
    const origLogitsBefore = resid.logitsFor(X, labels.length);
    expect(maxAbsDiff(snapLogitsBefore, origLogitsBefore)).toBe(0);
    expect(snap.loss).toBe(resid.loss);
    expect(snap.acc).toBe(resid.acc);
    expect(maxAbsDiff(snap.gradNorms, resid.gradNorms)).toBe(0);

    // Stepping the clone must not mutate the original
    for (let s = 0; s < 5; s++) snap.step(X, labels);
    expect(maxAbsDiff(resid.logitsFor(X, labels.length), origLogitsBefore)).toBe(0);
    expect(snap.loss).not.toBe(resid.loss);

    // Stepping the original the same number of times yields bit-for-bit identical state
    for (let s = 0; s < 5; s++) resid.step(X, labels);
    expect(resid.loss).toBe(snap.loss);
    expect(resid.acc).toBe(snap.acc);
    expect(maxAbsDiff(resid.gradNorms, snap.gradNorms)).toBe(0);
    expect(maxAbsDiff(resid.logitsFor(X, labels.length), snap.logitsFor(X, labels.length))).toBe(0);
  });
});
