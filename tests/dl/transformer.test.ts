import { describe, expect, it } from 'vitest';
import {
  initMultiHeadWeights,
  layerComplexity,
  layerNorm,
  multiHeadSelfAttention,
  runDemoSelfAttention,
  scaledDotProductAttention,
  sinusoidalPositionalEncoding,
  varianceScalingStats,
} from '~/dl/transformer';

describe('Module 13 — The Transformer (src/dl/transformer.ts)', () => {
  it('scaled dot-product attention rows sum to 1 and match finite-difference gradients w.r.t. Q', () => {
    const Q = [
      [0.5, -0.3, 0.8, 0.1],
      [-0.2, 0.7, -0.4, 0.9],
      [0.3, 0.2, 0.5, -0.6],
    ];
    const K = [
      [0.4, 0.1, -0.5, 0.7],
      [-0.6, 0.8, 0.2, -0.3],
      [0.9, -0.2, 0.3, 0.5],
    ];
    const V = [
      [1.0, 0.0],
      [0.0, 1.0],
      [0.5, 0.5],
    ];
    const res = scaledDotProductAttention(Q, K, V, { scale: true, causal: false });
    for (const row of res.weights) {
      const s = row.reduce((a, b) => a + b, 0);
      expect(s).toBeCloseTo(1, 10);
    }

    // Numerical gradient check on scalar loss L = sum(output[0]) w.r.t. Q[0][c]
    const dk = Q[0].length;
    const invSqrt = 1 / Math.sqrt(dk);
    const eps = 1e-6;
    // Analytic dL/dQ[0]: let g_j = sum_v V[j][v], a = weights[0], dL/ds_j = a_j (g_j - sum_k a_k g_k)
    const g = V.map((v) => v[0] + v[1]);
    const a = res.weights[0];
    const meanG = a.reduce((acc, aj, j) => acc + aj * g[j], 0);
    for (let c = 0; c < dk; c++) {
      let analytic = 0;
      for (let j = 0; j < K.length; j++) {
        analytic += a[j] * (g[j] - meanG) * K[j][c] * invSqrt;
      }
      const Qp = Q.map((r) => [...r]);
      const Qm = Q.map((r) => [...r]);
      Qp[0][c] += eps;
      Qm[0][c] -= eps;
      const lp = scaledDotProductAttention(Qp, K, V, { scale: true }).output[0].reduce((x, y) => x + y, 0);
      const lm = scaledDotProductAttention(Qm, K, V, { scale: true }).output[0].reduce((x, y) => x + y, 0);
      const numeric = (lp - lm) / (2 * eps);
      expect(Math.abs(analytic - numeric)).toBeLessThan(1e-6);
    }
  });

  it('dividing by sqrt(d_k) keeps dot-product variance near 1 while unscaled variance grows with d_k and collapses entropy', () => {
    const small = varianceScalingStats(4, 8, 80, 2017);
    const large = varianceScalingStats(128, 8, 80, 2017);

    expect(small.scaledVar).toBeGreaterThan(0.5);
    expect(small.scaledVar).toBeLessThan(1.8);
    expect(large.scaledVar).toBeGreaterThan(0.6);
    expect(large.scaledVar).toBeLessThan(1.5);

    // Unscaled variance scales ~ d_k
    expect(large.unscaledVar).toBeGreaterThan(80);
    // Unscaled softmax saturates dramatically compared to scaled softmax at d_k = 128
    expect(large.unscaledEntropy).toBeLessThan(0.4);
    expect(large.scaledEntropy).toBeGreaterThan(1.4);
  });

  it('causal mask zeros strictly upper-triangular weights and enforces exact causal invariance', () => {
    const w = initMultiHeadWeights(8, 2, 42);
    const X = [
      [0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, -0.1],
      [-0.3, 0.8, 0.1, -0.4, 0.2, 0.6, -0.7, 0.5],
      [0.6, 0.1, -0.9, 0.3, 0.4, -0.2, 0.8, -0.3],
      [0.1, -0.5, 0.2, 0.9, -0.1, 0.4, -0.3, 0.7],
    ];
    const base = multiHeadSelfAttention(X, w, { scale: true, causal: true, usePositionalEncoding: true });

    for (const headW of base.headWeights) {
      for (let i = 0; i < X.length; i++) {
        for (let j = i + 1; j < X.length; j++) {
          expect(headW[i][j]).toBe(0);
        }
      }
    }

    // Mutate future token 3 drastically; outputs at positions 0, 1, 2 must be identical
    const Xmut = X.map((r) => [...r]);
    Xmut[3] = [9.5, -8.2, 7.1, -6.3, 5.4, -4.5, 3.6, -2.7];
    const mutated = multiHeadSelfAttention(Xmut, w, { scale: true, causal: true, usePositionalEncoding: true });

    for (let i = 0; i < 3; i++) {
      for (let c = 0; c < 8; c++) {
        expect(Math.abs(base.output[i][c] - mutated.output[i][c])).toBeLessThan(1e-12);
      }
    }
    // Position 3 itself should change
    const diff3 = base.output[3].reduce((acc, v, c) => acc + Math.abs(v - mutated.output[3][c]), 0);
    expect(diff3).toBeGreaterThan(0.1);
  });

  it('self-attention without positional encoding is strictly permutation-equivariant, and PE breaks symmetry', () => {
    const w = initMultiHeadWeights(8, 2, 99);
    const X = [
      [1.0, 0.2, -0.5, 0.3, 0.8, -0.1, 0.4, 0.6],
      [-0.4, 0.9, 0.7, -0.2, 0.1, 0.5, -0.8, 0.2],
      [0.3, -0.6, 0.4, 1.1, -0.7, 0.2, 0.9, -0.5],
    ];
    const perm = [2, 0, 1];
    const Xp = perm.map((idx) => X[idx]);

    const outNoPE = multiHeadSelfAttention(X, w, { scale: true, causal: false, usePositionalEncoding: false }).output;
    const outNoPEPerm = multiHeadSelfAttention(Xp, w, { scale: true, causal: false, usePositionalEncoding: false }).output;

    for (let i = 0; i < perm.length; i++) {
      for (let c = 0; c < 8; c++) {
        expect(Math.abs(outNoPEPerm[i][c] - outNoPE[perm[i]][c])).toBeLessThan(1e-12);
      }
    }

    // With positional encoding enabled, permuting input changes the outputs at matched tokens
    const outPE = multiHeadSelfAttention(X, w, { scale: true, causal: false, usePositionalEncoding: true }).output;
    const outPEPerm = multiHeadSelfAttention(Xp, w, { scale: true, causal: false, usePositionalEncoding: true }).output;
    let totalDiff = 0;
    for (let i = 0; i < perm.length; i++) {
      for (let c = 0; c < 8; c++) {
        totalDiff += Math.abs(outPEPerm[i][c] - outPE[perm[i]][c]);
      }
    }
    expect(totalDiff).toBeGreaterThan(0.1);
  });

  it('sinusoidal positional encodings satisfy translation-invariant dot products PE(pos)·PE(pos+k)', () => {
    const pe = sinusoidalPositionalEncoding(12, 16);
    const dot = (a: number[], b: number[]) => a.reduce((acc, v, i) => acc + v * b[i], 0);
    // Offset k = 3 should yield the exact same dot product regardless of starting pos
    const d03 = dot(pe[0], pe[3]);
    const d25 = dot(pe[2], pe[5]);
    const d710 = dot(pe[7], pe[10]);
    expect(d03).toBeCloseTo(d25, 10);
    expect(d03).toBeCloseTo(d710, 10);
  });

  it('LayerNorm normalizes each token independently to zero mean and unit variance', () => {
    const norm = layerNorm([2, 4, 6, 8], undefined, undefined, 0);
    const mean = norm.reduce((a, b) => a + b, 0) / norm.length;
    const variance = norm.reduce((a, b) => a + (b - mean) ** 2, 0) / norm.length;
    expect(mean).toBeCloseTo(0, 10);
    expect(variance).toBeCloseTo(1, 10);

    const demo = runDemoSelfAttention({ head: 0, scale: true, causal: true, usePE: true, dkDemo: 64 });
    expect(demo.maskedCount).toBe(15);
    expect(layerComplexity(512, 512).selfAttention.maxPath).toBe(1);
    expect(layerComplexity(512, 512).recurrent.maxPath).toBe(512);
  });
});
