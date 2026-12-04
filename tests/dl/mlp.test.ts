/**
 * Quantitative verification of every mathematical and algorithmic claim in Lesson 1.1
 * (MLP + Backpropagation): sigmoid derivative, BCE-through-sigmoid simplification, analytic vs
 * central finite-difference gradients, zero-initialisation symmetry trap, and XOR / two-moons learning.
 */

import { describe, expect, it } from 'vitest';
import {
  accuracy,
  backward,
  bceLoss,
  forward,
  hiddenCoords,
  initMlp,
  initZeroMlp,
  makeMoons,
  makeXor,
  maxRelativeGradError,
  numericalGradients,
  outputDelta,
  runCanonicalXor,
  sgdStepInPlace,
  sigmoid,
  sigmoidDeriv,
} from '~/dl/mlp';

describe('Module 01 — MLP + Backpropagation (src/dl/mlp.ts)', () => {
  it('satisfies the sigmoid derivative identity σ′(z) = σ(z)(1 − σ(z)) and peaks at 1/4', () => {
    const eps = 1e-6;
    for (const z of [-4, -1.5, -0.5, 0, 0.5, 1.5, 4]) {
      const s = sigmoid(z);
      const analytic = sigmoidDeriv(z);
      const numeric = (sigmoid(z + eps) - sigmoid(z - eps)) / (2 * eps);
      expect(analytic).toBeCloseTo(s * (1 - s), 12);
      expect(Math.abs(analytic - numeric)).toBeLessThan(1e-9);
      expect(analytic).toBeLessThanOrEqual(0.25 + 1e-12);
    }
    expect(sigmoidDeriv(0)).toBeCloseTo(0.25, 12);
  });

  it('simplifies binary cross-entropy through sigmoid to δ_2 = ŷ − y', () => {
    const eps = 1e-6;
    for (const y of [0, 1] as const) {
      for (const z of [-2.5, -0.7, 0.0, 0.8, 3.0]) {
        const lossOf = (zv: number) => {
          const a = sigmoid(zv);
          return -(y * Math.log(a) + (1 - y) * Math.log(1 - a));
        };
        const numeric = (lossOf(z + eps) - lossOf(z - eps)) / (2 * eps);
        const analytic = outputDelta(sigmoid(z), y);
        expect(Math.abs(analytic - numeric)).toBeLessThan(1e-8);
      }
    }
  });

  it('matches central finite-difference gradients to < 1e-6 across all four parameter tensors', () => {
    const xorPts = makeXor();
    const pXor = initMlp(5, 11, 1.0);
    const errXor = maxRelativeGradError(backward(pXor, xorPts), numericalGradients(pXor, xorPts, 1e-5));
    expect(errXor.dW1).toBeLessThan(1e-6);
    expect(errXor.db1).toBeLessThan(1e-6);
    expect(errXor.dW2).toBeLessThan(1e-6);
    expect(errXor.db2).toBeLessThan(1e-6);
    expect(errXor.max).toBeLessThan(1e-6);

    const moonPts = makeMoons(7, 25, 0.12);
    const pMoons = initMlp(6, 19, 0.8);
    const errMoons = maxRelativeGradError(backward(pMoons, moonPts), numericalGradients(pMoons, moonPts, 1e-5));
    expect(errMoons.max).toBeLessThan(1e-6);
  });

  it('demonstrates the zero-initialisation symmetry trap: all hidden units stay identical forever', () => {
    const xorPts = makeXor();
    const p = initZeroMlp(4);
    for (let e = 0; e < 400; e++) {
      sgdStepInPlace(p, xorPts, 0.5);
    }
    for (let j = 1; j < 4; j++) {
      expect(p.W1[j][0]).toBeCloseTo(p.W1[0][0], 14);
      expect(p.W1[j][1]).toBeCloseTo(p.W1[0][1], 14);
      expect(p.b1[j]).toBeCloseTo(p.b1[0], 14);
      expect(p.W2[j]).toBeCloseTo(p.W2[0], 14);
    }
    // Identical hidden units collapse to a single degree of freedom and cannot solve XOR
    expect(accuracy(p, xorPts)).toBeLessThan(1);
    // All four XOR points sit along a single diagonal h0 == h1 in hidden space
    for (const c of hiddenCoords(p, xorPts)) {
      expect(c.h0).toBeCloseTo(c.h1, 14);
    }
  });

  it('solves XOR to 100% accuracy and drives BCE loss near zero with random initialisation', () => {
    const xorPts = makeXor();
    const p = initMlp(4, 7, 1.0);
    for (let e = 0; e < 3000; e++) {
      sgdStepInPlace(p, xorPts, 0.8);
    }
    expect(accuracy(p, xorPts)).toBe(1);
    expect(bceLoss(p, xorPts)).toBeLessThan(0.05);

    // Canonical LCG mirror (topics/01-mlp-backprop/c/mlp.c and python/mlp.py)
    const canon = runCanonicalXor(0.5, 20000, 1, 4);
    expect(canon.acc).toBe(1);
    expect(canon.loss).toBeLessThan(0.01);
  });

  it('separates two interleaving half-moons to > 90% accuracy with a bent decision boundary', () => {
    const moonPts = makeMoons(7, 60, 0.12);
    const p = initMlp(8, 7, 1.0);
    const initialLoss = bceLoss(p, moonPts);
    for (let e = 0; e < 2500; e++) {
      sgdStepInPlace(p, moonPts, 1.5);
    }
    expect(bceLoss(p, moonPts)).toBeLessThan(initialLoss * 0.25);
    expect(accuracy(p, moonPts)).toBeGreaterThan(0.95);
    // Forward pass stays strictly within (0, 1)
    const f = forward(p, 0.5, 0.25);
    expect(f.a2).toBeGreaterThan(0);
    expect(f.a2).toBeLessThan(1);
  });
});
