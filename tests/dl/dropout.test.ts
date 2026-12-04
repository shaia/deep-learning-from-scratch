/**
 * Quantitative verification of every mathematical and algorithmic claim in Lesson 4.1 (AlexNet):
 * inverted dropout expectation & test-mode identity, finite-difference gradient check,
 * strided/padded convolution & overlapping max-pool dimensions and scatter-add backward,
 * ReLU vs tanh deep-chain gradient preservation, LRN forward, and overfitting vs dropout on noisy data.
 */

import { describe, expect, it } from 'vitest';
import { uniform } from '~/dl/perceptron';
import {
  chainGradientFactor,
  convOutSize,
  dropoutBackward,
  dropoutForward,
  lrnPixelForward,
  maxPool2dBackward,
  maxPool2dForward,
  poolOutSize,
  runDropoutExperiment,
} from '~/dl/dropout';

describe('Module 04 — AlexNet & Inverted Dropout (src/dl/dropout.ts)', () => {
  it('preserves expectation E[y] = x in inverted dropout across many seeds and acts as identity in eval mode', () => {
    const x = Float64Array.of(1.5, -2.0, 0.75, 4.2, -0.3);
    const p = 0.4;
    const trials = 20_000;
    const sum = new Float64Array(x.length);
    const rand = uniform(2012);

    for (let t = 0; t < trials; t++) {
      const { out, scale } = dropoutForward(x, p, true, rand);
      expect(scale).toBeCloseTo(1 / (1 - p), 12);
      for (let j = 0; j < x.length; j++) sum[j] += out[j];
    }
    for (let j = 0; j < x.length; j++) {
      expect(sum[j] / trials).toBeCloseTo(x[j], 1);
    }

    // Eval mode is exact identity regardless of p
    const evalRes = dropoutForward(x, 0.5, false, uniform(99));
    expect(evalRes.scale).toBe(1);
    expect(evalRes.kept).toBe(x.length);
    for (let j = 0; j < x.length; j++) {
      expect(evalRes.out[j]).toBe(x[j]);
      expect(evalRes.mask[j]).toBe(1);
    }
  });

  it('matches finite-difference gradients for inverted dropout backward with fixed mask', () => {
    const x = Float64Array.of(0.8, -1.4, 2.3, 0.5, -0.9, 1.7);
    const w = Float64Array.of(1.2, -0.7, 0.4, 2.1, -1.5, 0.6); // upstream linear weights
    const p = 0.5;
    const { mask } = dropoutForward(x, p, true, uniform(77));

    // Loss L(x) = sum_j w_j * (x_j * mask_j), so dL/dy_j = w_j
    const analytic = dropoutBackward(w, mask);
    const eps = 1e-6;
    const evalLoss = (vec: Float64Array) => {
      let s = 0;
      for (let j = 0; j < vec.length; j++) s += w[j] * vec[j] * mask[j];
      return s;
    };

    for (let j = 0; j < x.length; j++) {
      const xp = Float64Array.from(x);
      const xm = Float64Array.from(x);
      xp[j] += eps;
      xm[j] -= eps;
      const numeric = (evalLoss(xp) - evalLoss(xm)) / (2 * eps);
      expect(analytic[j]).toBeCloseTo(numeric, 8);
    }
  });

  it('computes AlexNet conv1 (224->55 with K=11,S=4,P=2 and 227->55 with P=0) and overlapping pool (K=3,S=2) dimensions and scatter-add backward', () => {
    // Classic AlexNet conv1: 224x224 with P=2, K=11, S=4 -> floor((224 + 4 - 11)/4) + 1 = 55
    expect(convOutSize(224, 11, 4, 2)).toBe(55);
    // And the famous 227x227 with P=0, K=11, S=4 -> (227 - 11)/4 + 1 = 55; while 224 with P=0 -> 54
    expect(convOutSize(227, 11, 4, 0)).toBe(55);
    expect(convOutSize(224, 11, 4, 0)).toBe(54);

    // Overlapping max-pool (K=3, S=2): 55 -> 27, 27 -> 13, 13 -> 6
    expect(poolOutSize(55, 3, 2)).toBe(27);
    expect(poolOutSize(27, 3, 2)).toBe(13);
    expect(poolOutSize(13, 3, 2)).toBe(6);

    // Toy AlexNet dimensions from topics/04-alexnet/c/alexnet.c: 10->5 (K=5,S=2,P=2) then pool 3/2 -> 2
    expect(convOutSize(10, 5, 2, 2)).toBe(5);
    expect(poolOutSize(5, 3, 2)).toBe(2);

    // Overlapping pool backward MUST accumulate gradients when one centre cell wins multiple windows
    // 5x5 input whose unique maximum (10.0) sits at (2, 2), which belongs to ALL FOUR 3x3 stride-2 windows!
    const grid = new Float64Array(25);
    grid[2 * 5 + 2] = 10.0;
    const { out, argmax, outH, outW } = maxPool2dForward(grid, 5, 5, 3, 2);
    expect(outH).toBe(2);
    expect(outW).toBe(2);
    expect(Array.from(out)).toEqual([10, 10, 10, 10]);
    const gradOut = Float64Array.of(1.5, 2.0, 0.5, 3.0);
    const dX = maxPool2dBackward(gradOut, argmax, 25);
    expect(dX[2 * 5 + 2]).toBeCloseTo(7.0, 12); // sum of all four windows, NOT overwritten!
  });

  it('shows ReLU preserves unit gradient across 8 layers while saturating tanh collapses it by orders of magnitude', () => {
    const zs = Array(8).fill(2.0);
    const reluGrad = chainGradientFactor('relu', zs);
    const tanhGrad = chainGradientFactor('tanh', zs);
    expect(reluGrad).toBe(1);
    // tanh'(2) = 1 - tanh(2)^2 ≈ 0.07065 -> 0.07065^8 ≈ 6.2e-10
    expect(tanhGrad).toBeLessThan(1e-8);
    expect(reluGrad / tanhGrad).toBeGreaterThan(1e8);
  });

  it('computes AlexNet LRN lateral inhibition accurately', () => {
    // 5 channels, center channel strongly active suppresses neighbours; with k=2, alpha=1e-4, beta=0.75
    const a = Float64Array.of(0, 0, 10, 0, 0);
    const out = lrnPixelForward(a, 5, 1e-4, 0.75, 2);
    const expectedCenter = 10 / Math.pow(2 + 1e-4 * 100, 0.75);
    expect(out[2]).toBeCloseTo(expectedCenter, 10);
    expect(out[0]).toBe(0);
  });

  it('demonstrates memorization at p = 0 and lower validation loss & generalization gap with dropout (p = 0.5)', () => {
    const noDrop = runDropoutExperiment(0.0, 120, 11, 48);
    const withDrop = runDropoutExperiment(0.5, 120, 11, 48);

    const last0 = noDrop.history.at(-1)!;
    const lastD = withDrop.history.at(-1)!;

    // p = 0 memorizes training set (near-zero train loss, 95% train acc) while validation loss explodes
    expect(last0.trainLoss).toBeLessThan(0.12);
    expect(last0.trainAcc).toBeGreaterThanOrEqual(0.95);
    expect(last0.valLoss).toBeGreaterThan(last0.trainLoss + 0.7);

    // Inverted dropout lowers validation loss and shrinks the train-val generalization gap substantially
    expect(lastD.valLoss).toBeLessThan(last0.valLoss * 0.7);
    const gap0 = last0.valLoss - last0.trainLoss;
    const gapD = lastD.valLoss - lastD.trainLoss;
    expect(gapD).toBeLessThan(gap0 * 0.4);
  });
});
