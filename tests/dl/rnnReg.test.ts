/**
 * Quantitative verification of every mathematical claim in Module 08 (RNN Regularization).
 */

import { describe, expect, it } from 'vitest';
import { uniform } from '~/dl/perceptron';
import {
  invertedDropoutBackward,
  invertedDropoutForward,
  masksCrossed,
  memorySurvival,
  simulateRnnDropoutGrid,
  zarembaCellStep,
} from '~/dl/rnnReg';

describe('Module 08 — RNN Regularization (src/dl/rnnReg.ts)', () => {
  it('counts masks crossed: Zaremba depends only on depth L (L+1), whereas naive grows linearly with time T (L+1+Δt)', () => {
    expect(masksCrossed('zaremba', 2, 10)).toBe(3);
    expect(masksCrossed('zaremba', 2, 100)).toBe(3);
    expect(masksCrossed('naive', 2, 10)).toBe(13);
    expect(masksCrossed('naive', 2, 100)).toBe(103);
    expect(masksCrossed('variational', 2, 100)).toBe(3);
  });

  it('shows naive recurrent dropout erodes memory as (1 - p)^t while Zaremba preserves 100%', () => {
    expect(memorySurvival('zaremba', 0.5, 20)).toBe(1);
    expect(memorySurvival('naive', 0.5, 10)).toBeCloseTo(Math.pow(0.5, 10), 12);
    expect(memorySurvival('naive', 0.5, 20)).toBeLessThan(1e-6);
    expect(memorySurvival('variational', 0.5, 20)).toBeCloseTo(0.5, 12);
  });

  it('preserves expectation E[D(x)] = x under inverted dropout and reduces to identity at eval time', () => {
    const x = Float64Array.of(1.5, -2.0, 0.75, 4.0);
    const p = 0.4;
    const rand = uniform(123);
    const mean = new Float64Array(x.length);
    const trials = 12000;
    for (let t = 0; t < trials; t++) {
      const { out } = invertedDropoutForward(x, p, rand, true);
      for (let i = 0; i < x.length; i++) mean[i] += out[i] / trials;
    }
    for (let i = 0; i < x.length; i++) expect(mean[i]).toBeCloseTo(x[i], 1);

    const evalRes = invertedDropoutForward(x, p, rand, false);
    for (let i = 0; i < x.length; i++) expect(evalRes.out[i]).toBe(x[i]);
  });

  it('matches finite-difference gradients through inverted dropout backward', () => {
    const x = Float64Array.of(0.6, -1.1, 2.3, -0.4);
    const w = Float64Array.of(1.2, -0.5, 0.8, 1.7);
    const rand = uniform(77);
    const { mask } = invertedDropoutForward(x, 0.5, rand, true);
    const loss = (vec: Float64Array) => {
      let s = 0;
      for (let i = 0; i < vec.length; i++) s += w[i] * (vec[i] * mask[i]);
      return s;
    };
    const analytic = invertedDropoutBackward(w, mask);
    const eps = 1e-6;
    for (let i = 0; i < x.length; i++) {
      const xp = new Float64Array(x);
      const xm = new Float64Array(x);
      xp[i] += eps;
      xm[i] -= eps;
      const numeric = (loss(xp) - loss(xm)) / (2 * eps);
      expect(analytic[i]).toBeCloseTo(numeric, 8);
    }
  });

  it('keeps horizontal recurrent state cPrev/hPrev completely unmasked in zarembaCellStep even when verticalMask is zero', () => {
    const D = 2;
    const H = 2;
    const x = Float64Array.of(10, -10);
    const hPrev = Float64Array.of(0.5, -0.5);
    const cPrev = Float64Array.of(2.0, -3.0);
    const W = new Float64Array(4 * H * (D + H));
    const b = new Float64Array(4 * H);
    // Open forget gate strongly (b_f = 5), close input gate (b_i = -5)
    b[0] = -5;
    b[1] = -5;
    b[2] = 5;
    b[3] = 5;
    const zeroVertical = Float64Array.of(0, 0);
    const { c } = zarembaCellStep(x, hPrev, cPrev, W, b, zeroVertical);
    const sig5 = 1 / (1 + Math.exp(-5));
    expect(c[0]).toBeCloseTo(sig5 * cPrev[0], 6);
    expect(c[1]).toBeCloseTo(sig5 * cPrev[1], 6);
  });

  it('reproduces Monte Carlo memory retention matching analytical survival curves across regimes', () => {
    const z = simulateRnnDropoutGrid('zaremba', 0.5, 2, 12, 42, 400);
    const n = simulateRnnDropoutGrid('naive', 0.5, 2, 12, 42, 400);
    const v = simulateRnnDropoutGrid('variational', 0.5, 2, 12, 42, 400);
    expect(z.simulatedRetention[11]).toBe(1);
    expect(n.simulatedRetention[11]).toBeLessThan(0.02);
    expect(v.simulatedRetention[11]).toBeGreaterThan(0.4);
    expect(v.simulatedRetention[11]).toBeLessThan(0.6);
    expect(z.valPerplexity).toBeLessThan(n.valPerplexity);
  });
});
