/**
 * Quantitative verification of every mathematical and algorithmic claim made in Lesson 2.1
 * (Making deep nets trainable): activations & slopes, Xavier vs He variance propagation,
 * optimizer dynamics on 2D surfaces, exact Adam bias correction, and L2 weight decay.
 */

import { describe, expect, it } from 'vitest';
import {
  SURFACES,
  adamStep,
  l2Penalty,
  relu,
  reluDeriv,
  runRace,
  sgdL2Step,
  sigmoid,
  sigmoidDeriv,
  simulateVariancePropagation,
  tanhAct,
  tanhDeriv,
  weightNormSq,
} from '~/dl/toolkit';

describe('Module 02 — Making deep nets trainable (src/dl/toolkit.ts)', () => {
  it('satisfies exact activation derivative bounds: sigmoid <= 0.25, tanh <= 1, ReLU = 1 for z > 0', () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 12);
    expect(sigmoidDeriv(0)).toBeCloseTo(0.25, 12);
    expect(tanhAct(0)).toBeCloseTo(0, 12);
    expect(tanhDeriv(0)).toBeCloseTo(1, 12);

    for (let z = -10; z <= 10; z += 0.25) {
      expect(sigmoidDeriv(z)).toBeLessThanOrEqual(0.25 + 1e-15);
      expect(sigmoidDeriv(z)).toBeGreaterThan(0);
      expect(tanhDeriv(z)).toBeLessThanOrEqual(1 + 1e-15);
      expect(tanhDeriv(z)).toBeGreaterThan(0);
    }

    // Saturation in the tails
    expect(sigmoidDeriv(6)).toBeLessThan(0.003);
    expect(tanhDeriv(4)).toBeLessThan(0.002);

    // ReLU unit slope on positive side, zero on non-positive side
    expect(relu(3.5)).toBe(3.5);
    expect(relu(-3.5)).toBe(0);
    expect(reluDeriv(0.001)).toBe(1);
    expect(reluDeriv(100)).toBe(1);
    expect(reluDeriv(0)).toBe(0);
    expect(reluDeriv(-5)).toBe(0);

    // 10-layer sigmoid worst-case attenuation: (1/4)^10 = 2^-20 < 1e-6
    expect(Math.pow(sigmoidDeriv(0), 10)).toBeCloseTo(1 / 1_048_576, 12);
  });

  it('preserves forward second moment ~1 across 10 ReLU layers under He init while Xavier shrinks by ~(1/2)^L', () => {
    const depth = 10;
    const width = 128;

    const he = simulateVariancePropagation({ depth, width, activation: 'relu', init: 'he', batchSize: 128, seed: 7 });
    const xavier = simulateVariancePropagation({ depth, width, activation: 'relu', init: 'xavier', batchSize: 128, seed: 7 });
    const small = simulateVariancePropagation({ depth, width, activation: 'relu', init: 'small', batchSize: 128, seed: 7 });
    const naive = simulateVariancePropagation({ depth, width, activation: 'relu', init: 'naive', batchSize: 128, seed: 7 });

    // He init keeps E[a^2] near 1 all the way to layer 10 (half of ReLU units zeroed, compensated by 2/n_in)
    expect(he.secondMoments[depth]).toBeGreaterThan(0.4);
    expect(he.secondMoments[depth]).toBeLessThan(2.5);

    // Xavier on ReLU lacks the factor of 2, so E[a^2] decays roughly as (1/2)^10 = 1/1024 ≈ 0.00098
    const expectedXavierRatio = Math.pow(0.5, depth);
    expect(xavier.secondMoments[depth]).toBeLessThan(0.005);
    expect(xavier.secondMoments[depth] / he.secondMoments[depth]).toBeCloseTo(expectedXavierRatio, 2);

    // Small init vanishes completely; naive Uniform[-1, 1) explodes across 10 layers
    expect(small.secondMoments[depth]).toBeLessThan(1e-5);
    expect(naive.secondMoments[depth]).toBeGreaterThan(1e8);
  });

  it('preserves tanh activation std under Xavier far better than naive or small init', () => {
    const xavierTanh = simulateVariancePropagation({ depth: 6, width: 64, activation: 'tanh', init: 'xavier', batchSize: 128, seed: 11 });
    const smallTanh = simulateVariancePropagation({ depth: 6, width: 64, activation: 'tanh', init: 'small', batchSize: 128, seed: 11 });

    expect(xavierTanh.stds[6]).toBeGreaterThan(0.25);
    expect(smallTanh.stds[6]).toBeLessThan(0.005);
  });

  it('beats plain SGD with Adam and Momentum on the ill-conditioned Ravine surface', () => {
    // f(x, y) = 0.5 x^2 + 12 y^2; at lr = 0.082, SGD zig-zags violently (1 - 24*0.082 = -0.968)
    const race = runRace('ravine', 0.082, 40);
    expect(race.adam.loss).toBeLessThan(0.05);
    expect(race.momentum.loss).toBeLessThan(0.25);
    expect(race.rmsprop.loss).toBeLessThan(0.01);
    expect(race.adam.loss).toBeLessThan(race.sgd.loss / 20);
    expect(race.momentum.loss).toBeLessThan(race.sgd.loss / 4);

    // At high lr = 0.10 (> 2/24 = 0.0833), plain SGD diverges while Adam stays stable and converges
    const highLr = runRace('ravine', 0.1, 40);
    expect(highLr.sgd.diverged).toBe(true);
    expect(highLr.adam.diverged).toBe(false);
    expect(highLr.adam.loss).toBeLessThan(0.2);
  });

  it('escapes the saddle point faster with adaptive optimizers (Adam/RMSProp) than plain SGD', () => {
    const saddleRace = runRace('saddle', 0.08, 35);
    // Saddle at (0, 0) has f = 0; basins at (0, ±sqrt(3.125)) have f = -0.78125
    expect(saddleRace.adam.loss).toBeLessThan(-0.7);
    expect(saddleRace.rmsprop.loss).toBeLessThan(-0.7);
    expect(saddleRace.sgd.loss).toBeGreaterThan(-0.05);
    expect(saddleRace.adam.loss).toBeLessThan(saddleRace.sgd.loss);
  });

  it('navigates the Rosenbrock banana valley closer to (1, 1) with Adam than plain SGD', () => {
    const rosRace = runRace('rosenbrock', 0.08, 120);
    expect(rosRace.sgd.diverged).toBe(true);
    expect(rosRace.adam.diverged).toBe(false);
    expect(rosRace.adam.loss).toBeLessThan(0.05);
  });

  it('verifies exact Adam bias correction on step 1 (m_hat = g, v_hat = g^2)', () => {
    const state = { params: [2.0, -3.0], m: [0, 0], v: [0, 0], t: 0 };
    const grads = [0.4, -5.0];
    const lr = 0.01;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;

    const { next, mHat, vHat } = adamStep(state, grads, lr, b1, b2, eps);
    expect(next.t).toBe(1);
    // On step 1: m = (1 - b1) g -> mHat = m / (1 - b1) = g exactly
    expect(mHat[0]).toBeCloseTo(grads[0], 14);
    expect(mHat[1]).toBeCloseTo(grads[1], 14);
    // v = (1 - b2) g^2 -> vHat = v / (1 - b2) = g^2 exactly
    expect(vHat[0]).toBeCloseTo(grads[0] ** 2, 14);
    expect(vHat[1]).toBeCloseTo(grads[1] ** 2, 14);

    // Therefore step 1 update magnitude is almost exactly lr regardless of gradient scale!
    const delta0 = state.params[0] - next.params[0];
    const delta1 = state.params[1] - next.params[1];
    expect(delta0).toBeCloseTo((lr * 0.4) / (0.4 + eps), 14);
    expect(delta1).toBeCloseTo((lr * -5.0) / (5.0 + eps), 14);
    expect(Math.abs(delta0)).toBeCloseTo(lr, 7);
    expect(Math.abs(delta1)).toBeCloseTo(lr, 7);
  });

  it('shrinks weight norm strictly under L2 weight decay', () => {
    const w = [2.0, -1.5, 0.5];
    const zeroGrad = [0, 0, 0];
    const lr = 0.1;
    const lambda = 0.5;

    expect(l2Penalty(w, lambda)).toBeCloseTo(0.5 * lambda * (4 + 2.25 + 0.25), 12);
    const wNext = sgdL2Step(w, zeroGrad, lr, lambda);
    // Each weight multiplies by (1 - lr * lambda) = 0.95
    expect(wNext[0]).toBeCloseTo(2.0 * 0.95, 12);
    expect(wNext[1]).toBeCloseTo(-1.5 * 0.95, 12);
    expect(wNext[2]).toBeCloseTo(0.5 * 0.95, 12);
    expect(weightNormSq(wNext)).toBeCloseTo(weightNormSq(w) * 0.95 * 0.95, 12);
    expect(weightNormSq(wNext)).toBeLessThan(weightNormSq(w));
  });

  it('matches analytic gradients of all three surfaces against central finite differences', () => {
    const eps = 1e-6;
    const probes: [number, number][] = [
      [-1.3, 0.7],
      [0.4, -0.9],
      [1.1, 1.2],
    ];
    for (const id of ['ravine', 'rosenbrock', 'saddle'] as const) {
      const s = SURFACES[id];
      for (const [x, y] of probes) {
        const [gx, gy] = s.grad(x, y);
        const numGx = (s.f(x + eps, y) - s.f(x - eps, y)) / (2 * eps);
        const numGy = (s.f(x, y + eps) - s.f(x, y - eps)) / (2 * eps);
        expect(gx).toBeCloseTo(numGx, 6);
        expect(gy).toBeCloseTo(numGy, 6);
      }
    }
  });
});
