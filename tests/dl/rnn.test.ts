/**
 * Quantitative verification of Module 06 — Recurrent Neural Networks (`src/dl/rnn.ts`):
 *   1. Full BPTT analytic gradients match central finite differences to < 1e-6 for every parameter.
 *   2. Truncated BPTT with K = 1 zeroes hidden gradients beyond 1 step back (and K-step truncation
 *      cuts off lags >= K cleanly).
 *   3. Global gradient-norm clipping caps ||g|| exactly at maxNorm, preserves gradient direction
 *      (cosine similarity = 1), and leaves gradients below maxNorm untouched.
 *   4. Spectral radius governs gradient norm through time: shrinks exponentially when ρ < 1 and
 *      grows when ρ > 1 (in the linear/unsaturated regime).
 *   5. Pascanu 1D cliff: unclipped GD flies off the cliff, clipped GD crosses smoothly to ~0 loss.
 *   6. Echo task (d = 3): full BPTT learns to >95% accuracy while Elman K = 1 stays near chance (25%).
 */

import { describe, expect, it } from 'vitest';
import {
  EchoTrainer,
  clipGradients,
  cloneParams,
  evalPascanuCliff,
  globalGradNorm,
  gradThroughTime,
  initRnn,
  makeEchoSample,
  perplexity,
  rnnLossAndBptt,
  runPascanuCliff,
  sequenceToOneHot,
  spectralRadius,
  type RnnParams,
} from '~/dl/rnn';
import { uniform } from '~/dl/perceptron';

function flattenGrads(g: ReturnType<typeof rnnLossAndBptt>['grads']): number[] {
  return [...g.dW_xh, ...g.dW_hh, ...g.db_h, ...g.dW_hy, ...g.db_y];
}

describe('Module 06 — Recurrent Neural Networks (src/dl/rnn.ts)', () => {
  it('matches central finite differences to < 1e-6 for every parameter under full BPTT', () => {
    const params = initRnn(4, 5, 3, 42);
    const rand = uniform(99);
    const T = 6;
    const xs: Float64Array[] = [];
    const targets: number[] = [];
    for (let t = 0; t < T; t++) {
      const x = new Float64Array(4);
      for (let i = 0; i < 4; i++) x[i] = 2 * rand() - 1;
      xs.push(x);
      targets.push(Math.floor(rand() * 3));
    }
    const h0 = new Float64Array(5);
    for (let j = 0; j < 5; j++) h0[j] = 0.5 * (2 * rand() - 1);

    const res = rnnLossAndBptt(params, xs, targets, { truncate: 0, h0, startStep: 1 });
    expect(res.perplexity).toBeCloseTo(Math.exp(res.loss), 12);

    const eps = 1e-6;
    const keys: (keyof Pick<RnnParams, 'W_xh' | 'W_hh' | 'b_h' | 'W_hy' | 'b_y'>)[] = [
      'W_xh',
      'W_hh',
      'b_h',
      'W_hy',
      'b_y',
    ];
    const gradKeys = ['dW_xh', 'dW_hh', 'db_h', 'dW_hy', 'db_y'] as const;

    let maxErr = 0;
    for (let k = 0; k < keys.length; k++) {
      const pKey = keys[k];
      const gKey = gradKeys[k];
      const analytic = res.grads[gKey];
      const baseArr = params[pKey];
      for (let i = 0; i < baseArr.length; i++) {
        const pPlus = cloneParams(params);
        const pMinus = cloneParams(params);
        pPlus[pKey][i] += eps;
        pMinus[pKey][i] -= eps;
        const lPlus = rnnLossAndBptt(pPlus, xs, targets, { truncate: 0, h0, startStep: 1 }).loss;
        const lMinus = rnnLossAndBptt(pMinus, xs, targets, { truncate: 0, h0, startStep: 1 }).loss;
        const num = (lPlus - lMinus) / (2 * eps);
        const err = Math.abs(num - analytic[i]);
        if (err > maxErr) maxErr = err;
        expect(err).toBeLessThan(1e-6);
      }
    }
    expect(maxErr).toBeLessThan(1e-7);
  });

  it('zeroes hidden gradients beyond 1 step back under truncated BPTT with K = 1', () => {
    const params = initRnn(4, 6, 4, 7);
    const rand = uniform(21);
    const T = 8;
    const sample = makeEchoSample(T, 3, rand);

    // Put loss ONLY on the final step t = T - 1
    const full = rnnLossAndBptt(params, sample.xs, Array.from(sample.targets), {
      truncate: 0,
      startStep: T - 1,
    });
    const elman = rnnLossAndBptt(params, sample.xs, Array.from(sample.targets), {
      truncate: 1,
      startStep: T - 1,
    });

    // Under full BPTT, gradient flows all the way back to t = 0
    expect(full.dhNorms[T - 1]).toBeGreaterThan(0);
    expect(full.dhNorms[T - 2]).toBeGreaterThan(0);
    expect(full.dhNorms[0]).toBeGreaterThan(0);

    // Under K = 1 (Elman), only the readout step t = T - 1 gets gradient; every earlier step is identically 0
    expect(elman.dhNorms[T - 1]).toBeCloseTo(full.dhNorms[T - 1], 12);
    for (let t = 0; t < T - 1; t++) {
      expect(elman.dhNorms[t]).toBe(0);
    }

    // gradThroughTime profile with truncate = 3 cuts off lags k >= 3 exactly to 0
    const prof = gradThroughTime(params, [sample.xs], 7, 3, 13);
    expect(prof[0]).toBeCloseTo(1, 12);
    expect(prof[1]).toBeGreaterThan(0);
    expect(prof[2]).toBeGreaterThan(0);
    for (let k = 3; k <= 7; k++) {
      expect(prof[k]).toBe(0);
    }
  });

  it('clips global gradient norm exactly to maxNorm while preserving exact direction', () => {
    const params = initRnn(4, 6, 4, 15);
    const sample = makeEchoSample(10, 2, uniform(17));
    const { grads } = rnnLossAndBptt(params, sample.xs, Array.from(sample.targets), { truncate: 0 });
    const rawNorm = globalGradNorm(grads);
    expect(rawNorm).toBeGreaterThan(0.1);

    // Clip below rawNorm
    const maxNorm = rawNorm * 0.25;
    const clipped = clipGradients(grads, maxNorm);
    expect(clipped.clipped).toBe(true);
    expect(clipped.norm).toBeCloseTo(rawNorm, 12);
    expect(globalGradNorm(clipped.grads)).toBeCloseTo(maxNorm, 12);

    // Verify direction preserved: cosine similarity === 1
    const rawVec = flattenGrads(grads);
    const clipVec = flattenGrads(clipped.grads);
    let dot = 0;
    for (let i = 0; i < rawVec.length; i++) dot += rawVec[i] * clipVec[i];
    const cosine = dot / (rawNorm * globalGradNorm(clipped.grads));
    expect(cosine).toBeCloseTo(1, 12);

    // Clip above rawNorm is an exact no-op
    const untouched = clipGradients(grads, rawNorm * 10);
    expect(untouched.clipped).toBe(false);
    expect(untouched.scale).toBe(1);
    expect(globalGradNorm(untouched.grads)).toBeCloseTo(rawNorm, 12);
  });

  it('estimates spectral radius accurately and shows exponential vanishing (ρ < 1) vs growth (ρ > 1)', () => {
    // 2×2 scaled rotation matrix with complex conjugate eigenvalues r * e^{±iθ}, |λ| = 1.25
    const r = 1.25;
    const theta = 0.7;
    const rot = new Float64Array([
      r * Math.cos(theta),
      -r * Math.sin(theta),
      r * Math.sin(theta),
      r * Math.cos(theta),
    ]);
    expect(spectralRadius(rot, 2)).toBeCloseTo(1.25, 2);

    // Small inputs so tanh stays in its linear regime (1 - h^2 ≈ 1) and Jacobian ≈ W_hh^T
    const zeroSeqs = [Array.from({ length: 25 }, () => new Float64Array(4))];
    const smallRho = initRnn(4, 12, 4, 5, 0.6);
    const largeRho = initRnn(4, 12, 4, 5, 1.35);

    expect(spectralRadius(smallRho.W_hh, 12)).toBeCloseTo(0.6, 2);
    expect(spectralRadius(largeRho.W_hh, 12)).toBeCloseTo(1.35, 2);

    const profSmall = gradThroughTime(smallRho, zeroSeqs, 18, 0, 19);
    const profLarge = gradThroughTime(largeRho, zeroSeqs, 18, 0, 19);

    expect(profSmall[0]).toBeCloseTo(1, 12);
    expect(profSmall[18]).toBeLessThan(1e-3);
    expect(profLarge[18]).toBeGreaterThan(20);
  });

  it('reproduces the Pascanu 1D exploding cliff and shows clipping taming it', () => {
    // Check analytic gradient of Pascanu 1D cliff against finite differences
    const w = 1.4;
    const b = 0.2;
    const ev = evalPascanuCliff(w, b, 20);
    const eps = 1e-6;
    const dwNum = (evalPascanuCliff(w + eps, b, 20).loss - evalPascanuCliff(w - eps, b, 20).loss) / (2 * eps);
    const dbNum = (evalPascanuCliff(w, b + eps, 20).loss - evalPascanuCliff(w, b - eps, 20).loss) / (2 * eps);
    expect(ev.dw).toBeCloseTo(dwNum, 6);
    expect(ev.db).toBeCloseTo(dbNum, 6);

    const unclipped = runPascanuCliff({ w0: 2.0, b0: 0.5, lr: 0.2, maxNorm: null, iterations: 80, T: 50 });
    const clipped = runPascanuCliff({ w0: 2.0, b0: 0.5, lr: 0.2, maxNorm: 1.0, iterations: 80, T: 50 });

    const finalUnclipped = unclipped[unclipped.length - 1];
    const finalClipped = clipped[clipped.length - 1];

    // Unclipped jumps off the cliff and gets pinned with high loss; clipped crosses smoothly to near 0
    expect(finalUnclipped.loss).toBeGreaterThan(0.05);
    expect(finalClipped.loss).toBeLessThan(1e-4);
    expect(clipped.some((p) => p.clipped)).toBe(true);
  });

  it('solves Echo (d = 3) with full BPTT while truncated K = 1 fails near chance (25%)', () => {
    const full = new EchoTrainer({ delay: 3, truncate: 0, spectral: 1.0, lr: 0.015, seed: 3 });
    const elman = new EchoTrainer({ delay: 3, truncate: 1, spectral: 1.0, lr: 0.015, seed: 3 });

    full.step(260);
    elman.step(260);

    const fullEval = full.evaluate(10);
    const elmanEval = elman.evaluate(10);

    expect(fullEval.accuracy).toBeGreaterThan(0.95);
    expect(fullEval.perplexity).toBeLessThan(1.3);
    expect(elmanEval.accuracy).toBeLessThan(0.45);
    expect(elmanEval.gradProfile[3]).toBe(0);
    expect(fullEval.gradProfile[3]).toBeGreaterThan(0.1);
  });

  it('converts symbol sequences to one-hot vectors and computes perplexity = exp(loss)', () => {
    const xs = sequenceToOneHot([0, 2, 1, 3], 4);
    expect(xs.length).toBe(4);
    expect(xs[2][1]).toBe(1);
    expect(xs[2][0]).toBe(0);
    expect(perplexity(Math.log(4))).toBeCloseTo(4, 12);
    expect(perplexity(1.654)).toBeCloseTo(Math.exp(1.654), 12);
  });
});
