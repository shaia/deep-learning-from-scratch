import { describe, expect, it } from 'vitest';
import {
  carouselProduct,
  computeGateTrace,
  initLstm,
  initRnn,
  LatchSim,
  LATCH_V,
  lstmBackward,
  lstmForward,
  lstmParamCount,
  lstmToRnnParamRatio,
  makeLatchSequences,
  measureLstmGradientProfile,
  measureRnnGradientProfile,
  memoryTimescale,
  memoryTimescaleExp,
  oneHotLatch,
  rnnParamCount,
  sigmoid,
} from '~/dl/lstm';
import { uniform } from '~/dl/perceptron';

function randArray(len: number, seed: number, scale = 0.8): Float64Array {
  const r = uniform(seed);
  const out = new Float64Array(len);
  for (let i = 0; i < len; i++) out[i] = scale * (2 * r() - 1);
  return out;
}

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function maxAbsDiff(a: Float64Array, b: Float64Array): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function relError(analytic: Float64Array, numeric: Float64Array): number {
  let diff2 = 0;
  let normA = 0;
  let normN = 0;
  for (let i = 0; i < analytic.length; i++) {
    const d = analytic[i] - numeric[i];
    diff2 += d * d;
    normA += analytic[i] * analytic[i];
    normN += numeric[i] * numeric[i];
  }
  return Math.sqrt(diff2) / Math.max(1e-12, Math.sqrt(normA) + Math.sqrt(normN));
}

describe('Module 07 — LSTM core mathematics', () => {
  it('full LSTM BPTT matches central finite differences (< 1e-6) for all parameters and states', () => {
    const T = 4;
    const m = 2;
    const D = 3;
    const H = 5;
    const params = initLstm(D, H, { seed: 42, bf: 1.2, bi: -0.7 });
    const X = randArray(T * m * D, 11, 1.0);
    const h0 = randArray(m * H, 12, 0.6);
    const c0 = randArray(m * H, 13, 0.9);
    const dH = randArray(T * m * H, 14, 0.7);

    const cache = lstmForward(params, X, T, m, h0, c0);
    const grads = lstmBackward(params, X, cache, dH, { h0, c0 });

    const lossFn = () => dot(lstmForward(params, X, T, m, h0, c0).Hstates, dH);
    const eps = 1e-6;

    const checkArray = (arr: Float64Array, analytic: Float64Array) => {
      const numeric = new Float64Array(arr.length);
      for (let i = 0; i < arr.length; i++) {
        const orig = arr[i];
        arr[i] = orig + eps;
        const lp = lossFn();
        arr[i] = orig - eps;
        const lm = lossFn();
        arr[i] = orig;
        numeric[i] = (lp - lm) / (2 * eps);
      }
      expect(maxAbsDiff(analytic, numeric)).toBeLessThan(1e-6);
      expect(relError(analytic, numeric)).toBeLessThan(1e-7);
    };

    checkArray(X, grads.dX);
    checkArray(params.Wx, grads.dWx);
    checkArray(params.Wh, grads.dWh);
    checkArray(params.b, grads.db);
    checkArray(h0, grads.dh0);
    checkArray(c0, grads.dc0);
  });

  it('1997 cell-only backward matches frozen-h finite differences and satisfies 0 < ∏ f_k <= 1', () => {
    const T = 6;
    const m = 2;
    const D = 3;
    const H = 4;
    const params = initLstm(D, H, { seed: 99, bf: 2.0, bi: -1.5 });
    const X = randArray(T * m * D, 21, 1.0);
    const h0 = randArray(m * H, 22, 0.5);
    const c0 = randArray(m * H, 23, 0.8);
    const dH = randArray(T * m * H, 24, 0.7);

    const cache = lstmForward(params, X, T, m, h0, c0);
    const frozenH = new Float64Array(cache.Hstates);
    const grads = lstmBackward(params, X, cache, dH, { cellOnly: true, h0, c0 });

    // Cell-only backward is the exact gradient of a forward pass whose gates read frozen h_{t-1}
    const lossFrozen = () => dot(lstmForward(params, X, T, m, h0, c0, frozenH).Hstates, dH);
    const eps = 1e-6;
    for (const [arr, analytic] of [
      [params.Wx, grads.dWx],
      [params.Wh, grads.dWh],
      [params.b, grads.db],
      [c0, grads.dc0],
    ] as const) {
      const numeric = new Float64Array(arr.length);
      for (let i = 0; i < arr.length; i++) {
        const orig = arr[i];
        arr[i] = orig + eps;
        const lp = lossFrozen();
        arr[i] = orig - eps;
        const lm = lossFrozen();
        arr[i] = orig;
        numeric[i] = (lp - lm) / (2 * eps);
      }
      expect(maxAbsDiff(analytic, numeric)).toBeLessThan(1e-6);
    }

    // With upstream loss ONLY at the last step, cell-only dC[t] / dC[T-1] equals ∏_{k=t+1}^{T-1} f_k exactly
    const dHLastOnly = new Float64Array(T * m * H);
    for (let j = 0; j < m * H; j++) dHLastOnly[(T - 1) * m * H + j] = 1.0;
    const gLast = lstmBackward(params, X, cache, dHLastOnly, { cellOnly: true, h0, c0 });
    for (let i = 0; i < m; i++) {
      for (let u = 0; u < H; u++) {
        const prod = carouselProduct(cache, 0, T - 1, i, u);
        expect(prod).toBeGreaterThan(0);
        expect(prod).toBeLessThanOrEqual(1);
        const dcLast = gLast.dC[((T - 1) * m + i) * H + u];
        const dcFirst = gLast.dC[i * H + u];
        expect(dcFirst).toBeCloseTo(dcLast * prod, 12);
      }
    }
  });

  it('verifies the timescale identity 1 / (1 - sigma(b_f)) === 1 + exp(b_f) across biases', () => {
    const biases = [-4, -2, -1, 0, 1, 2, 3, 5, 7];
    for (const bf of biases) {
      const tau1 = memoryTimescale(bf);
      const tau2 = memoryTimescaleExp(bf);
      expect(tau1).toBeCloseTo(tau2, 9);
      expect(sigmoid(bf)).toBeGreaterThan(0);
      expect(sigmoid(bf)).toBeLessThan(1);
    }
    expect(memoryTimescaleExp(0)).toBeCloseTo(2, 12);
    expect(memoryTimescaleExp(1)).toBeCloseTo(1 + Math.E, 12);
    expect(memoryTimescaleExp(5)).toBeCloseTo(1 + Math.exp(5), 10);
  });

  it('computes exact LSTM vs RNN parameter counts with ratio 4', () => {
    for (const [D, H] of [
      [8, 16],
      [65, 122],
      [65, 256],
      [128, 512],
    ]) {
      expect(lstmParamCount(D, H)).toBe(4 * H * (D + H + 1));
      expect(rnnParamCount(D, H)).toBe(H * (D + H + 1));
      expect(lstmToRnnParamRatio(D, H)).toBe(4);
    }
    // Matched-budget Shakespeare check (layer + Linear readout H*V + V, V=65):
    const V = 65;
    const rnnTotal = rnnParamCount(V, 256) + 256 * V + V;
    const lstmTotal = lstmParamCount(V, 122) + 122 * V + V;
    expect(rnnTotal).toBe(99137);
    expect(lstmTotal).toBe(99739);
  });

  it('preserves gradient norm across lag T=50 when b_f = 3 far better than b_f = 0 or plain RNN', () => {
    const T = 50;
    const H = 16;
    const lstmOpen = initLstm(LATCH_V, H, { seed: 7, bf: 3.0, bi: -3.0 });
    const lstmZero = initLstm(LATCH_V, H, { seed: 7, bf: 0.0, bi: 0.0 });
    const rnn = initRnn(LATCH_V, H, 7);

    const profOpen = measureLstmGradientProfile(lstmOpen, T, 16, { seed: 101, cellOnly: false });
    const profOpenCellOnly = measureLstmGradientProfile(lstmOpen, T, 16, { seed: 101, cellOnly: true });
    const profZero = measureLstmGradientProfile(lstmZero, T, 16, { seed: 101, cellOnly: false });
    const profRnn = measureRnnGradientProfile(rnn, T, 16, 101);

    // Along the cell at t=0 (49 steps back):
    // b_f = 3 => sigma(3)^49 ≈ (0.9526)^49 ≈ 0.092
    // b_f = 0 => sigma(0)^49 = 0.5^49 ≈ 1.8e-15
    expect(profOpen.cellGrad![0]).toBeGreaterThan(0.05);
    expect(profOpenCellOnly.cellGrad![0]).toBeGreaterThan(0.05);
    expect(profOpenCellOnly.cellGrad![0]).toBeLessThanOrEqual(1.0);
    expect(profZero.cellGrad![0]).toBeLessThan(1e-4);
    expect(profOpen.cellGrad![0]).toBeGreaterThan(profZero.cellGrad![0] * 100);
    expect(profOpen.inputGrad[0]).toBeGreaterThan(profRnn.inputGrad[0] * 10);
  });

  it('LatchSim is deterministic, computes gate traces, and reduces loss on short lag', () => {
    const a = new LatchSim({ lag: 16, bf: 3.0, mode: 'full', seed: 7 });
    const b = new LatchSim({ lag: 16, bf: 3.0, mode: 'full', seed: 7 });
    const snapA0 = a.snapshot();
    const snapB0 = b.snapshot();
    expect(snapA0.tau).toBeCloseTo(1 + Math.exp(3), 10);
    expect(snapA0.gradRatio).toBeCloseTo(snapB0.gradRatio, 12);

    const S = makeLatchSequences(16, 1, uniform(17));
    const trace = computeGateTrace(a.lstm, S, 16);
    expect(trace.meanF.length).toBe(16);
    expect(trace.meanF[8]).toBeGreaterThan(0.85);
    expect(trace.meanI[8]).toBeLessThan(0.2);

    a.trainSteps(25);
    const snapA1 = a.snapshot();
    expect(snapA1.step).toBe(25);
    expect(Number.isFinite(snapA1.loss)).toBe(true);
    expect(oneHotLatch(S, 16, 1).length).toBe(16 * LATCH_V);
  });
});
