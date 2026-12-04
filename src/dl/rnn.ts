/**
 * Module 06 — Recurrent Neural Networks (Elman 1990, Werbos 1990, Pascanu et al. 2013).
 *
 * Pure TypeScript computational core for lesson 6.1 and its live figure (`fig-6-1a`).
 * Implements:
 *   - Elman tanh RNN forward pass: h_t = tanh(W_xh x_t + W_hh h_{t-1} + b_h), y_t = W_hy h_t + b_y
 *   - Softmax cross-entropy loss & perplexity exp(loss)
 *   - Full and truncated Backpropagation Through Time (BPTT) with horizon K
 *   - Per-lag gradient-through-time norm ||∂L_{T-1} / ∂h_{T-1-k}||
 *   - Global gradient-norm clipping (Pascanu, Mikolov & Bengio 2013)
 *   - Spectral radius estimation via normalized repeated squaring (Gelfand's formula)
 *   - 1D Pascanu exploding-cliff benchmark
 *   - Echo task (remember symbol from d steps back) with deterministic sfc32 PRNG (`uniform`)
 *
 * Weight layout uses standard column-vector convention matching the lesson equations:
 *   W_xh: [H, I], W_hh: [H, H], b_h: [H], W_hy: [O, H], b_y: [O] (row-major).
 */

import { uniform } from '~/dl/perceptron';

export interface RnnParams {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  /** [hiddenSize, inputSize] row-major */
  W_xh: Float64Array;
  /** [hiddenSize, hiddenSize] row-major */
  W_hh: Float64Array;
  /** [hiddenSize] */
  b_h: Float64Array;
  /** [outputSize, hiddenSize] row-major */
  W_hy: Float64Array;
  /** [outputSize] */
  b_y: Float64Array;
}

export interface RnnGrads {
  dW_xh: Float64Array;
  dW_hh: Float64Array;
  db_h: Float64Array;
  dW_hy: Float64Array;
  db_y: Float64Array;
}

export interface ForwardCache {
  T: number;
  h0: Float64Array;
  xs: Float64Array[];
  zs: Float64Array[];
  hs: Float64Array[];
  logits: Float64Array[];
  probs: Float64Array[];
}

export interface BpttOptions {
  /** Truncation horizon K. 0 = full BPTT; K >= 1 cuts gradient flow every K steps (K = 1 is Elman). */
  truncate?: number;
  /** Initial hidden state h_{-1}; defaults to zeros. */
  h0?: Float64Array;
  /** First step included in loss & readout gradient (e.g. delay d for Echo). Defaults to 0. */
  startStep?: number;
}

export interface BpttResult {
  loss: number;
  perplexity: number;
  grads: RnnGrads;
  /** ||∂L / ∂h_t|| for each step t = 0 .. T - 1. */
  dhNorms: Float64Array;
  /** Per-step dL / dh_t vectors (length T, each length H). */
  dhs: Float64Array[];
  cache: ForwardCache;
}

export interface ClipResult {
  grads: RnnGrads;
  norm: number;
  clipped: boolean;
  scale: number;
}

/* ------------------------------------------------------------------ RNG helpers */

/** Box-Muller standard normal draw driven by the platform sfc32 PRNG. */
export function gaussian(rand: () => number): number {
  let u = rand();
  while (u <= 1e-15) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

/** Xavier normal matrix of shape [rows, cols] with std = 1 / sqrt(cols). */
function xavierMatrix(rows: number, cols: number, rand: () => number): Float64Array {
  const out = new Float64Array(rows * cols);
  const std = 1 / Math.sqrt(cols);
  for (let i = 0; i < out.length; i++) out[i] = std * gaussian(rand);
  return out;
}

/**
 * Estimate the spectral radius ρ(W) = max_i |λ_i(W)| of an n × n real matrix using
 * Gelfand's formula ρ(W) = lim_{k→∞} ||W^k||_F^(1/k) via normalized repeated squaring.
 * Works cleanly even when the dominant eigenvalues are complex conjugate pairs.
 */
export function spectralRadius(W: Float64Array, n: number, squarings = 9): number {
  let A: Float64Array = new Float64Array(W);
  let B: Float64Array = new Float64Array(n * n);
  let logScale = 0;
  let power = 1;

  for (let s = 0; s < squarings; s++) {
    let normSq = 0;
    for (let i = 0; i < A.length; i++) normSq += A[i] * A[i];
    const norm = Math.sqrt(normSq);
    if (norm < 1e-300) return 0;
    const inv = 1 / norm;
    for (let i = 0; i < A.length; i++) A[i] *= inv;
    logScale += power * 0 + Math.log(norm);

    // B = A * A
    B.fill(0);
    for (let i = 0; i < n; i++) {
      const iOff = i * n;
      for (let k = 0; k < n; k++) {
        const aik = A[iOff + k];
        if (aik === 0) continue;
        const kOff = k * n;
        for (let j = 0; j < n; j++) B[iOff + j] += aik * A[kOff + j];
      }
    }
    logScale *= 2;
    power *= 2;
    const tmp = A;
    A = B;
    B = tmp;
  }

  let finalSq = 0;
  for (let i = 0; i < A.length; i++) finalSq += A[i] * A[i];
  const finalNorm = Math.sqrt(finalSq);
  if (finalNorm < 1e-300) return 0;
  return Math.exp((logScale + Math.log(finalNorm)) / power);
}

/**
 * Initialise an Elman RNN with Xavier weights. If `targetRho` is provided (> 0),
 * rescales W_hh so its exact spectral radius equals `targetRho`.
 */
export function initRnn(
  inputSize: number,
  hiddenSize: number,
  outputSize: number,
  seed = 1,
  targetRho?: number,
): RnnParams {
  const rand = uniform(seed);
  const W_xh = xavierMatrix(hiddenSize, inputSize, rand);
  const W_hh = xavierMatrix(hiddenSize, hiddenSize, rand);
  const b_h = new Float64Array(hiddenSize);
  const W_hy = xavierMatrix(outputSize, hiddenSize, rand);
  const b_y = new Float64Array(outputSize);

  if (targetRho !== undefined && targetRho >= 0) {
    const cur = spectralRadius(W_hh, hiddenSize);
    if (cur > 1e-12) {
      const scale = targetRho / cur;
      for (let i = 0; i < W_hh.length; i++) W_hh[i] *= scale;
    }
  }

  return { inputSize, hiddenSize, outputSize, W_xh, W_hh, b_h, W_hy, b_y };
}

export function cloneParams(p: RnnParams): RnnParams {
  return {
    inputSize: p.inputSize,
    hiddenSize: p.hiddenSize,
    outputSize: p.outputSize,
    W_xh: new Float64Array(p.W_xh),
    W_hh: new Float64Array(p.W_hh),
    b_h: new Float64Array(p.b_h),
    W_hy: new Float64Array(p.W_hy),
    b_y: new Float64Array(p.b_y),
  };
}

export function oneHot(sym: number, vocabSize: number): Float64Array {
  const v = new Float64Array(vocabSize);
  if (sym >= 0 && sym < vocabSize) v[sym] = 1;
  return v;
}

export function sequenceToOneHot(seq: ArrayLike<number>, vocabSize: number): Float64Array[] {
  const xs: Float64Array[] = new Array(seq.length);
  for (let t = 0; t < seq.length; t++) xs[t] = oneHot(seq[t], vocabSize);
  return xs;
}

/* ------------------------------------------------------------------ softmax & loss */

export function softmax(logits: Float64Array): Float64Array {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  const probs = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - mx);
    probs[i] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let i = 0; i < probs.length; i++) probs[i] *= inv;
  return probs;
}

export function crossEntropyLoss(probs: Float64Array, target: number): number {
  return -Math.log(Math.max(probs[target], 1e-15));
}

export function perplexity(loss: number): number {
  return Math.exp(loss);
}

/* ------------------------------------------------------------------ forward & BPTT */

/**
 * Elman RNN forward pass over a sequence x_0, ..., x_{T-1}:
 *   z_t = W_xh x_t + W_hh h_{t-1} + b_h
 *   h_t = tanh(z_t)
 *   y_t = W_hy h_t + b_y
 *   p_t = softmax(y_t)
 */
export function rnnForward(
  params: RnnParams,
  xs: readonly Float64Array[],
  h0?: Float64Array,
): ForwardCache {
  const { inputSize: I, hiddenSize: H, outputSize: O, W_xh, W_hh, b_h, W_hy, b_y } = params;
  const T = xs.length;
  const initH = h0 ? new Float64Array(h0) : new Float64Array(H);

  const zs: Float64Array[] = new Array(T);
  const hs: Float64Array[] = new Array(T);
  const logits: Float64Array[] = new Array(T);
  const probs: Float64Array[] = new Array(T);

  let hPrev: Float64Array = initH;
  for (let t = 0; t < T; t++) {
    const x = xs[t];
    const z = new Float64Array(H);
    const h = new Float64Array(H);
    for (let j = 0; j < H; j++) {
      let s = b_h[j];
      const xRow = j * I;
      for (let i = 0; i < I; i++) s += W_xh[xRow + i] * x[i];
      const hRow = j * H;
      for (let k = 0; k < H; k++) s += W_hh[hRow + k] * hPrev[k];
      z[j] = s;
      h[j] = Math.tanh(s);
    }

    const y = new Float64Array(O);
    for (let c = 0; c < O; c++) {
      let s = b_y[c];
      const yRow = c * H;
      for (let j = 0; j < H; j++) s += W_hy[yRow + j] * h[j];
      y[c] = s;
    }

    zs[t] = z;
    hs[t] = h;
    logits[t] = y;
    probs[t] = softmax(y);
    hPrev = h;
  }

  return { T, h0: initH, xs: xs.map((v) => new Float64Array(v)), zs, hs, logits, probs };
}

/**
 * Full or truncated Backpropagation Through Time (BPTT) on a single sequence.
 * Computes exact parameter gradients, mean cross-entropy loss over `t >= startStep`,
 * perplexity `exp(loss)`, and per-step hidden gradient norms `||∂L / ∂h_t||`.
 */
export function rnnLossAndBptt(
  params: RnnParams,
  xs: readonly Float64Array[],
  targets: readonly number[],
  options: BpttOptions = {},
): BpttResult {
  const truncate = options.truncate ?? 0;
  const startStep = options.startStep ?? 0;
  const cache = rnnForward(params, xs, options.h0);
  const { inputSize: I, hiddenSize: H, outputSize: O, W_hh, W_hy } = params;
  const T = cache.T;

  const activeCount = Math.max(1, T - startStep);
  let lossSum = 0;

  const dW_xh = new Float64Array(H * I);
  const dW_hh = new Float64Array(H * H);
  const db_h = new Float64Array(H);
  const dW_hy = new Float64Array(O * H);
  const db_y = new Float64Array(O);

  const dhReadout: Float64Array[] = new Array(T);
  for (let t = 0; t < T; t++) {
    const dh = new Float64Array(H);
    if (t >= startStep) {
      const p = cache.probs[t];
      const target = targets[t];
      lossSum += crossEntropyLoss(p, target);
      const h = cache.hs[t];
      for (let c = 0; c < O; c++) {
        const dy = (p[c] - (c === target ? 1 : 0)) / activeCount;
        db_y[c] += dy;
        const yRow = c * H;
        for (let j = 0; j < H; j++) {
          dW_hy[yRow + j] += dy * h[j];
          dh[j] += W_hy[yRow + j] * dy;
        }
      }
    }
    dhReadout[t] = dh;
  }

  const dhNorms = new Float64Array(T);
  const dhs: Float64Array[] = new Array(T);
  let dhNext: Float64Array = new Float64Array(H);
  const dz = new Float64Array(H);

  for (let t = T - 1; t >= 0; t--) {
    const h = cache.hs[t];
    const hPrev = t > 0 ? cache.hs[t - 1] : cache.h0;
    const x = cache.xs[t];
    const dh = new Float64Array(H);

    let normSq = 0;
    for (let j = 0; j < H; j++) {
      const val = dhReadout[t][j] + dhNext[j];
      dh[j] = val;
      normSq += val * val;
      dz[j] = val * (1 - h[j] * h[j]);
    }
    dhs[t] = dh;
    dhNorms[t] = Math.sqrt(normSq);

    for (let j = 0; j < H; j++) {
      const dzj = dz[j];
      db_h[j] += dzj;
      const xRow = j * I;
      for (let i = 0; i < I; i++) dW_xh[xRow + i] += dzj * x[i];
      const hRow = j * H;
      for (let k = 0; k < H; k++) dW_hh[hRow + k] += dzj * hPrev[k];
    }

    // Propagate back to t - 1 unless truncated at this boundary.
    // truncate = 1 cuts at every step (Elman 1990); truncate = K cuts every K steps from the end.
    const stepsFromEnd = T - t;
    const cut = truncate > 0 && stepsFromEnd % truncate === 0;
    if (cut) {
      dhNext = new Float64Array(H);
    } else {
      const next = new Float64Array(H);
      for (let k = 0; k < H; k++) {
        let s = 0;
        for (let j = 0; j < H; j++) s += W_hh[j * H + k] * dz[j];
        next[k] = s;
      }
      dhNext = next;
    }
  }

  const loss = lossSum / activeCount;
  return {
    loss,
    perplexity: perplexity(loss),
    grads: { dW_xh, dW_hh, db_h, dW_hy, db_y },
    dhNorms,
    dhs,
    cache,
  };
}

/**
 * Measure how much of a unit gradient injected at the final hidden state h_{T-1}
 * survives k steps back: returns ||∂L_{T-1} / ∂h_{T-1-k}|| for k = 0 .. maxLag.
 * When `truncate > 0`, lags k >= truncate are identically zero (cut off by the horizon).
 */
export function gradThroughTime(
  params: RnnParams,
  sequences: readonly (readonly Float64Array[])[],
  maxLag: number,
  truncate = 0,
  seed = 13,
): Float64Array {
  const { hiddenSize: H, W_hh } = params;
  const rand = uniform(seed);
  const profile = new Float64Array(maxLag + 1);
  if (sequences.length === 0) return profile;

  const dz = new Float64Array(H);
  for (const xs of sequences) {
    const cache = rnnForward(params, xs);
    const T = cache.T;
    let dh: Float64Array = new Float64Array(H);
    let gNormSq = 0;
    for (let j = 0; j < H; j++) {
      const v = gaussian(rand);
      dh[j] = v;
      gNormSq += v * v;
    }
    const inv = 1 / Math.sqrt(gNormSq || 1);
    for (let j = 0; j < H; j++) dh[j] *= inv;

    const limit = Math.min(maxLag, T - 1);
    for (let k = 0; k <= limit; k++) {
      if (truncate > 0 && k >= truncate) break;
      let nSq = 0;
      for (let j = 0; j < H; j++) nSq += dh[j] * dh[j];
      profile[k] += Math.sqrt(nSq);

      const t = T - 1 - k;
      const h = cache.hs[t];
      for (let j = 0; j < H; j++) dz[j] = dh[j] * (1 - h[j] * h[j]);
      const next = new Float64Array(H);
      for (let col = 0; col < H; col++) {
        let s = 0;
        for (let row = 0; row < H; row++) s += W_hh[row * H + col] * dz[row];
        next[col] = s;
      }
      dh = next;
    }
  }

  const invM = 1 / sequences.length;
  for (let k = 0; k <= maxLag; k++) profile[k] *= invM;
  return profile;
}

/* ------------------------------------------------------------------ global norm clipping */

export function globalGradNorm(g: RnnGrads): number {
  let sumSq = 0;
  for (const arr of [g.dW_xh, g.dW_hh, g.db_h, g.dW_hy, g.db_y]) {
    for (let i = 0; i < arr.length; i++) sumSq += arr[i] * arr[i];
  }
  return Math.sqrt(sumSq);
}

/**
 * Global gradient-norm clipping (Pascanu, Mikolov & Bengio 2013):
 *   if ||g|| > maxNorm: g <- g * (maxNorm / ||g||)
 * Preserves the exact direction of the concatenated gradient vector while bounding its norm.
 */
export function clipGradients(grads: RnnGrads, maxNorm: number): ClipResult {
  const norm = globalGradNorm(grads);
  const clipped = norm > maxNorm && maxNorm > 0;
  const scale = clipped ? maxNorm / norm : 1;

  const scaleArr = (src: Float64Array): Float64Array => {
    const out = new Float64Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = src[i] * scale;
    return out;
  };

  return {
    grads: {
      dW_xh: scaleArr(grads.dW_xh),
      dW_hh: scaleArr(grads.dW_hh),
      db_h: scaleArr(grads.db_h),
      dW_hy: scaleArr(grads.dW_hy),
      db_y: scaleArr(grads.db_y),
    },
    norm,
    clipped,
    scale,
  };
}

/* ------------------------------------------------------------------ Pascanu 1D cliff */

export interface CliffEval {
  hFinal: number;
  loss: number;
  dw: number;
  db: number;
  gradNorm: number;
}

/**
 * Pascanu, Mikolov & Bengio (2013) 1-unit scalar RNN:
 *   h_t = tanh(w * h_{t-1} + b),  t = 1 .. T,  h_0 = 0.5
 *   L(w, b) = 0.5 * (h_T - target)^2
 * Exhibits a sharp cliff where the fixed point jumps across the diagonal ridge.
 */
export function evalPascanuCliff(
  w: number,
  b: number,
  T = 50,
  h0 = 0.5,
  target = -0.5,
): CliffEval {
  const hs = new Float64Array(T + 1);
  hs[0] = h0;
  for (let t = 1; t <= T; t++) hs[t] = Math.tanh(w * hs[t - 1] + b);

  const hFinal = hs[T];
  const loss = 0.5 * (hFinal - target) * (hFinal - target);
  let dh = hFinal - target;
  let dw = 0;
  let db = 0;
  for (let t = T; t >= 1; t--) {
    const dz = dh * (1 - hs[t] * hs[t]);
    dw += dz * hs[t - 1];
    db += dz;
    dh = dz * w;
  }
  return { hFinal, loss, dw, db, gradNorm: Math.hypot(dw, db) };
}

export interface CliffTrajectoryPoint {
  step: number;
  w: number;
  b: number;
  loss: number;
  gradNorm: number;
  clipped: boolean;
}

export function runPascanuCliff(opts: {
  w0?: number;
  b0?: number;
  lr?: number;
  maxNorm?: number | null;
  iterations?: number;
  T?: number;
} = {}): CliffTrajectoryPoint[] {
  let w = opts.w0 ?? 2.0;
  let b = opts.b0 ?? 0.5;
  const lr = opts.lr ?? 0.2;
  const maxNorm = opts.maxNorm === undefined ? 1.0 : opts.maxNorm;
  const iterations = opts.iterations ?? 40;
  const T = opts.T ?? 50;

  const trace: CliffTrajectoryPoint[] = [];
  for (let step = 0; step <= iterations; step++) {
    const ev = evalPascanuCliff(w, b, T);
    const clipped = maxNorm !== null && ev.gradNorm > maxNorm;
    trace.push({ step, w, b, loss: ev.loss, gradNorm: ev.gradNorm, clipped });
    const scale = clipped && maxNorm !== null ? maxNorm / ev.gradNorm : 1;
    w -= lr * ev.dw * scale;
    b -= lr * ev.db * scale;
  }
  return trace;
}

/* ------------------------------------------------------------------ Echo task & Adam trainer */

export const ECHO_VOCAB = 4;
export const ECHO_HIDDEN = 16;

export interface EchoSample {
  symbols: Int32Array;
  xs: Float64Array[];
  targets: Int32Array;
}

/** Generate one random symbol stream of length T and targets shifted by `delay` steps. */
export function makeEchoSample(T: number, delay: number, rand: () => number, vocab = ECHO_VOCAB): EchoSample {
  const symbols = new Int32Array(T);
  const targets = new Int32Array(T);
  for (let t = 0; t < T; t++) {
    symbols[t] = Math.floor(rand() * vocab);
    targets[t] = t >= delay ? symbols[t - delay] : 0;
  }
  return { symbols, xs: sequenceToOneHot(symbols, vocab), targets };
}

export interface EchoTrainerOptions {
  delay?: number;
  /** Truncation horizon K (0 = full BPTT, 1..12 = cut every K steps). */
  truncate?: number;
  /** Initial spectral radius ρ(W_hh). */
  spectral?: number;
  /** Global gradient norm clip threshold (null disables clipping). */
  clipNorm?: number | null;
  lr?: number;
  batchSize?: number;
  hiddenSize?: number;
  seed?: number;
}

export interface EchoEvalSummary {
  accuracy: number;
  loss: number;
  perplexity: number;
  tapeSymbols: Int32Array;
  tapeTargets: Int32Array;
  tapePreds: Int32Array;
  tapeHidden: Float64Array[];
  gradProfile: Float64Array;
  rho: number;
}

function zeroGrads(p: RnnParams): RnnGrads {
  return {
    dW_xh: new Float64Array(p.W_xh.length),
    dW_hh: new Float64Array(p.W_hh.length),
    db_h: new Float64Array(p.b_h.length),
    dW_hy: new Float64Array(p.W_hy.length),
    db_y: new Float64Array(p.b_y.length),
  };
}

function addGrads(acc: RnnGrads, g: RnnGrads, scale: number): void {
  for (let i = 0; i < acc.dW_xh.length; i++) acc.dW_xh[i] += g.dW_xh[i] * scale;
  for (let i = 0; i < acc.dW_hh.length; i++) acc.dW_hh[i] += g.dW_hh[i] * scale;
  for (let i = 0; i < acc.db_h.length; i++) acc.db_h[i] += g.db_h[i] * scale;
  for (let i = 0; i < acc.dW_hy.length; i++) acc.dW_hy[i] += g.dW_hy[i] * scale;
  for (let i = 0; i < acc.db_y.length; i++) acc.db_y[i] += g.db_y[i] * scale;
}

/**
 * Fast, deterministic Adam-trained Echo RNN driven purely by sfc32 (`uniform`).
 * Used by both unit tests and the interactive `RnnEcho` live figure.
 */
export class EchoTrainer {
  readonly delay: number;
  readonly truncate: number;
  readonly spectral: number;
  readonly clipNorm: number | null;
  readonly lr: number;
  readonly batchSize: number;
  readonly trainT: number;
  readonly params: RnnParams;

  steps = 0;
  lastLoss = Math.log(ECHO_VOCAB);
  lastGradNorm = 0;
  clipCount = 0;

  private readonly dataRand: () => number;
  private readonly testSamples: EchoSample[];
  private readonly tapeSample: EchoSample;
  private readonly profileSeqs: Float64Array[][];
  private readonly m: Float64Array[];
  private readonly v: Float64Array[];

  constructor(opts: EchoTrainerOptions = {}) {
    this.delay = opts.delay ?? 3;
    this.truncate = opts.truncate ?? 0;
    this.spectral = opts.spectral ?? 1.0;
    this.clipNorm = opts.clipNorm === undefined ? 1.0 : opts.clipNorm;
    this.lr = opts.lr ?? 0.015;
    this.batchSize = opts.batchSize ?? 12;
    const hiddenSize = opts.hiddenSize ?? ECHO_HIDDEN;
    const seed = opts.seed ?? 3;

    this.trainT = Math.max(16, 2 * this.delay + 8);
    this.params = initRnn(ECHO_VOCAB, hiddenSize, ECHO_VOCAB, seed, this.spectral);
    this.dataRand = uniform(seed * 97 + 11);

    const testRand = uniform(1201);
    this.testSamples = Array.from({ length: 16 }, () => makeEchoSample(32, this.delay, testRand));
    this.tapeSample = makeEchoSample(22, this.delay, uniform(1409));
    const profRand = uniform(1307);
    this.profileSeqs = Array.from({ length: 12 }, () => makeEchoSample(20, this.delay, profRand).xs);

    const ps = this.paramArrays();
    this.m = ps.map((a) => new Float64Array(a.length));
    this.v = ps.map((a) => new Float64Array(a.length));
  }

  private paramArrays(): Float64Array[] {
    return [this.params.W_xh, this.params.W_hh, this.params.b_h, this.params.W_hy, this.params.b_y];
  }

  /** Perform `n` Adam updates on fresh random echo mini-batches. */
  step(n = 1): void {
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const ps = this.paramArrays();

    for (let s = 0; s < n; s++) {
      const acc = zeroGrads(this.params);
      let batchLoss = 0;
      const invB = 1 / this.batchSize;

      for (let b = 0; b < this.batchSize; b++) {
        const sample = makeEchoSample(this.trainT, this.delay, this.dataRand);
        const res = rnnLossAndBptt(this.params, sample.xs, Array.from(sample.targets), {
          truncate: this.truncate,
          startStep: this.delay,
        });
        batchLoss += res.loss * invB;
        addGrads(acc, res.grads, invB);
      }

      this.lastLoss = batchLoss;
      let activeGrads: RnnGrads = acc;
      if (this.clipNorm !== null) {
        const cl = clipGradients(acc, this.clipNorm);
        this.lastGradNorm = cl.norm;
        if (cl.clipped) this.clipCount++;
        activeGrads = cl.grads;
      } else {
        this.lastGradNorm = globalGradNorm(acc);
      }

      this.steps++;
      const b1c = 1 - b1 ** this.steps;
      const b2c = 1 - b2 ** this.steps;
      const gs = [
        activeGrads.dW_xh,
        activeGrads.dW_hh,
        activeGrads.db_h,
        activeGrads.dW_hy,
        activeGrads.db_y,
      ];

      for (let k = 0; k < ps.length; k++) {
        const P = ps[k];
        const G = gs[k];
        const M = this.m[k];
        const V = this.v[k];
        for (let i = 0; i < P.length; i++) {
          M[i] = b1 * M[i] + (1 - b1) * G[i];
          V[i] = b2 * V[i] + (1 - b2) * G[i] * G[i];
          P[i] -= (this.lr * (M[i] / b1c)) / (Math.sqrt(V[i] / b2c) + eps);
        }
      }
    }
  }

  /** Evaluate accuracy, loss, tape predictions, and per-lag gradient norm profile. */
  evaluate(maxLag = 12): EchoEvalSummary {
    let correct = 0;
    let total = 0;
    let lossSum = 0;

    for (const sample of this.testSamples) {
      const cache = rnnForward(this.params, sample.xs);
      for (let t = this.delay; t < cache.T; t++) {
        const p = cache.probs[t];
        let best = 0;
        for (let c = 1; c < p.length; c++) if (p[c] > p[best]) best = c;
        if (best === sample.targets[t]) correct++;
        lossSum += crossEntropyLoss(p, sample.targets[t]);
        total++;
      }
    }

    const tapeCache = rnnForward(this.params, this.tapeSample.xs);
    const tapePreds = new Int32Array(tapeCache.T);
    for (let t = 0; t < tapeCache.T; t++) {
      const p = tapeCache.probs[t];
      let best = 0;
      for (let c = 1; c < p.length; c++) if (p[c] > p[best]) best = c;
      tapePreds[t] = best;
    }

    const meanLoss = lossSum / Math.max(1, total);
    const gradProfile = gradThroughTime(this.params, this.profileSeqs, maxLag, this.truncate, 1309);
    const rho = spectralRadius(this.params.W_hh, this.params.hiddenSize);

    return {
      accuracy: correct / Math.max(1, total),
      loss: meanLoss,
      perplexity: perplexity(meanLoss),
      tapeSymbols: this.tapeSample.symbols,
      tapeTargets: this.tapeSample.targets,
      tapePreds,
      tapeHidden: tapeCache.hs,
      gradProfile,
      rho,
    };
  }
}
