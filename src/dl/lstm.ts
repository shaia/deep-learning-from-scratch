/**
 * Module 07 — Long Short-Term Memory (Hochreiter & Schmidhuber 1997; Gers, Schmidhuber & Cummins 2000).
 *
 * Pure TypeScript computational core for lesson 7.1 and its live figure (`LstmLatch`).
 * Implements:
 * - Full LSTM layer forward pass (`i_t, f_t, o_t, g_t`, `c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t`,
 *   `h_t = o_t ⊙ tanh(c_t)`) with configurable gate-bias initialisation (`b_f`, `b_i`).
 * - Full BPTT backward pass AND Hochreiter & Schmidhuber's 1997 cell-only backward pass
 *   (`cellOnly = true`, blocking indirect gate-recurrency paths so `∂c_T/∂c_t = ∏ f_k`).
 * - Elman RNN layer for direct Latch and gradient-through-time comparison.
 * - Memory timescale formula `tau(b_f) = 1 / (1 - sigmoid(b_f)) = 1 + exp(b_f)` and
 *   parameter-count comparator (`4 * H * (D + H + 1)` vs RNN `H * (D + H + 1)`).
 * - The Latch toy task (remember initial signal across `T - 1` distractors) using `uniform`
 *   (sfc32) from `~/dl/perceptron`.
 */

import { uniform } from '~/dl/perceptron';

export const LATCH_NS = 4; // signals A, B, C, D -> 0..3
export const LATCH_ND = 4; // distractors w, x, y, z -> 4..7
export const LATCH_V = LATCH_NS + LATCH_ND; // 8 one-hot input symbols

/* ------------------------------------------------------------------ scalars & formulas */

/** Overflow-safe logistic sigmoid matching C/Python nanograd. */
export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/**
 * Characteristic memory timescale of a cell initialised with forget-gate bias `bf`:
 *   tau(b_f) = 1 / (1 - sigma(b_f)) = 1 + exp(b_f).
 */
export function memoryTimescale(bf: number): number {
  return 1 / (1 - sigmoid(bf));
}

/** Closed-form equivalent `1 + exp(b_f)` of the characteristic memory timescale. */
export function memoryTimescaleExp(bf: number): number {
  return 1 + Math.exp(bf);
}

/** Number of parameters in a single LSTM layer of input dim `D` and hidden size `H`: 4H(D + H + 1). */
export function lstmParamCount(D: number, H: number): number {
  return 4 * H * (D + H + 1);
}

/** Number of parameters in a single Elman RNN layer of input dim `D` and hidden size `H`: H(D + H + 1). */
export function rnnParamCount(D: number, H: number): number {
  return H * (D + H + 1);
}

/** Ratio of LSTM parameters to RNN parameters for the same `(D, H)` — always 4. */
export function lstmToRnnParamRatio(D: number, H: number): number {
  return lstmParamCount(D, H) / rnnParamCount(D, H);
}

/** Standard normal draw via Box–Muller using a seeded `uniform` (sfc32) generator. */
function gauss(rand: () => number): number {
  let u = rand();
  while (u <= 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

/** Xavier normal weight matrix (row-major `nIn × nOut`, std = sqrt(1 / nIn)). */
export function xavierMatrix(nIn: number, nOut: number, rand: () => number): Float64Array {
  const W = new Float64Array(nIn * nOut);
  const std = Math.sqrt(1 / nIn);
  for (let i = 0; i < W.length; i++) W[i] = std * gauss(rand);
  return W;
}

/* ------------------------------------------------------------------ LSTM layer */

export interface LstmParams {
  readonly D: number;
  readonly H: number;
  /** Input-to-gates matrix, row-major `D × 4H`, gate order `[i | f | g | o]`. */
  Wx: Float64Array;
  /** Hidden-to-gates matrix, row-major `H × 4H`, gate order `[i | f | g | o]`. */
  Wh: Float64Array;
  /** Gate bias vector of length `4H`, order `[i | f | g | o]`. */
  b: Float64Array;
}

export interface LstmInitOptions {
  seed?: number;
  bi?: number;
  bf?: number;
  bg?: number;
  bo?: number;
}

/** Initialise an LSTM layer with Xavier weights and configurable gate biases. */
export function initLstm(D: number, H: number, opts: LstmInitOptions = {}): LstmParams {
  const rand = uniform(opts.seed ?? 7);
  const H4 = 4 * H;
  const Wx = xavierMatrix(D, H4, rand);
  const Wh = xavierMatrix(H, H4, rand);
  const b = new Float64Array(H4);
  if (opts.bi !== undefined) b.fill(opts.bi, 0, H);
  if (opts.bf !== undefined) b.fill(opts.bf, H, 2 * H);
  if (opts.bg !== undefined) b.fill(opts.bg, 2 * H, 3 * H);
  if (opts.bo !== undefined) b.fill(opts.bo, 3 * H, 4 * H);
  return { D, H, Wx, Wh, b };
}

export interface LstmCache {
  readonly T: number;
  readonly m: number;
  readonly H: number;
  /** Hidden states `h_t`, shape `(T, m, H)`. */
  Hstates: Float64Array;
  /** Cell states `c_t`, shape `(T, m, H)`. */
  C: Float64Array;
  /** `tanh(c_t)`, shape `(T, m, H)`. */
  TC: Float64Array;
  /** Activated gates `[i | f | g | o]`, shape `(T, m, 4H)`. */
  G: Float64Array;
}

/**
 * LSTM forward pass over `T` steps and batch size `m`.
 * `X` has shape `(T, m, D)` flattened in time-major order `((t * m + i) * D + d)`.
 * Optional `frozenH` substitutes a constant copy for `h_{t-1}` (used to finite-difference-check
 * Hochreiter & Schmidhuber's 1997 cell-only gradient).
 */
export function lstmForward(
  params: LstmParams,
  X: Float64Array,
  T: number,
  m: number,
  h0?: Float64Array,
  c0?: Float64Array,
  frozenH?: Float64Array,
): LstmCache {
  const { D, H, Wx, Wh, b } = params;
  const H4 = 4 * H;
  const Hstates = new Float64Array(T * m * H);
  const C = new Float64Array(T * m * H);
  const TC = new Float64Array(T * m * H);
  const G = new Float64Array(T * m * H4);
  const z = new Float64Array(H4);
  const hSrc = frozenH ?? Hstates;

  for (let t = 0; t < T; t++) {
    for (let i = 0; i < m; i++) {
      const p = t * m + i;
      const xo = p * D;
      for (let j = 0; j < H4; j++) z[j] = b[j];
      for (let d = 0; d < D; d++) {
        const xd = X[xo + d];
        if (xd === 0) continue;
        const wo = d * H4;
        for (let j = 0; j < H4; j++) z[j] += xd * Wx[wo + j];
      }
      if (t > 0 || h0) {
        const po = t > 0 ? ((t - 1) * m + i) * H : i * H;
        const hArr = t > 0 ? hSrc : (frozenH ? h0! : h0!);
        for (let k = 0; k < H; k++) {
          const hk = hArr[po + k];
          if (hk === 0) continue;
          const wo = k * H4;
          for (let j = 0; j < H4; j++) z[j] += hk * Wh[wo + j];
        }
      }
      const ho = p * H;
      const go = p * H4;
      const cPrevBase = t > 0 ? ((t - 1) * m + i) * H : i * H;
      for (let j = 0; j < H; j++) {
        const ig = sigmoid(z[j]);
        const fg = sigmoid(z[H + j]);
        const gg = Math.tanh(z[2 * H + j]);
        const og = sigmoid(z[3 * H + j]);
        G[go + j] = ig;
        G[go + H + j] = fg;
        G[go + 2 * H + j] = gg;
        G[go + 3 * H + j] = og;
        const cPrev = t > 0 ? C[cPrevBase + j] : (c0 ? c0[cPrevBase + j] : 0);
        const c = fg * cPrev + ig * gg;
        const tc = Math.tanh(c);
        C[ho + j] = c;
        TC[ho + j] = tc;
        Hstates[ho + j] = og * tc;
      }
    }
  }
  return { T, m, H, Hstates, C, TC, G };
}

export interface LstmBackwardOptions {
  /** If true, cut the indirect gate-recurrency gradient `dh_next = 0` (Hochreiter & Schmidhuber 1997). */
  cellOnly?: boolean;
  h0?: Float64Array;
  c0?: Float64Array;
}

export interface LstmGrads {
  dX: Float64Array;
  dWx: Float64Array;
  dWh: Float64Array;
  db: Float64Array;
  dh0: Float64Array;
  dc0: Float64Array;
  dZ: Float64Array;
  dC: Float64Array;
}

/**
 * LSTM backward pass (full BPTT or 1997 cell-only).
 * `dH` has shape `(T, m, H)` — upstream gradient on hidden states `h_t`.
 */
export function lstmBackward(
  params: LstmParams,
  X: Float64Array,
  cache: LstmCache,
  dH: Float64Array,
  opts: LstmBackwardOptions = {},
): LstmGrads {
  const { D, H, Wx, Wh } = params;
  const { T, m, Hstates, C, TC, G } = cache;
  const H4 = 4 * H;
  const cellOnly = opts.cellOnly ?? false;
  const h0 = opts.h0;
  const c0 = opts.c0;

  const dX = new Float64Array(T * m * D);
  const dWx = new Float64Array(D * H4);
  const dWh = new Float64Array(H * H4);
  const db = new Float64Array(H4);
  const dZ = new Float64Array(T * m * H4);
  const dC = new Float64Array(T * m * H);
  const dhNext = new Float64Array(m * H);
  const dcNext = new Float64Array(m * H);
  const dz = new Float64Array(H4);

  for (let t = T - 1; t >= 0; t--) {
    for (let i = 0; i < m; i++) {
      const p = t * m + i;
      const ho = p * H;
      const go = p * H4;
      const no = i * H;
      const cPrevBase = t > 0 ? ((t - 1) * m + i) * H : i * H;

      for (let j = 0; j < H; j++) {
        const dh = dH[ho + j] + dhNext[no + j];
        const ig = G[go + j];
        const fg = G[go + H + j];
        const gg = G[go + 2 * H + j];
        const og = G[go + 3 * H + j];
        const tc = TC[ho + j];

        const dc = dcNext[no + j] + dh * og * (1 - tc * tc);
        dC[ho + j] = dc;
        const cPrev = t > 0 ? C[cPrevBase + j] : (c0 ? c0[cPrevBase + j] : 0);

        dz[j] = dc * gg * ig * (1 - ig);
        dz[H + j] = dc * cPrev * fg * (1 - fg);
        dz[2 * H + j] = dc * ig * (1 - gg * gg);
        dz[3 * H + j] = dh * tc * og * (1 - og);
        dcNext[no + j] = dc * fg;
      }

      dZ.set(dz, go);

      // dX[t, i] = dz * Wx^T, dWx += X[t, i]^T * dz, db += dz
      const xo = p * D;
      for (let j = 0; j < H4; j++) db[j] += dz[j];
      for (let d = 0; d < D; d++) {
        const xd = X[xo + d];
        const wo = d * H4;
        let dxVal = 0;
        for (let j = 0; j < H4; j++) {
          const dzj = dz[j];
          dxVal += dzj * Wx[wo + j];
          if (xd !== 0) dWx[wo + j] += xd * dzj;
        }
        dX[xo + d] = dxVal;
      }

      // dWh += h_{t-1}^T * dz
      if (t > 0 || h0) {
        const po = t > 0 ? ((t - 1) * m + i) * H : i * H;
        const hArr = t > 0 ? Hstates : h0!;
        for (let k = 0; k < H; k++) {
          const hk = hArr[po + k];
          if (hk === 0) continue;
          const wo = k * H4;
          for (let j = 0; j < H4; j++) dWh[wo + j] += hk * dz[j];
        }
      }

      // dh_next = 0 if cellOnly else dz * Wh^T
      if (cellOnly) {
        for (let k = 0; k < H; k++) dhNext[no + k] = 0;
      } else {
        for (let k = 0; k < H; k++) {
          let s = 0;
          const wo = k * H4;
          for (let j = 0; j < H4; j++) s += dz[j] * Wh[wo + j];
          dhNext[no + k] = s;
        }
      }
    }
  }

  return { dX, dWx, dWh, db, dh0: dhNext, dc0: dcNext, dZ, dC };
}

/**
 * Exact Constant Error Carousel product `∏_{k = tFrom + 1}^{tTo} f_k` for one cell unit
 * in one sequence: always strictly in `(0, 1]` because every forget gate `f_k ∈ (0, 1)`.
 */
export function carouselProduct(
  cache: LstmCache,
  tFrom: number,
  tTo: number,
  sampleIdx = 0,
  unitIdx = 0,
): number {
  const { m, H, G } = cache;
  const H4 = 4 * H;
  let prod = 1;
  for (let t = tFrom + 1; t <= tTo; t++) {
    const go = (t * m + sampleIdx) * H4;
    prod *= G[go + H + unitIdx];
  }
  return prod;
}

/* ------------------------------------------------------------------ Elman RNN (comparison) */

export interface RnnParams {
  readonly D: number;
  readonly H: number;
  Wxh: Float64Array;
  Whh: Float64Array;
  bh: Float64Array;
}

export function initRnn(D: number, H: number, seed = 7): RnnParams {
  const rand = uniform(seed);
  return {
    D,
    H,
    Wxh: xavierMatrix(D, H, rand),
    Whh: xavierMatrix(H, H, rand),
    bh: new Float64Array(H),
  };
}

export function rnnForward(
  params: RnnParams,
  X: Float64Array,
  T: number,
  m: number,
  h0?: Float64Array,
): Float64Array {
  const { D, H, Wxh, Whh, bh } = params;
  const Hstates = new Float64Array(T * m * H);
  const z = new Float64Array(H);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < m; i++) {
      const p = t * m + i;
      const xo = p * D;
      for (let j = 0; j < H; j++) z[j] = bh[j];
      for (let d = 0; d < D; d++) {
        const xd = X[xo + d];
        if (xd === 0) continue;
        const wo = d * H;
        for (let j = 0; j < H; j++) z[j] += xd * Wxh[wo + j];
      }
      if (t > 0 || h0) {
        const po = t > 0 ? ((t - 1) * m + i) * H : i * H;
        const hArr = t > 0 ? Hstates : h0!;
        for (let k = 0; k < H; k++) {
          const hk = hArr[po + k];
          if (hk === 0) continue;
          const wo = k * H;
          for (let j = 0; j < H; j++) z[j] += hk * Whh[wo + j];
        }
      }
      const ho = p * H;
      for (let j = 0; j < H; j++) Hstates[ho + j] = Math.tanh(z[j]);
    }
  }
  return Hstates;
}

export function rnnBackward(
  params: RnnParams,
  X: Float64Array,
  Hstates: Float64Array,
  T: number,
  m: number,
  dH: Float64Array,
  h0?: Float64Array,
): { dX: Float64Array; dWxh: Float64Array; dWhh: Float64Array; dbh: Float64Array } {
  const { D, H, Wxh, Whh } = params;
  const dX = new Float64Array(T * m * D);
  const dWxh = new Float64Array(D * H);
  const dWhh = new Float64Array(H * H);
  const dbh = new Float64Array(H);
  const dhNext = new Float64Array(m * H);
  const dz = new Float64Array(H);

  for (let t = T - 1; t >= 0; t--) {
    for (let i = 0; i < m; i++) {
      const p = t * m + i;
      const ho = p * H;
      const no = i * H;
      for (let j = 0; j < H; j++) {
        const h = Hstates[ho + j];
        const dh = dH[ho + j] + dhNext[no + j];
        dz[j] = dh * (1 - h * h);
        dbh[j] += dz[j];
      }
      const xo = p * D;
      for (let d = 0; d < D; d++) {
        const xd = X[xo + d];
        const wo = d * H;
        let dxVal = 0;
        for (let j = 0; j < H; j++) {
          dxVal += dz[j] * Wxh[wo + j];
          if (xd !== 0) dWxh[wo + j] += xd * dz[j];
        }
        dX[xo + d] = dxVal;
      }
      if (t > 0 || h0) {
        const po = t > 0 ? ((t - 1) * m + i) * H : i * H;
        const hArr = t > 0 ? Hstates : h0!;
        for (let k = 0; k < H; k++) {
          const hk = hArr[po + k];
          if (hk === 0) continue;
          const wo = k * H;
          for (let j = 0; j < H; j++) dWhh[wo + j] += hk * dz[j];
        }
      }
      for (let k = 0; k < H; k++) {
        let s = 0;
        const wo = k * H;
        for (let j = 0; j < H; j++) s += dz[j] * Whh[wo + j];
        dhNext[no + k] = s;
      }
    }
  }
  return { dX, dWxh, dWhh, dbh };
}

/* ------------------------------------------------------------------ Latch task & analysis */

/**
 * Generate `m` Latch sequences of length `T` (time-major `S[t * m + i]`):
 * step 0 is a signal in `0..3` (A, B, C, D); steps `1..T-1` are distractors in `4..7` (w, x, y, z).
 */
export function makeLatchSequences(T: number, m: number, rand: () => number): Int32Array {
  const S = new Int32Array(T * m);
  for (let i = 0; i < m; i++) {
    S[i] = Math.floor(rand() * LATCH_NS);
    for (let t = 1; t < T; t++) {
      S[t * m + i] = LATCH_NS + Math.floor(rand() * LATCH_ND);
    }
  }
  return S;
}

/** One-hot encode `(T, m)` symbol indices into `(T, m, V)` `Float64Array`. */
export function oneHotLatch(S: Int32Array, T: number, m: number, V = LATCH_V): Float64Array {
  const X = new Float64Array(T * m * V);
  for (let p = 0; p < T * m; p++) {
    X[p * V + S[p]] = 1;
  }
  return X;
}

export interface GradientProfile {
  /** Relative gradient norm `||∂L/∂x_t|| / ||∂L/∂x_{T-1}||` for `t = 0 .. T-1`. */
  inputGrad: Float64Array;
  /** Relative cell gradient norm `||∂L/∂c_t|| / ||∂L/∂c_{T-1}||` for `t = 0 .. T-1` (LSTM only). */
  cellGrad: Float64Array | null;
}

/**
 * Send a unit-norm random gradient into `h_{T-1}` on `m` Latch sequences of length `T`
 * and measure relative gradient magnitude at every step `t = 0 .. T-1`.
 */
export function measureLstmGradientProfile(
  params: LstmParams,
  T: number,
  m = 16,
  opts: { seed?: number; cellOnly?: boolean } = {},
): GradientProfile {
  const rand = uniform(opts.seed ?? 101);
  const S = makeLatchSequences(T, m, rand);
  const X = oneHotLatch(S, T, m, params.D);
  const cache = lstmForward(params, X, T, m);
  const dH = new Float64Array(T * m * params.H);
  for (let i = 0; i < m; i++) {
    let n2 = 0;
    const base = ((T - 1) * m + i) * params.H;
    for (let j = 0; j < params.H; j++) {
      const v = gauss(rand);
      dH[base + j] = v;
      n2 += v * v;
    }
    const inv = 1 / Math.sqrt(n2);
    for (let j = 0; j < params.H; j++) dH[base + j] *= inv;
  }
  const grads = lstmBackward(params, X, cache, dH, { cellOnly: opts.cellOnly ?? false });
  const inputGrad = new Float64Array(T);
  const cellGrad = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let sumX = 0;
    let sumC = 0;
    for (let i = 0; i < m; i++) {
      const p = t * m + i;
      let nx = 0;
      for (let d = 0; d < params.D; d++) {
        const v = grads.dX[p * params.D + d];
        nx += v * v;
      }
      sumX += Math.sqrt(nx);
      let nc = 0;
      for (let j = 0; j < params.H; j++) {
        const v = grads.dC[p * params.H + j];
        nc += v * v;
      }
      sumC += Math.sqrt(nc);
    }
    inputGrad[t] = sumX / m;
    cellGrad[t] = sumC / m;
  }
  const xEnd = inputGrad[T - 1] > 0 ? inputGrad[T - 1] : 1;
  const cEnd = cellGrad[T - 1] > 0 ? cellGrad[T - 1] : 1;
  for (let t = 0; t < T; t++) {
    inputGrad[t] /= xEnd;
    cellGrad[t] /= cEnd;
  }
  return { inputGrad, cellGrad };
}

/** Same gradient-through-time measurement for an Elman RNN (`||∂L/∂x_t|| / ||∂L/∂x_{T-1}||`). */
export function measureRnnGradientProfile(
  params: RnnParams,
  T: number,
  m = 16,
  seed = 101,
): GradientProfile {
  const rand = uniform(seed);
  const S = makeLatchSequences(T, m, rand);
  const X = oneHotLatch(S, T, m, params.D);
  const Hstates = rnnForward(params, X, T, m);
  const dH = new Float64Array(T * m * params.H);
  for (let i = 0; i < m; i++) {
    let n2 = 0;
    const base = ((T - 1) * m + i) * params.H;
    for (let j = 0; j < params.H; j++) {
      const v = gauss(rand);
      dH[base + j] = v;
      n2 += v * v;
    }
    const inv = 1 / Math.sqrt(n2);
    for (let j = 0; j < params.H; j++) dH[base + j] *= inv;
  }
  const grads = rnnBackward(params, X, Hstates, T, m, dH);
  const inputGrad = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let sumX = 0;
    for (let i = 0; i < m; i++) {
      const p = t * m + i;
      let nx = 0;
      for (let d = 0; d < params.D; d++) {
        const v = grads.dX[p * params.D + d];
        nx += v * v;
      }
      sumX += Math.sqrt(nx);
    }
    inputGrad[t] = sumX / m;
  }
  const xEnd = inputGrad[T - 1] > 0 ? inputGrad[T - 1] : 1;
  for (let t = 0; t < T; t++) inputGrad[t] /= xEnd;
  return { inputGrad, cellGrad: null };
}

export interface GateTrace {
  /** Mean forget gate across hidden units at each step `t = 0 .. T-1`. */
  meanF: Float64Array;
  /** Mean input gate across hidden units at each step `t = 0 .. T-1`. */
  meanI: Float64Array;
  /** Mean output gate across hidden units at each step `t = 0 .. T-1`. */
  meanO: Float64Array;
  /** Mean absolute cell state `|c_t|` across hidden units at each step `t = 0 .. T-1`. */
  meanAbsC: Float64Array;
  /** Signed cell state of representative unit 0 at each step `t = 0 .. T-1`. */
  cell0: Float64Array;
}

/** Run one Latch sequence through an LSTM and extract per-step gate and cell traces. */
export function computeGateTrace(params: LstmParams, S: Int32Array, T: number): GateTrace {
  const X = oneHotLatch(S, T, 1, params.D);
  const cache = lstmForward(params, X, T, 1);
  const { H, G, C } = cache;
  const H4 = 4 * H;
  const meanF = new Float64Array(T);
  const meanI = new Float64Array(T);
  const meanO = new Float64Array(T);
  const meanAbsC = new Float64Array(T);
  const cell0 = new Float64Array(T);

  for (let t = 0; t < T; t++) {
    const go = t * H4;
    const co = t * H;
    let si = 0;
    let sf = 0;
    let so = 0;
    let sc = 0;
    for (let j = 0; j < H; j++) {
      si += G[go + j];
      sf += G[go + H + j];
      so += G[go + 3 * H + j];
      sc += Math.abs(C[co + j]);
    }
    meanI[t] = si / H;
    meanF[t] = sf / H;
    meanO[t] = so / H;
    meanAbsC[t] = sc / H;
    cell0[t] = C[co];
  }
  return { meanF, meanI, meanO, meanAbsC, cell0 };
}

/* ------------------------------------------------------------------ Interactive Latch Trainer */

export interface LatchSnapshot {
  step: number;
  loss: number;
  acc: number;
  gradNorm: number;
  clipped: number;
  tau: number;
  /** Relative gradient reaching t=0 (`||∂c_T/∂c_0||` for LSTM or `||∂x_0||` for RNN). */
  gradRatio: number;
  /** Full LSTM cell gradient curve across `t = 0 .. T-1`. */
  lstmFullGrad: Float64Array;
  /** 1997 cell-only gradient curve across `t = 0 .. T-1`. */
  lstmCellOnlyGrad: Float64Array;
  /** Elman RNN input gradient curve across `t = 0 .. T-1`. */
  rnnGrad: Float64Array;
  /** Gate & cell state traces on the canonical display sequence. */
  trace: GateTrace;
  /** Display sequence symbols (length `T`). */
  seq: Int32Array;
  /** Predicted signal index (0..3) on the display sequence. */
  predSignal: number;
}

export type LatchMode = 'full' | 'cell-only' | 'compare-rnn';

/**
 * Lightweight deterministic Latch trainer for the interactive figure and tests.
 * Trains an LSTM (configured by `bf`, `bi`, `cellOnly`) and keeps a matched-seed RNN
 * baseline so all three gradient curves (`Full BPTT`, `Cell-only 1997`, `RNN`) can be
 * compared live at any lag `T` and forget-gate bias `b_f`.
 */
export class LatchSim {
  readonly lag: number;
  readonly bf: number;
  readonly bi: number;
  readonly mode: LatchMode;
  readonly H: number;
  readonly lstm: LstmParams;
  readonly rnn: RnnParams;
  Why: Float64Array;
  bo: Float64Array;

  stepCount = 0;
  loss = Math.log(LATCH_NS);
  acc = 0.25;
  gradNorm = 0;
  clipped = 0;

  private readonly dataRand: () => number;
  private readonly testS: Int32Array;
  private readonly displaySeq: Int32Array;
  private readonly m1: Float64Array[];
  private readonly v2: Float64Array[];

  constructor(opts: { lag?: number; bf?: number; bi?: number; mode?: LatchMode; H?: number; seed?: number } = {}) {
    this.lag = Math.max(4, Math.round(opts.lag ?? 50));
    this.bf = opts.bf ?? 3.0;
    this.bi = opts.bi ?? Math.min(0, -this.bf);
    this.mode = opts.mode ?? 'full';
    this.H = opts.H ?? 8;
    const seed = opts.seed ?? 7;

    this.lstm = initLstm(LATCH_V, this.H, { seed, bf: this.bf, bi: this.bi });
    this.rnn = initRnn(LATCH_V, this.H, seed);
    const headRand = uniform(seed + 100);
    this.Why = xavierMatrix(this.H, LATCH_NS, headRand);
    this.bo = new Float64Array(LATCH_NS);

    this.dataRand = uniform(seed + 200);
    this.testS = makeLatchSequences(this.lag, 24, uniform(seed + 300));
    this.displaySeq = makeLatchSequences(this.lag, 1, uniform(seed + 400));

    const ps = this.trainableParams();
    this.m1 = ps.map((p) => new Float64Array(p.length));
    this.v2 = ps.map((p) => new Float64Array(p.length));
    this.acc = this.evaluate();
  }

  private trainableParams(): Float64Array[] {
    if (this.mode === 'compare-rnn') {
      return [this.rnn.Wxh, this.rnn.Whh, this.rnn.bh, this.Why, this.bo];
    }
    return [this.lstm.Wx, this.lstm.Wh, this.lstm.b, this.Why, this.bo];
  }

  private logitsFromH(Hstates: Float64Array, T: number, m: number, i: number, out: Float64Array): void {
    const base = ((T - 1) * m + i) * this.H;
    for (let c = 0; c < LATCH_NS; c++) {
      let s = this.bo[c];
      for (let k = 0; k < this.H; k++) s += Hstates[base + k] * this.Why[k * LATCH_NS + c];
      out[c] = s;
    }
  }

  evaluate(): number {
    const m = 24;
    const X = oneHotLatch(this.testS, this.lag, m);
    const Hstates =
      this.mode === 'compare-rnn'
        ? rnnForward(this.rnn, X, this.lag, m)
        : lstmForward(this.lstm, X, this.lag, m).Hstates;
    const lg = new Float64Array(LATCH_NS);
    let ok = 0;
    for (let i = 0; i < m; i++) {
      this.logitsFromH(Hstates, this.lag, m, i, lg);
      let best = 0;
      for (let c = 1; c < LATCH_NS; c++) if (lg[c] > lg[best]) best = c;
      if (best === this.testS[i]) ok++;
    }
    return ok / m;
  }

  predictDisplay(): number {
    const X = oneHotLatch(this.displaySeq, this.lag, 1);
    const Hstates =
      this.mode === 'compare-rnn'
        ? rnnForward(this.rnn, X, this.lag, 1)
        : lstmForward(this.lstm, X, this.lag, 1).Hstates;
    const lg = new Float64Array(LATCH_NS);
    this.logitsFromH(Hstates, this.lag, 1, 0, lg);
    let best = 0;
    for (let c = 1; c < LATCH_NS; c++) if (lg[c] > lg[best]) best = c;
    return best;
  }

  /** Run `nUpdates` Adam updates (lr = 0.015, batch = 16, clip = 1.0). */
  trainSteps(nUpdates = 1): void {
    const batch = 16;
    const lr = 0.015;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const clip = 1.0;

    for (let u = 0; u < nUpdates; u++) {
      const S = makeLatchSequences(this.lag, batch, this.dataRand);
      const X = oneHotLatch(S, this.lag, batch);
      const isRnn = this.mode === 'compare-rnn';
      let Hstates: Float64Array;
      let cache: LstmCache | null = null;
      if (isRnn) {
        Hstates = rnnForward(this.rnn, X, this.lag, batch);
      } else {
        cache = lstmForward(this.lstm, X, this.lag, batch);
        Hstates = cache.Hstates;
      }

      const dH = new Float64Array(this.lag * batch * this.H);
      const gWhy = new Float64Array(this.H * LATCH_NS);
      const gbo = new Float64Array(LATCH_NS);
      const lg = new Float64Array(LATCH_NS);
      let totalLoss = 0;

      for (let i = 0; i < batch; i++) {
        this.logitsFromH(Hstates, this.lag, batch, i, lg);
        let mx = -Infinity;
        for (let c = 0; c < LATCH_NS; c++) if (lg[c] > mx) mx = lg[c];
        let sum = 0;
        for (let c = 0; c < LATCH_NS; c++) {
          lg[c] = Math.exp(lg[c] - mx);
          sum += lg[c];
        }
        const y = S[i];
        totalLoss += -Math.log(Math.max(1e-15, lg[y] / sum));
        const base = ((this.lag - 1) * batch + i) * this.H;
        for (let c = 0; c < LATCH_NS; c++) {
          const d = (lg[c] / sum - (c === y ? 1 : 0)) / batch;
          gbo[c] += d;
          for (let k = 0; k < this.H; k++) {
            gWhy[k * LATCH_NS + c] += Hstates[base + k] * d;
            dH[base + k] += d * this.Why[k * LATCH_NS + c];
          }
        }
      }

      this.loss = totalLoss / batch;
      let grads: Float64Array[];
      if (isRnn) {
        const rg = rnnBackward(this.rnn, X, Hstates, this.lag, batch, dH);
        grads = [rg.dWxh, rg.dWhh, rg.dbh, gWhy, gbo];
      } else {
        const lgRes = lstmBackward(this.lstm, X, cache!, dH, { cellOnly: this.mode === 'cell-only' });
        grads = [lgRes.dWx, lgRes.dWh, lgRes.db, gWhy, gbo];
      }

      let n2 = 0;
      for (const g of grads) for (let j = 0; j < g.length; j++) n2 += g[j] * g[j];
      const norm = Math.sqrt(n2);
      this.gradNorm = norm;
      if (norm > clip) {
        this.clipped++;
        const scale = clip / norm;
        for (const g of grads) for (let j = 0; j < g.length; j++) g[j] *= scale;
      }

      this.stepCount++;
      const b1c = 1 - b1 ** this.stepCount;
      const b2c = 1 - b2 ** this.stepCount;
      const ps = this.trainableParams();
      for (let k = 0; k < ps.length; k++) {
        const P = ps[k];
        const g = grads[k];
        const m1 = this.m1[k];
        const v2 = this.v2[k];
        for (let j = 0; j < P.length; j++) {
          m1[j] = b1 * m1[j] + (1 - b1) * g[j];
          v2[j] = b2 * v2[j] + (1 - b2) * g[j] * g[j];
          P[j] -= (lr * (m1[j] / b1c)) / (Math.sqrt(v2[j] / b2c) + eps);
        }
      }
    }
    this.acc = this.evaluate();
  }

  snapshot(): LatchSnapshot {
    const fullProf = measureLstmGradientProfile(this.lstm, this.lag, 8, { seed: 501, cellOnly: false });
    const cellProf = measureLstmGradientProfile(this.lstm, this.lag, 8, { seed: 501, cellOnly: true });
    const rnnProf = measureRnnGradientProfile(this.rnn, this.lag, 8, 501);
    const trace = computeGateTrace(this.lstm, this.displaySeq, this.lag);
    const lstmFullGrad = fullProf.cellGrad!;
    const lstmCellOnlyGrad = cellProf.cellGrad!;
    const rnnGrad = rnnProf.inputGrad;

    const gradRatio =
      this.mode === 'compare-rnn'
        ? rnnGrad[0]
        : this.mode === 'cell-only'
          ? lstmCellOnlyGrad[0]
          : lstmFullGrad[0];

    return {
      step: this.stepCount,
      loss: this.loss,
      acc: this.acc,
      gradNorm: this.gradNorm,
      clipped: this.clipped,
      tau: memoryTimescaleExp(this.bf),
      gradRatio,
      lstmFullGrad,
      lstmCellOnlyGrad,
      rnnGrad,
      trace,
      seq: this.displaySeq,
      predSignal: this.predictDisplay(),
    };
  }
}
