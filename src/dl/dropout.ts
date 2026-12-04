/**
 * Module 04 — AlexNet: Stride, Padding, Overlapping Pooling, ReLU at Depth, and Inverted Dropout.
 *
 * Pure TypeScript computational core for Lesson 4.1 and its live figure (DropoutLab).
 * Uses the platform's seeded sfc32 PRNG (`uniform` from ~/dl/perceptron) — never Math.random()
 * or mulberry32.
 */

import { uniform } from '~/dl/perceptron';

/* ------------------------------------------------------------------ PRNG helpers */

/** Standard normal draw via Box–Muller from a seeded uniform generator. */
export function gaussian(rand: () => number): number {
  let u = rand();
  while (u <= 1e-12) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

/* ------------------------------------------------------------------ Convolution & Pooling geometry */

/**
 * Spatial output dimension of a 1D/2D convolution or pooling layer:
 *   out = floor((size + 2 * padding - kernel) / stride) + 1
 */
export function convOutSize(size: number, kernel: number, stride = 1, padding = 0): number {
  if (stride <= 0 || kernel <= 0) throw new Error('kernel and stride must be positive');
  return Math.floor((size + 2 * padding - kernel) / stride) + 1;
}

/** Spatial output dimension of a pooling layer (including overlapping pooling when stride < pool). */
export function poolOutSize(size: number, pool: number, stride: number, padding = 0): number {
  return convOutSize(size, pool, stride, padding);
}

/**
 * 2D single-channel max pooling forward with arbitrary window size and stride (supports overlap
 * when stride < pool). Returns pooled values and flat winner indices into the input array.
 */
export function maxPool2dForward(
  x: Float64Array,
  h: number,
  w: number,
  pool: number,
  stride: number,
): { out: Float64Array; argmax: Int32Array; outH: number; outW: number } {
  const outH = poolOutSize(h, pool, stride, 0);
  const outW = poolOutSize(w, pool, stride, 0);
  const out = new Float64Array(outH * outW);
  const argmax = new Int32Array(outH * outW);
  for (let u = 0; u < outH; u++) {
    for (let v = 0; v < outW; v++) {
      let best = -Infinity;
      let bestIdx = -1;
      for (let p = 0; p < pool; p++) {
        for (let q = 0; q < pool; q++) {
          const idx = (u * stride + p) * w + (v * stride + q);
          const val = x[idx];
          if (bestIdx < 0 || val > best) {
            best = val;
            bestIdx = idx;
          }
        }
      }
      const o = u * outW + v;
      out[o] = best;
      argmax[o] = bestIdx;
    }
  }
  return { out, argmax, outH, outW };
}

/**
 * 2D max pooling backward using scatter-add (`+=`).
 * Essential for overlapping pooling (e.g. K=3, S=2): an input cell that wins multiple
 * overlapping windows must receive the SUM of upstream gradients, not an overwrite.
 */
export function maxPool2dBackward(
  gradOut: Float64Array,
  argmax: Int32Array,
  inputLen: number,
): Float64Array {
  const dX = new Float64Array(inputLen);
  for (let o = 0; o < gradOut.length; o++) {
    dX[argmax[o]] += gradOut[o];
  }
  return dX;
}

/* ------------------------------------------------------------------ ReLU vs tanh at depth */

/** Derivative of ReLU or tanh at pre-activation z. */
export function activationDeriv(kind: 'relu' | 'tanh', z: number): number {
  if (kind === 'relu') return z > 0 ? 1 : 0;
  const t = Math.tanh(z);
  return 1 - t * t;
}

/**
 * Product of activation derivatives across a chain of layers, measuring pure activation
 * attenuation of backpropagated gradients from output back to layer 1.
 */
export function chainGradientFactor(kind: 'relu' | 'tanh', preActivations: readonly number[]): number {
  let prod = 1;
  for (const z of preActivations) {
    prod *= activationDeriv(kind, z);
  }
  return prod;
}

/* ------------------------------------------------------------------ Inverted Dropout */

export interface DropoutForwardResult {
  out: Float64Array;
  mask: Float64Array;
  scale: number;
  kept: number;
}

/**
 * Inverted dropout forward pass:
 * - Training mode (`training = true` and `0 < p < 1`): each unit is kept with probability
 *   `1 - p` and multiplied by `scale = 1 / (1 - p)`, preserving E[y] = x.
 * - Evaluation mode (`training = false`) or `p = 0`: exact identity (`out = x`, `mask = 1`).
 */
export function dropoutForward(
  x: ArrayLike<number>,
  p: number,
  training: boolean,
  rand: () => number,
): DropoutForwardResult {
  if (p < 0 || p >= 1) throw new Error('dropout probability p must satisfy 0 <= p < 1');
  const n = x.length;
  const out = new Float64Array(n);
  const mask = new Float64Array(n);

  if (!training || p === 0) {
    for (let j = 0; j < n; j++) {
      mask[j] = 1;
      out[j] = x[j];
    }
    return { out, mask, scale: 1, kept: n };
  }

  const keep = 1 - p;
  const scale = 1 / keep;
  let kept = 0;
  for (let j = 0; j < n; j++) {
    if (rand() < keep) {
      mask[j] = scale;
      out[j] = x[j] * scale;
      kept++;
    } else {
      mask[j] = 0;
      out[j] = 0;
    }
  }
  return { out, mask, scale, kept };
}

/**
 * Inverted dropout backward pass:
 *   dL/dh = dL/dh_tilde * mask
 * Dropped units receive 0 gradient; surviving units receive gradients scaled by 1 / (1 - p).
 */
export function dropoutBackward(gradOut: ArrayLike<number>, mask: ArrayLike<number>): Float64Array {
  const n = gradOut.length;
  const gradIn = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    gradIn[j] = gradOut[j] * mask[j];
  }
  return gradIn;
}

/* ------------------------------------------------------------------ Local Response Normalization (LRN) */

/**
 * AlexNet's cross-channel Local Response Normalization at a single pixel across C channels:
 *   b_c = a_c / (k + alpha * sum_{j=max(0,c-r)}^{min(C-1,c+r)} a_j^2)^beta
 * where r = floor(n / 2). Default hyperparameters match Krizhevsky et al. (2012):
 * k = 2, n = 5, alpha = 1e-4, beta = 0.75.
 */
export function lrnPixelForward(
  a: ArrayLike<number>,
  n = 5,
  alpha = 1e-4,
  beta = 0.75,
  k = 2,
): Float64Array {
  const C = a.length;
  const r = Math.floor(n / 2);
  const out = new Float64Array(C);
  for (let c = 0; c < C; c++) {
    let sumSq = 0;
    const lo = Math.max(0, c - r);
    const hi = Math.min(C - 1, c + r);
    for (let j = lo; j <= hi; j++) sumSq += a[j] * a[j];
    out[c] = a[c] / Math.pow(k + alpha * sumSq, beta);
  }
  return out;
}

/* ------------------------------------------------------------------ Wide MLP on noisy two-moons */

export type Label = 0 | 1;

export interface MoonPoint {
  x: number;
  y: number;
  label: Label;
  flipped: boolean;
}

export interface DatasetSplit {
  train: MoonPoint[];
  val: MoonPoint[];
}

export const MOONS_DOMAIN = { xmin: -1.6, xmax: 2.6, ymin: -1.4, ymax: 1.9 } as const;

const normX = (x: number) => (x - 0.5) / 1.2;
const normY = (y: number) => (y - 0.25) / 0.8;

/** Generate noisy two-moons training and clean-label validation splits using sfc32. */
export function makeNoisyMoons(
  seed = 11,
  nTrain = 40,
  nVal = 240,
  noise = 0.28,
  labelFlipRate = 0.125,
): DatasetSplit {
  const rand = uniform(seed);
  const gen = (n: number): MoonPoint[] => {
    const pts: MoonPoint[] = [];
    for (let i = 0; i < n; i++) {
      const label = (i % 2) as Label;
      const t = Math.PI * rand();
      const bx = label === 0 ? Math.cos(t) : 1 - Math.cos(t);
      const by = label === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
      pts.push({
        x: bx + noise * gaussian(rand),
        y: by + noise * gaussian(rand),
        label,
        flipped: false,
      });
    }
    return pts;
  };

  const train = gen(nTrain);
  // Flip a deterministic subset of training labels to make memorization starkly visible
  const nFlips = Math.round(nTrain * labelFlipRate);
  for (let k = 0; k < nFlips; k++) {
    const idx = Math.floor(((k + 0.5) / nFlips) * nTrain);
    train[idx].label = (1 - train[idx].label) as Label;
    train[idx].flipped = true;
  }
  const val = gen(nVal);
  return { train, val };
}

interface DenseLayer {
  W: Float64Array;
  b: Float64Array;
  nIn: number;
  nOut: number;
}

function makeDense(nIn: number, nOut: number, rand: () => number): DenseLayer {
  const W = new Float64Array(nIn * nOut);
  const std = Math.sqrt(2 / nIn); // He initialization for ReLU
  for (let i = 0; i < W.length; i++) W[i] = std * gaussian(rand);
  return { W, b: new Float64Array(nOut), nIn, nOut };
}

function denseForward(L: DenseLayer, X: Float64Array, m: number): Float64Array {
  const Y = new Float64Array(m * L.nOut);
  for (let i = 0; i < m; i++) {
    const xOff = i * L.nIn;
    const yOff = i * L.nOut;
    for (let o = 0; o < L.nOut; o++) {
      let s = L.b[o];
      for (let k = 0; k < L.nIn; k++) s += X[xOff + k] * L.W[k * L.nOut + o];
      Y[yOff + o] = s;
    }
  }
  return Y;
}

export interface EvalMetrics {
  loss: number;
  acc: number;
}

export interface EpochRecord {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
}

/**
 * Wide 2 -> H -> H -> 2 ReLU MLP trained with Adam and inverted dropout on both hidden layers.
 * With H = 48 (~2,546 parameters) against 40 noisy points, p = 0 rapidly memorizes the training
 * set (including flipped labels) and suffers exploding validation loss, while p = 0.4–0.5
 * suppresses co-adaptation and keeps validation loss substantially lower.
 */
export class DropoutNet {
  readonly hidden: number;
  readonly lr: number;
  readonly layers: DenseLayer[];
  private m: Float64Array[];
  private v: Float64Array[];
  private t = 0;
  /** Latest per-layer inverted dropout mask (0 or 1/(1-p)) for the first sample / display. */
  lastMasks: Float64Array[];
  /** Latest dropout rate used for `lastMasks`. */
  lastP = 0;

  constructor(seed = 12, hidden = 48, lr = 0.015) {
    this.hidden = hidden;
    this.lr = lr;
    const rand = uniform(seed);
    this.layers = [
      makeDense(2, hidden, rand),
      makeDense(hidden, hidden, rand),
      makeDense(hidden, 2, rand),
    ];
    const params = this.layers.flatMap((L) => [L.W, L.b]);
    this.m = params.map((a) => new Float64Array(a.length));
    this.v = params.map((a) => new Float64Array(a.length));
    this.lastMasks = [
      new Float64Array(hidden).fill(1),
      new Float64Array(hidden).fill(1),
    ];
  }

  /** Draw a fresh display mask for training-mode visualization at dropout rate p. */
  sampleDisplayMask(p: number, rand: () => number): void {
    this.lastP = p;
    const ones = new Float64Array(this.hidden).fill(1);
    const m0 = dropoutForward(ones, p, p > 0, rand);
    const m1 = dropoutForward(ones, p, p > 0, rand);
    this.lastMasks = [m0.mask, m1.mask];
  }

  /**
   * Forward logits for a single point (x, y).
   * - `evalMode = true`: full network, no dropout, identity scaling.
   * - `evalMode = false`: thinned network using `this.lastMasks` (already scaled by 1/(1-p)).
   */
  logits(x: number, y: number, evalMode = true): [number, number] {
    let a: Float64Array = Float64Array.of(normX(x), normY(y));
    for (let l = 0; l < 3; l++) {
      a = denseForward(this.layers[l], a, 1);
      if (l < 2) {
        const mk = evalMode ? null : this.lastMasks[l];
        for (let j = 0; j < a.length; j++) {
          const r = a[j] > 0 ? a[j] : 0;
          a[j] = mk ? r * mk[j] : r;
        }
      }
    }
    return [a[0], a[1]];
  }

  /** Evaluate mean softmax cross-entropy loss and accuracy on a dataset split. */
  evaluate(pts: readonly MoonPoint[], evalMode = true): EvalMetrics {
    if (pts.length === 0) return { loss: 0, acc: 1 };
    let lossSum = 0;
    let ok = 0;
    for (const pt of pts) {
      const [z0, z1] = this.logits(pt.x, pt.y, evalMode);
      const mx = Math.max(z0, z1);
      const e0 = Math.exp(z0 - mx);
      const e1 = Math.exp(z1 - mx);
      const sum = e0 + e1;
      const pTarget = (pt.label === 1 ? e1 : e0) / sum;
      lossSum += -Math.log(Math.max(pTarget, 1e-12));
      const pred: Label = z1 > z0 ? 1 : 0;
      if (pred === pt.label) ok++;
    }
    return { loss: lossSum / pts.length, acc: ok / pts.length };
  }

  /** One full-batch Adam step with inverted dropout on both hidden layers. */
  trainEpoch(pts: readonly MoonPoint[], p: number, rand: () => number): void {
    const m = pts.length;
    const H = this.hidden;
    const X = new Float64Array(m * 2);
    for (let i = 0; i < m; i++) {
      X[2 * i] = normX(pts[i].x);
      X[2 * i + 1] = normY(pts[i].y);
    }

    const inputs: Float64Array[] = [];
    const pres: Float64Array[] = [];
    const masks: Float64Array[] = [];
    let a: Float64Array = X;

    for (let l = 0; l < 3; l++) {
      inputs.push(a);
      const z = denseForward(this.layers[l], a, m);
      if (l === 2) {
        a = z;
        break;
      }
      pres.push(z);
      const reluOut = new Float64Array(m * H);
      for (let j = 0; j < reluOut.length; j++) reluOut[j] = z[j] > 0 ? z[j] : 0;
      const drop = dropoutForward(reluOut, p, p > 0, rand);
      masks.push(drop.mask);
      a = drop.out;
    }

    // Store the first training point's masks so the figure shows the exact active sub-network
    this.lastP = p;
    this.lastMasks = masks.map((mk) => Float64Array.from(mk.subarray(0, H)));

    // Softmax cross-entropy gradient wrt logits
    let d: Float64Array = new Float64Array(m * 2);
    for (let i = 0; i < m; i++) {
      const z0 = a[2 * i];
      const z1 = a[2 * i + 1];
      const mx = Math.max(z0, z1);
      const e0 = Math.exp(z0 - mx);
      const e1 = Math.exp(z1 - mx);
      const p1 = e1 / (e0 + e1);
      d[2 * i] = (1 - p1 - (pts[i].label === 0 ? 1 : 0)) / m;
      d[2 * i + 1] = (p1 - (pts[i].label === 1 ? 1 : 0)) / m;
    }

    // Backward pass through dense, inverted dropout, and ReLU
    const grads: Float64Array[] = [];
    for (let l = 2; l >= 0; l--) {
      const L = this.layers[l];
      const Xin = inputs[l];
      const dW = new Float64Array(L.W.length);
      const db = new Float64Array(L.nOut);
      for (let i = 0; i < m; i++) {
        const xOff = i * L.nIn;
        const dOff = i * L.nOut;
        for (let o = 0; o < L.nOut; o++) {
          const g = d[dOff + o];
          if (g === 0) continue;
          db[o] += g;
          for (let k = 0; k < L.nIn; k++) dW[k * L.nOut + o] += Xin[xOff + k] * g;
        }
      }
      grads.unshift(dW, db);
      if (l === 0) break;

      const dDropOut = new Float64Array(m * L.nIn);
      for (let i = 0; i < m; i++) {
        const dOff = i * L.nOut;
        const outOff = i * L.nIn;
        for (let k = 0; k < L.nIn; k++) {
          let s = 0;
          const wRow = k * L.nOut;
          for (let o = 0; o < L.nOut; o++) s += d[dOff + o] * L.W[wRow + o];
          dDropOut[outOff + k] = s;
        }
      }
      const dRelu = dropoutBackward(dDropOut, masks[l - 1]);
      const pre = pres[l - 1];
      for (let j = 0; j < dRelu.length; j++) {
        if (pre[j] <= 0) dRelu[j] = 0;
      }
      d = dRelu;
    }

    // Adam update
    this.t += 1;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const c1 = 1 - Math.pow(b1, this.t);
    const c2 = 1 - Math.pow(b2, this.t);
    const params = this.layers.flatMap((L) => [L.W, L.b]);
    for (let k = 0; k < params.length; k++) {
      const P = params[k];
      const g = grads[k];
      const mm = this.m[k];
      const vv = this.v[k];
      for (let j = 0; j < P.length; j++) {
        mm[j] = b1 * mm[j] + (1 - b1) * g[j];
        vv[j] = b2 * vv[j] + (1 - b2) * g[j] * g[j];
        P[j] -= (this.lr * (mm[j] / c1)) / (Math.sqrt(vv[j] / c2) + eps);
      }
    }
  }
}

/** Run a deterministic training trajectory and collect epoch-by-epoch train/val loss & accuracy. */
export function runDropoutExperiment(
  p: number,
  epochs: number,
  seed = 11,
  hidden = 48,
): { net: DropoutNet; data: DatasetSplit; history: EpochRecord[] } {
  const data = makeNoisyMoons(seed);
  const net = new DropoutNet(seed + 1, hidden);
  const dropRand = uniform(seed + 2);
  const initTr = net.evaluate(data.train, true);
  const initVa = net.evaluate(data.val, true);
  const history: EpochRecord[] = [
    { epoch: 0, trainLoss: initTr.loss, valLoss: initVa.loss, trainAcc: initTr.acc, valAcc: initVa.acc },
  ];
  for (let e = 1; e <= epochs; e++) {
    net.trainEpoch(data.train, p, dropRand);
    const tr = net.evaluate(data.train, true);
    const va = net.evaluate(data.val, true);
    history.push({ epoch: e, trainLoss: tr.loss, valLoss: va.loss, trainAcc: tr.acc, valAcc: va.acc });
  }
  return { net, data, history };
}
