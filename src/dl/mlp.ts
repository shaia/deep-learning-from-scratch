/**
 * Module 01 — MLP + Backpropagation (Rumelhart, Hinton & Williams 1986).
 *
 * Pure TypeScript computational core for lesson 1.1 and its live figure (`MlpBoundary`).
 * Implements a 2 -> H -> 1 sigmoid MLP with binary cross-entropy loss, analytic backpropagation,
 * central finite-difference gradient verification, zero-initialisation symmetry-trap demonstration,
 * hidden-space projection coordinates, and deterministic XOR / two-moons datasets.
 *
 * Uses `uniform` (sfc32) from `~/dl/perceptron` for interactive figures and tests, and `LcgRng`
 * for bit-exact reproduction of `topics/01-mlp-backprop/c/mlp.c` and `python/mlp.py`.
 */

import { LcgRng, makeXor, uniform, type Label, type Point } from '~/dl/perceptron';

export { makeXor, type Label, type Point };

export interface MlpParams {
  /** Hidden weights, shape [H][2] (row j = unit j). */
  W1: number[][];
  /** Hidden biases, shape [H]. */
  b1: number[];
  /** Output weights, shape [H]. */
  W2: number[];
  /** Output bias (scalar). */
  b2: number;
}

export interface MlpGrads {
  dW1: number[][];
  db1: number[];
  dW2: number[];
  db2: number;
}

export interface ForwardCache {
  z1: number[];
  a1: number[];
  z2: number;
  a2: number;
}

export interface HiddenCoord {
  h0: number;
  h1: number;
  y: Label;
  pred: Label;
}

export interface GradCheckErrors {
  dW1: number;
  db1: number;
  dW2: number;
  db2: number;
  max: number;
}

/* ------------------------------------------------------------------ activation & loss */

/** Numerically stable logistic sigmoid σ(z) = 1 / (1 + e^(-z)). */
export function sigmoid(z: number): number {
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/** Sigmoid derivative σ'(z) = σ(z)(1 - σ(z)). */
export function sigmoidDeriv(z: number): number {
  const s = sigmoid(z);
  return s * (1 - s);
}

/** Binary cross-entropy through sigmoid: output error signal δ_2 = ∂L/∂z_2 = ŷ - y. */
export function outputDelta(yhat: number, y: number): number {
  return yhat - y;
}

/* ------------------------------------------------------------------ datasets */

/**
 * Two interleaving half-moons (not linearly separable) generated with sfc32 `uniform(seed)`.
 */
export function makeMoons(seed = 7, perClass = 60, noise = 0.12): Point[] {
  const rand = uniform(seed);
  const pts: Point[] = [];
  for (let i = 0; i < perClass; i++) {
    const t = (Math.PI * i) / Math.max(1, perClass - 1);
    pts.push({
      x0: Math.cos(t) + noise * (2 * rand() - 1),
      x1: Math.sin(t) + noise * (2 * rand() - 1),
      y: 0,
    });
    pts.push({
      x0: 1 - Math.cos(t) + noise * (2 * rand() - 1),
      x1: 0.5 - Math.sin(t) + noise * (2 * rand() - 1),
      y: 1,
    });
  }
  return pts;
}

/* ------------------------------------------------------------------ initialisation */

/** Initialise a 2 -> H -> 1 MLP with uniform draws in [-scale, +scale] via sfc32. */
export function initMlp(hidden: number, seed = 7, scale = 1.0): MlpParams {
  const rand = uniform(seed);
  const signed = () => scale * (2 * rand() - 1);
  const W1: number[][] = [];
  const b1: number[] = [];
  const W2: number[] = [];
  for (let j = 0; j < hidden; j++) W1.push([signed(), signed()]);
  for (let j = 0; j < hidden; j++) b1.push(signed());
  for (let j = 0; j < hidden; j++) W2.push(signed());
  const b2 = signed();
  return { W1, b1, W2, b2 };
}

/** Initialise every weight and bias to exactly zero (demonstrates the symmetry trap). */
export function initZeroMlp(hidden: number): MlpParams {
  return {
    W1: Array.from({ length: hidden }, () => [0, 0]),
    b1: new Array<number>(hidden).fill(0),
    W2: new Array<number>(hidden).fill(0),
    b2: 0,
  };
}

/**
 * Exact 64-bit LCG initialisation matching `topics/01-mlp-backprop/c/mlp.c` and `python/mlp.py`
 * in row-major order: W1, then b1, then W2, then b2.
 */
export function initCanonicalMlp(hidden = 4, seed = 1, scale = 1.0): MlpParams {
  const rng = new LcgRng(seed);
  const W1: number[][] = [];
  const b1: number[] = [];
  const W2: number[] = [];
  for (let j = 0; j < hidden; j++) W1.push([scale * rng.signed(), scale * rng.signed()]);
  for (let j = 0; j < hidden; j++) b1.push(scale * rng.signed());
  for (let j = 0; j < hidden; j++) W2.push(scale * rng.signed());
  const b2 = scale * rng.signed();
  return { W1, b1, W2, b2 };
}

export function cloneMlp(p: MlpParams): MlpParams {
  return {
    W1: p.W1.map((row) => [row[0], row[1]]),
    b1: [...p.b1],
    W2: [...p.W2],
    b2: p.b2,
  };
}

/* ------------------------------------------------------------------ forward & metrics */

/** Forward pass for one 2D input: caches z1, a1, z2, a2 (= ŷ). */
export function forward(p: MlpParams, x0: number, x1: number): ForwardCache {
  const H = p.W1.length;
  const z1 = new Array<number>(H);
  const a1 = new Array<number>(H);
  for (let j = 0; j < H; j++) {
    const z = p.b1[j] + p.W1[j][0] * x0 + p.W1[j][1] * x1;
    z1[j] = z;
    a1[j] = sigmoid(z);
  }
  let z2 = p.b2;
  for (let j = 0; j < H; j++) z2 += p.W2[j] * a1[j];
  const a2 = sigmoid(z2);
  return { z1, a1, z2, a2 };
}

export function predict(p: MlpParams, x0: number, x1: number): Label {
  return forward(p, x0, x1).a2 >= 0.5 ? 1 : 0;
}

export function accuracy(p: MlpParams, pts: readonly Point[]): number {
  if (pts.length === 0) return 1;
  let ok = 0;
  for (const pt of pts) if (predict(p, pt.x0, pt.x1) === pt.y) ok++;
  return ok / pts.length;
}

/** Mean binary cross-entropy loss over a dataset. */
export function bceLoss(p: MlpParams, pts: readonly Point[]): number {
  if (pts.length === 0) return 0;
  let total = 0;
  for (const pt of pts) {
    const a2 = Math.min(1 - 1e-12, Math.max(1e-12, forward(p, pt.x0, pt.x1).a2));
    total += -(pt.y * Math.log(a2) + (1 - pt.y) * Math.log(1 - a2));
  }
  return total / pts.length;
}

/** Project every data point into the hidden layer's first two coordinates (a1_0, a1_1). */
export function hiddenCoords(p: MlpParams, pts: readonly Point[]): HiddenCoord[] {
  const H = p.W1.length;
  return pts.map((pt) => {
    const { a1, a2 } = forward(p, pt.x0, pt.x1);
    return {
      h0: a1[0] ?? 0.5,
      h1: H >= 2 ? a1[1] : 0.5,
      y: pt.y,
      pred: a2 >= 0.5 ? 1 : 0,
    };
  });
}

/* ------------------------------------------------------------------ backpropagation & SGD */

/** Analytic gradients of mean binary cross-entropy via backpropagation. */
export function backward(p: MlpParams, pts: readonly Point[]): MlpGrads {
  const H = p.W1.length;
  const n = pts.length;
  const dW1 = Array.from({ length: H }, () => [0, 0]);
  const db1 = new Array<number>(H).fill(0);
  const dW2 = new Array<number>(H).fill(0);
  let db2 = 0;
  if (n === 0) return { dW1, db1, dW2, db2 };

  for (const pt of pts) {
    const { a1, a2 } = forward(p, pt.x0, pt.x1);
    const dz2 = outputDelta(a2, pt.y);
    for (let j = 0; j < H; j++) dW2[j] += dz2 * a1[j];
    db2 += dz2;
    for (let j = 0; j < H; j++) {
      const da1 = dz2 * p.W2[j];
      const dz1 = da1 * a1[j] * (1 - a1[j]);
      dW1[j][0] += dz1 * pt.x0;
      dW1[j][1] += dz1 * pt.x1;
      db1[j] += dz1;
    }
  }

  for (let j = 0; j < H; j++) {
    dW1[j][0] /= n;
    dW1[j][1] /= n;
    db1[j] /= n;
    dW2[j] /= n;
  }
  db2 /= n;
  return { dW1, db1, dW2, db2 };
}

/** One full-batch gradient-descent step (pure: returns a new MlpParams). */
export function sgdStep(p: MlpParams, pts: readonly Point[], lr: number): MlpParams {
  const next = cloneMlp(p);
  sgdStepInPlace(next, pts, lr);
  return next;
}

/** In-place full-batch gradient-descent step for fast inner training loops. */
export function sgdStepInPlace(p: MlpParams, pts: readonly Point[], lr: number): void {
  const g = backward(p, pts);
  const H = p.W1.length;
  for (let j = 0; j < H; j++) {
    p.W1[j][0] -= lr * g.dW1[j][0];
    p.W1[j][1] -= lr * g.dW1[j][1];
    p.b1[j] -= lr * g.db1[j];
    p.W2[j] -= lr * g.dW2[j];
  }
  p.b2 -= lr * g.db2;
}

/* ------------------------------------------------------------------ numerical gradient check */

/** Central finite-difference approximation (L(θ + ε) - L(θ - ε)) / (2ε) for every parameter. */
export function numericalGradients(p: MlpParams, pts: readonly Point[], eps = 1e-5): MlpGrads {
  const H = p.W1.length;
  const work = cloneMlp(p);
  const dW1 = Array.from({ length: H }, () => [0, 0]);
  const db1 = new Array<number>(H).fill(0);
  const dW2 = new Array<number>(H).fill(0);

  const probe = (set: (v: number) => void, base: number): number => {
    set(base + eps);
    const lp = bceLoss(work, pts);
    set(base - eps);
    const lm = bceLoss(work, pts);
    set(base);
    return (lp - lm) / (2 * eps);
  };

  for (let j = 0; j < H; j++) {
    for (let k = 0; k < 2; k++) {
      dW1[j][k] = probe((v) => { work.W1[j][k] = v; }, work.W1[j][k]);
    }
    db1[j] = probe((v) => { work.b1[j] = v; }, work.b1[j]);
    dW2[j] = probe((v) => { work.W2[j] = v; }, work.W2[j]);
  }
  const db2 = probe((v) => { work.b2 = v; }, work.b2);
  return { dW1, db1, dW2, db2 };
}

function relErr(a: number, b: number): number {
  const denom = Math.max(1e-8, Math.abs(a) + Math.abs(b));
  return Math.abs(a - b) / denom;
}

/** Maximum per-tensor relative error between analytic and numerical gradients. */
export function maxRelativeGradError(analytic: MlpGrads, numeric: MlpGrads): GradCheckErrors {
  const H = analytic.dW1.length;
  let eW1 = 0;
  let eb1 = 0;
  let eW2 = 0;
  for (let j = 0; j < H; j++) {
    eW1 = Math.max(eW1, relErr(analytic.dW1[j][0], numeric.dW1[j][0]), relErr(analytic.dW1[j][1], numeric.dW1[j][1]));
    eb1 = Math.max(eb1, relErr(analytic.db1[j], numeric.db1[j]));
    eW2 = Math.max(eW2, relErr(analytic.dW2[j], numeric.dW2[j]));
  }
  const eb2 = relErr(analytic.db2, numeric.db2);
  return { dW1: eW1, db1: eb1, dW2: eW2, db2: eb2, max: Math.max(eW1, eb1, eW2, eb2) };
}

/* ------------------------------------------------------------------ canonical XOR mirror */

export interface CanonicalXorResult {
  params: MlpParams;
  loss: number;
  acc: number;
  wsum: number;
}

/** Exact mirror of `run_xor()` in `topics/01-mlp-backprop/c/mlp.c` and `python/mlp.py`. */
export function runCanonicalXor(lr = 0.5, epochs = 20000, seed = 1, hidden = 4): CanonicalXorResult {
  const pts = makeXor();
  const params = initCanonicalMlp(hidden, seed, 1.0);
  for (let e = 0; e < epochs; e++) {
    sgdStepInPlace(params, pts, lr);
  }
  let wsum = params.b2;
  for (let j = 0; j < hidden; j++) {
    wsum += params.b1[j] + params.W2[j] + params.W1[j][0] + params.W1[j][1];
  }
  return {
    params,
    loss: bceLoss(params, pts),
    acc: accuracy(params, pts),
    wsum,
  };
}
