/**
 * Module 00 — The Perceptron (McCulloch–Pitts 1943, Rosenblatt 1957, Novikoff 1962).
 *
 * Pure TypeScript computational core for lesson 0.1 and its live figures.
 * Mirrors topics/00-perceptron/c/perceptron.c and topics/00-perceptron/python/perceptron.py
 * bit-for-bit on the canonical blobs and XOR experiments (using the exact same 64-bit LCG),
 * and also provides an sfc32 PRNG (`uniform`) for interactive figures and multi-seed tests.
 */

export type Label = 0 | 1;

export interface Point {
  x0: number;
  x1: number;
  y: Label;
}

export interface Perceptron {
  w0: number;
  w1: number;
  b: number;
}

export type GateId = 'and' | 'or' | 'not' | 'nand' | 'xor';

/**
 * sfc32 seeded PRNG returning numbers in [0, 1).
 * Standard across the living-book platform (never mulberry32 or Math.random).
 */
export function uniform(seed: number): () => number {
  let a = (seed >>> 0) || 1;
  let b = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) >>> 0;
  let c = Math.imul(b ^ 0xc2b2ae35, 0x27d4eb2d) >>> 0;
  let d = 1;
  const next = () => {
    const t = (a + b + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = ((c << 21) | (c >>> 11)) + t;
    return (t >>> 0) / 4294967296;
  };
  for (let i = 0; i < 12; i++) next();
  return next;
}

/**
 * Exact 64-bit Knuth/PCG LCG matching topics/00-perceptron/c/perceptron.c and python/perceptron.py
 * bit-for-bit so C, Python, and TypeScript produce identical numbers on the same seed.
 */
const MASK64 = (1n << 64n) - 1n;
const LCG_MUL = 6364136223846793005n;
const LCG_INC = 1442695040888963407n;

export class LcgRng {
  state: bigint;

  constructor(seed: number | bigint) {
    this.state = BigInt(seed) & MASK64;
  }

  nextU64(): bigint {
    this.state = (this.state * LCG_MUL + LCG_INC) & MASK64;
    return this.state;
  }

  uniform(): number {
    return Number(this.nextU64() >> 11n) * (1.0 / 9007199254740992.0);
  }

  signed(): number {
    return 2.0 * this.uniform() - 1.0;
  }
}

/* ------------------------------------------------------------------ core unit */

export function preactivation(p: Perceptron, x0: number, x1: number): number {
  return p.w0 * x0 + p.w1 * x1 + p.b;
}

export function predict(p: Perceptron, x0: number, x1: number): Label {
  return preactivation(p, x0, x1) >= 0 ? 1 : 0;
}

export function accuracy(p: Perceptron, pts: readonly Point[]): number {
  if (pts.length === 0) return 1;
  let ok = 0;
  for (const pt of pts) if (predict(p, pt.x0, pt.x1) === pt.y) ok++;
  return ok / pts.length;
}

export function weightNorm(p: Perceptron): number {
  return Math.hypot(p.w0, p.w1);
}

/** Signed perpendicular distance from (x0, x1) to the boundary w0*x0 + w1*x1 + b = 0. */
export function signedDistance(p: Perceptron, x0: number, x1: number): number {
  const n = weightNorm(p);
  return n === 0 ? 0 : preactivation(p, x0, x1) / n;
}

/** Closest point (foot of the perpendicular) on the boundary from (x0, x1). */
export function boundaryFoot(p: Perceptron, x0: number, x1: number): [number, number] {
  const nn = p.w0 * p.w0 + p.w1 * p.w1;
  if (nn === 0) return [x0, x1];
  const z = preactivation(p, x0, x1);
  return [x0 - (z / nn) * p.w0, x1 - (z / nn) * p.w1];
}

/** Two endpoints of the decision boundary clipped to [xmin, xmax] × [ymin, ymax], or null if w = 0. */
export function boundarySegment(
  p: Perceptron,
  xmin: number,
  xmax: number,
  ymin: number,
  ymax: number,
): [[number, number], [number, number]] | null {
  if (p.w0 === 0 && p.w1 === 0) return null;
  if (Math.abs(p.w1) >= Math.abs(p.w0)) {
    return [
      [xmin, -(p.w0 * xmin + p.b) / p.w1],
      [xmax, -(p.w0 * xmax + p.b) / p.w1],
    ];
  }
  return [
    [-(p.w1 * ymin + p.b) / p.w0, ymin],
    [-(p.w1 * ymax + p.b) / p.w0, ymax],
  ];
}

/* ------------------------------------------------------------------ logic gates */

export interface GateSpec {
  id: GateId;
  separable: boolean;
  /** Default hand-set weights (for XOR, an instructive best-effort linear cut getting 3/4). */
  model: Perceptron;
  points: readonly Point[];
}

export const GATES: Record<GateId, GateSpec> = {
  and: {
    id: 'and',
    separable: true,
    model: { w0: 1, w1: 1, b: -1.5 },
    points: [
      { x0: 0, x1: 0, y: 0 },
      { x0: 0, x1: 1, y: 0 },
      { x0: 1, x1: 0, y: 0 },
      { x0: 1, x1: 1, y: 1 },
    ],
  },
  or: {
    id: 'or',
    separable: true,
    model: { w0: 1, w1: 1, b: -0.5 },
    points: [
      { x0: 0, x1: 0, y: 0 },
      { x0: 0, x1: 1, y: 1 },
      { x0: 1, x1: 0, y: 1 },
      { x0: 1, x1: 1, y: 1 },
    ],
  },
  not: {
    id: 'not',
    separable: true,
    model: { w0: -1, w1: 0, b: 0.5 },
    points: [
      { x0: 0, x1: 0.5, y: 1 },
      { x0: 1, x1: 0.5, y: 0 },
    ],
  },
  nand: {
    id: 'nand',
    separable: true,
    model: { w0: -1, w1: -1, b: 1.5 },
    points: [
      { x0: 0, x1: 0, y: 1 },
      { x0: 0, x1: 1, y: 1 },
      { x0: 1, x1: 0, y: 1 },
      { x0: 1, x1: 1, y: 0 },
    ],
  },
  xor: {
    id: 'xor',
    separable: false,
    model: { w0: 1, w1: 1, b: -0.5 },
    points: [
      { x0: 0, x1: 0, y: 0 },
      { x0: 0, x1: 1, y: 1 },
      { x0: 1, x1: 0, y: 1 },
      { x0: 1, x1: 1, y: 0 },
    ],
  },
};

/* ------------------------------------------------------------------ Rosenblatt learning */

export interface StepResult {
  next: Perceptron;
  wrong: boolean;
  err: number;
  zBefore: number;
  zAfter: number;
}

/** One Rosenblatt update on a single labelled point (returns a new Perceptron). */
export function stepUpdate(p: Perceptron, pt: Point, lr: number): StepResult {
  const zBefore = preactivation(p, pt.x0, pt.x1);
  const yhat: Label = zBefore >= 0 ? 1 : 0;
  const err = pt.y - yhat;
  const next: Perceptron = {
    w0: p.w0 + lr * err * pt.x0,
    w1: p.w1 + lr * err * pt.x1,
    b: p.b + lr * err,
  };
  const zAfter = preactivation(next, pt.x0, pt.x1);
  return { next, wrong: err !== 0, err, zBefore, zAfter };
}

/** One epoch of Rosenblatt's rule in fixed sample order (mirrors C and Python). */
export function trainEpoch(p: Perceptron, pts: readonly Point[], lr: number): { model: Perceptron; mistakes: number } {
  let cur: Perceptron = { ...p };
  let mistakes = 0;
  for (const pt of pts) {
    const r = stepUpdate(cur, pt, lr);
    cur = r.next;
    if (r.wrong) mistakes++;
  }
  return { model: cur, mistakes };
}

/* ------------------------------------------------------------------ datasets */

/**
 * Canonical blobs dataset from topics/00-perceptron/c/perceptron.c and python/perceptron.py:
 * 50 points per class around (-2, -2) and (+2, +2), spread 1.5, generated by the 64-bit LCG.
 */
export function makeCanonicalBlobs(seed = 42, nPerClass = 50, spread = 1.5): Point[] {
  const rng = new LcgRng(seed);
  const centers: readonly [number, number][] = [
    [-2, -2],
    [2, 2],
  ];
  const pts: Point[] = [];
  for (let c = 0; c < 2; c++) {
    for (let k = 0; k < nPerClass; k++) {
      pts.push({
        x0: centers[c][0] + spread * rng.signed(),
        x1: centers[c][1] + spread * rng.signed(),
        y: c as Label,
      });
    }
  }
  return pts;
}

/**
 * Interactive widget blobs: both centres sit in the first quadrant ((0.5, 0.5) and (2.5, 2.5))
 * so the initial boundary through the origin does not accidentally separate them on update 1;
 * the bias must accumulate and you watch the line swing into place over several epochs.
 */
export function makeInteractiveBlobs(seed = 7, nPerClass = 14, spread = 1.15): Point[] {
  const rand = uniform(seed);
  const centers: readonly [number, number][] = [
    [0.5, 0.5],
    [2.5, 2.5],
  ];
  const pts: Point[] = [];
  for (let c = 0; c < 2; c++) {
    for (let k = 0; k < nPerClass; k++) {
      pts.push({
        x0: centers[c][0] + spread * (2 * rand() - 1),
        x1: centers[c][1] + spread * (2 * rand() - 1),
        y: c as Label,
      });
    }
  }
  return pts;
}

export function makeXor(): Point[] {
  return GATES.xor.points.map((p) => ({ ...p }));
}

/* ------------------------------------------------------------------ canonical experiments */

export interface ExperimentSummary {
  model: Perceptron;
  acc: number;
  totalMistakes: number;
  accHistory: number[];
}

/** Exact mirror of run_blobs() in topics/00-perceptron/c/perceptron.c and python/perceptron.py. */
export function runCanonicalBlobs(lr = 0.1, epochs = 20, seed = 42): ExperimentSummary {
  const pts = makeCanonicalBlobs(seed);
  let model: Perceptron = { w0: 0, w1: 0, b: 0 };
  let totalMistakes = 0;
  const accHistory: number[] = [];
  for (let e = 0; e < epochs; e++) {
    const res = trainEpoch(model, pts, lr);
    model = res.model;
    totalMistakes += res.mistakes;
    accHistory.push(accuracy(model, pts));
  }
  return { model, acc: accuracy(model, pts), totalMistakes, accHistory };
}

/** Exact mirror of run_xor() in topics/00-perceptron/c/perceptron.c and python/perceptron.py. */
export function runCanonicalXor(lr = 0.1, epochs = 100): ExperimentSummary {
  const pts = makeXor();
  let model: Perceptron = { w0: 0, w1: 0, b: 0 };
  let totalMistakes = 0;
  const accHistory: number[] = [];
  for (let e = 0; e < epochs; e++) {
    const res = trainEpoch(model, pts, lr);
    model = res.model;
    totalMistakes += res.mistakes;
    accHistory.push(accuracy(model, pts));
  }
  return { model, acc: accuracy(model, pts), totalMistakes, accHistory };
}

/* ------------------------------------------------------------------ Novikoff convergence */

export interface NovikoffResult {
  R: number;
  gamma: number;
  bound: number;
}

/**
 * Given a separating augmented vector wStar = (w0, w1, b) (will be normalised to unit length),
 * compute R = max ||(x0, x1, 1)||, margin gamma = min y_pm1 * (uStar · (x0, x1, 1)),
 * and Novikoff's mistake ceiling (R / gamma)^2.
 */
export function novikoffBound(pts: readonly Point[], wStar: readonly [number, number, number]): NovikoffResult {
  const n = Math.hypot(wStar[0], wStar[1], wStar[2]);
  if (n === 0) throw new Error('wStar must be non-zero');
  const u: [number, number, number] = [wStar[0] / n, wStar[1] / n, wStar[2] / n];
  let R = 0;
  let gamma = Infinity;
  for (const pt of pts) {
    const y = pt.y === 1 ? 1 : -1;
    const normX = Math.hypot(pt.x0, pt.x1, 1);
    if (normX > R) R = normX;
    const margin = y * (u[0] * pt.x0 + u[1] * pt.x1 + u[2]);
    if (margin < gamma) gamma = margin;
  }
  const bound = gamma > 0 ? (R / gamma) ** 2 : Infinity;
  return { R, gamma, bound };
}

/**
 * Standard ±1 mistake-driven perceptron starting from w = (0, 0, 0) with augmented x = (x0, x1, 1):
 * updates w <- w + y * x whenever y * (w · x) <= 0 (matching Novikoff's proof).
 */
export function trainPm1Perceptron(
  pts: readonly Point[],
  maxEpochs = 10_000,
): { w: [number, number, number]; mistakes: number; converged: boolean } {
  const w: [number, number, number] = [0, 0, 0];
  let mistakes = 0;
  for (let e = 0; e < maxEpochs; e++) {
    let epochMistakes = 0;
    for (const pt of pts) {
      const y = pt.y === 1 ? 1 : -1;
      const z = w[0] * pt.x0 + w[1] * pt.x1 + w[2];
      if (y * z <= 0) {
        w[0] += y * pt.x0;
        w[1] += y * pt.x1;
        w[2] += y;
        mistakes++;
        epochMistakes++;
      }
    }
    if (epochMistakes === 0) return { w, mistakes, converged: true };
  }
  return { w, mistakes, converged: false };
}
