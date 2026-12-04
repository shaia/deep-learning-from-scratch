/**
 * Module 11 — Pointer Networks (Vinyals, Fortunato & Jaitly 2015).
 *
 * Pure TypeScript computational core for:
 *   1. Deterministic 2D point-cloud generation using sfc32 `uniform` from ~/dl/perceptron
 *   2. Exact 2D Convex Hull (Andrew's monotone chain) returning vertex indices in CCW order
 *   3. Nearest-neighbour TSP heuristic tour & exact Euclidean tour length
 *   4. Pointer-Network additive score & masked softmax distribution P(C_i = j | C_{<i}, P)
 */

import { uniform } from '~/dl/perceptron';

export interface Point2D {
  x: number;
  y: number;
}

export type PointerTask = 'hull' | 'tsp';

/** Deterministic 2D point cloud in [0.12, 0.88]^2 using sfc32 PRNG. */
export function generatePointCloud(n: number, seed = 11): Point2D[] {
  const rand = uniform(seed);
  const pts: Point2D[] = [];
  for (let i = 0; i < n; i++) {
    pts.push({
      x: 0.12 + 0.76 * rand(),
      y: 0.12 + 0.76 * rand(),
    });
  }
  return pts;
}

const cross = (o: Point2D, a: Point2D, b: Point2D): number =>
  (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

/**
 * Exact 2D convex hull via Andrew's monotone chain.
 * Returns 0-based indices into `points` ordered counter-clockwise starting from the leftmost point.
 */
export function convexHullIndices(points: readonly Point2D[]): number[] {
  const n = points.length;
  if (n <= 1) return points.map((_, i) => i);

  const idx = points.map((_, i) => i).sort((i, j) =>
    points[i].x !== points[j].x ? points[i].x - points[j].x : points[i].y - points[j].y,
  );

  const lower: number[] = [];
  for (const i of idx) {
    while (lower.length >= 2 && cross(points[lower[lower.length - 2]], points[lower[lower.length - 1]], points[i]) <= 0) {
      lower.pop();
    }
    lower.push(i);
  }

  const upper: number[] = [];
  for (let k = idx.length - 1; k >= 0; k--) {
    const i = idx[k];
    while (upper.length >= 2 && cross(points[upper[upper.length - 2]], points[upper[upper.length - 1]], points[i]) <= 0) {
      upper.pop();
    }
    upper.push(i);
  }

  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

export function dist2D(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Exact closed-tour Euclidean length for a permutation of point indices. */
export function tourLength(points: readonly Point2D[], order: readonly number[]): number {
  if (order.length < 2) return 0;
  let total = 0;
  for (let i = 0; i < order.length; i++) {
    const a = points[order[i]];
    const b = points[order[(i + 1) % order.length]];
    total += dist2D(a, b);
  }
  return total;
}

/** Deterministic greedy nearest-neighbour TSP tour starting at index 0. */
export function nearestNeighbourTour(points: readonly Point2D[]): number[] {
  const n = points.length;
  if (n === 0) return [];
  const visited = new Uint8Array(n);
  const tour = [0];
  visited[0] = 1;
  for (let step = 1; step < n; step++) {
    const cur = points[tour[tour.length - 1]];
    let bestJ = -1;
    let bestD = Infinity;
    for (let j = 0; j < n; j++) {
      if (visited[j]) continue;
      const d = dist2D(cur, points[j]);
      if (d < bestD) {
        bestD = d;
        bestJ = j;
      }
    }
    tour.push(bestJ);
    visited[bestJ] = 1;
  }
  return tour;
}

/**
 * Masked pointer softmax: sets logits of masked indices to -Infinity before normalising,
 * enforcing P(C_i = j) = 0 identically for already-visited elements.
 */
export function maskedPointerSoftmax(
  logits: readonly number[],
  masked: readonly boolean[],
  temp = 1.0,
): number[] {
  const tau = Math.max(1e-4, temp);
  let maxVal = -Infinity;
  const scaled = logits.map((u, j) => {
    if (masked[j]) return -Infinity;
    const v = u / tau;
    if (v > maxVal) maxVal = v;
    return v;
  });
  if (!Number.isFinite(maxVal)) return logits.map(() => 0);
  const exps = scaled.map((v) => (Number.isFinite(v) ? Math.exp(v - maxVal) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => (sum > 0 ? v / sum : 0));
}

/**
 * Simulate one pointer-network decoding step i on `points` for either Convex Hull or TSP:
 * computes geometric compatibility logits favouring the target next vertex and applies
 * optional visited-index masking.
 */
export function simulatePointerDecoding(
  points: readonly Point2D[],
  task: PointerTask,
  stepIdx: number,
  maskVisited: boolean,
  temp = 0.7,
): {
  sequence: number[];
  step: number;
  targetIdx: number;
  visited: boolean[];
  probs: number[];
  predictedIdx: number;
} {
  const sequence = task === 'hull' ? convexHullIndices(points) : nearestNeighbourTour(points);
  const clampedStep = Math.max(0, Math.min(sequence.length - 1, stepIdx));
  const targetIdx = sequence[clampedStep];
  const visited = points.map(() => false);
  for (let s = 0; s < clampedStep; s++) visited[sequence[s]] = true;

  // Stylised pointer logits u_j^i peaking at targetIdx, with mild geometric proximity scores
  const targetPt = points[targetIdx];
  const prevPt = clampedStep > 0 ? points[sequence[clampedStep - 1]] : targetPt;
  const logits = points.map((p, j) => {
    if (j === targetIdx) return 4.2;
    const dTarget = dist2D(p, targetPt);
    const dPrev = dist2D(p, prevPt);
    // Notice: without masking, a previously visited neighbour can receive high score!
    return 2.0 * Math.exp(-3.5 * dTarget) + (visited[j] ? 1.8 * Math.exp(-2.0 * dPrev) : 0.4 * Math.exp(-3.0 * dPrev));
  });

  const effectiveMask = maskVisited ? visited : points.map(() => false);
  const probs = maskedPointerSoftmax(logits, effectiveMask, temp);
  let predictedIdx = 0;
  for (let j = 1; j < probs.length; j++) {
    if (probs[j] > probs[predictedIdx]) predictedIdx = j;
  }

  return { sequence, step: clampedStep, targetIdx, visited, probs, predictedIdx };
}
