/**
 * Quantitative verification of every mathematical and algorithmic claim made in Lesson 0.1
 * (The Perceptron), including three-way agreement against topics/00-perceptron/{c,python}/perceptron.{c,py}.
 */

import { describe, expect, it } from 'vitest';
import {
  GATES,
  accuracy,
  boundaryFoot,
  makeCanonicalBlobs,
  makeInteractiveBlobs,
  makeXor,
  novikoffBound,
  preactivation,
  runCanonicalBlobs,
  runCanonicalXor,
  signedDistance,
  stepUpdate,
  trainPm1Perceptron,
  uniform,
  weightNorm,
  type Point,
} from '~/dl/perceptron';

describe('Module 00 — The Perceptron (src/dl/perceptron.ts)', () => {
  it('reproduces topics/00-perceptron C and Python canonical blobs output bit-for-bit', () => {
    const res = runCanonicalBlobs(0.1, 20, 42);
    expect(res.model.w0).toBeCloseTo(0.17953090200682775, 12);
    expect(res.model.w1).toBeCloseTo(0.28236097131567467, 12);
    expect(res.model.b).toBeCloseTo(-0.1, 12);
    expect(res.acc).toBe(1.0);
    expect(res.totalMistakes).toBe(1);
  });

  it('reproduces topics/00-perceptron C and Python canonical XOR output bit-for-bit', () => {
    const res = runCanonicalXor(0.1, 100);
    expect(res.model.w0).toBeCloseTo(-0.1, 12);
    expect(res.model.w1).toBeCloseTo(0.0, 12);
    expect(res.model.b).toBeCloseTo(0.0, 12);
    expect(res.acc).toBe(0.5);
    expect(res.totalMistakes).toBe(398);
  });

  it('separates AND, OR, NOT, and NAND with hand-set McCulloch–Pitts weights, and never separates XOR', () => {
    for (const id of ['and', 'or', 'not', 'nand'] as const) {
      const g = GATES[id];
      expect(accuracy(g.model, g.points)).toBe(1);
    }
    // Best-effort linear cut on XOR cannot exceed 3/4
    expect(accuracy(GATES.xor.model, GATES.xor.points)).toBeLessThanOrEqual(0.75);
    // Brute-force grid confirms no single line achieves 4/4 on XOR
    const xorPts = makeXor();
    for (let w0 = -3; w0 <= 3; w0 += 0.5) {
      for (let w1 = -3; w1 <= 3; w1 += 0.5) {
        for (let b = -3; b <= 3; b += 0.5) {
          expect(accuracy({ w0, w1, b }, xorPts)).toBeLessThan(1);
        }
      }
    }
  });

  it('satisfies boundary geometry: foot lies on z = 0, perpendicular is parallel to w, and signed distance is z / ||w||', () => {
    const p = { w0: 3, w1: -4, b: 5 }; // ||w|| = 5
    const x0 = 2;
    const x1 = 1;
    const z = preactivation(p, x0, x1);
    expect(z).toBe(7);
    expect(weightNorm(p)).toBe(5);
    expect(signedDistance(p, x0, x1)).toBeCloseTo(1.4, 12);

    const [fx, fy] = boundaryFoot(p, x0, x1);
    expect(preactivation(p, fx, fy)).toBeCloseTo(0, 12);
    expect(Math.hypot(x0 - fx, x1 - fy)).toBeCloseTo(Math.abs(signedDistance(p, x0, x1)), 12);
    // Vector (x - foot) is parallel to w: cross product is zero
    const cross = (x0 - fx) * p.w1 - (x1 - fy) * p.w0;
    expect(cross).toBeCloseTo(0, 12);
  });

  it('proves the local update identity z\' = z + lr * (y - yhat) * (||x||^2 + 1) on every mistake', () => {
    const p = { w0: -0.4, w1: 0.2, b: -0.1 };
    const lr = 0.15;
    const pt: Point = { x0: 2.0, x1: -1.5, y: 1 };
    const r = stepUpdate(p, pt, lr);
    expect(r.wrong).toBe(true);
    expect(r.err).toBe(1);
    const expectedDelta = lr * r.err * (pt.x0 * pt.x0 + pt.x1 * pt.x1 + 1);
    expect(r.zAfter - r.zBefore).toBeCloseTo(expectedDelta, 12);
    expect(r.zAfter).toBeGreaterThan(r.zBefore);
  });

  it('holds Novikoff’s Perceptron Convergence Theorem k <= (R / gamma)^2 across datasets and 16 seeds', () => {
    // Canonical blobs: ideal separating plane x0 + x1 = 0 -> wStar = (1, 1, 0)
    const canon = makeCanonicalBlobs(42);
    const bCanon = novikoffBound(canon, [1, 1, 0]);
    const rCanon = trainPm1Perceptron(canon);
    expect(rCanon.converged).toBe(true);
    expect(bCanon.gamma).toBeGreaterThan(0);
    expect(rCanon.mistakes).toBeLessThanOrEqual(bCanon.bound);

    // Interactive blobs: ideal plane x0 + x1 - 3 = 0
    const inter = makeInteractiveBlobs(7);
    const bInter = novikoffBound(inter, [1, 1, -3]);
    const rInter = trainPm1Perceptron(inter);
    expect(rInter.converged).toBe(true);
    expect(rInter.mistakes).toBeLessThanOrEqual(bInter.bound);

    // Logic gates AND, OR, NAND
    for (const id of ['and', 'or', 'nand'] as const) {
      const g = GATES[id];
      const bnd = novikoffBound(g.points, [g.model.w0, g.model.w1, g.model.b]);
      const run = trainPm1Perceptron(g.points);
      expect(run.converged).toBe(true);
      expect(run.mistakes).toBeLessThanOrEqual(bnd.bound);
    }

    // 16 random linearly-separable datasets via sfc32
    for (let seed = 1; seed <= 16; seed++) {
      const rand = uniform(seed * 97);
      const pts: Point[] = [];
      for (let i = 0; i < 40; i++) {
        const y = (i < 20 ? 0 : 1) as 0 | 1;
        const c = y === 0 ? -1.8 : 1.8;
        pts.push({ x0: c + 0.9 * (2 * rand() - 1), x1: c + 0.9 * (2 * rand() - 1), y });
      }
      const bnd = novikoffBound(pts, [1, 1, 0]);
      const run = trainPm1Perceptron(pts);
      expect(run.converged).toBe(true);
      expect(run.mistakes).toBeLessThanOrEqual(bnd.bound);
    }
  });
});
