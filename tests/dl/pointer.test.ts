import { describe, expect, it } from 'vitest';
import {
  convexHullIndices,
  generatePointCloud,
  maskedPointerSoftmax,
  nearestNeighbourTour,
  simulatePointerDecoding,
  tourLength,
} from '~/dl/pointer';

describe('Module 11 — Pointer Networks (src/dl/pointer.ts)', () => {
  it('convexHullIndices finds the exact CCW hull vertices of a square with interior points', () => {
    const pts = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
      { x: 0.5, y: 0.5 }, // interior
      { x: 0.3, y: 0.7 }, // interior
    ];
    const hull = convexHullIndices(pts);
    expect(hull).toEqual([0, 1, 2, 3]);
  });

  it('maskedPointerSoftmax assigns exact 0 probability to masked indices and sums remaining to 1', () => {
    const logits = [5.0, 2.0, 1.0, 0.0];
    const masked = [true, false, false, true];
    const probs = maskedPointerSoftmax(logits, masked, 1.0);

    expect(probs[0]).toBe(0);
    expect(probs[3]).toBe(0);
    expect(probs[1] + probs[2]).toBeCloseTo(1, 12);
    expect(probs[1]).toBeGreaterThan(probs[2]);
  });

  it('nearestNeighbourTour visits every city exactly once with positive finite length', () => {
    const pts = generatePointCloud(10, 11);
    const tour = nearestNeighbourTour(pts);
    expect(tour).toHaveLength(10);
    expect(new Set(tour).size).toBe(10);
    expect(tourLength(pts, tour)).toBeGreaterThan(0);
  });

  it('simulatePointerDecoding scales zero-shot across different point counts n = 5..20', () => {
    for (const n of [5, 10, 18]) {
      const pts = generatePointCloud(n, 7);
      const sim = simulatePointerDecoding(pts, 'hull', 2, true, 0.7);
      expect(sim.probs).toHaveLength(n);
      expect(sim.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
      expect(sim.predictedIdx).toBe(sim.targetIdx);
      for (let j = 0; j < n; j++) {
        if (sim.visited[j]) expect(sim.probs[j]).toBe(0);
      }
    }
  });
});
