import { describe, expect, it } from 'vitest';
import {
  activationMemoryReport,
  buildGpipeSchedule,
  verifyMicroBatchGradientEquivalence,
} from '~/dl/gpipe';
import { uniform } from '~/dl/perceptron';

describe('Module 15 — GPipe & Pipeline Parallelism (src/dl/gpipe.ts)', () => {
  it('exact GPipe schedule slot counts match bubble formula (K−1)/(M+K−1) and utilization M/(M+K−1)', () => {
    for (const K of [2, 4, 8]) {
      for (const M of [1, 4, 8, 16, 32]) {
        const s = buildGpipeSchedule(K, M);
        const totalCells = K * s.totalSlots;
        expect(s.busySlots + s.idleSlots).toBe(totalCells);
        expect(s.idleSlots / totalCells).toBeCloseTo(s.bubbleFraction, 12);
        expect(s.busySlots / totalCells).toBeCloseTo(s.utilization, 12);
        expect(s.bubbleFraction + s.utilization).toBeCloseTo(1, 12);
      }
    }
    // Naive model parallelism (M = 1) leaves (K-1)/K idle
    const naive4 = buildGpipeSchedule(4, 1);
    expect(naive4.bubbleFraction).toBeCloseTo(0.75, 10);
    expect(naive4.utilization).toBeCloseTo(0.25, 10);

    // Huang et al. M >= 4K sweet spot keeps bubble < 20%
    const sweet = buildGpipeSchedule(4, 16);
    expect(sweet.bubbleFraction).toBeCloseTo(3 / 19, 10);
    expect(sweet.bubbleFraction).toBeLessThan(0.2);
    expect(sweet.utilization).toBeGreaterThan(0.8);
  });

  it('respects strict stage-to-stage causal dependencies for every micro-batch in forward and backward', () => {
    const s = buildGpipeSchedule(4, 6);
    for (let m = 1; m <= 6; m++) {
      // Forward stage k must finish strictly before stage k+1 starts
      const fTimes: number[] = [];
      const bTimes: number[] = [];
      for (let k = 0; k < 4; k++) {
        fTimes.push(s.grid[k].findIndex((c) => c.kind === 'F' && c.microBatch === m));
        bTimes.push(s.grid[k].findIndex((c) => c.kind === 'B' && c.microBatch === m));
      }
      for (let k = 0; k < 3; k++) {
        expect(fTimes[k + 1]).toBeGreaterThan(fTimes[k]);
        expect(bTimes[k]).toBeGreaterThan(bTimes[k + 1]);
      }
      // Every backward starts strictly after forward finishes on the last stage
      expect(bTimes[3]).toBeGreaterThan(fTimes[3]);
    }
  });

  it('proves synchronous micro-batch gradient accumulation is bit-exact with full-batch gradients', () => {
    const rng = uniform(2018);
    const N = 32;
    const d = 5;
    const X = Array.from({ length: N }, () => Array.from({ length: d }, () => rng() * 2 - 1));
    const y = Array.from({ length: N }, () => rng() * 2 - 1);
    const w = Array.from({ length: d }, () => rng() * 0.6 - 0.3);
    const b = 0.15;

    for (const M of [1, 2, 4, 8, 16]) {
      const res = verifyMicroBatchGradientEquivalence(X, y, w, b, M);
      expect(res.maxDiff).toBeLessThan(1e-12);
    }
  });

  it('activation recomputation slashes peak per-stage memory from O(NL/K) to O(N + (L/K)(N/M))', () => {
    const mem = activationMemoryReport(4, 16, 64, 64);
    expect(mem.withoutRecompute).toBe(1024); // (64/4) * 64
    expect(mem.withRecompute).toBe(128); // 64 + 16 * 4
    expect(mem.savingsFactor).toBeCloseTo(8, 10);
    expect(mem.flopRatio).toBeCloseTo(4 / 3, 10);
  });
});
