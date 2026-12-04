/**
 * Module 15 — GPipe & Pipeline Parallelism (Huang et al., 2018).
 * Pure, dependency-free TypeScript implementation of:
 *   - Exact GPipe synchronous micro-batch pipeline schedule for K stages and M micro-batches
 *   - Bubble overhead O_bubble = (K − 1)/(M + K − 1) and hardware utilization U = M/(M + K − 1)
 *   - Per-stage peak activation memory with vs without rematerialization (recomputation)
 *   - Mathematical equivalence test of synchronous gradient accumulation across M micro-batches
 */

export type SlotKind = 'F' | 'B' | 'idle';

export interface ScheduleCell {
  kind: SlotKind;
  /** 1-indexed micro-batch id (1..M) when busy, 0 when idle. */
  microBatch: number;
}

export interface GpipeSchedule {
  K: number;
  M: number;
  halfSlots: number;
  totalSlots: number;
  /** grid[stage][timeSlot] for stage in 0..K-1, timeSlot in 0..totalSlots-1. */
  grid: ScheduleCell[][];
  busySlots: number;
  idleSlots: number;
  bubbleFraction: number;
  utilization: number;
}

/**
 * Construct Huang et al.'s (2018) GPipe synchronous pipeline schedule (Figure 2):
 *   - Forward phase: time slots 0 .. M + K − 2; stage k runs F_{m} at t = k + m.
 *   - Backward phase: time slots T .. 2T − 1 where T = M + K − 1; stage k runs B_{M−b} at t = T + (K − 1 − k) + b.
 */
export function buildGpipeSchedule(K: number, M: number): GpipeSchedule {
  const stages = Math.max(1, Math.floor(K));
  const microBatches = Math.max(1, Math.floor(M));
  const halfSlots = microBatches + stages - 1;
  const totalSlots = 2 * halfSlots;

  const grid: ScheduleCell[][] = Array.from({ length: stages }, () =>
    Array.from({ length: totalSlots }, () => ({ kind: 'idle' as SlotKind, microBatch: 0 })),
  );

  // Forward pass: micro-batch m = 0..M-1 flows from stage 0 -> stage K-1
  for (let m = 0; m < microBatches; m++) {
    for (let k = 0; k < stages; k++) {
      const t = k + m;
      grid[k][t] = { kind: 'F', microBatch: m + 1 };
    }
  }

  // Backward pass: micro-batches flow in reverse from stage K-1 -> stage 0
  for (let b = 0; b < microBatches; b++) {
    const mbId = microBatches - b; // M, M-1, ..., 1
    for (let k = stages - 1; k >= 0; k--) {
      const t = halfSlots + (stages - 1 - k) + b;
      grid[k][t] = { kind: 'B', microBatch: mbId };
    }
  }

  let busySlots = 0;
  let idleSlots = 0;
  for (let k = 0; k < stages; k++) {
    for (let t = 0; t < totalSlots; t++) {
      if (grid[k][t].kind === 'idle') idleSlots++;
      else busySlots++;
    }
  }

  const bubbleFraction = (stages - 1) / (microBatches + stages - 1);
  const utilization = microBatches / (microBatches + stages - 1);

  return {
    K: stages,
    M: microBatches,
    halfSlots,
    totalSlots,
    grid,
    busySlots,
    idleSlots,
    bubbleFraction,
    utilization,
  };
}

export interface ActivationMemoryReport {
  K: number;
  M: number;
  L: number;
  N: number;
  /** Per-stage peak activation units WITHOUT recomputation: (L / K) * N. */
  withoutRecompute: number;
  /** Per-stage peak activation units WITH GPipe recomputation: N + (L / K) * (N / M). */
  withRecompute: number;
  /** Reduction factor withoutRecompute / withRecompute. */
  savingsFactor: number;
  /** Effective training FLOP multiplier (6ND -> 8ND = 4/3 with recomputation). */
  flopRatio: number;
}

/**
 * Huang et al. (2018) Section 2.2 peak activation memory per accelerator stage:
 *   - Standard backprop stores all L/K layers for all M micro-batches (batch size N): (L/K) * N.
 *   - Rematerialization stores only stage-boundary inputs for all M micro-batches (N)
 *     plus internal activations for a single micro-batch at a time ((L/K) * (N/M)).
 */
export function activationMemoryReport(
  K: number,
  M: number,
  L = 64,
  N = 64,
): ActivationMemoryReport {
  const layersPerStage = L / K;
  const withoutRecompute = layersPerStage * N;
  const withRecompute = N + layersPerStage * (N / M);
  return {
    K,
    M,
    L,
    N,
    withoutRecompute,
    withRecompute,
    savingsFactor: withoutRecompute / withRecompute,
    flopRatio: 8 / 6,
  };
}

/**
 * Exact gradient verification proving synchronous gradient accumulation across M micro-batches
 * matches full-batch gradients identically for additive per-example losses (no BatchNorm).
 */
export function verifyMicroBatchGradientEquivalence(
  inputs: readonly number[][],
  targets: readonly number[],
  weights: readonly number[],
  bias: number,
  M: number,
): { fullGradW: number[]; accumGradW: number[]; fullGradB: number; accumGradB: number; maxDiff: number } {
  const N = inputs.length;
  const d = weights.length;
  const computeBatchGrad = (sliceX: readonly number[][], sliceY: readonly number[]) => {
    const gW = new Array<number>(d).fill(0);
    let gB = 0;
    for (let i = 0; i < sliceX.length; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) z += weights[j] * sliceX[i][j];
      const pred = Math.tanh(z);
      const err = pred - sliceY[i];
      const dz = err * (1 - pred * pred);
      for (let j = 0; j < d; j++) gW[j] += dz * sliceX[i][j];
      gB += dz;
    }
    return { gW, gB };
  };

  // Full mini-batch mean gradient
  const full = computeBatchGrad(inputs, targets);
  const fullGradW = full.gW.map((v) => v / N);
  const fullGradB = full.gB / N;

  // Synchronous accumulation across M micro-batches of size N / M
  const accumW = new Array<number>(d).fill(0);
  let accumB = 0;
  const mbSize = Math.floor(N / M);
  for (let m = 0; m < M; m++) {
    const start = m * mbSize;
    const end = m === M - 1 ? N : start + mbSize;
    const part = computeBatchGrad(inputs.slice(start, end), targets.slice(start, end));
    for (let j = 0; j < d; j++) accumW[j] += part.gW[j];
    accumB += part.gB;
  }
  const accumGradW = accumW.map((v) => v / N);
  const accumGradB = accumB / N;

  let maxDiff = Math.abs(fullGradB - accumGradB);
  for (let j = 0; j < d; j++) {
    maxDiff = Math.max(maxDiff, Math.abs(fullGradW[j] - accumGradW[j]));
  }

  return { fullGradW, accumGradW, fullGradB, accumGradB, maxDiff };
}
