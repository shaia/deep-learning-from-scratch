/**
 * Module 08 — RNN Regularization (Zaremba, Sutskever & Vinyals 2014; Gal & Ghahramani 2016).
 *
 * Pure TypeScript computational core comparing:
 *   1. Naive dropout (applied to both vertical non-recurrent and horizontal recurrent connections)
 *   2. Zaremba dropout (applied strictly to non-recurrent vertical connections between layers)
 *   3. Variational / locked-mask dropout (one mask per sequence reused across all time steps)
 *
 * Uses sfc32 `uniform` from ~/dl/perceptron (never Math.random or mulberry32).
 */

import { uniform } from '~/dl/perceptron';

export type RnnDropoutMode = 'zaremba' | 'naive' | 'variational';

/** Number of independent dropout masks crossed by a path from input (layer 0, time t0) to output (layer L, time t0 + deltaT). */
export function masksCrossed(mode: RnnDropoutMode, layers: number, deltaT: number): number {
  if (mode === 'zaremba') return layers + 1; // input -> L1, L1 -> L2, ..., L -> output (independent of deltaT!)
  if (mode === 'naive') return layers + 1 + Math.max(0, deltaT); // every recurrent step adds another independent mask
  // Variational (Gal & Ghahramani): locked mask per layer (each unit either survives all T steps or is dropped for all T steps)
  return layers + 1;
}

/** Probability that a single memory coordinate survives uncorrupted across `deltaT` recurrent steps. */
export function memorySurvival(mode: RnnDropoutMode, p: number, deltaT: number): number {
  const keep = Math.max(0, Math.min(1, 1 - p));
  if (mode === 'zaremba') return 1; // horizontal recurrent highway is completely unmasked
  if (mode === 'naive') return Math.pow(keep, Math.max(0, deltaT)); // fresh mask every step -> exponential decay!
  return keep; // locked mask: survives all T steps with constant probability (1 - p)
}

/** Inverted dropout forward on a vector (returns output and mask scaled by 1/(1-p)). */
export function invertedDropoutForward(
  x: Float64Array,
  p: number,
  rand: () => number,
  training = true,
): { out: Float64Array; mask: Float64Array } {
  const n = x.length;
  const out = new Float64Array(n);
  const mask = new Float64Array(n);
  if (!training || p <= 0) {
    out.set(x);
    mask.fill(1);
    return { out, mask };
  }
  const scale = 1 / (1 - p);
  for (let i = 0; i < n; i++) {
    const keep = rand() >= p ? scale : 0;
    mask[i] = keep;
    out[i] = x[i] * keep;
  }
  return { out, mask };
}

/** Backward pass through inverted dropout: identical mask multiplies upstream gradient. */
export function invertedDropoutBackward(dout: Float64Array, mask: Float64Array): Float64Array {
  const dx = new Float64Array(dout.length);
  for (let i = 0; i < dout.length; i++) dx[i] = dout[i] * mask[i];
  return dx;
}

export interface GridSample {
  /** verticalMasks[l][t] = fraction of active units on vertical edge entering layer l at time t (l = 0..layers) */
  verticalActive: number[][];
  /** horizontalMasks[l][t] = fraction of active units on recurrent edge at layer l from t-1 to t (l = 0..layers-1) */
  horizontalActive: number[][];
  /** survivalCurve[dt] = analytical survival probability of a memory unit after dt steps */
  survivalCurve: number[];
  /** simulatedRetention[dt] = Monte Carlo fraction of initial unit signal surviving after dt steps */
  simulatedRetention: number[];
  /** total masks a long-range path from (layer 0, t=0) to (layer L, t=steps-1) crosses */
  pathMasks: number;
  /** representative PTB-style validation perplexity curve vs dropout rate (analytical model matching Zaremba Table 1 trends) */
  valPerplexity: number;
  trainPerplexity: number;
}

/**
 * Simulate signal retention through an unrolled L-layer × T-step recurrent grid under the chosen
 * dropout regime. Uses unit-identity memory cells c_t = c_{t-1} so only dropout corrupts the signal.
 */
export function simulateRnnDropoutGrid(
  mode: RnnDropoutMode,
  p: number,
  layers: number,
  steps: number,
  seed = 42,
  units = 64,
): GridSample {
  const rand = uniform(seed);
  const keepProb = Math.max(1e-6, 1 - p);

  const verticalActive: number[][] = [];
  for (let l = 0; l <= layers; l++) {
    const row: number[] = [];
    // Variational reuses one mask per layer across all time steps
    const lockedFrac = (() => {
      let alive = 0;
      for (let u = 0; u < units; u++) if (rand() >= p) alive++;
      return alive / units;
    })();
    for (let t = 0; t < steps; t++) {
      if (mode === 'variational') {
        row.push(lockedFrac);
      } else {
        let alive = 0;
        for (let u = 0; u < units; u++) if (rand() >= p) alive++;
        row.push(alive / units);
      }
    }
    verticalActive.push(row);
  }

  const horizontalActive: number[][] = [];
  for (let l = 0; l < layers; l++) {
    const row: number[] = [];
    const lockedH = (() => {
      let alive = 0;
      for (let u = 0; u < units; u++) if (rand() >= p) alive++;
      return alive / units;
    })();
    for (let t = 0; t < steps; t++) {
      if (mode === 'zaremba') {
        row.push(1.0);
      } else if (mode === 'variational') {
        row.push(lockedH);
      } else {
        let alive = 0;
        for (let u = 0; u < units; u++) if (rand() >= p) alive++;
        row.push(alive / units);
      }
    }
    horizontalActive.push(row);
  }

  // Track exact fraction of memory units that remain strictly non-zero after dt steps
  const survivalCurve: number[] = [];
  const simulatedRetention: number[] = [];
  const aliveFlags = new Uint8Array(units);
  aliveFlags.fill(1);
  // For variational, sample one persistent recurrent mask per unit at t = 0
  const lockedUnits = new Uint8Array(units);
  for (let u = 0; u < units; u++) lockedUnits[u] = rand() >= p ? 1 : 0;

  for (let dt = 0; dt < steps; dt++) {
    survivalCurve.push(memorySurvival(mode, p, dt));
    if (dt > 0) {
      if (mode === 'naive') {
        for (let u = 0; u < units; u++) {
          if (aliveFlags[u] && rand() < p) aliveFlags[u] = 0;
        }
      } else if (mode === 'variational') {
        for (let u = 0; u < units; u++) {
          if (!lockedUnits[u]) aliveFlags[u] = 0;
        }
      }
      // zaremba leaves aliveFlags all 1
    }
    let count = 0;
    for (let u = 0; u < units; u++) count += aliveFlags[u];
    simulatedRetention.push(count / units);
  }

  // Stylised Penn Treebank perplexity trade-off matching Zaremba et al. (2014) qualitative regimes:
  // p = 0 overfits (low train ~38, high val ~115); Zaremba p ~ 0.5 reaches ~82; naive collapses at p > 0.2.
  const pClamped = Math.max(0, Math.min(0.85, p));
  let trainPerplexity: number;
  let valPerplexity: number;
  if (mode === 'zaremba') {
    trainPerplexity = 38 + 48 * pClamped + 35 * pClamped * pClamped;
    valPerplexity = 82 + 130 * (pClamped - 0.5) * (pClamped - 0.5) + 12 * Math.max(0, pClamped - 0.65);
  } else if (mode === 'variational') {
    trainPerplexity = 40 + 52 * pClamped + 30 * pClamped * pClamped;
    valPerplexity = 78 + 140 * (pClamped - 0.45) * (pClamped - 0.45) + 15 * Math.max(0, pClamped - 0.6);
  } else {
    // Naive recurrent dropout: memory erodes exponentially with p, hurting both train and val!
    const erosion = Math.pow(1 / keepProb, Math.min(4, steps * 0.25)) - 1;
    trainPerplexity = 38 + 90 * pClamped + 40 * erosion;
    valPerplexity = 115 + 45 * erosion;
  }

  return {
    verticalActive,
    horizontalActive,
    survivalCurve,
    simulatedRetention,
    pathMasks: masksCrossed(mode, layers, steps - 1),
    valPerplexity,
    trainPerplexity,
  };
}

/**
 * One-step Zaremba stacked-LSTM forward equation helper for numerical checks:
 * applies inverted dropout mask `dIn` ONLY to vertical input `x` (layer l-1),
 * never to horizontal `hPrev` or `cPrev`.
 */
export function zarembaCellStep(
  x: Float64Array,
  hPrev: Float64Array,
  cPrev: Float64Array,
  W: Float64Array,
  b: Float64Array,
  verticalMask: Float64Array,
): { h: Float64Array; c: Float64Array } {
  const D = x.length;
  const H = hPrev.length;
  const xDrop = new Float64Array(D);
  for (let i = 0; i < D; i++) xDrop[i] = x[i] * verticalMask[i];

  const gates = new Float64Array(4 * H);
  const inDim = D + H;
  for (let g = 0; g < 4 * H; g++) {
    let sum = b[g];
    const row = g * inDim;
    for (let i = 0; i < D; i++) sum += W[row + i] * xDrop[i];
    for (let j = 0; j < H; j++) sum += W[row + D + j] * hPrev[j];
    gates[g] = sum;
  }

  const sig = (v: number) => 1 / (1 + Math.exp(-v));
  const c = new Float64Array(H);
  const h = new Float64Array(H);
  for (let j = 0; j < H; j++) {
    const iGate = sig(gates[j]);
    const fGate = sig(gates[H + j]);
    const oGate = sig(gates[2 * H + j]);
    const gCand = Math.tanh(gates[3 * H + j]);
    c[j] = fGate * cPrev[j] + iGate * gCand;
    h[j] = oGate * Math.tanh(c[j]);
  }
  return { h, c };
}
