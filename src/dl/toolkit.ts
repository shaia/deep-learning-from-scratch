/**
 * Module 02 — Making deep nets trainable: activations, initialization, optimizers, regularization.
 *
 * Pure TypeScript computational core for lesson 2.1 and its live OptimizerRace figure.
 * Implements:
 *   - Activations & derivatives (sigmoid, tanh, ReLU)
 *   - Forward variance-propagation simulation across deep stacks (naive, small, Xavier, He)
 *     using the course-standard sfc32 PRNG (`uniform` from `~/dl/perceptron`)
 *   - 2D loss surfaces (Ravine, Rosenbrock banana valley, Saddle)
 *   - The optimizer lineage (SGD, Momentum, RMSProp, Adam with exact bias correction)
 *   - L2 regularization / weight-decay helpers
 */

import { uniform } from '~/dl/perceptron';

/* ------------------------------------------------------------------ activations */

export type ActivationId = 'sigmoid' | 'tanh' | 'relu';

export function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function sigmoidDeriv(z: number): number {
  const s = sigmoid(z);
  return s * (1 - s);
}

export function tanhAct(z: number): number {
  return Math.tanh(z);
}

export function tanhDeriv(z: number): number {
  const t = Math.tanh(z);
  return 1 - t * t;
}

export function relu(z: number): number {
  return z > 0 ? z : 0;
}

export function reluDeriv(z: number): number {
  return z > 0 ? 1 : 0;
}

export function applyActivation(act: ActivationId, z: number): number {
  if (act === 'sigmoid') return sigmoid(z);
  if (act === 'tanh') return tanhAct(z);
  return relu(z);
}

export function applyActivationDeriv(act: ActivationId, z: number): number {
  if (act === 'sigmoid') return sigmoidDeriv(z);
  if (act === 'tanh') return tanhDeriv(z);
  return reluDeriv(z);
}

/* ------------------------------------------------------------------ initialization & variance propagation */

export type InitId = 'naive' | 'small' | 'xavier' | 'he';

/** Box–Muller standard normal N(0, 1) built on the deterministic sfc32 `uniform` stream. */
export function makeNormal(seed: number): () => number {
  const rand = uniform(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u1 = rand();
    while (u1 <= 1e-12) u1 = rand();
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
}

/** Standard deviation of weights for a layer with fan-in `nIn`. */
export function initWeightStd(init: InitId, nIn: number): number {
  if (init === 'xavier') return Math.sqrt(1 / nIn);
  if (init === 'he') return Math.sqrt(2 / nIn);
  if (init === 'small') return 0.05;
  // 'naive': Uniform[-1, 1) has variance 1/3 -> std = 1/sqrt(3)
  return Math.sqrt(1 / 3);
}

export interface VariancePropConfig {
  depth: number;
  width: number;
  activation: ActivationId | 'linear';
  init: InitId;
  batchSize?: number;
  seed?: number;
}

export interface VariancePropResult {
  /** Mean squared activation (second moment) at layer 0 (input) through layer `depth`. */
  secondMoments: number[];
  /** Sample variance across units and batch at layer 0 through layer `depth`. */
  variances: number[];
  /** Sample standard deviations (sqrt of variances). */
  stds: number[];
}

/**
 * Push a standard-normal batch through `depth` width-by-width layers (zero bias) and record the
 * activation variance / second moment at every layer. Demonstrates:
 *   - Naive Uniform[-1, 1): explodes immediately (or saturates tanh/sigmoid)
 *   - Small N(0, 0.05^2): vanishes exponentially
 *   - Xavier N(0, 1/n_in): preserves variance for linear/tanh, shrinks by (1/2)^L on ReLU
 *   - He N(0, 2/n_in): preserves second moment ~1 across deep ReLU stacks
 */
export function simulateVariancePropagation(cfg: VariancePropConfig): VariancePropResult {
  const { depth, width, activation, init } = cfg;
  const batchSize = cfg.batchSize ?? 64;
  const seed = cfg.seed ?? 42;
  const normal = makeNormal(seed);
  const unif = uniform(seed ^ 0x5bf03635);

  const stats = (arr: Float64Array) => {
    const n = arr.length;
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      sum += v;
      sumSq += v * v;
    }
    const mean = sum / n;
    const secondMoment = sumSq / n;
    const variance = Math.max(0, secondMoment - mean * mean);
    return { secondMoment, variance, std: Math.sqrt(variance) };
  };

  let act = new Float64Array(batchSize * width);
  for (let i = 0; i < act.length; i++) act[i] = normal();

  const secondMoments: number[] = [];
  const variances: number[] = [];
  const stds: number[] = [];
  const s0 = stats(act);
  secondMoments.push(s0.secondMoment);
  variances.push(s0.variance);
  stds.push(s0.std);

  for (let l = 0; l < depth; l++) {
    const W = new Float64Array(width * width);
    if (init === 'naive') {
      for (let i = 0; i < W.length; i++) W[i] = 2 * unif() - 1;
    } else {
      const std = initWeightStd(init, width);
      for (let i = 0; i < W.length; i++) W[i] = std * normal();
    }

    const next = new Float64Array(batchSize * width);
    for (let b = 0; b < batchSize; b++) {
      const rowOff = b * width;
      for (let j = 0; j < width; j++) {
        let z = 0;
        for (let k = 0; k < width; k++) {
          z += act[rowOff + k] * W[k * width + j];
        }
        next[rowOff + j] = activation === 'linear' ? z : applyActivation(activation, z);
      }
    }
    act = next;
    const sl = stats(act);
    secondMoments.push(sl.secondMoment);
    variances.push(sl.variance);
    stds.push(sl.std);
  }

  return { secondMoments, variances, stds };
}

/* ------------------------------------------------------------------ 2D loss surfaces */

export type SurfaceId = 'ravine' | 'rosenbrock' | 'saddle';

export interface SurfaceSpec {
  id: SurfaceId;
  f(x: number, y: number): number;
  grad(x: number, y: number): [number, number];
  /** [xmin, xmax, ymin, ymax] */
  domain: [number, number, number, number];
  /** Known minimum (or one of the basins for saddle) */
  min: [number, number];
  /** Optional second basin (for saddle) */
  extraMin?: [number, number];
  /** Optional saddle point marker */
  saddle?: [number, number];
  start: [number, number];
  defaultLr: number;
  lrRange: [number, number, number]; // [min, max, step]
}

export const SURFACES: Record<SurfaceId, SurfaceSpec> = {
  /** Ill-conditioned ravine: f(x, y) = 0.5 x^2 + 12 y^2 (condition number kappa = 24). */
  ravine: {
    id: 'ravine',
    f: (x, y) => 0.5 * x * x + 12 * y * y,
    grad: (x, y) => [x, 24 * y],
    domain: [-3.4, 3.4, -1.8, 1.8],
    min: [0, 0],
    start: [-2.4, 1.2],
    defaultLr: 0.082,
    lrRange: [0.01, 0.3, 0.002],
  },
  /** Scaled Rosenbrock banana valley: f(x, y) = (1 - x)^2 + 10 (y - x^2)^2, min at (1, 1). */
  rosenbrock: {
    id: 'rosenbrock',
    f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
    grad: (x, y) => {
      const d = y - x * x;
      return [-2 * (1 - x) - 40 * x * d, 20 * d];
    },
    domain: [-1.8, 1.8, -0.6, 2.2],
    min: [1, 1],
    start: [-1.2, 1.0],
    defaultLr: 0.08,
    lrRange: [0.005, 0.25, 0.005],
  },
  /** Bounded saddle: f(x, y) = 0.5 x^2 - 0.5 y^2 + 0.08 y^4, saddle at (0,0), basins at (0, ±sqrt(3.125)). */
  saddle: {
    id: 'saddle',
    f: (x, y) => 0.5 * x * x - 0.5 * y * y + 0.08 * y * y * y * y,
    grad: (x, y) => [x, -y + 0.32 * y * y * y],
    domain: [-2.8, 2.8, -2.5, 2.5],
    min: [0, Math.sqrt(3.125)],
    extraMin: [0, -Math.sqrt(3.125)],
    saddle: [0, 0],
    start: [-2.2, 0.005],
    defaultLr: 0.08,
    lrRange: [0.01, 0.25, 0.005],
  },
};

/* ------------------------------------------------------------------ optimizers */

export type OptimizerId = 'sgd' | 'momentum' | 'rmsprop' | 'adam';

export const OPTIMIZER_ORDER: readonly OptimizerId[] = ['sgd', 'momentum', 'rmsprop', 'adam'];

export interface OptimizerHyper {
  mu?: number;    // momentum factor (default 0.9)
  beta?: number;  // RMSProp decay (default 0.9)
  beta1?: number; // Adam 1st moment decay (default 0.9)
  beta2?: number; // Adam 2nd moment decay (default 0.999)
  eps?: number;   // numerical floor (default 1e-8)
}

export interface OptimizerRunner {
  id: OptimizerId;
  pos: [number, number];
  path: [number, number][];
  m: [number, number]; // velocity (momentum) or 1st moment (adam)
  v: [number, number]; // 2nd moment (rmsprop / adam)
  t: number;
  loss: number;
  diverged: boolean;
}

export function createRunner(id: OptimizerId, surface: SurfaceId, start?: [number, number]): OptimizerRunner {
  const s = SURFACES[surface];
  const p: [number, number] = start ? [start[0], start[1]] : [s.start[0], s.start[1]];
  return {
    id,
    pos: [p[0], p[1]],
    path: [[p[0], p[1]]],
    m: [0, 0],
    v: [0, 0],
    t: 0,
    loss: s.f(p[0], p[1]),
    diverged: false,
  };
}

const CLAMP_BOUND = 1e4;

/** Advance one 2D optimizer runner by a single step (pure, returns a new runner). */
export function stepRunner(
  runner: OptimizerRunner,
  surface: SurfaceId,
  lr: number,
  hyper: OptimizerHyper = {},
): OptimizerRunner {
  if (runner.diverged) {
    return {
      ...runner,
      t: runner.t + 1,
    };
  }
  const s = SURFACES[surface];
  const [gx, gy] = s.grad(runner.pos[0], runner.pos[1]);
  const g: [number, number] = [gx, gy];
  const pos: [number, number] = [runner.pos[0], runner.pos[1]];
  const m: [number, number] = [runner.m[0], runner.m[1]];
  const v: [number, number] = [runner.v[0], runner.v[1]];
  const t = runner.t + 1;

  if (runner.id === 'sgd') {
    pos[0] -= lr * g[0];
    pos[1] -= lr * g[1];
  } else if (runner.id === 'momentum') {
    const mu = hyper.mu ?? 0.9;
    m[0] = mu * m[0] + g[0];
    m[1] = mu * m[1] + g[1];
    pos[0] -= lr * m[0];
    pos[1] -= lr * m[1];
  } else if (runner.id === 'rmsprop') {
    const beta = hyper.beta ?? 0.9;
    const eps = hyper.eps ?? 1e-8;
    for (let i = 0; i < 2; i++) {
      v[i] = beta * v[i] + (1 - beta) * g[i] * g[i];
      pos[i] -= (lr * g[i]) / (Math.sqrt(v[i]) + eps);
    }
  } else {
    const b1 = hyper.beta1 ?? 0.9;
    const b2 = hyper.beta2 ?? 0.999;
    const eps = hyper.eps ?? 1e-8;
    const b1c = 1 - Math.pow(b1, t);
    const b2c = 1 - Math.pow(b2, t);
    for (let i = 0; i < 2; i++) {
      m[i] = b1 * m[i] + (1 - b1) * g[i];
      v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
      const mHat = m[i] / b1c;
      const vHat = v[i] / b2c;
      pos[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  }

  const diverged =
    !Number.isFinite(pos[0]) ||
    !Number.isFinite(pos[1]) ||
    Math.abs(pos[0]) > CLAMP_BOUND ||
    Math.abs(pos[1]) > CLAMP_BOUND;

  const clampedPos: [number, number] = [
    Number.isFinite(pos[0]) ? Math.max(-CLAMP_BOUND, Math.min(CLAMP_BOUND, pos[0])) : CLAMP_BOUND,
    Number.isFinite(pos[1]) ? Math.max(-CLAMP_BOUND, Math.min(CLAMP_BOUND, pos[1])) : CLAMP_BOUND,
  ];

  const path = runner.path.length < 2000 ? [...runner.path, clampedPos] : [...runner.path.slice(-1999), clampedPos];
  return {
    id: runner.id,
    pos: clampedPos,
    path,
    m,
    v,
    t,
    loss: s.f(clampedPos[0], clampedPos[1]),
    diverged,
  };
}

/** Run all four optimizers for `steps` steps on `surface` with learning rate `lr`. */
export function runRace(
  surface: SurfaceId,
  lr: number,
  steps: number,
  start?: [number, number],
  hyper: OptimizerHyper = {},
): Record<OptimizerId, OptimizerRunner> {
  const out = {} as Record<OptimizerId, OptimizerRunner>;
  for (const id of OPTIMIZER_ORDER) {
    let r = createRunner(id, surface, start);
    for (let k = 0; k < steps; k++) r = stepRunner(r, surface, lr, hyper);
    out[id] = r;
  }
  return out;
}

/**
 * Scalar / vector Adam step with exact bias correction (matches lib/c/nanograd/optim.c and
 * lib/python/nanograd/optim.py).
 */
export interface AdamState {
  params: number[];
  m: number[];
  v: number[];
  t: number;
}

export function adamStep(
  state: AdamState,
  grads: readonly number[],
  lr: number,
  beta1 = 0.9,
  beta2 = 0.999,
  eps = 1e-8,
  weightDecay = 0,
): { next: AdamState; mHat: number[]; vHat: number[] } {
  const t = state.t + 1;
  const b1c = 1 - Math.pow(beta1, t);
  const b2c = 1 - Math.pow(beta2, t);
  const params = new Array<number>(state.params.length);
  const m = new Array<number>(state.m.length);
  const v = new Array<number>(state.v.length);
  const mHat = new Array<number>(state.params.length);
  const vHat = new Array<number>(state.params.length);

  for (let i = 0; i < state.params.length; i++) {
    const g = grads[i] + weightDecay * state.params[i];
    m[i] = beta1 * state.m[i] + (1 - beta1) * g;
    v[i] = beta2 * state.v[i] + (1 - beta2) * g * g;
    mHat[i] = m[i] / b1c;
    vHat[i] = v[i] / b2c;
    params[i] = state.params[i] - (lr * mHat[i]) / (Math.sqrt(vHat[i]) + eps);
  }
  return { next: { params, m, v, t }, mHat, vHat };
}

/* ------------------------------------------------------------------ L2 regularization */

export function weightNormSq(weights: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < weights.length; i++) s += weights[i] * weights[i];
  return s;
}

export function l2Penalty(weights: readonly number[], lambda: number): number {
  return 0.5 * lambda * weightNormSq(weights);
}

/**
 * One SGD step with L2 regularization:
 *   w' = w - lr * (g + lambda * w) = (1 - lr * lambda) * w - lr * g
 */
export function sgdL2Step(
  weights: readonly number[],
  grads: readonly number[],
  lr: number,
  lambda: number,
): number[] {
  return weights.map((w, i) => w - lr * (grads[i] + lambda * w));
}
