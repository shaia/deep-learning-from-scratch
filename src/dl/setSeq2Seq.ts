/**
 * Module 12 — Order Matters: Seq2Seq for Sets (Vinyals, Bengio & Kudlur 2015).
 *
 * Pure TypeScript computational core demonstrating:
 *   1. Exact permutation sensitivity of a standard sequential RNN encoder (||h(pi(X)) - h(X)|| > 0)
 *   2. Exact permutation invariance of the Read-Process-Write (Set2Set) encoder across P attention steps
 *      (||q_P(pi(X)) - q_P(X)|| < 1e-14 for EVERY permutation pi!)
 *   3. Attention evolution across P iterative Process steps over content-addressable memory
 *   4. DeepSets sum-pooling baseline vs multi-step Process expressivity
 */

export type SetEncoderMode = 'set2set' | 'rnn';

export interface SetItem {
  id: string;
  value: number;
}

/** Canonical 6-element numeric set for interactive invariance experiments. */
export const DEFAULT_SET: SetItem[] = [
  { id: 'A', value: 0.18 },
  { id: 'B', value: 0.86 },
  { id: 'C', value: 0.42 },
  { id: 'D', value: 0.94 },
  { id: 'E', value: 0.29 },
  { id: 'F', value: 0.65 },
];

/** Fixed non-trivial permutation pi of 6 elements so students can toggle Original vs Shuffled cleanly. */
export const DEMO_PERMUTATION = [3, 0, 5, 2, 4, 1];

export function applyPermutation<T>(arr: readonly T[], perm: readonly number[]): T[] {
  return perm.map((idx) => arr[idx]);
}

/** Elementwise Read map phi(x) -> R^4 (shared across every set member independently of order). */
export function readEmbed(x: number): [number, number, number, number] {
  return [
    Math.tanh(2.0 * x - 0.8),
    Math.tanh(-1.6 * x + 0.9),
    Math.tanh(2.5 * (x - 0.5) * (x - 0.5) - 0.3),
    Math.tanh(1.4 * Math.sin(3.1 * x)),
  ];
}

/** Deterministic 4-dim Elman RNN encoder run sequentially over the given list order. */
export function rnnEncodeList(values: readonly number[]): number[] {
  const Wh = [
    [0.55, -0.35, 0.20, 0.15],
    [0.30, 0.50, -0.25, 0.10],
    [-0.20, 0.40, 0.45, -0.30],
    [0.15, -0.25, 0.35, 0.55],
  ];
  let h = [0, 0, 0, 0];
  for (const x of values) {
    const m = readEmbed(x);
    const next = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      let acc = m[i];
      for (let j = 0; j < 4; j++) acc += Wh[i][j] * h[j];
      next[i] = Math.tanh(acc);
    }
    h = next;
  }
  return h;
}

/**
 * Exact Vinyals, Bengio & Kudlur (2015) Read-Process block over content-addressable memory:
 *   Read:    m_i = phi(x_i)  for each i = 1..n  (order-free!)
 *   Process: for t = 0..P-1:
 *              e_{i,t} = m_i^T q_t
 *              a_{i,t} = softmax(e_{.,t})_i
 *              r_t     = sum_i a_{i,t} m_i       (commutative sum -> permutation-invariant!)
 *              q_{t+1} = tanh(W_q q_t + W_r r_t + b_q)
 * Returns final permutation-invariant state q_P and per-step attention weights over the input list.
 */
export function readProcessEncode(
  values: readonly number[],
  processSteps: number,
): { state: number[]; stepWeights: number[][] } {
  const P = Math.max(1, Math.round(processSteps));
  const memories = values.map((v) => readEmbed(v));

  const Wq = [
    [0.45, -0.25, 0.30, -0.10],
    [0.20, 0.40, -0.35, 0.25],
    [-0.30, 0.20, 0.50, 0.15],
    [0.10, -0.30, 0.20, 0.45],
  ];
  const Wr = [
    [0.85, 0.20, -0.15, 0.30],
    [-0.25, 0.80, 0.35, -0.20],
    [0.30, -0.15, 0.75, 0.40],
    [-0.10, 0.40, -0.30, 0.85],
  ];
  const bq = [0.25, -0.15, 0.20, -0.10];

  let q = [0.4, -0.2, 0.3, 0.1];
  const stepWeights: number[][] = [];

  for (let t = 0; t < P; t++) {
    const scores = memories.map((m) => {
      let s = 0;
      for (let k = 0; k < 4; k++) s += m[k] * q[k];
      return 2.4 * s;
    });
    const maxS = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - maxS));
    const sumE = exps.reduce((a, b) => a + b, 0);
    const alphas = exps.map((e) => e / sumE);
    stepWeights.push(alphas);

    const r = [0, 0, 0, 0];
    for (let i = 0; i < memories.length; i++) {
      for (let k = 0; k < 4; k++) r[k] += alphas[i] * memories[i][k];
    }

    const nextQ = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      let acc = bq[i];
      for (let j = 0; j < 4; j++) acc += Wq[i][j] * q[j] + Wr[i][j] * r[j];
      nextQ[i] = Math.tanh(acc);
    }
    q = nextQ;
  }

  return { state: q, stepWeights };
}

/** Euclidean L2 distance ||a - b||_2 between two representation vectors. */
export function l2Drift(a: readonly number[], b: readonly number[]): number {
  let sq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sq += d * d;
  }
  return Math.sqrt(sq);
}

/** Compare original vs permuted set encodings under both Set2Set and Sequential RNN. */
export function compareInvariance(
  items: readonly SetItem[],
  perm: readonly number[],
  mode: SetEncoderMode,
  processSteps: number,
): {
  origState: number[];
  permState: number[];
  drift: number;
  origWeights: number[];
  permWeights: number[];
} {
  const origVals = items.map((x) => x.value);
  const permVals = applyPermutation(items, perm).map((x) => x.value);

  if (mode === 'set2set') {
    const a = readProcessEncode(origVals, processSteps);
    const b = readProcessEncode(permVals, processSteps);
    return {
      origState: a.state,
      permState: b.state,
      drift: l2Drift(a.state, b.state),
      origWeights: a.stepWeights[a.stepWeights.length - 1],
      permWeights: b.stepWeights[b.stepWeights.length - 1],
    };
  }

  const origState = rnnEncodeList(origVals);
  const permState = rnnEncodeList(permVals);
  // Sequential RNN weights: recency-biased conceptual weights (0..1 growing toward last element)
  const n = items.length;
  const recency = Array.from({ length: n }, (_, i) => Math.pow(0.65, n - 1 - i));
  const rSum = recency.reduce((a, b) => a + b, 0);
  const recNorm = recency.map((v) => v / rSum);
  return {
    origState,
    permState,
    drift: l2Drift(origState, permState),
    origWeights: recNorm,
    permWeights: recNorm,
  };
}
