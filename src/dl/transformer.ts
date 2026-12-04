/**
 * Module 13 — The Transformer (Vaswani et al. 2017, "Attention Is All You Need").
 * Pure, dependency-free TypeScript implementation of:
 *   - Scaled dot-product self-attention with optional 1/sqrt(d_k) scaling and causal (−∞) mask
 *   - Multi-head attention projections (h parallel subspaces of width d_k = d_model / h)
 *   - Sinusoidal positional encodings PE(pos, 2i) / PE(pos, 2i+1)
 *   - Per-token Layer Normalization
 *   - Deterministic variance-scaling experiment showing why 1/sqrt(d_k) stops softmax collapse
 */

import { uniform } from './perceptron';

export type Matrix = number[][];

function randn(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Numerically stable row-wise softmax that handles −Infinity masked entries cleanly. */
export function softmaxRow(logits: readonly number[]): number[] {
  let maxFinite = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (Number.isFinite(logits[i]) && logits[i] > maxFinite) {
      maxFinite = logits[i];
    }
  }
  if (!Number.isFinite(maxFinite)) {
    return logits.map(() => 0);
  }
  const exps = logits.map((v) => (Number.isFinite(v) ? Math.exp(v - maxFinite) : 0));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (sum <= 0) return logits.map(() => 0);
  return exps.map((e) => e / sum);
}

/** Shannon entropy H(p) = −∑ p_i ln p_i in nats. */
export function rowEntropy(probs: readonly number[]): number {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 1e-15) h -= p * Math.log(p);
  }
  return h;
}

export function matMul(A: Matrix, B: Matrix): Matrix {
  const m = A.length;
  const k = A[0]?.length ?? 0;
  const n = B[0]?.length ?? 0;
  const out: Matrix = Array.from({ length: m }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += A[i][t] * B[t][j];
      out[i][j] = s;
    }
  }
  return out;
}

export interface AttentionOptions {
  /** Divide dot products by sqrt(d_k). Defaults to true. */
  scale?: boolean;
  /** Apply upper-triangular −Infinity mask (j > i) before softmax. Defaults to false. */
  causal?: boolean;
  /** Optional explicit d_k override for scaling demonstrations. */
  dkOverride?: number;
}

export interface AttentionResult {
  rawLogits: Matrix;
  scaledLogits: Matrix;
  weights: Matrix;
  output: Matrix;
  avgEntropy: number;
  logitStd: number;
  maskedCount: number;
}

/**
 * Vaswani et al. (2017) scaled dot-product attention:
 *   Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k) + M) V
 */
export function scaledDotProductAttention(
  Q: Matrix,
  K: Matrix,
  V: Matrix,
  opts: AttentionOptions = {},
): AttentionResult {
  const scale = opts.scale ?? true;
  const causal = opts.causal ?? false;
  const n = Q.length;
  const m = K.length;
  const dk = opts.dkOverride ?? (Q[0]?.length ?? 1);
  const dv = V[0]?.length ?? 0;
  const invSqrtDk = scale ? 1 / Math.sqrt(dk) : 1;

  const rawLogits: Matrix = [];
  const scaledLogits: Matrix = [];
  const weights: Matrix = [];
  const finiteLogits: number[] = [];
  let maskedCount = 0;

  for (let i = 0; i < n; i++) {
    const rawRow: number[] = [];
    const scaledRow: number[] = [];
    for (let j = 0; j < m; j++) {
      let dot = 0;
      for (let c = 0; c < Q[i].length; c++) dot += Q[i][c] * K[j][c];
      rawRow.push(dot);
      if (causal && j > i) {
        scaledRow.push(-Infinity);
        maskedCount++;
      } else {
        const s = dot * invSqrtDk;
        scaledRow.push(s);
        finiteLogits.push(s);
      }
    }
    rawLogits.push(rawRow);
    scaledLogits.push(scaledRow);
    weights.push(softmaxRow(scaledRow));
  }

  const output: Matrix = Array.from({ length: n }, (_, i) => {
    const row = new Array<number>(dv).fill(0);
    for (let j = 0; j < m; j++) {
      const w = weights[i][j];
      if (w === 0) continue;
      for (let c = 0; c < dv; c++) row[c] += w * V[j][c];
    }
    return row;
  });

  const avgEntropy =
    weights.reduce((acc, row) => acc + rowEntropy(row), 0) / Math.max(1, weights.length);

  const meanL = finiteLogits.reduce((a, b) => a + b, 0) / Math.max(1, finiteLogits.length);
  const varL =
    finiteLogits.reduce((a, b) => a + (b - meanL) * (b - meanL), 0) /
    Math.max(1, finiteLogits.length);

  return {
    rawLogits,
    scaledLogits,
    weights,
    output,
    avgEntropy,
    logitStd: Math.sqrt(varL),
    maskedCount,
  };
}

/**
 * Sinusoidal positional encodings (Vaswani et al. 2017, Section 3.5):
 *   PE(pos, 2i)     = sin(pos / 10000^(2i / dModel))
 *   PE(pos, 2i + 1) = cos(pos / 10000^(2i / dModel))
 */
export function sinusoidalPositionalEncoding(seqLen: number, dModel: number): Matrix {
  const pe: Matrix = [];
  for (let pos = 0; pos < seqLen; pos++) {
    const row = new Array<number>(dModel).fill(0);
    for (let i = 0; i < dModel; i += 2) {
      const divTerm = Math.pow(10000, i / dModel);
      row[i] = Math.sin(pos / divTerm);
      if (i + 1 < dModel) {
        row[i + 1] = Math.cos(pos / divTerm);
      }
    }
    pe.push(row);
  }
  return pe;
}

/** Per-token Layer Normalization across the feature dimension d_model. */
export function layerNorm(
  x: readonly number[],
  gamma?: readonly number[],
  beta?: readonly number[],
  eps = 1e-5,
): number[] {
  const d = x.length;
  let mean = 0;
  for (let i = 0; i < d; i++) mean += x[i];
  mean /= d;
  let variance = 0;
  for (let i = 0; i < d; i++) {
    const diff = x[i] - mean;
    variance += diff * diff;
  }
  variance /= d;
  const invStd = 1 / Math.sqrt(variance + eps);
  return x.map((v, i) => {
    const norm = (v - mean) * invStd;
    const g = gamma ? gamma[i] : 1;
    const b = beta ? beta[i] : 0;
    return norm * g + b;
  });
}

export interface MultiHeadWeights {
  numHeads: number;
  dModel: number;
  Wq: Matrix;
  Wk: Matrix;
  Wv: Matrix;
  Wo: Matrix;
}

export interface MultiHeadResult {
  output: Matrix;
  headWeights: Matrix[];
  headEntropies: number[];
  avgEntropy: number;
}

export function initMultiHeadWeights(dModel: number, numHeads: number, seed = 13): MultiHeadWeights {
  const rng = uniform(seed);
  const scale = Math.sqrt(1 / dModel);
  const makeMat = (): Matrix =>
    Array.from({ length: dModel }, () =>
      Array.from({ length: dModel }, () => randn(rng) * scale),
    );
  return {
    numHeads,
    dModel,
    Wq: makeMat(),
    Wk: makeMat(),
    Wv: makeMat(),
    Wo: makeMat(),
  };
}

/**
 * Multi-Head Self-Attention:
 *   MultiHead(X) = Concat(head_1, ..., head_h) W^O
 *   where head_r = Attention(X W_r^Q, X W_r^K, X W_r^V) with d_k = d_model / h.
 */
export function multiHeadSelfAttention(
  X: Matrix,
  w: MultiHeadWeights,
  opts: AttentionOptions & { usePositionalEncoding?: boolean } = {},
): MultiHeadResult {
  const { numHeads, dModel } = w;
  const dk = dModel / numHeads;
  if (!Number.isInteger(dk)) {
    throw new Error(`dModel (${dModel}) must be divisible by numHeads (${numHeads})`);
  }

  let Xin = X;
  if (opts.usePositionalEncoding) {
    const pe = sinusoidalPositionalEncoding(X.length, dModel);
    Xin = X.map((row, pos) => row.map((v, c) => v + pe[pos][c]));
  }

  const Qall = matMul(Xin, w.Wq);
  const Kall = matMul(Xin, w.Wk);
  const Vall = matMul(Xin, w.Wv);

  const headWeights: Matrix[] = [];
  const headOutputs: Matrix[] = [];
  const headEntropies: number[] = [];

  for (let h = 0; h < numHeads; h++) {
    const start = h * dk;
    const end = start + dk;
    const Qh = Qall.map((r) => r.slice(start, end));
    const Kh = Kall.map((r) => r.slice(start, end));
    const Vh = Vall.map((r) => r.slice(start, end));
    const res = scaledDotProductAttention(Qh, Kh, Vh, opts);
    headWeights.push(res.weights);
    headOutputs.push(res.output);
    headEntropies.push(res.avgEntropy);
  }

  const concat: Matrix = X.map((_, i) => {
    const row: number[] = [];
    for (let h = 0; h < numHeads; h++) {
      for (let c = 0; c < dk; c++) row.push(headOutputs[h][i][c]);
    }
    return row;
  });

  const output = matMul(concat, w.Wo);
  const avgEntropy = headEntropies.reduce((a, b) => a + b, 0) / numHeads;

  return { output, headWeights, headEntropies, avgEntropy };
}

export interface VarianceScalingStats {
  dk: number;
  unscaledVar: number;
  scaledVar: number;
  unscaledStd: number;
  scaledStd: number;
  unscaledEntropy: number;
  scaledEntropy: number;
}

/**
 * Empirically demonstrates Vaswani et al.'s variance argument for q, k ~ N(0, I_{dk}):
 *   Var(q · k) = d_k, whereas Var((q · k) / sqrt(d_k)) = 1.
 */
export function varianceScalingStats(
  dk: number,
  seqLen = 6,
  trials = 40,
  seed = 2017,
): VarianceScalingStats {
  const rng = uniform(seed);
  const rawDots: number[] = [];
  const scaledDots: number[] = [];
  let sumUnscaledH = 0;
  let sumScaledH = 0;

  const invSqrt = 1 / Math.sqrt(dk);
  for (let t = 0; t < trials; t++) {
    const q = Array.from({ length: dk }, () => randn(rng));
    const rawRow: number[] = [];
    const scaledRow: number[] = [];
    for (let j = 0; j < seqLen; j++) {
      let dot = 0;
      for (let c = 0; c < dk; c++) dot += q[c] * randn(rng);
      rawRow.push(dot);
      scaledRow.push(dot * invSqrt);
      rawDots.push(dot);
      scaledDots.push(dot * invSqrt);
    }
    sumUnscaledH += rowEntropy(softmaxRow(rawRow));
    sumScaledH += rowEntropy(softmaxRow(scaledRow));
  }

  const variance = (arr: number[]) => {
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    return arr.reduce((a, b) => a + (b - mean) * (b - mean), 0) / arr.length;
  };

  const unscaledVar = variance(rawDots);
  const scaledVar = variance(scaledDots);
  return {
    dk,
    unscaledVar,
    scaledVar,
    unscaledStd: Math.sqrt(unscaledVar),
    scaledStd: Math.sqrt(scaledVar),
    unscaledEntropy: sumUnscaledH / trials,
    scaledEntropy: sumScaledH / trials,
  };
}

/**
 * Pedagogical 6-token sentence demo for Figure 13.1a:
 * Head 0 highlights local syntactic neighbors (verb ↔ subject, preposition ↔ noun),
 * Head 1 highlights long-range coreference & determiner-noun links ("The" ↔ "cat", "mat" ↔ "cat").
 * Scaling amplitude reflects sqrt(dkDemo / 4) when unscaled so students watch softmax saturate as d_k grows.
 */
export const DEMO_TOKENS_EN = ['The', 'cat', 'sat', 'on', 'the', 'mat'] as const;
export const DEMO_TOKENS_HE = ['החתול', 'ישב', 'על', 'השטיח', 'החם', 'שלו'] as const;

export interface DemoAttentionState {
  weights: Matrix;
  peMatrix: Matrix;
  avgEntropy: number;
  logitStd: number;
  maskedCount: number;
  varianceStats: VarianceScalingStats;
}

export function runDemoSelfAttention(opts: {
  head: 0 | 1;
  scale: boolean;
  causal: boolean;
  usePE: boolean;
  dkDemo: number;
}): DemoAttentionState {
  const n = 6;
  const dModel = 8;
  const peMatrix = sinusoidalPositionalEncoding(n, dModel);

  // Structured base token embeddings (role features: [det, noun, verb, prep, loc, self])
  const baseQHead0: Matrix = [
    [1.4, 0.2, 0.1, 0.0], // pos 0
    [0.2, 1.5, 0.8, 0.1], // pos 1
    [0.1, 1.6, 0.4, 0.3], // pos 2 (verb attends to subject pos 1)
    [0.0, 0.3, 1.4, 0.8], // pos 3 (prep attends to verb pos 2 & object pos 5)
    [1.3, 0.2, 0.0, 1.1], // pos 4 (det attends to noun pos 5)
    [0.2, 0.5, 0.2, 1.6], // pos 5 (noun attends to prep/det)
  ];
  const baseKHead0: Matrix = [
    [1.2, 0.4, 0.1, 0.1],
    [0.9, 1.5, 0.4, 0.1],
    [0.1, 0.6, 1.4, 0.4],
    [0.1, 0.2, 0.9, 0.9],
    [0.8, 0.1, 0.1, 1.2],
    [0.4, 0.3, 0.2, 1.5],
  ];

  const baseQHead1: Matrix = [
    [1.5, 0.1, 0.2, 0.1],
    [1.4, 0.6, 0.2, 0.2],
    [0.3, 1.4, 0.8, 0.3],
    [0.2, 0.3, 1.4, 0.9],
    [1.4, 0.2, 0.1, 0.7],
    [0.3, 1.5, 0.2, 0.8], // long-range back to subject pos 1
  ];
  const baseKHead1: Matrix = [
    [1.4, 0.3, 0.1, 0.1],
    [0.4, 1.6, 0.3, 0.2],
    [0.2, 0.4, 1.3, 0.2],
    [0.1, 0.2, 0.7, 1.0],
    [1.3, 0.2, 0.2, 0.4],
    [0.2, 0.7, 0.4, 1.4],
  ];

  const rawQ = opts.head === 0 ? baseQHead0 : baseQHead1;
  const rawK = opts.head === 0 ? baseKHead0 : baseKHead1;

  // Inject PE modulation if enabled; without PE, identical-role tokens ("The"/"the") stay symmetric
  const Q: Matrix = rawQ.map((row, pos) =>
    row.map((v, c) => v + (opts.usePE ? 0.45 * peMatrix[pos][c] : 0)),
  );
  const K: Matrix = rawK.map((row, pos) =>
    row.map((v, c) => v + (opts.usePE ? 0.45 * peMatrix[pos][c] : 0)),
  );

  // Reflect unscaled dot-product magnitude growth ~ sqrt(dkDemo) when scale=false
  const amp = opts.scale ? 1 : Math.sqrt(opts.dkDemo / 4);
  const Qamp = Q.map((row) => row.map((v) => v * amp));
  const V = K;

  const res = scaledDotProductAttention(Qamp, K, V, {
    scale: opts.scale,
    causal: opts.causal,
    dkOverride: 4,
  });

  const varianceStats = varianceScalingStats(opts.dkDemo, n, 40, 2017);

  return {
    weights: res.weights,
    peMatrix,
    avgEntropy: res.avgEntropy,
    logitStd: opts.scale ? res.logitStd : res.logitStd,
    maskedCount: res.maskedCount,
    varianceStats,
  };
}

/** Asymptotic layer comparison table from Vaswani et al. (2017) Table 1. */
export function layerComplexity(n: number, d: number, k = 3) {
  return {
    selfAttention: { ops: n * n * d, seqOps: 1, maxPath: 1 },
    recurrent: { ops: n * d * d, seqOps: n, maxPath: n },
    convolutional: { ops: k * n * d * d, seqOps: 1, maxPath: Math.ceil(Math.log(n) / Math.log(k)) },
  };
}
