/**
 * Module 05 — ResNet (He, Zhang, Ren & Sun 2015; Ioffe & Szegedy 2015).
 *
 * Pure TypeScript computational core for Lesson 5.1 and its live ResidualFlow figure:
 *  - Batch Normalization 1D (training mini-batch stats + running averages, eval mode, exact coupled backward)
 *  - Residual block forward y = x + F(x) (optional post-ReLU & BatchNorm) and forked backward dx = dF_dx + dy
 *  - Deep-network spiral comparator (ToyResNet: plain vs residual twins from identical He-initialised weights)
 *  - Gradient-shattering measurement (lag-1 correlation of input gradients along a line)
 *  - Option-(A) zero-padding vs Option-(B) 1×1 projection shortcut helpers & Global Average Pooling 2D
 *
 * Uses the platform-standard sfc32 PRNG (`uniform` from ~/dl/perceptron) — never mulberry32 or Math.random.
 */

import { uniform } from './perceptron';

/* ------------------------------------------------------------------ tunables */

export const SEED = 4;
export const DATA_SEED = 2;
export const N_TOY = 128;
export const TURNS = 1.5;
export const WIDTH = 16;
export const LR = 0.05;
export const MOMENTUM = 0.9;
export const BN_EPS = 1e-5;
export const BN_MOM = 0.1;
export const MAX_STEPS = 400;

/** Total weight layers (Linear) in a ToyResNet of `depth` blocks: stem + 2 per block + head. */
export const layerCount = (depth: number): number => 2 * depth + 2;

export type Label = 0 | 1;

export interface SpiralPoint {
  x: number;
  y: number;
  label: Label;
}

/** Standard normal draw via Box–Muller on a seeded sfc32 stream. */
export function gauss(rand: () => number): number {
  let u = rand();
  while (u <= 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

/** Two interleaved spirals (class i % 2), radius 0.15 + 0.85 t, angle 2π·turns·t + π·class. */
export function makeSpirals(n = N_TOY, seed = DATA_SEED, turns = TURNS): SpiralPoint[] {
  const rand = uniform(seed);
  const pts: SpiralPoint[] = [];
  for (let i = 0; i < n; i++) {
    const label = (i % 2) as Label;
    const t = rand();
    const r = 0.15 + 0.85 * t;
    const a = 2 * Math.PI * turns * t + Math.PI * label;
    pts.push({ x: r * Math.cos(a), y: r * Math.sin(a), label });
  }
  return pts;
}

/** Pack SpiralPoint[] into flat row-major (m × 2) features and label array. */
export function packPoints(pts: readonly SpiralPoint[]): { X: Float64Array; labels: Uint8Array } {
  const X = new Float64Array(pts.length * 2);
  const labels = new Uint8Array(pts.length);
  for (let i = 0; i < pts.length; i++) {
    X[2 * i] = pts[i].x;
    X[2 * i + 1] = pts[i].y;
    labels[i] = pts[i].label;
  }
  return { X, labels };
}

/* ------------------------------------------------------------------ dense ops */

export function heNormal(nIn: number, nOut: number, rand: () => number): Float64Array {
  const W = new Float64Array(nIn * nOut);
  const std = Math.sqrt(2 / nIn);
  for (let i = 0; i < W.length; i++) W[i] = std * gauss(rand);
  return W;
}

/** Y = X W (+ b), X: m × nIn, W: nIn × nOut. */
export function matmul(
  X: Float64Array,
  W: Float64Array,
  m: number,
  nIn: number,
  nOut: number,
  b?: Float64Array,
): Float64Array {
  const Y = new Float64Array(m * nOut);
  for (let i = 0; i < m; i++) {
    const yo = i * nOut;
    if (b) {
      for (let o = 0; o < nOut; o++) Y[yo + o] = b[o];
    }
    for (let k = 0; k < nIn; k++) {
      const x = X[i * nIn + k];
      if (x === 0) continue;
      const wo = k * nOut;
      for (let o = 0; o < nOut; o++) Y[yo + o] += x * W[wo + o];
    }
  }
  return Y;
}

/** dW = X^T D, X: m × nIn, D: m × nOut. */
export function matmulTA(X: Float64Array, D: Float64Array, m: number, nIn: number, nOut: number): Float64Array {
  const dW = new Float64Array(nIn * nOut);
  for (let i = 0; i < m; i++) {
    const xoff = i * nIn;
    const doff = i * nOut;
    for (let k = 0; k < nIn; k++) {
      const x = X[xoff + k];
      if (x === 0) continue;
      const wo = k * nOut;
      for (let o = 0; o < nOut; o++) dW[wo + o] += x * D[doff + o];
    }
  }
  return dW;
}

/** dX = D W^T, D: m × nOut, W: nIn × nOut. */
export function matmulTB(D: Float64Array, W: Float64Array, m: number, nIn: number, nOut: number): Float64Array {
  const dX = new Float64Array(m * nIn);
  for (let i = 0; i < m; i++) {
    const doff = i * nOut;
    const xoff = i * nIn;
    for (let k = 0; k < nIn; k++) {
      let s = 0;
      const wo = k * nOut;
      for (let o = 0; o < nOut; o++) s += D[doff + o] * W[wo + o];
      dX[xoff + k] = s;
    }
  }
  return dX;
}

export function reluForward(Z: Float64Array): Float64Array {
  const A = new Float64Array(Z.length);
  for (let j = 0; j < Z.length; j++) A[j] = Z[j] > 0 ? Z[j] : 0;
  return A;
}

export function reluBackward(Z: Float64Array, dA: Float64Array): Float64Array {
  const dZ = new Float64Array(Z.length);
  for (let j = 0; j < Z.length; j++) dZ[j] = Z[j] > 0 ? dA[j] : 0;
  return dZ;
}

/* ------------------------------------------------------------------ BatchNorm 1D */

export interface BnRunningStats {
  runningMean: Float64Array;
  runningVar: Float64Array;
}

export function createBnRunningStats(C: number): BnRunningStats {
  return {
    runningMean: new Float64Array(C),
    runningVar: new Float64Array(C).fill(1),
  };
}

export interface BnForwardCache {
  xhat: Float64Array;
  invStd: Float64Array;
  mean: Float64Array;
  variance: Float64Array;
  m: number;
  C: number;
}

/**
 * Batch Normalization 1D forward pass on row-major X of shape (m, C).
 * - training = true: normalises using the mini-batch mean and biased variance,
 *   and updates runningMean / runningVar (unbiased variance when m > 1).
 * - training = false: normalises using the stored runningMean and runningVar without mutating them.
 */
export function batchNorm1dForward(
  X: Float64Array,
  m: number,
  C: number,
  gamma: Float64Array,
  beta: Float64Array,
  stats: BnRunningStats,
  training: boolean,
  eps = BN_EPS,
  momentum = BN_MOM,
): { Y: Float64Array; cache: BnForwardCache } {
  const mean = new Float64Array(C);
  const variance = new Float64Array(C);
  const invStd = new Float64Array(C);

  if (training) {
    for (let c = 0; c < C; c++) {
      let mu = 0;
      for (let i = 0; i < m; i++) mu += X[i * C + c];
      mu /= m;
      let v = 0;
      for (let i = 0; i < m; i++) {
        const d = X[i * C + c] - mu;
        v += d * d;
      }
      v /= m;
      mean[c] = mu;
      variance[c] = v;
      invStd[c] = 1 / Math.sqrt(v + eps);
      const unbiased = m > 1 ? (v * m) / (m - 1) : v;
      stats.runningMean[c] = (1 - momentum) * stats.runningMean[c] + momentum * mu;
      stats.runningVar[c] = (1 - momentum) * stats.runningVar[c] + momentum * unbiased;
    }
  } else {
    for (let c = 0; c < C; c++) {
      mean[c] = stats.runningMean[c];
      variance[c] = stats.runningVar[c];
      invStd[c] = 1 / Math.sqrt(stats.runningVar[c] + eps);
    }
  }

  const xhat = new Float64Array(m * C);
  const Y = new Float64Array(m * C);
  for (let i = 0; i < m; i++) {
    const off = i * C;
    for (let c = 0; c < C; c++) {
      const xh = (X[off + c] - mean[c]) * invStd[c];
      xhat[off + c] = xh;
      Y[off + c] = gamma[c] * xh + beta[c];
    }
  }

  return { Y, cache: { xhat, invStd, mean, variance, m, C } };
}

/**
 * Exact Batch Normalization 1D backward pass.
 * - training = true: couples every sample in the mini-batch through mu and sigma^2:
 *     dBeta[c]  = sum_i dY[i, c]
 *     dGamma[c] = sum_i dY[i, c] * xhat[i, c]
 *     dX[i, c]  = (gamma[c] * invStd[c] / m) * (m * dY[i, c] - dBeta[c] - xhat[i, c] * dGamma[c])
 * - training = false: running stats are fixed constants, so dX[i, c] = dY[i, c] * gamma[c] * invStd[c].
 */
export function batchNorm1dBackward(
  dY: Float64Array,
  gamma: Float64Array,
  cache: BnForwardCache,
  training: boolean,
): { dX: Float64Array; dGamma: Float64Array; dBeta: Float64Array } {
  const { xhat, invStd, m, C } = cache;
  const dX = new Float64Array(m * C);
  const dGamma = new Float64Array(C);
  const dBeta = new Float64Array(C);

  for (let c = 0; c < C; c++) {
    let sb = 0;
    let sg = 0;
    for (let i = 0; i < m; i++) {
      const idx = i * C + c;
      sb += dY[idx];
      sg += dY[idx] * xhat[idx];
    }
    dBeta[c] = sb;
    dGamma[c] = sg;
    if (training) {
      const kc = (gamma[c] * invStd[c]) / m;
      for (let i = 0; i < m; i++) {
        const idx = i * C + c;
        dX[idx] = kc * (m * dY[idx] - sb - xhat[idx] * sg);
      }
    } else {
      const scale = gamma[c] * invStd[c];
      for (let i = 0; i < m; i++) {
        const idx = i * C + c;
        dX[idx] = dY[idx] * scale;
      }
    }
  }

  return { dX, dGamma, dBeta };
}

/* ------------------------------------------------------------------ Residual Block */

export interface ResidualBlockParams {
  C: number;
  W1: Float64Array;
  g1: Float64Array;
  be1: Float64Array;
  W2: Float64Array;
  g2: Float64Array;
  be2: Float64Array;
  stats1: BnRunningStats;
  stats2: BnRunningStats;
}

export interface ResidualBlockCache {
  Ain: Float64Array;
  U1: Float64Array;
  A1: Float64Array;
  S: Float64Array;
  bn1: BnForwardCache | null;
  bn2: BnForwardCache | null;
  m: number;
}

export interface ResidualBlockOptions {
  residual: boolean;
  batchNorm: boolean;
  training: boolean;
  postRelu?: boolean;
  eps?: number;
  momentum?: number;
}

export interface ResidualBlockGrads {
  dX: Float64Array;
  dF_dx: Float64Array;
  dSkip: Float64Array;
  dW1: Float64Array;
  dg1: Float64Array;
  dbe1: Float64Array;
  dW2: Float64Array;
  dg2: Float64Array;
  dbe2: Float64Array;
}

export function createResidualBlock(C: number, rand: () => number): ResidualBlockParams {
  return {
    C,
    W1: heNormal(C, C, rand),
    g1: new Float64Array(C).fill(1),
    be1: new Float64Array(C),
    W2: heNormal(C, C, rand),
    g2: new Float64Array(C).fill(1),
    be2: new Float64Array(C),
    stats1: createBnRunningStats(C),
    stats2: createBnRunningStats(C),
  };
}

/**
 * Residual block forward pass:
 *   F(x) = BN2(W2 · ReLU(BN1(W1 · x)))   (when batchNorm = true; otherwise BN is identity)
 *   S    = x + F(x)                      (when residual = true; otherwise S = F(x))
 *   Y    = ReLU(S)                       (when postRelu = true, default; otherwise Y = S)
 */
export function residualBlockForward(
  X: Float64Array,
  m: number,
  blk: ResidualBlockParams,
  opts: ResidualBlockOptions,
): { Y: Float64Array; cache: ResidualBlockCache } {
  const C = blk.C;
  const eps = opts.eps ?? BN_EPS;
  const mom = opts.momentum ?? BN_MOM;
  const postRelu = opts.postRelu ?? true;

  const Z1 = matmul(X, blk.W1, m, C, C);
  let U1: Float64Array = Z1;
  let bn1: BnForwardCache | null = null;
  if (opts.batchNorm) {
    const r1 = batchNorm1dForward(Z1, m, C, blk.g1, blk.be1, blk.stats1, opts.training, eps, mom);
    U1 = r1.Y;
    bn1 = r1.cache;
  }
  const A1 = reluForward(U1);
  const Z2 = matmul(A1, blk.W2, m, C, C);
  let U2: Float64Array = Z2;
  let bn2: BnForwardCache | null = null;
  if (opts.batchNorm) {
    const r2 = batchNorm1dForward(Z2, m, C, blk.g2, blk.be2, blk.stats2, opts.training, eps, mom);
    U2 = r2.Y;
    bn2 = r2.cache;
  }

  let S: Float64Array = U2;
  if (opts.residual) {
    S = new Float64Array(U2.length);
    for (let j = 0; j < S.length; j++) S[j] = U2[j] + X[j];
  }

  const Y: Float64Array = postRelu ? reluForward(S) : S;
  return { Y, cache: { Ain: X, U1, A1, S, bn1, bn2, m } };
}

/**
 * Residual block backward pass.
 * When residual = true, dx = dF_dx + dS: the +1 identity highway carries dS straight past all weights.
 */
export function residualBlockBackward(
  dOut: Float64Array,
  blk: ResidualBlockParams,
  cache: ResidualBlockCache,
  opts: ResidualBlockOptions,
): ResidualBlockGrads {
  const C = blk.C;
  const m = cache.m;
  const postRelu = opts.postRelu ?? true;

  const dS: Float64Array = postRelu ? reluBackward(cache.S, dOut) : dOut;

  let dZ2: Float64Array = dS;
  let dg2: Float64Array = new Float64Array(C);
  let dbe2: Float64Array = new Float64Array(C);
  if (opts.batchNorm && cache.bn2) {
    const b2 = batchNorm1dBackward(dS, blk.g2, cache.bn2, opts.training);
    dZ2 = b2.dX;
    dg2 = b2.dGamma;
    dbe2 = b2.dBeta;
  }

  const dW2 = matmulTA(cache.A1, dZ2, m, C, C);
  const dA1 = matmulTB(dZ2, blk.W2, m, C, C);
  const dU1 = reluBackward(cache.U1, dA1);

  let dZ1: Float64Array = dU1;
  let dg1: Float64Array = new Float64Array(C);
  let dbe1: Float64Array = new Float64Array(C);
  if (opts.batchNorm && cache.bn1) {
    const b1 = batchNorm1dBackward(dU1, blk.g1, cache.bn1, opts.training);
    dZ1 = b1.dX;
    dg1 = b1.dGamma;
    dbe1 = b1.dBeta;
  }

  const dW1 = matmulTA(cache.Ain, dZ1, m, C, C);
  const dF_dx = matmulTB(dZ1, blk.W1, m, C, C);

  let dX: Float64Array = dF_dx;
  const dSkip = new Float64Array(dS.length);
  if (opts.residual) {
    dX = new Float64Array(dF_dx.length);
    for (let j = 0; j < dX.length; j++) {
      dSkip[j] = dS[j];
      dX[j] = dF_dx[j] + dS[j];
    }
  }

  return { dX, dF_dx, dSkip, dW1, dg1, dbe1, dW2, dg2, dbe2 };
}

/* ------------------------------------------------------------------ ToyResNet comparator */

export interface ToyNetConfig {
  seed?: number;
  depth?: number;
  width?: number;
  residual?: boolean;
  batchNorm?: boolean;
  lr?: number;
  momentum?: number;
}

/**
 * Deep spiral classifier: stem Linear(2->W)->ReLU, `depth` residual/plain blocks, head Linear(W->2).
 * Two networks built with the same `seed` draw the exact same He weights in the exact same order;
 * `residual` and `batchNorm` toggle only the skip addition and BatchNorm layers.
 */
export class ToyResNet {
  readonly residual: boolean;
  readonly batchNorm: boolean;
  readonly depth: number;
  readonly width: number;
  readonly lr: number;
  readonly momentum: number;

  W0: Float64Array;
  b0: Float64Array;
  blocks: ResidualBlockParams[] = [];
  Wh: Float64Array;
  bh: Float64Array;
  vel: Float64Array[];

  loss = Math.log(2);
  acc = 0.5;
  gradNorms: Float64Array;
  /** Latest batch stats snapshot (for consistent decision-surface evaluation without lag). */
  private latestBatchStats: { s1: BnRunningStats; s2: BnRunningStats }[] = [];

  constructor(cfg: ToyNetConfig = {}) {
    const seed = cfg.seed ?? SEED;
    this.depth = cfg.depth ?? 16;
    this.width = cfg.width ?? WIDTH;
    this.residual = cfg.residual ?? true;
    this.batchNorm = cfg.batchNorm ?? true;
    this.lr = cfg.lr ?? LR;
    this.momentum = cfg.momentum ?? MOMENTUM;

    const rand = uniform(seed);
    this.W0 = heNormal(2, this.width, rand);
    this.b0 = new Float64Array(this.width);
    for (let d = 0; d < this.depth; d++) {
      this.blocks.push(createResidualBlock(this.width, rand));
      this.latestBatchStats.push({
        s1: createBnRunningStats(this.width),
        s2: createBnRunningStats(this.width),
      });
    }
    this.Wh = heNormal(this.width, 2, rand);
    this.bh = new Float64Array(2);
    this.vel = this.params().map((p) => new Float64Array(p.length));
    this.gradNorms = new Float64Array(this.depth);
  }

  params(): Float64Array[] {
    const ps: Float64Array[] = [this.W0, this.b0];
    for (const b of this.blocks) ps.push(b.W1, b.g1, b.be1, b.W2, b.g2, b.be2);
    ps.push(this.Wh, this.bh);
    return ps;
  }

  /** Deep copy of weights, momentum buffers, BN stats, and metrics (for deterministic trajectory caching). */
  clone(): ToyResNet {
    const copy = Object.create(ToyResNet.prototype) as ToyResNet;
    Object.assign(copy, {
      residual: this.residual,
      batchNorm: this.batchNorm,
      depth: this.depth,
      width: this.width,
      lr: this.lr,
      momentum: this.momentum,
    });
    copy.W0 = this.W0.slice();
    copy.b0 = this.b0.slice();
    copy.blocks = this.blocks.map((b) => ({
      C: b.C,
      W1: b.W1.slice(),
      g1: b.g1.slice(),
      be1: b.be1.slice(),
      W2: b.W2.slice(),
      g2: b.g2.slice(),
      be2: b.be2.slice(),
      stats1: { runningMean: b.stats1.runningMean.slice(), runningVar: b.stats1.runningVar.slice() },
      stats2: { runningMean: b.stats2.runningMean.slice(), runningVar: b.stats2.runningVar.slice() },
    }));
    copy.Wh = this.Wh.slice();
    copy.bh = this.bh.slice();
    copy.vel = this.vel.map((v) => v.slice());
    copy.loss = this.loss;
    copy.acc = this.acc;
    copy.gradNorms = this.gradNorms.slice();
    copy.latestBatchStats = this.latestBatchStats.map((s) => ({
      s1: { runningMean: s.s1.runningMean.slice(), runningVar: s.s1.runningVar.slice() },
      s2: { runningMean: s.s2.runningMean.slice(), runningVar: s.s2.runningVar.slice() },
    }));
    return copy;
  }

  private forwardInternal(X: Float64Array, m: number, training: boolean, useLatestBatchStats = false) {
    const H0 = matmul(X, this.W0, m, 2, this.width, this.b0);
    let A: Float64Array = reluForward(H0);
    const caches: ResidualBlockCache[] = [];

    for (let d = 0; d < this.depth; d++) {
      const b = this.blocks[d];
      const evalBlk: ResidualBlockParams =
        !training && useLatestBatchStats
          ? { ...b, stats1: this.latestBatchStats[d].s1, stats2: this.latestBatchStats[d].s2 }
          : b;
      const res = residualBlockForward(A, m, evalBlk, {
        residual: this.residual,
        batchNorm: this.batchNorm,
        training,
        postRelu: true,
      });
      if (training && this.batchNorm && res.cache.bn1 && res.cache.bn2) {
        this.latestBatchStats[d].s1.runningMean.set(res.cache.bn1.mean);
        this.latestBatchStats[d].s1.runningVar.set(res.cache.bn1.variance);
        this.latestBatchStats[d].s2.runningMean.set(res.cache.bn2.mean);
        this.latestBatchStats[d].s2.runningVar.set(res.cache.bn2.variance);
      }
      if (training) caches.push(res.cache);
      A = res.Y;
    }

    const logits = matmul(A, this.Wh, m, this.width, 2, this.bh);
    return { logits, A, H0, caches };
  }

  /** Evaluation-mode logits using the latest full-batch BN statistics (for decision surface). */
  logitsFor(X: Float64Array, m: number, useRunningStats = false): Float64Array {
    return this.forwardInternal(X, m, false, !useRunningStats).logits;
  }

  /** Full-batch forward + backward; updates loss, acc, gradNorms without mutating weights. */
  computeGrads(X: Float64Array, labels: Uint8Array): Float64Array[] {
    const m = labels.length;
    const { logits, A, H0, caches } = this.forwardInternal(X, m, true);

    let total = 0;
    let ok = 0;
    const dlog = new Float64Array(m * 2);
    for (let i = 0; i < m; i++) {
      const z0 = logits[2 * i];
      const z1 = logits[2 * i + 1];
      const mx = Math.max(z0, z1);
      const e0 = Math.exp(z0 - mx);
      const e1 = Math.exp(z1 - mx);
      const s = e0 + e1;
      const p0 = e0 / s;
      const p1 = e1 / s;
      const y = labels[i];
      const py = y === 0 ? p0 : p1;
      total += -Math.log(py + 1e-12);
      if ((z1 > z0 ? 1 : 0) === y) ok++;
      dlog[2 * i] = (p0 - (y === 0 ? 1 : 0)) / m;
      dlog[2 * i + 1] = (p1 - (y === 1 ? 1 : 0)) / m;
    }
    this.loss = Number.isFinite(total / m) ? total / m : 10;
    this.acc = ok / m;

    const gWh = matmulTA(A, dlog, m, this.width, 2);
    const gbh = new Float64Array(2);
    for (let i = 0; i < m; i++) {
      gbh[0] += dlog[2 * i];
      gbh[1] += dlog[2 * i + 1];
    }
    let dA: Float64Array = matmulTB(dlog, this.Wh, m, this.width, 2);

    const blockGrads: Float64Array[][] = new Array(this.depth);
    for (let d = this.depth - 1; d >= 0; d--) {
      const b = this.blocks[d];
      const g = residualBlockBackward(dA, b, caches[d], {
        residual: this.residual,
        batchNorm: this.batchNorm,
        training: true,
        postRelu: true,
      });
      let nrm = 0;
      for (let j = 0; j < g.dW1.length; j++) nrm += g.dW1[j] * g.dW1[j];
      this.gradNorms[d] = Math.sqrt(nrm);
      dA = g.dX;
      blockGrads[d] = [g.dW1, g.dg1, g.dbe1, g.dW2, g.dg2, g.dbe2];
    }

    const dH0 = reluBackward(H0, dA);
    const gW0 = matmulTA(X, dH0, m, 2, this.width);
    const gb0 = new Float64Array(this.width);
    for (let i = 0; i < m; i++) {
      for (let c = 0; c < this.width; c++) gb0[c] += dH0[i * this.width + c];
    }

    const grads: Float64Array[] = [gW0, gb0];
    for (let d = 0; d < this.depth; d++) grads.push(...blockGrads[d]);
    grads.push(gWh, gbh);
    return grads;
  }

  /** One full-batch SGD + momentum update: v = mom * v + g; theta -= lr * v. */
  step(X: Float64Array, labels: Uint8Array): void {
    const grads = this.computeGrads(X, labels);
    const ps = this.params();
    for (let k = 0; k < ps.length; k++) {
      const P = ps[k];
      const g = grads[k];
      const v = this.vel[k];
      for (let j = 0; j < P.length; j++) {
        const nextV = this.momentum * v[j] + g[j];
        if (!Number.isFinite(nextV)) continue;
        v[j] = nextV;
        P[j] -= this.lr * v[j];
      }
    }
  }

  /**
   * Balduzzi et al. (2017) shattered-gradients probe:
   * walk input x = (s, 0) for s in [-1, 1], calibrate BN stats on the grid, then freeze (eval)
   * and compute d(logit_1)/ds at every grid point.
   */
  inputGradients(nGrid = 120): { s: Float64Array; grads: Float64Array } {
    const s = new Float64Array(nGrid);
    const G = new Float64Array(nGrid * 2);
    for (let i = 0; i < nGrid; i++) {
      const v = -1 + (2 * i) / (nGrid - 1);
      s[i] = v;
      G[2 * i] = v;
      G[2 * i + 1] = 0;
    }
    // Calibrate latestBatchStats on the line grid
    this.forwardInternal(G, nGrid, true);

    // Eval forward with frozen grid stats
    const H0 = matmul(G, this.W0, nGrid, 2, this.width, this.b0);
    let A: Float64Array = reluForward(H0);
    const caches: ResidualBlockCache[] = [];
    for (let d = 0; d < this.depth; d++) {
      const b = this.blocks[d];
      const evalBlk: ResidualBlockParams = {
        ...b,
        stats1: this.latestBatchStats[d].s1,
        stats2: this.latestBatchStats[d].s2,
      };
      const res = residualBlockForward(A, nGrid, evalBlk, {
        residual: this.residual,
        batchNorm: this.batchNorm,
        training: false,
        postRelu: true,
      });
      caches.push(res.cache);
      A = res.Y;
    }

    const dLogits = new Float64Array(nGrid * 2);
    for (let i = 0; i < nGrid; i++) dLogits[2 * i + 1] = 1;
    let dA: Float64Array = matmulTB(dLogits, this.Wh, nGrid, this.width, 2);
    for (let d = this.depth - 1; d >= 0; d--) {
      const b = this.blocks[d];
      const evalBlk: ResidualBlockParams = {
        ...b,
        stats1: this.latestBatchStats[d].s1,
        stats2: this.latestBatchStats[d].s2,
      };
      const g = residualBlockBackward(dA, evalBlk, caches[d], {
        residual: this.residual,
        batchNorm: this.batchNorm,
        training: false,
        postRelu: true,
      });
      dA = g.dX;
    }
    const dH0 = reluBackward(H0, dA);
    const dG = matmulTB(dH0, this.W0, nGrid, 2, this.width);
    const grads = new Float64Array(nGrid);
    for (let i = 0; i < nGrid; i++) grads[i] = dG[2 * i];
    return { s, grads };
  }
}

/** Build plain and residual twins from the exact same initial weights. */
export function buildTwins(
  depth: number,
  seed = SEED,
  batchNorm = true,
): { plain: ToyResNet; resid: ToyResNet } {
  return {
    plain: new ToyResNet({ seed, depth, residual: false, batchNorm }),
    resid: new ToyResNet({ seed, depth, residual: true, batchNorm }),
  };
}

/** Ratio of input-side block gradient norm to output-side block gradient norm. */
export function gradientRatio(gradNorms: Float64Array): number {
  if (gradNorms.length === 0) return 1;
  const first = gradNorms[0];
  const last = gradNorms[gradNorms.length - 1];
  if (last === 0) return first === 0 ? 1 : Infinity;
  return first / last;
}

/** Lag-1 Pearson correlation of an input-gradient sequence (1 = smooth, ~0 = shattered noise). */
export function gradientCorrelation(grads: Float64Array): number {
  const n = grads.length - 1;
  if (n <= 1) return 1;
  let m0 = 0;
  let m1 = 0;
  for (let i = 0; i < n; i++) {
    m0 += grads[i];
    m1 += grads[i + 1];
  }
  m0 /= n;
  m1 /= n;
  let cov = 0;
  let v0 = 0;
  let v1 = 0;
  for (let i = 0; i < n; i++) {
    const a = grads[i] - m0;
    const b = grads[i + 1] - m1;
    cov += a * b;
    v0 += a * a;
    v1 += b * b;
  }
  const denom = Math.sqrt(v0 * v1);
  return denom > 0 ? cov / denom : 0;
}

/* ------------------------------------------------------------------ shortcuts & GAP */

/**
 * Option-(A) zero-padding shortcut forward on NCHW tensor X of shape (N, cIn, H, W).
 * Subsamples spatial coordinates by `stride` and centres the input channels inside cOut zero-padded channels.
 */
export function zeroPadShortcutForward(
  X: Float64Array,
  N: number,
  cIn: number,
  H: number,
  W: number,
  cOut: number,
  stride: number,
): Float64Array {
  const oH = Math.floor((H + stride - 1) / stride);
  const oW = Math.floor((W + stride - 1) / stride);
  const c0 = Math.floor((cOut - cIn) / 2);
  const Y = new Float64Array(N * cOut * oH * oW);
  for (let n = 0; n < N; n++) {
    for (let c = 0; c < cIn; c++) {
      for (let u = 0; u < oH; u++) {
        for (let v = 0; v < oW; v++) {
          const inIdx = ((n * cIn + c) * H + u * stride) * W + v * stride;
          const outIdx = ((n * cOut + (c + c0)) * oH + u) * oW + v;
          Y[outIdx] = X[inIdx];
        }
      }
    }
  }
  return Y;
}

/** Option-(A) zero-padding shortcut backward: routes gradients back to kept pixels and drops padded channels. */
export function zeroPadShortcutBackward(
  dY: Float64Array,
  N: number,
  cIn: number,
  H: number,
  W: number,
  cOut: number,
  stride: number,
): Float64Array {
  const oH = Math.floor((H + stride - 1) / stride);
  const oW = Math.floor((W + stride - 1) / stride);
  const c0 = Math.floor((cOut - cIn) / 2);
  const dX = new Float64Array(N * cIn * H * W);
  for (let n = 0; n < N; n++) {
    for (let c = 0; c < cIn; c++) {
      for (let u = 0; u < oH; u++) {
        for (let v = 0; v < oW; v++) {
          const inIdx = ((n * cIn + c) * H + u * stride) * W + v * stride;
          const outIdx = ((n * cOut + (c + c0)) * oH + u) * oW + v;
          dX[inIdx] = dY[outIdx];
        }
      }
    }
  }
  return dX;
}

/** Parameter count of a shape-changing shortcut: Option A (zero-pad) = 0; Option B (1×1 conv [+ BN]). */
export function shortcutParamCount(cIn: number, cOut: number, option: 'A' | 'B', withBn = true): number {
  if (option === 'A') return 0;
  return cIn * cOut + (withBn ? 2 * cOut : 0);
}

/** Global Average Pooling 2D forward: averages (N, C, H, W) over H×W into (N, C). */
export function globalAvgPool2dForward(
  X: Float64Array,
  N: number,
  C: number,
  H: number,
  W: number,
): Float64Array {
  const hw = H * W;
  const Y = new Float64Array(N * C);
  for (let n = 0; n < N; n++) {
    for (let c = 0; c < C; c++) {
      const base = (n * C + c) * hw;
      let sum = 0;
      for (let k = 0; k < hw; k++) sum += X[base + k];
      Y[n * C + c] = sum / hw;
    }
  }
  return Y;
}

/** Global Average Pooling 2D backward: distributes dY[n, c] / (H*W) uniformly across every spatial pixel. */
export function globalAvgPool2dBackward(
  dY: Float64Array,
  N: number,
  C: number,
  H: number,
  W: number,
): Float64Array {
  const hw = H * W;
  const dX = new Float64Array(N * C * hw);
  for (let n = 0; n < N; n++) {
    for (let c = 0; c < C; c++) {
      const val = dY[n * C + c] / hw;
      const base = (n * C + c) * hw;
      for (let k = 0; k < hw; k++) dX[base + k] = val;
    }
  }
  return dX;
}

/** Exact layer & parameter count of the CIFAR-10 ResNet-(6n+2) family (Option A shortcuts, GAP head). */
export function resnetCifarParamCount(n: number): { total: number; layers: number; headParams: number } {
  const layers = 6 * n + 2;
  const stem = 3 * 16 * 9 + 2 * 16; // conv 3->16 (no bias) + BN(16)
  const stage1 = n * 2 * (16 * 16 * 9 + 2 * 16);
  const stage2 = 16 * 32 * 9 + 2 * 32 + 32 * 32 * 9 + 2 * 32 + (n - 1) * 2 * (32 * 32 * 9 + 2 * 32);
  const stage3 = 32 * 64 * 9 + 2 * 64 + 64 * 64 * 9 + 2 * 64 + (n - 1) * 2 * (64 * 64 * 9 + 2 * 64);
  const headParams = 64 * 10 + 10;
  return { total: stem + stage1 + stage2 + stage3 + headParams, layers, headParams };
}
