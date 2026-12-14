/**
 * Module 14 — Neural Scaling Laws (Kaplan et al. 2020; Hoffmann et al. 2022 Chinchilla).
 * Pure, dependency-free TypeScript implementation of:
 *   - Chinchilla parametric loss L(N, D) = E + A N^(-α) + B D^(-β)
 *   - Transformer compute accounting C ≈ 6 N D FLOPs
 *   - Exact Lagrange-multiplier compute-optimal allocation N_opt(C), D_opt(C)
 *   - Kaplan vs Chinchilla allocation comparison and isoFLOP valley curves
 *   - Ordinary least-squares power-law fitting in log–log coordinates
 */

export interface ScalingParams {
  /** Fitted asymptote for this corpus and tokenizer (nats/token). */
  E: number;
  /** Parameter-scaling prefactor A. */
  A: number;
  /** Data-scaling prefactor B. */
  B: number;
  /** Parameter power-law exponent α. */
  alpha: number;
  /** Data power-law exponent β. */
  beta: number;
}

/** Hoffmann et al. (2022) Chinchilla Approach 3 canonical fit. */
export const CHINCHILLA_PARAMS: ScalingParams = {
  E: 1.69,
  A: 406.4,
  B: 410.7,
  alpha: 0.34,
  beta: 0.28,
};

/** Standard dense Transformer training FLOPs approximation: 2N forward + 4N backward = 6 N D. */
export function computeFlops(N: number, D: number): number {
  return 6 * N * D;
}

/** Parametric cross-entropy loss L(N, D) = E + A N^(-α) + B D^(-β). */
export function chinchillaLoss(
  N: number,
  D: number,
  p: ScalingParams = CHINCHILLA_PARAMS,
): number {
  return p.E + p.A * Math.pow(N, -p.alpha) + p.B * Math.pow(D, -p.beta);
}

/** Given compute budget C and desired tokens-per-parameter ratio r = D / N, solve C = 6 N D. */
export function allocationFromRatio(
  C: number,
  tokensPerParam: number,
  p: ScalingParams = CHINCHILLA_PARAMS,
) {
  const N = Math.sqrt(C / (6 * tokensPerParam));
  const D = tokensPerParam * N;
  const loss = chinchillaLoss(N, D, p);
  return { N, D, loss, tokensPerParam };
}

export interface OptimalAllocation {
  C: number;
  Nopt: number;
  Dopt: number;
  lossOpt: number;
  tokensPerParam: number;
  a: number;
  b: number;
  excessN: number;
  excessD: number;
}

/**
 * Exact Lagrange-multiplier minimization of L(N, D) = E + A N^(-α) + B D^(-β)
 * subject to C = 6 N D:
 *   a = β / (α + β),  b = α / (α + β),  G = (α A / (β B))^(1 / (α + β))
 *   N_opt(C) = G (C / 6)^a,  D_opt(C) = G^(-1) (C / 6)^b
 */
export function optimalAllocation(
  C: number,
  p: ScalingParams = CHINCHILLA_PARAMS,
): OptimalAllocation {
  const sumExp = p.alpha + p.beta;
  const a = p.beta / sumExp;
  const b = p.alpha / sumExp;
  const G = Math.pow((p.alpha * p.A) / (p.beta * p.B), 1 / sumExp);
  const c6 = C / 6;
  const Nopt = G * Math.pow(c6, a);
  const Dopt = (1 / G) * Math.pow(c6, b);
  const excessN = p.A * Math.pow(Nopt, -p.alpha);
  const excessD = p.B * Math.pow(Dopt, -p.beta);
  const lossOpt = p.E + excessN + excessD;
  return {
    C,
    Nopt,
    Dopt,
    lossOpt,
    tokensPerParam: Dopt / Nopt,
    a,
    b,
    excessN,
    excessD,
  };
}

/**
 * Kaplan et al. (2020) compute allocation (N ∝ C^0.73, D ∝ C^0.27),
 * anchored to Gopher's historical allocation (C ≈ 5.04e23 -> N = 280B, D = 300B).
 */
export function kaplanAllocation(
  C: number,
  p: ScalingParams = CHINCHILLA_PARAMS,
) {
  const C_REF = 6 * 280e9 * 300e9; // 5.04e23 FLOPs (Gopher)
  const N_REF = 280e9;
  const N = N_REF * Math.pow(C / C_REF, 0.73);
  const D = C / (6 * N);
  const loss = chinchillaLoss(N, D, p);
  return { C, N, D, loss, tokensPerParam: D / N };
}

export interface IsoFlopPoint {
  N: number;
  D: number;
  loss: number;
  tokensPerParam: number;
}

/** Generate an isoFLOP valley curve centered around N_opt across ±1.5 decades of N. */
export function isoFlopCurve(
  C: number,
  steps = 49,
  p: ScalingParams = CHINCHILLA_PARAMS,
) {
  const opt = optimalAllocation(C, p);
  const kaplan = kaplanAllocation(C, p);
  const points: IsoFlopPoint[] = [];
  const logMinRatio = Math.log10(Math.max(0.5, opt.tokensPerParam / 40));
  const logMaxRatio = Math.log10(opt.tokensPerParam * 40);
  for (let i = 0; i < steps; i++) {
    const frac = i / Math.max(1, steps - 1);
    const ratio = Math.pow(10, logMaxRatio - frac * (logMaxRatio - logMinRatio));
    points.push(allocationFromRatio(C, ratio, p));
  }
  return { points, opt, kaplan };
}

export interface FrontierPoint {
  C: number;
  log10C: number;
  lossOpt: number;
  lossKaplan: number;
  Nopt: number;
  Dopt: number;
}

/** Compute the Pareto frontier across orders of magnitude of FLOPs C. */
export function paretoFrontier(
  log10CMin = 18,
  log10CMax = 25,
  steps = 36,
  p: ScalingParams = CHINCHILLA_PARAMS,
): FrontierPoint[] {
  const out: FrontierPoint[] = [];
  for (let i = 0; i < steps; i++) {
    const log10C = log10CMin + ((log10CMax - log10CMin) * i) / Math.max(1, steps - 1);
    const C = Math.pow(10, log10C);
    const opt = optimalAllocation(C, p);
    const kap = kaplanAllocation(C, p);
    out.push({
      C,
      log10C,
      lossOpt: opt.lossOpt,
      lossKaplan: kap.loss,
      Nopt: opt.Nopt,
      Dopt: opt.Dopt,
    });
  }
  return out;
}

/** Ordinary least-squares fit of y - E = A * x^(-alpha) in log–log space. */
export function fitPowerLaw(
  xs: readonly number[],
  ys: readonly number[],
  E = 0,
): { A: number; alpha: number; r2: number } {
  if (xs.length !== ys.length || xs.length < 2 ||
      xs.some(x => !Number.isFinite(x) || x <= 0) ||
      ys.some(y => !Number.isFinite(y - E) || y <= E)) {
    throw new RangeError('Expected paired positive budgets and positive excess losses');
  }
  const lx = xs.map((x) => Math.log(x));
  const ly = ys.map((y) => Math.log(y - E));
  const n = lx.length;
  const mx = lx.reduce((a, b) => a + b, 0) / n;
  const my = ly.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (lx[i] - mx) * (ly[i] - my);
    den += (lx[i] - mx) * (lx[i] - mx);
  }
  if (!den || new Set(ly).size < 2) throw new RangeError('Both axes must vary');
  const slope = num / den;
  const intercept = my - slope * mx;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const pred = intercept + slope * lx[i];
    ssRes += (ly[i] - pred) ** 2;
    ssTot += (ly[i] - my) ** 2;
  }
  const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
  return { A: Math.exp(intercept), alpha: -slope, r2 };
}

/** Fit a prefix and retain every residual, including the unseen budgets. */
export function forecast(xs: number[], losses: number[], floor: number, count: number) {
  if (!Number.isInteger(count) || count < 2 || count > xs.length ||
      xs.length !== losses.length || xs.some(x => !Number.isFinite(x) || x <= 0)) {
    throw new RangeError('Invalid forecast window');
  }
  const fit = fitPowerLaw(xs.slice(0, count), losses.slice(0, count), floor);
  const predicted = xs.map(x => floor + fit.A * x ** -fit.alpha);
  const errors = losses.map((y, i) => y - predicted[i]);
  return { ...fit, predicted, errors };
}

/** Dense arithmetic estimate, excluding attention, memory traffic and batching. */
export function lifetimeFlops(n: number, d: number, served: number) {
  return computeFlops(n, d) + 2 * n * served;
}

/** Format large parameter or token counts cleanly (e.g. 70.0B, 1.40T, 450M). */
export function formatCount(v: number): string {
  if (v >= 1e12) return `${(v / 1e12).toFixed(2)}T`;
  if (v >= 1e9) return `${(v / 1e9).toFixed(1)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return v.toFixed(0);
}
