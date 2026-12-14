import { describe, expect, it } from 'vitest';
import {
  allocationFromRatio,
  CHINCHILLA_PARAMS,
  chinchillaLoss,
  computeFlops,
  fitPowerLaw,
  forecast,
  lifetimeFlops,
  isoFlopCurve,
  kaplanAllocation,
  optimalAllocation,
  paretoFrontier,
} from '~/dl/scaling';

describe('Module 14 — Scaling Laws (src/dl/scaling.ts)', () => {
  it('holds future measurements out of the fit and reports signed errors', () => {
    const xs = [1, 4, 16, 64];
    const result = forecast(xs, [5, 3, 2, 1.75], 1, 3);
    expect(result.alpha).toBeCloseTo(.5);
    expect(result.errors[3]).toBeCloseTo(.25);
    expect(forecast(xs, [5, 3, 2, 2.1], 1, 3).predicted).toEqual(result.predicted);
    expect(() => fitPowerLaw([1, 2], [2, 1], 1)).toThrow();
    expect(() => fitPowerLaw([1, 1], [3, 2])).toThrow();
  });

  it('breaks even at 2.25 trillion served tokens and distinguishes the 20x heuristic', () => {
    expect(lifetimeFlops(70e9, 1.4e12, 2.25e12) / lifetimeFlops(14e9, 10e12, 2.25e12)).toBeCloseTo(1);
    expect(optimalAllocation(1e23).tokensPerParam).toBeCloseTo(78.2, 1);
    expect(allocationFromRatio(1e23, 20).loss).toBeCloseTo(2.01191, 5);
    expect(chinchillaLoss(280e9, 350e9)).toBeCloseTo(1.98265, 5);
  });
  it('computes C = 6 N D and matches the Lagrange-multiplier optimality condition α A N^(-α) = β B D^(-β)', () => {
    const C = 5.76e23; // Chinchilla compute budget (~70B params * 1.4T tokens * 6)
    const opt = optimalAllocation(C);
    expect(computeFlops(opt.Nopt, opt.Dopt)).toBeCloseTo(C, -10);

    // Exact KKT / Lagrange optimality: α * excessN === β * excessD
    expect(CHINCHILLA_PARAMS.alpha * opt.excessN).toBeCloseTo(
      CHINCHILLA_PARAMS.beta * opt.excessD,
      10,
    );

    // Any perturbation away from N_opt at fixed C = 6 N D strictly increases loss
    const smaller = allocationFromRatio(C, opt.tokensPerParam * 2);
    const larger = allocationFromRatio(C, opt.tokensPerParam * 0.5);
    expect(smaller.loss).toBeGreaterThan(opt.lossOpt);
    expect(larger.loss).toBeGreaterThan(opt.lossOpt);
  });

  it('produces compute-optimal exponents a = β/(α+β) ≈ 0.45 and b = α/(α+β) ≈ 0.55 and beats Kaplan at Gopher scale', () => {
    const C = 6 * 280e9 * 300e9; // Gopher compute budget (5.04e23 FLOPs)
    const opt = optimalAllocation(C);
    const kap = kaplanAllocation(C);

    expect(opt.a).toBeCloseTo(0.28 / 0.62, 10);
    expect(opt.b).toBeCloseTo(0.34 / 0.62, 10);
    expect(opt.a + opt.b).toBeCloseTo(1, 10);

    // At Gopher compute, Approach 3 optimal model is far smaller than 280B Kaplan/Gopher with strictly lower loss
    expect(opt.Nopt).toBeLessThan(kap.N);
    expect(opt.Dopt).toBeGreaterThan(kap.D);
    expect(opt.tokensPerParam).toBeGreaterThan(20);
    expect(opt.tokensPerParam).toBeLessThan(120);
    expect(opt.lossOpt).toBeLessThan(kap.loss - 0.05);
  });

  it('excess loss L_opt(C) − E follows an exact power law with exponent γ = αβ/(α+β) on log–log axes', () => {
    const frontier = paretoFrontier(18, 25, 30);
    const Cs = frontier.map((pt) => pt.C);
    const Ls = frontier.map((pt) => pt.lossOpt);
    const fit = fitPowerLaw(Cs, Ls, CHINCHILLA_PARAMS.E);
    const expectedGamma =
      (CHINCHILLA_PARAMS.alpha * CHINCHILLA_PARAMS.beta) /
      (CHINCHILLA_PARAMS.alpha + CHINCHILLA_PARAMS.beta);

    expect(fit.alpha).toBeCloseTo(expectedGamma, 6);
    expect(fit.r2).toBeCloseTo(1.0, 10);
  });

  it('isoFLOP curve forms a strict U-shaped valley minimizing at N_opt', () => {
    const { points, opt } = isoFlopCurve(1e22, 41);
    const minPt = points.reduce((best, cur) => (cur.loss < best.loss ? cur : best), points[0]);
    expect(minPt.loss).toBeCloseTo(opt.lossOpt, 3);
    // Endpoints (extreme overtraining or extreme undertraining) have higher loss than minimum
    expect(points[0].loss).toBeGreaterThan(minPt.loss + 0.05);
    expect(points[points.length - 1].loss).toBeGreaterThan(minPt.loss + 0.05);
    // Irreducible entropy floor E = 1.69 is never breached
    expect(chinchillaLoss(1e20, 1e20)).toBeGreaterThan(CHINCHILLA_PARAMS.E);
  });
});
