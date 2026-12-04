import { describe, expect, it } from 'vitest';
import {
  gaussianKL,
  gaussianKLGrad,
  reparameterize,
  simulateVaeLatent,
} from '~/dl/vae';

describe('Module 16 — VAE → Variational Lossy Autoencoder (src/dl/vae.ts)', () => {
  it('computes exact Gaussian KL divergence D_KL(N(μ, σ²) ‖ N(0, I)) ≥ 0 with equality iff μ=0, σ=1', () => {
    // Exact zero at standard normal prior
    expect(gaussianKL([0, 0, 0], [0, 0, 0])).toBeCloseTo(0, 12);

    // Known analytic value: μ = [2], σ = [1] (logVar = 0) -> KL = 0.5 * 4 = 2.0
    expect(gaussianKL([2], [0])).toBeCloseTo(2.0, 10);

    // Strictly non-negative for arbitrary μ and logVar
    expect(gaussianKL([1.2, -0.8], [-1.4, 0.7])).toBeGreaterThan(0);

    // Finite-difference gradient check for gaussianKLGrad
    const mu = [0.7, -1.3];
    const logVar = [-0.6, 0.4];
    const { dMu, dLogVar } = gaussianKLGrad(mu, logVar);
    const eps = 1e-6;
    for (let j = 0; j < 2; j++) {
      const mup = [...mu];
      const mum = [...mu];
      mup[j] += eps;
      mum[j] -= eps;
      expect(dMu[j]).toBeCloseTo((gaussianKL(mup, logVar) - gaussianKL(mum, logVar)) / (2 * eps), 6);

      const lvp = [...logVar];
      const lvm = [...logVar];
      lvp[j] += eps;
      lvm[j] -= eps;
      expect(dLogVar[j]).toBeCloseTo(
        (gaussianKL(mu, lvp) - gaussianKL(mu, lvm)) / (2 * eps),
        6,
      );
    }
  });

  it('reparameterization trick matches exact pathwise gradients ∂z/∂μ = 1 and ∂z/∂logVar = 0.5 σ ε', () => {
    const mu = [1.5, -0.4];
    const logVar = [0.6, -1.0];
    const noise = [0.8, -1.2];
    const res = reparameterize(mu, logVar, noise);
    const eps = 1e-6;

    for (let j = 0; j < 2; j++) {
      const mup = [...mu];
      const mum = [...mu];
      mup[j] += eps;
      mum[j] -= eps;
      const numDmu = (reparameterize(mup, logVar, noise).z[j] - reparameterize(mum, logVar, noise).z[j]) / (2 * eps);
      expect(res.dzDmu[j]).toBeCloseTo(numDmu, 6);

      const lvp = [...logVar];
      const lvm = [...logVar];
      lvp[j] += eps;
      lvm[j] -= eps;
      const numDlv = (reparameterize(mu, lvp, noise).z[j] - reparameterize(mu, lvm, noise).z[j]) / (2 * eps);
      expect(res.dzDlogVar[j]).toBeCloseTo(numDlv, 6);
    }
  });

  it('demonstrates posterior collapse under full AR decoder, latent holes at β=0, and VLAE rescue', () => {
    const ae = simulateVaeLatent('vanilla', 0.0);
    expect(ae.status).toBe('holes');
    expect(ae.avgKL).toBeGreaterThan(5);

    const collapsed = simulateVaeLatent('full_ar', 1.0);
    expect(collapsed.status).toBe('collapsed');
    expect(collapsed.avgKL).toBeLessThan(0.1);

    const vlae = simulateVaeLatent('vlae', 1.0);
    expect(vlae.status).toBe('vlae');
    expect(vlae.avgKL).toBeGreaterThan(0.8);
    // VLAE achieves strictly better ELBO (higher = less negative) than Vanilla VAE
    const vanilla = simulateVaeLatent('vanilla', 1.0);
    expect(vlae.elbo).toBeGreaterThan(vanilla.elbo);
  });
});
