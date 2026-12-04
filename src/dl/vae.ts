/**
 * Module 16 — VAE → Variational Lossy Autoencoder (Kingma & Welling 2013; Chen et al. 2016).
 * Pure, dependency-free TypeScript implementation of:
 *   - Closed-form diagonal Gaussian KL divergence D_KL(N(μ, σ²) ‖ N(0, I)) and exact gradients
 *   - Reparameterization trick z = μ + σ ⊙ ε (ε ~ N(0, I)) with seeded Box–Muller sampling
 *   - ELBO decomposition: L_ELBO = E_q[log p(x|z)] − D_KL(q(z|x) ‖ p(z))
 *   - Interactive 2D latent-space simulation contrasting Vanilla VAE, VLAE (local AR decoder),
 *     Full AR decoder (posterior collapse!), and deterministic Autoencoder (β = 0 holes)
 */

import { uniform } from './perceptron';

export type VaeDecoderMode = 'vanilla' | 'vlae' | 'full_ar';

function randn(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Exact closed-form KL divergence between diagonal Gaussian q(z|x) = N(μ, diag(exp(logVar)))
 * and standard normal prior p(z) = N(0, I):
 *   D_KL(q ‖ p) = −0.5 ∑_j (1 + log σ_j² − μ_j² − σ_j²)
 */
export function gaussianKL(mu: readonly number[], logVar: readonly number[]): number {
  let kl = 0;
  for (let j = 0; j < mu.length; j++) {
    const v = Math.exp(logVar[j]);
    kl += -0.5 * (1 + logVar[j] - mu[j] * mu[j] - v);
  }
  return kl;
}

/** Exact analytic gradients of D_KL(N(μ, diag(exp(logVar))) ‖ N(0, I)). */
export function gaussianKLGrad(mu: readonly number[], logVar: readonly number[]) {
  const dMu = mu.map((m) => m);
  const dLogVar = logVar.map((lv) => 0.5 * (Math.exp(lv) - 1));
  return { dMu, dLogVar };
}

/**
 * Kingma & Welling (2013) reparameterization trick:
 *   z_j = μ_j + σ_j ε_j,   σ_j = exp(0.5 logVar_j),   ε ~ N(0, I)
 * Returns z alongside exact pathwise derivatives ∂z/∂μ = 1 and ∂z/∂logVar = 0.5 σ ε.
 */
export function reparameterize(
  mu: readonly number[],
  logVar: readonly number[],
  eps: readonly number[],
) {
  const sigma = logVar.map((lv) => Math.exp(0.5 * lv));
  const z = mu.map((m, j) => m + sigma[j] * eps[j]);
  const dzDmu = mu.map(() => 1);
  const dzDsigma = eps.map((e) => e);
  const dzDlogVar = sigma.map((s, j) => 0.5 * s * eps[j]);
  return { z, sigma, dzDmu, dzDsigma, dzDlogVar };
}

/** Sample a deterministic batch of standard normal 2D vectors ε ~ N(0, I_2). */
export function sampleNormal2D(count: number, seed = 2013): [number, number][] {
  const rng = uniform(seed);
  const out: [number, number][] = [];
  for (let i = 0; i < count; i++) {
    out.push([randn(rng), randn(rng)]);
  }
  return out;
}

export interface LatentCluster {
  id: string;
  mu: [number, number];
  sigma: [number, number];
  kl: number;
  samples: [number, number][];
}

export interface VaeLabState {
  mode: VaeDecoderMode;
  beta: number;
  clusters: LatentCluster[];
  avgKL: number;
  reconNll: number;
  elbo: number;
  status: 'holes' | 'balanced' | 'vlae' | 'collapsed';
}

const BASE_CENTERS: readonly { id: string; dir: [number, number] }[] = [
  { id: 'A', dir: [-1.0, 0.9] },
  { id: 'B', dir: [1.0, 0.9] },
  { id: 'C', dir: [-1.0, -0.9] },
  { id: 'D', dir: [1.0, -0.9] },
];

/**
 * Pedagogical 2D latent-space & rate-distortion simulation for Figure 16.1a:
 *   - β = 0 (AE limit): μ spreads out to radius ~2.6, σ → 0.08 (tiny dots + giant empty holes!)
 *   - Vanilla VAE (β = 1): well-packed posteriors under N(0, I), higher distortion (blurry local pixels)
 *   - VLAE (Local AR decoder, Chen et al. 2016): crisp global separation + low local distortion!
 *   - Full AR decoder (PixelCNN / Transformer): posterior collapse! μ → 0, σ → 1, D_KL → 0!
 */
export function simulateVaeLatent(
  mode: VaeDecoderMode,
  beta: number,
  sampleSeed = 2013,
): VaeLabState {
  // Base regime parameters at β = 1
  const betaEff = Math.max(0, beta);
  let radius: number;
  let sigmaBase: number;
  let baseDistortion: number;

  if (mode === 'full_ar') {
    // Full-receptive-field AR decoder ignores z whenever β > 0 (posterior collapse!)
    const collapseFactor = betaEff === 0 ? 1 : 1 / (1 + 22 * betaEff);
    radius = 0.06 + 2.2 * collapseFactor;
    sigmaBase = betaEff === 0 ? 0.1 : 0.98 - 0.8 * collapseFactor;
    baseDistortion = 1.82; // powerful AR decoder fits x cleanly even with zero z
  } else if (mode === 'vlae') {
    // Restricted local AR decoder handles local texture, forces global structure into z
    radius = 2.4 / (1 + 0.95 * Math.pow(betaEff, 0.85));
    sigmaBase = Math.min(0.95, 0.12 + 0.34 * Math.pow(betaEff, 0.7));
    baseDistortion = 1.92;
  } else {
    // Vanilla factorized decoder: needs more latent bits, still blurrier distortion
    radius = 2.6 / (1 + 0.72 * Math.pow(betaEff, 0.85));
    sigmaBase = Math.min(0.95, 0.08 + 0.24 * Math.pow(betaEff, 0.75));
    baseDistortion = 2.65;
  }

  const clusters: LatentCluster[] = BASE_CENTERS.map((c, idx) => {
    const mu: [number, number] = [c.dir[0] * radius, c.dir[1] * radius];
    const s1 = sigmaBase * (idx % 2 === 0 ? 1.05 : 0.95);
    const s2 = sigmaBase * (idx < 2 ? 0.95 : 1.05);
    const logVar = [2 * Math.log(s1), 2 * Math.log(s2)];
    const kl = gaussianKL(mu, logVar);
    const epsBatch = sampleNormal2D(10, sampleSeed + idx * 97);
    const samples: [number, number][] = epsBatch.map(([e1, e2]) => [
      mu[0] + s1 * e1,
      mu[1] + s2 * e2,
    ]);
    return { id: c.id, mu, sigma: [s1, s2], kl, samples };
  });

  const avgKL = clusters.reduce((acc, cl) => acc + cl.kl, 0) / clusters.length;

  // Rate-distortion coupling: less KL rate raises distortion slightly (except full_ar which ignores z)
  const distortionPenalty =
    mode === 'full_ar'
      ? 0.04 * (1 - Math.exp(-betaEff))
      : mode === 'vlae'
        ? 0.35 * Math.exp(-avgKL / 1.4)
        : 1.45 * Math.exp(-avgKL / 2.2);
  const reconNll = baseDistortion + distortionPenalty;
  const elbo = -(reconNll + avgKL);

  let status: VaeLabState['status'] = 'balanced';
  if (betaEff <= 0.05) status = 'holes';
  else if (avgKL < 0.2) status = 'collapsed';
  else if (mode === 'vlae') status = 'vlae';

  return { mode, beta: betaEff, clusters, avgKL, reconNll, elbo, status };
}
