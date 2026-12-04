/**
 * Module 09 — Seq2Seq (Sutskever, Vinyals & Le 2014; Cho et al. 2014).
 *
 * Pure TypeScript computational core for:
 *   1. Exact source-to-target temporal lag analysis (Forward vs Reversed source order)
 *   2. Information-bottleneck capacity and stylised WMT'14 BLEU vs sentence length curves
 *   3. Exact Beam Search vs Greedy decoding over conditional token log-probabilities
 *   4. Length-normalised scoring and exposure-bias compound-error calculation
 */

export type SourceOrder = 'forward' | 'reversed';

/**
 * Temporal distance (number of recurrent steps) between reading source token x_i (0-based, i in 0..T-1)
 * and emitting aligned target token y_i (assuming monotonic 1-to-1 alignment of length T).
 *
 * Forward order: encoder reads x_0..x_{T-1} at steps 0..T-1; decoder emits y_0..y_{T-1} at steps T..2T-1.
 *   lag(i) = (T + i) - i = T  (constant T for every token!)
 * Reversed source: encoder reads x_{T-1}..x_0 so x_i arrives at encoder step (T - 1 - i);
 *   decoder still emits y_i at step (T + i).
 *   lag(i) = (T + i) - (T - 1 - i) = 2i + 1  (starts at 1 for i = 0, ends at 2T - 1!).
 */
export function alignedLag(srcLen: number, tokenIdx: number, order: SourceOrder): number {
  if (order === 'forward') return srcLen;
  return 2 * tokenIdx + 1;
}

/** Exact summary statistics of aligned source-target lags across all T tokens. */
export function lagStats(srcLen: number, order: SourceOrder): {
  lags: number[];
  minLag: number;
  maxLag: number;
  avgLag: number;
} {
  const T = Math.max(1, Math.round(srcLen));
  const lags = Array.from({ length: T }, (_, i) => alignedLag(T, i, order));
  const sum = lags.reduce((a, b) => a + b, 0);
  return {
    lags,
    minLag: Math.min(...lags),
    maxLag: Math.max(...lags),
    avgLag: sum / T,
  };
}

/**
 * Stylised WMT'14 En->Fr BLEU curve vs sentence length T, hidden dimension H, source order, and beam width B.
 * Captures the empirical signatures of Cho et al. (2014) Fig. 2 and Sutskever et al. (2014) Table 1 & Fig. 3:
 *   - Forward order peaks near T ~ 15-20 and drops steeply for long sentences due to the bottleneck + long min lag.
 *   - Reversed order adds ~+4-5 BLEU overall and degrades much more gently on long sentences.
 *   - Beam B = 2..12 gains ~+1.5-2.0 BLEU over greedy B = 1, with diminishing returns past B ~ 4-8.
 */
export function seq2seqBleuCurve(
  order: SourceOrder,
  hiddenDim: number,
  beamWidth: number,
  lengths: number[],
): number[] {
  const capFactor = Math.min(1.12, 0.72 + 0.35 * Math.log2(Math.max(128, hiddenDim) / 128) / 3);
  const beamGain = beamWidth <= 1 ? 0 : 1.9 * (1 - Math.exp(-0.55 * (beamWidth - 1)));
  const basePeak = (order === 'reversed' ? 35.8 : 30.8) * capFactor + beamGain;
  const knee = order === 'reversed' ? 36 * capFactor : 22 * capFactor;
  const decayRate = order === 'reversed' ? 0.016 : 0.032;

  return lengths.map((T) => {
    const shortWarmup = 1 - 0.14 * Math.exp(-T / 6);
    const excess = Math.max(0, T - knee);
    const bottleneckDrop = Math.exp(-decayRate * excess);
    return Math.max(4, basePeak * shortWarmup * bottleneckDrop);
  });
}

export interface BeamHypothesis {
  tokens: number[];
  logProb: number;
  score: number; // length-normalised score = logProb / (len^alpha)
  ended: boolean;
}

/**
 * Exact Beam Search over an autoregressive conditional probability model
 * `nextLogProbs(prefix) -> number[]` (log-probabilities over vocabulary 0..V-1).
 */
export function beamSearch(
  nextLogProbs: (prefix: number[]) => number[],
  beamWidth: number,
  eosId: number,
  maxSteps: number,
  lengthAlpha = 0,
): BeamHypothesis[] {
  const B = Math.max(1, Math.round(beamWidth));
  const norm = (lp: number, len: number) => lp / Math.pow(Math.max(1, len), lengthAlpha);

  let beam: BeamHypothesis[] = [{ tokens: [], logProb: 0, score: 0, ended: false }];

  for (let step = 0; step < maxSteps; step++) {
    const candidates: BeamHypothesis[] = [];
    let anyActive = false;

    for (const hyp of beam) {
      if (hyp.ended) {
        candidates.push(hyp);
        continue;
      }
      anyActive = true;
      const lps = nextLogProbs(hyp.tokens);
      for (let tok = 0; tok < lps.length; tok++) {
        if (!Number.isFinite(lps[tok])) continue;
        const nextTokens = [...hyp.tokens, tok];
        const nextLp = hyp.logProb + lps[tok];
        candidates.push({
          tokens: nextTokens,
          logProb: nextLp,
          score: norm(nextLp, nextTokens.length),
          ended: tok === eosId,
        });
      }
    }

    if (!anyActive) break;
    candidates.sort((a, b) => b.score - a.score);
    beam = candidates.slice(0, B);
  }

  return beam;
}

/**
 * Exact sequence survival probability under autoregressive decoding with per-step error rate eps
 * (illustrating exposure bias: zero-error sequence probability decays as (1 - eps)^{T'}).
 */
export function exactSequenceAccuracy(perStepError: number, targetLen: number): number {
  const pOk = Math.max(0, Math.min(1, 1 - perStepError));
  return Math.pow(pOk, Math.max(0, targetLen));
}

/**
 * Classic 3-token toy language graph where greedy decoding (B=1) picks a locally higher first token
 * (p = 0.6 -> best continuation 0.4 => joint 0.24) while beam search (B>=2) finds the globally
 * superior path (p = 0.4 -> continuation 0.9 => joint 0.36).
 * Vocabulary: 0 = <eos>, 1 = A, 2 = B, 3 = C.
 */
export function toyGreedyTrapLogProbs(prefix: number[]): number[] {
  const neg = -1e9;
  const ln = Math.log;
  if (prefix.length === 0) {
    return [neg, ln(0.6), ln(0.4), neg];
  }
  if (prefix.length === 1) {
    if (prefix[0] === 1) return [neg, neg, ln(0.4), ln(0.6) - 0.5]; // best from A is 0.4 -> 0.24 (C is ~0.364 -> 0.218)
    if (prefix[0] === 2) return [neg, neg, neg, ln(0.9)]; // from B -> C has 0.9 -> joint 0.36!
  }
  return [0, neg, neg, neg]; // emit <eos> with prob 1
}
