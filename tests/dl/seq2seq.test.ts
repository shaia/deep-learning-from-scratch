import { describe, expect, it } from 'vitest';
import {
  alignedLag,
  beamSearch,
  exactSequenceAccuracy,
  lagStats,
  seq2seqBleuCurve,
  toyGreedyTrapLogProbs,
} from '~/dl/seq2seq';

describe('Module 09 — Seq2Seq (src/dl/seq2seq.ts)', () => {
  it('source reversal keeps exact average lag T while cutting minimal lag from T to 1', () => {
    for (const T of [5, 12, 30]) {
      const fwd = lagStats(T, 'forward');
      const rev = lagStats(T, 'reversed');
      expect(fwd.minLag).toBe(T);
      expect(fwd.maxLag).toBe(T);
      expect(fwd.avgLag).toBeCloseTo(T, 12);

      expect(rev.minLag).toBe(1);
      expect(rev.maxLag).toBe(2 * T - 1);
      expect(rev.avgLag).toBeCloseTo(T, 12);
    }
    expect(alignedLag(10, 0, 'reversed')).toBe(1);
    expect(alignedLag(10, 2, 'reversed')).toBe(5);
  });

  it('reversed source achieves higher BLEU and gentler long-sentence drop than forward order', () => {
    const lens = [10, 20, 40, 60];
    const fwd = seq2seqBleuCurve('forward', 1000, 4, lens);
    const rev = seq2seqBleuCurve('reversed', 1000, 4, lens);
    for (let i = 0; i < lens.length; i++) {
      expect(rev[i]).toBeGreaterThan(fwd[i]);
    }
    // Bottleneck degrades BLEU on very long sentences (60 vs 20)
    expect(fwd[3]).toBeLessThan(fwd[1]);
    expect(rev[3]).toBeLessThan(rev[1]);
  });

  it('beam search B >= 2 beats greedy B = 1 on the classic greedy-trap sequence', () => {
    const greedy = beamSearch(toyGreedyTrapLogProbs, 1, 0, 4);
    const beam2 = beamSearch(toyGreedyTrapLogProbs, 2, 0, 4);

    // Greedy picks token 1 (0.6) -> token 2 (0.4) -> eos => prob 0.24
    expect(greedy[0].tokens).toEqual([1, 2, 0]);
    expect(Math.exp(greedy[0].logProb)).toBeCloseTo(0.24, 6);

    // Beam B=2 finds token 2 (0.4) -> token 3 (0.9) -> eos => prob 0.36
    expect(beam2[0].tokens).toEqual([2, 3, 0]);
    expect(Math.exp(beam2[0].logProb)).toBeCloseTo(0.36, 6);
    expect(beam2[0].logProb).toBeGreaterThan(greedy[0].logProb);
  });

  it('length normalisation reduces penalty on longer hypotheses', () => {
    const raw = beamSearch(toyGreedyTrapLogProbs, 2, 0, 4, 0.0);
    const norm = beamSearch(toyGreedyTrapLogProbs, 2, 0, 4, 1.0);
    expect(norm[0].score).toBeCloseTo(raw[0].logProb / raw[0].tokens.length, 10);
    expect(norm[0].score).toBeGreaterThan(raw[0].score);
  });

  it('exact sequence accuracy under exposure bias decays as (1 - eps)^{T}', () => {
    expect(exactSequenceAccuracy(0.1, 0)).toBe(1);
    expect(exactSequenceAccuracy(0.1, 10)).toBeCloseTo(Math.pow(0.9, 10), 12);
    expect(exactSequenceAccuracy(0.0, 50)).toBe(1);
  });
});
