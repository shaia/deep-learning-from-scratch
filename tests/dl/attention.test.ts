import { describe, expect, it } from 'vitest';
import {
  additiveScore,
  attentionBackward,
  attentionEntropy,
  buildAlignmentDemo,
  contextVector,
  dotProductScore,
  softmaxWithTemp,
} from '~/dl/attention';

describe('Module 10 — Attention (src/dl/attention.ts)', () => {
  it('softmax weights sum to 1 and sharpen/flatten monotonically with temperature', () => {
    const scores = [3.0, 1.0, 0.0, -1.0];
    const sharp = softmaxWithTemp(scores, 0.25);
    const base = softmaxWithTemp(scores, 1.0);
    const flat = softmaxWithTemp(scores, 10.0);

    for (const w of [sharp, base, flat]) {
      expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
      expect(w.every((v) => v >= 0)).toBe(true);
    }
    expect(sharp[0]).toBeGreaterThan(base[0]);
    expect(base[0]).toBeGreaterThan(flat[0]);
    expect(attentionEntropy(sharp)).toBeLessThan(attentionEntropy(base));
    expect(attentionEntropy(base)).toBeLessThan(attentionEntropy(flat));
    expect(attentionEntropy(flat)).toBeLessThanOrEqual(Math.log(scores.length) + 1e-9);
  });

  it('additive and dot-product scorers compute exact alignment energies', () => {
    const s = [1.0, -0.5];
    const h = [0.5, 2.0];
    expect(dotProductScore(s, h, false)).toBeCloseTo(1.0 * 0.5 + -0.5 * 2.0, 12);
    expect(dotProductScore(s, h, true)).toBeCloseTo(-0.5 / Math.sqrt(2), 12);

    const Wa = [[1, 0], [0, 1]];
    const Ua = [[1, 0], [0, 1]];
    const va = [1.0, -1.0];
    const expected = 1.0 * Math.tanh(1.5) - 1.0 * Math.tanh(1.5);
    expect(additiveScore(s, h, Wa, Ua, va)).toBeCloseTo(expected, 12);
  });

  it('attentionBackward matches central finite differences for both scores and annotations', () => {
    const scores = [1.2, -0.4, 0.7, 0.1];
    const annotations = [
      [1.0, -0.5, 0.2],
      [0.3, 0.8, -1.1],
      [-0.7, 0.4, 0.9],
      [0.5, -0.2, 0.6],
    ];
    const dc = [0.6, -1.2, 0.4];
    const weights = softmaxWithTemp(scores, 1.0);
    const { dScores, dAnnotations } = attentionBackward(weights, annotations, dc);

    const loss = (sc: number[], ann: number[][]) => {
      const w = softmaxWithTemp(sc, 1.0);
      const c = contextVector(w, ann);
      return c.reduce((acc, v, k) => acc + v * dc[k], 0);
    };

    const eps = 1e-6;
    for (let j = 0; j < scores.length; j++) {
      const sp = [...scores];
      const sm = [...scores];
      sp[j] += eps;
      sm[j] -= eps;
      const num = (loss(sp, annotations) - loss(sm, annotations)) / (2 * eps);
      expect(dScores[j]).toBeCloseTo(num, 6);
    }

    for (let j = 0; j < annotations.length; j++) {
      for (let k = 0; k < dc.length; k++) {
        const ap = annotations.map((r) => [...r]);
        const am = annotations.map((r) => [...r]);
        ap[j][k] += eps;
        am[j][k] -= eps;
        const num = (loss(scores, ap) - loss(scores, am)) / (2 * eps);
        expect(dAnnotations[j][k]).toBeCloseTo(num, 6);
      }
    }
  });

  it('Bahdanau reorder demo captures the iconic non-monotonic anti-diagonal on European Economic Area', () => {
    const demo = buildAlignmentDemo('reorder', 'additive', 1.0);
    // "zone" (i=4) peaks on "Area" (j=6); "économique" (i=5) peaks on "Economic" (j=5); "européenne" (i=6) peaks on "European" (j=4)
    const argmax = (row: number[]) => row.indexOf(Math.max(...row));
    expect(argmax(demo.weights[4])).toBe(6);
    expect(argmax(demo.weights[5])).toBe(5);
    expect(argmax(demo.weights[6])).toBe(4);
  });
});
