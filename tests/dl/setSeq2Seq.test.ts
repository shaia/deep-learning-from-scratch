import { describe, expect, it } from 'vitest';
import {
  applyPermutation,
  compareInvariance,
  DEFAULT_SET,
  DEMO_PERMUTATION,
  l2Drift,
  readProcessEncode,
  rnnEncodeList,
} from '~/dl/setSeq2Seq';

describe('Module 12 — Order Matters: Seq2Seq for Sets (src/dl/setSeq2Seq.ts)', () => {
  it('Read-Process-Write (Set2Set) is strictly permutation-invariant across all P steps', () => {
    const orig = DEFAULT_SET.map((x) => x.value);
    const perms = [
      DEMO_PERMUTATION,
      [5, 4, 3, 2, 1, 0],
      [2, 5, 0, 4, 1, 3],
    ];
    for (const P of [1, 3, 6]) {
      const ref = readProcessEncode(orig, P);
      for (const perm of perms) {
        const shuf = applyPermutation(orig, perm);
        const got = readProcessEncode(shuf, P);
        expect(l2Drift(ref.state, got.state)).toBeLessThan(1e-13);
        // Attention weights are permutation-EQUIVARIANT: weight on original index j matches its permuted slot!
        const wRef = ref.stepWeights[P - 1];
        const wGot = got.stepWeights[P - 1];
        for (let pos = 0; pos < perm.length; pos++) {
          expect(wGot[pos]).toBeCloseTo(wRef[perm[pos]], 12);
        }
      }
    }
  });

  it('standard sequential RNN encoder violates permutation invariance with substantial L2 drift', () => {
    const orig = DEFAULT_SET.map((x) => x.value);
    const shuf = applyPermutation(orig, DEMO_PERMUTATION);
    const hOrig = rnnEncodeList(orig);
    const hShuf = rnnEncodeList(shuf);
    expect(l2Drift(hOrig, hShuf)).toBeGreaterThan(0.1);
  });

  it('multiple Process steps (P > 1) refine the memory state beyond P = 1', () => {
    const orig = DEFAULT_SET.map((x) => x.value);
    const s1 = readProcessEncode(orig, 1).state;
    const s4 = readProcessEncode(orig, 4).state;
    expect(l2Drift(s1, s4)).toBeGreaterThan(0.05);
  });

  it('compareInvariance reports exact zero drift for set2set and non-zero drift for rnn', () => {
    const setRes = compareInvariance(DEFAULT_SET, DEMO_PERMUTATION, 'set2set', 3);
    const rnnRes = compareInvariance(DEFAULT_SET, DEMO_PERMUTATION, 'rnn', 3);
    expect(setRes.drift).toBeLessThan(1e-13);
    expect(rnnRes.drift).toBeGreaterThan(0.1);
  });
});
