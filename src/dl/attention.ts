/**
 * Module 10 — Attention (Bahdanau, Cho & Bengio 2014; Luong, Pham & Manning 2015).
 *
 * Pure TypeScript computational core for:
 *   1. Additive (Bahdanau) and Multiplicative / Dot-Product (Luong) alignment scores
 *   2. Numerically stable softmax attention weights with temperature τ and Shannon entropy
 *   3. Weighted context vector c_i = sum_j alpha_{ij} h_j and exact backward pass
 *   4. Classic Bahdanau alignment-matrix presets (including "European Economic Area" ->
 *      "Zone économique européenne" non-monotonic adjective-noun reversal!)
 */

export type AttentionScorer = 'additive' | 'dot';
export type AlignmentPreset = 'reorder' | 'monotonic';

/** Stable softmax with temperature tau > 0: alpha_j = exp(e_j / tau) / sum_k exp(e_k / tau). */
export function softmaxWithTemp(scores: readonly number[], temp = 1.0): number[] {
  const tau = Math.max(1e-4, temp);
  const scaled = scores.map((e) => e / tau);
  const m = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/** Shannon entropy H(alpha) = -sum_j alpha_j ln(alpha_j) in nats (0 = sharp argmax, ln T = uniform). */
export function attentionEntropy(weights: readonly number[]): number {
  let h = 0;
  for (const a of weights) {
    if (a > 1e-12) h -= a * Math.log(a);
  }
  return h;
}

/** Bahdanau additive alignment score: v_a^T tanh(W_a s + U_a h). */
export function additiveScore(
  s: readonly number[],
  h: readonly number[],
  Wa: readonly (readonly number[])[],
  Ua: readonly (readonly number[])[],
  va: readonly number[],
): number {
  let score = 0;
  for (let k = 0; k < va.length; k++) {
    let acc = 0;
    for (let a = 0; a < s.length; a++) acc += Wa[k][a] * s[a];
    for (let b = 0; b < h.length; b++) acc += Ua[k][b] * h[b];
    score += va[k] * Math.tanh(acc);
  }
  return score;
}

/** Luong dot-product alignment score: s^T h (optionally scaled by 1/sqrt(d)). */
export function dotProductScore(s: readonly number[], h: readonly number[], scaled = false): number {
  let dot = 0;
  for (let i = 0; i < s.length; i++) dot += s[i] * h[i];
  return scaled ? dot / Math.sqrt(Math.max(1, s.length)) : dot;
}

/** Compute soft-attention context vector c = sum_j alpha_j * h_j. */
export function contextVector(weights: readonly number[], annotations: readonly (readonly number[])[]): number[] {
  const d = annotations[0]?.length ?? 0;
  const c = new Array<number>(d).fill(0);
  for (let j = 0; j < weights.length; j++) {
    const a = weights[j];
    const hj = annotations[j];
    for (let k = 0; k < d; k++) c[k] += a * hj[k];
  }
  return c;
}

/**
 * Exact backward pass through soft attention:
 *   e -> alpha = softmax(e) -> c = sum_j alpha_j h_j
 * Given upstream dc = dL/dc, returns exact dAnnotations (dL/dh_j), dAlpha (dL/dalpha_j),
 * and dScores (dL/de_j) using the softmax Jacobian alpha_j (dAlpha_j - sum_k alpha_k dAlpha_k).
 */
export function attentionBackward(
  weights: readonly number[],
  annotations: readonly (readonly number[])[],
  dc: readonly number[],
): { dAlpha: number[]; dScores: number[]; dAnnotations: number[][] } {
  const T = weights.length;
  const d = dc.length;
  const dAlpha = new Array<number>(T).fill(0);
  const dAnnotations: number[][] = [];

  for (let j = 0; j < T; j++) {
    let dot = 0;
    const dh = new Array<number>(d);
    for (let k = 0; k < d; k++) {
      dot += dc[k] * annotations[j][k];
      dh[k] = weights[j] * dc[k];
    }
    dAlpha[j] = dot;
    dAnnotations.push(dh);
  }

  let baseline = 0;
  for (let j = 0; j < T; j++) baseline += weights[j] * dAlpha[j];
  const dScores = weights.map((a, j) => a * (dAlpha[j] - baseline));

  return { dAlpha, dScores, dAnnotations };
}

export interface AlignmentDemo {
  src: string[];
  tgt: string[];
  /** rawScores[i][j] = alignment energy e_{ij} for target step i, source position j */
  rawScores: number[][];
  /** weights[i][j] = alpha_{ij} after softmax at temperature temp */
  weights: number[][];
}

/**
 * Built-in translation alignment demos matching Bahdanau, Cho & Bengio (2014) Figure 3:
 *   - 'reorder': "The agreement on the European Economic Area" -> "L'accord sur la zone économique européenne"
 *     (shows the iconic anti-diagonal 3-word reversal: European Economic Area <-> zone économique européenne!)
 *   - 'monotonic': "The black cat sat on the mat" -> "Le chat noir s'est assis sur tapis" (mostly diagonal + adj-noun swap)
 */
export function buildAlignmentDemo(preset: AlignmentPreset, scorer: AttentionScorer, temp = 1.0): AlignmentDemo {
  const bonus = scorer === 'additive' ? 0.3 : 0.0;
  if (preset === 'reorder') {
    const src = ['The', 'agreement', 'on', 'the', 'European', 'Economic', 'Area'];
    const tgt = ["L'", 'accord', 'sur', 'la', 'zone', 'économique', 'européenne'];
    // Target indices: 0->0, 1->1, 2->2, 3->3, 4->6 (Area->zone), 5->5 (Economic->économique), 6->4 (European->européenne)
    const alignMap = [0, 1, 2, 3, 6, 5, 4];
    const rawScores = alignMap.map((targetJ, i) =>
      src.map((_, j) => {
        if (j === targetJ) return 3.6 + bonus;
        if (Math.abs(j - targetJ) === 1) return 1.1;
        if (i >= 4 && j >= 4) return 0.9; // mild phrase co-attention
        return 0.0;
      }),
    );
    const weights = rawScores.map((row) => softmaxWithTemp(row, temp));
    return { src, tgt, rawScores, weights };
  }

  const src = ['The', 'cat', 'sat', 'on', 'the', 'warm', 'mat'];
  const tgt = ['Le', 'chat', 'assis', 'sur', 'le', 'tapis', 'chaud'];
  // Notice monotonic 0..4 plus French noun-adjective swap (warm mat -> tapis chaud: 5->6, 6->5)
  const alignMap = [0, 1, 2, 3, 4, 6, 5];
  const rawScores = alignMap.map((targetJ) =>
    src.map((_, j) => {
      if (j === targetJ) return 3.5 + bonus;
      if (Math.abs(j - targetJ) === 1) return 1.0;
      return 0.0;
    }),
  );
  const weights = rawScores.map((row) => softmaxWithTemp(row, temp));
  return { src, tgt, rawScores, weights };
}
