/**
 * Quantitative verification of Module 03 (Convolutions & LeNet-5):
 *   1. Exact output spatial dimensions for valid, same, strided, and padded layers
 *   2. im2col GEMM equivalence against direct 7-loop 2D conv to < 1e-12
 *   3. Analytic conv backward (dX, dW, db) matches central finite differences to < 1e-6
 *   4. MaxPool2D and AvgPool2D forward & backward match central finite differences to < 1e-6
 *   5. Translation equivariance: shifting the input shifts the feature map identically
 *   6. LeNet-5 parameter count (44,426) and receptive-field growth (5 → 6 → 14 → 16)
 */

import { describe, expect, it } from 'vitest';
import {
  IMAGE_PRESETS,
  KERNEL_PRESETS,
  avgPool2dBackward,
  avgPool2dForward,
  col2im,
  conv2dBackward,
  conv2dForward,
  conv2dIm2colForward,
  convParamCount,
  convolveGrid2D,
  im2col,
  lenetParamBreakdown,
  makeTensor,
  maxPool2dBackward,
  maxPool2dForward,
  outputSize,
  randomTensor,
  receptiveField,
  uniform,
} from '~/dl/conv';

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

describe('Module 03 — Convolutions & LeNet-5 (src/dl/conv.ts)', () => {
  it('computes exact output dimensions for valid, padded, and strided convolutions', () => {
    // LeNet conv1 (28 -> 24), pool1 (24 -> 12), conv2 (12 -> 8), pool2 (8 -> 4)
    expect(outputSize(28, 5, 0, 1)).toBe(24);
    expect(outputSize(24, 2, 0, 2)).toBe(12);
    expect(outputSize(12, 5, 0, 1)).toBe(8);
    expect(outputSize(8, 2, 0, 2)).toBe(4);
    // Original 1998 LeNet-5 with 32x32 input -> 28 -> 14 -> 10 -> 5
    expect(outputSize(32, 5, 0, 1)).toBe(28);
    expect(outputSize(28, 2, 0, 2)).toBe(14);
    expect(outputSize(14, 5, 0, 1)).toBe(10);
    expect(outputSize(10, 2, 0, 2)).toBe(5);
    // Same padding (K=3, P=1, S=1; K=5, P=2, S=1)
    expect(outputSize(28, 3, 1, 1)).toBe(28);
    expect(outputSize(28, 5, 2, 1)).toBe(28);
    // Strided with padding: AlexNet conv1 (227, K=11, P=0, S=4) -> 55
    expect(outputSize(227, 11, 0, 4)).toBe(55);
    // Non-divisible floor case: (7 + 0 - 3)/2 + 1 = 3, (8 + 0 - 3)/2 + 1 = 3
    expect(outputSize(7, 3, 0, 2)).toBe(3);
    expect(outputSize(8, 3, 0, 2)).toBe(3);
  });

  it('matches im2col matrix multiplication to direct 2D conv within 1e-12 across configs', () => {
    const configs = [
      { n: 2, c: 3, h: 7, w: 6, f: 4, kh: 3, kw: 3, stride: 1, padding: 0 },
      { n: 2, c: 2, h: 8, w: 8, f: 5, kh: 3, kw: 5, stride: 1, padding: 1 },
      { n: 3, c: 3, h: 9, w: 7, f: 4, kh: 3, kw: 3, stride: 2, padding: 1 },
    ];
    for (let idx = 0; idx < configs.length; idx++) {
      const cfg = configs[idx];
      const X = randomTensor(cfg.n, cfg.c, cfg.h, cfg.w, 100 + idx);
      const W = randomTensor(cfg.f, cfg.c, cfg.kh, cfg.kw, 200 + idx);
      const rand = uniform(300 + idx);
      const b = Float64Array.from({ length: cfg.f }, () => 2 * rand() - 1);
      const opts = { stride: cfg.stride, padding: cfg.padding };

      const yDirect = conv2dForward(X, W, b, opts);
      const yIm2col = conv2dIm2colForward(X, W, b, opts);

      expect(yIm2col.n).toBe(yDirect.n);
      expect(yIm2col.c).toBe(yDirect.c);
      expect(yIm2col.h).toBe(yDirect.h);
      expect(yIm2col.w).toBe(yDirect.w);
      let maxDiff = 0;
      for (let i = 0; i < yDirect.data.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(yDirect.data[i] - yIm2col.data[i]));
      }
      expect(maxDiff).toBeLessThan(1e-12);
    }
  });

  it('matches analytic conv2dBackward (dX, dW, db) against central finite differences to < 1e-6', () => {
    const configs = [
      { stride: 1, padding: 0 },
      { stride: 1, padding: 1 },
      { stride: 2, padding: 1 },
    ];
    const eps = 1e-6;

    for (let ci = 0; ci < configs.length; ci++) {
      const opts = configs[ci];
      const X = randomTensor(2, 3, 6, 5, 400 + ci);
      const W = randomTensor(4, 3, 3, 2, 500 + ci);
      const rand = uniform(600 + ci);
      const b = Float64Array.from({ length: 4 }, () => 2 * rand() - 1);

      const Y = conv2dForward(X, W, b, opts);
      const dY = randomTensor(Y.n, Y.c, Y.h, Y.w, 700 + ci);
      const { dX, dW, db } = conv2dBackward(X, W, dY, opts);

      const loss = () => dot(conv2dForward(X, W, b, opts).data, dY.data);

      // Check every weight gradient dW
      for (let i = 0; i < W.data.length; i++) {
        const orig = W.data[i];
        W.data[i] = orig + eps;
        const lp = loss();
        W.data[i] = orig - eps;
        const lm = loss();
        W.data[i] = orig;
        const num = (lp - lm) / (2 * eps);
        expect(Math.abs(dW.data[i] - num)).toBeLessThan(1e-6);
      }

      // Check every bias gradient db
      for (let i = 0; i < b.length; i++) {
        const orig = b[i];
        b[i] = orig + eps;
        const lp = loss();
        b[i] = orig - eps;
        const lm = loss();
        b[i] = orig;
        const num = (lp - lm) / (2 * eps);
        expect(Math.abs(db[i] - num)).toBeLessThan(1e-6);
      }

      // Check every input gradient dX
      for (let i = 0; i < X.data.length; i++) {
        const orig = X.data[i];
        X.data[i] = orig + eps;
        const lp = loss();
        X.data[i] = orig - eps;
        const lm = loss();
        X.data[i] = orig;
        const num = (lp - lm) / (2 * eps);
        expect(Math.abs(dX.data[i] - num)).toBeLessThan(1e-6);
      }

      // Also verify col2im is the exact adjoint of im2col: <im2col(X), G> === <X, col2im(G)>
      const col = im2col(X, W.h, W.w, opts);
      const rG = uniform(800 + ci);
      const G = Float64Array.from({ length: col.data.length }, () => 2 * rG() - 1);
      const back = col2im({ ...col, data: G }, X.n, X.c, X.h, X.w, W.h, W.w, opts);
      expect(Math.abs(dot(col.data, G) - dot(X.data, back.data))).toBeLessThan(1e-12);
    }
  });

  it('matches maxPool2d and avgPool2d backward against central finite differences to < 1e-6', () => {
    const eps = 1e-6;
    // Continuous random values avoid exact max ties
    const X = randomTensor(2, 3, 6, 6, 901);

    // MaxPool2D
    const { out: maxOut, argmax } = maxPool2dForward(X, 2, 2);
    expect(maxOut.h).toBe(3);
    expect(maxOut.w).toBe(3);
    const dYMax = randomTensor(2, 3, 3, 3, 902);
    const dXMax = maxPool2dBackward(argmax, dYMax, 6, 6);
    for (let i = 0; i < X.data.length; i++) {
      const orig = X.data[i];
      X.data[i] = orig + eps;
      const lp = dot(maxPool2dForward(X, 2, 2).out.data, dYMax.data);
      X.data[i] = orig - eps;
      const lm = dot(maxPool2dForward(X, 2, 2).out.data, dYMax.data);
      X.data[i] = orig;
      expect(Math.abs(dXMax.data[i] - (lp - lm) / (2 * eps))).toBeLessThan(1e-6);
    }

    // AvgPool2D
    const avgOut = avgPool2dForward(X, 2, 2);
    expect(avgOut.h).toBe(3);
    expect(avgOut.w).toBe(3);
    const dYAvg = randomTensor(2, 3, 3, 3, 903);
    const dXAvg = avgPool2dBackward(dYAvg, 6, 6, 2, 2);
    for (let i = 0; i < X.data.length; i++) {
      const orig = X.data[i];
      X.data[i] = orig + eps;
      const lp = dot(avgPool2dForward(X, 2, 2).data, dYAvg.data);
      X.data[i] = orig - eps;
      const lm = dot(avgPool2dForward(X, 2, 2).data, dYAvg.data);
      X.data[i] = orig;
      expect(Math.abs(dXAvg.data[i] - (lp - lm) / (2 * eps))).toBeLessThan(1e-6);
    }
  });

  it('exhibits exact translation equivariance: shifting the input shifts the feature map', () => {
    const H = 10;
    const W_in = 10;
    const K = 3;
    const X = makeTensor(1, 1, H, W_in);
    const XShift = makeTensor(1, 1, H, W_in);

    // Place a 3×3 asymmetric pattern at (2, 2) in X, and shifted by (+2, +3) to (4, 5) in XShift
    const dr = 2;
    const dc = 3;
    const pattern = [
      [1.0, 0.5, 0.0],
      [0.2, 0.9, 0.4],
      [0.0, 0.7, 1.0],
    ];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        X.data[(2 + r) * W_in + (2 + c)] = pattern[r][c];
        XShift.data[(2 + dr + r) * W_in + (2 + dc + c)] = pattern[r][c];
      }
    }

    const kernel = randomTensor(2, 1, K, K, 42);
    const bias = new Float64Array([0.1, -0.25]);
    const Y = conv2dForward(X, kernel, bias);
    const YShift = conv2dForward(XShift, kernel, bias);

    // Every interior cell around the pattern matches at the exact shifted coordinate (u+dr, v+dc)
    for (let f = 0; f < 2; f++) {
      for (let u = 0; u < Y.h - dr; u++) {
        for (let v = 0; v < Y.w - dc; v++) {
          const orig = Y.data[(f * Y.h + u) * Y.w + v];
          const shifted = YShift.data[(f * YShift.h + (u + dr)) * YShift.w + (v + dc)];
          expect(shifted).toBeCloseTo(orig, 12);
        }
      }
    }
  });

  it('computes exact LeNet-5 parameter count (44,426) and receptive-field growth (5 -> 6 -> 14 -> 16)', () => {
    const p = lenetParamBreakdown();
    expect(p.conv1).toBe(156);
    expect(p.conv2).toBe(2416);
    expect(p.fc1).toBe(30840);
    expect(p.fc2).toBe(10164);
    expect(p.fc3).toBe(850);
    expect(p.total).toBe(44426);
    // Fewer than half of Module 01's 784->128->10 MLP (101,770 params)
    expect(p.total).toBeLessThan(101770 / 2);

    // Parameter count scales with C_in and C_out, NOT H or W
    expect(convParamCount(1, 6, 5, 5)).toBe(156);
    expect(convParamCount(6, 16, 5, 5)).toBe(2416);

    // Receptive field across LeNet-5 backbone
    expect(receptiveField([{ kernel: 5, stride: 1 }])).toEqual({ rf: 5, jump: 1 });
    expect(
      receptiveField([
        { kernel: 5, stride: 1 },
        { kernel: 2, stride: 2 },
      ]),
    ).toEqual({ rf: 6, jump: 2 });
    expect(
      receptiveField([
        { kernel: 5, stride: 1 },
        { kernel: 2, stride: 2 },
        { kernel: 5, stride: 1 },
      ]),
    ).toEqual({ rf: 14, jump: 2 });
    expect(
      receptiveField([
        { kernel: 5, stride: 1 },
        { kernel: 2, stride: 2 },
        { kernel: 5, stride: 1 },
        { kernel: 2, stride: 2 },
      ]),
    ).toEqual({ rf: 16, jump: 4 });
  });

  it('validates the baked LeNet-5 filter and digit presets used by ConvKernel', () => {
    expect(KERNEL_PRESETS.learned1.length).toBe(5);
    expect(KERNEL_PRESETS.learned6[0].length).toBe(5);
    expect(IMAGE_PRESETS.digit7.length).toBe(28);
    expect(IMAGE_PRESETS.bars.length).toBe(28);

    const fmap = convolveGrid2D(IMAGE_PRESETS.digit7, KERNEL_PRESETS.vertical);
    expect(fmap.length).toBe(24);
    expect(fmap[0].length).toBe(24);
    // Vertical edge kernel on a 0-row (top of digit 7) is 0; on stroke edge is strongly non-zero
    expect(fmap[0][0]).toBeCloseTo(0, 12);
    const maxAbs = Math.max(...fmap.flat().map(Math.abs));
    expect(maxAbs).toBeGreaterThan(0.5);
  });
});
