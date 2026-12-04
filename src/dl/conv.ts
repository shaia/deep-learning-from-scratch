/**
 * Module 03 — Convolutions & LeNet-5 (Hubel–Wiesel 1962, Fukushima 1980, LeCun et al. 1989/1998).
 *
 * Pure TypeScript computational core for lesson 3.1 and its live figure (`ConvKernel`).
 * Implements 2D multi-channel cross-correlation (conv2d) forward and backward (dX, dW, db),
 * im2col / col2im matrix equivalence, maxPool2d & avgPool2d forward and backward,
 * output-size geometry, parameter counts, and receptive-field tracking.
 *
 * Flat row-major NCHW tensor layout matches lib/c/nanograd/conv.c and topics/03-lenet/python/lenet.py:
 *   X[((i * C + c) * H + h) * W + w]
 *   K[((f * C + c) * KH + p) * KW + q]
 */

import { uniform } from './perceptron';
import bakedFilters from './lenetFilters.json';

export { uniform };

export interface Tensor4D {
  data: Float64Array;
  n: number;
  c: number;
  h: number;
  w: number;
}

export interface Conv2DOptions {
  stride?: number;
  padding?: number;
}

export interface Conv2DBackward {
  dX: Tensor4D;
  dW: Tensor4D;
  db: Float64Array;
}

export interface MaxPool2DResult {
  out: Tensor4D;
  /** Flat input offset of each window's winning element (for backward routing). */
  argmax: Int32Array;
}

export interface ReceptiveFieldStep {
  kernel: number;
  stride: number;
}

export interface ReceptiveFieldState {
  rf: number;
  jump: number;
}

/* ------------------------------------------------------------------ geometry & counts */

/** Output spatial dimension H_out = floor((H + 2P - K) / S) + 1. */
export function outputSize(size: number, kernel: number, padding = 0, stride = 1): number {
  if (stride <= 0 || kernel <= 0) throw new Error('kernel and stride must be positive');
  const num = size + 2 * padding - kernel;
  if (num < 0) throw new Error(`kernel ${kernel} exceeds padded input ${size + 2 * padding}`);
  return Math.floor(num / stride) + 1;
}

/** Parameter count of a 2D conv layer: F * (C_in * KH * KW + (withBias ? 1 : 0)). */
export function convParamCount(
  cIn: number,
  cOut: number,
  kH: number,
  kW = kH,
  withBias = true,
): number {
  return cOut * (cIn * kH * kW + (withBias ? 1 : 0));
}

/** Exact parameter count breakdown for our modernized LeNet-5 on 28×28 MNIST. */
export function lenetParamBreakdown() {
  const conv1 = convParamCount(1, 6, 5, 5, true); // 6 * (1*25 + 1) = 156
  const conv2 = convParamCount(6, 16, 5, 5, true); // 16 * (6*25 + 1) = 2,416
  const fc1 = 256 * 120 + 120; // 30,840
  const fc2 = 120 * 84 + 84; // 10,164
  const fc3 = 84 * 10 + 10; // 850
  const total = conv1 + conv2 + fc1 + fc2 + fc3; // 44,426
  return { conv1, conv2, fc1, fc2, fc3, total };
}

/**
 * Receptive-field recurrence across stacked conv / pooling layers:
 *   RF_l = RF_{l-1} + (K_l - 1) * J_{l-1}
 *   J_l  = J_{l-1} * S_l
 * starting from RF_0 = 1, J_0 = 1.
 */
export function receptiveField(layers: readonly ReceptiveFieldStep[]): ReceptiveFieldState {
  let rf = 1;
  let jump = 1;
  for (const layer of layers) {
    rf = rf + (layer.kernel - 1) * jump;
    jump = jump * layer.stride;
  }
  return { rf, jump };
}

/* ------------------------------------------------------------------ tensor helpers */

export function makeTensor(
  n: number,
  c: number,
  h: number,
  w: number,
  values?: ArrayLike<number>,
): Tensor4D {
  const size = n * c * h * w;
  const data = new Float64Array(size);
  if (values) {
    if (values.length !== size) throw new Error(`Expected ${size} values, got ${values.length}`);
    for (let i = 0; i < size; i++) data[i] = values[i];
  }
  return { data, n, c, h, w };
}

export function randomTensor(
  n: number,
  c: number,
  h: number,
  w: number,
  seed: number,
  scale = 1,
): Tensor4D {
  const rand = uniform(seed);
  const size = n * c * h * w;
  const data = new Float64Array(size);
  for (let i = 0; i < size; i++) data[i] = (2 * rand() - 1) * scale;
  return { data, n, c, h, w };
}

/* ------------------------------------------------------------------ direct 2D conv */

/**
 * Direct multi-channel 2D cross-correlation (conv2d):
 *   Y[i, f, u, v] = b[f] + sum_{c,p,q} W[f, c, p, q] * X_pad[i, c, u*S + p, v*S + q]
 */
export function conv2dForward(
  X: Tensor4D,
  W: Tensor4D,
  b: Float64Array,
  opts: Conv2DOptions = {},
): Tensor4D {
  const S = opts.stride ?? 1;
  const P = opts.padding ?? 0;
  const { n, c: C, h: H, w: W_in } = X;
  const { n: F, c: WC, h: KH, w: KW } = W;
  if (WC !== C) throw new Error(`Channel mismatch: X has ${C}, W has ${WC}`);
  if (b.length !== F) throw new Error(`Bias length ${b.length} !== filter count ${F}`);

  const OH = outputSize(H, KH, P, S);
  const OW = outputSize(W_in, KW, P, S);
  const Y = new Float64Array(n * F * OH * OW);

  for (let i = 0; i < n; i++) {
    for (let f = 0; f < F; f++) {
      for (let u = 0; u < OH; u++) {
        for (let v = 0; v < OW; v++) {
          let acc = b[f];
          for (let c = 0; c < C; c++) {
            for (let p = 0; p < KH; p++) {
              const hr = u * S + p - P;
              if (hr < 0 || hr >= H) continue;
              for (let q = 0; q < KW; q++) {
                const wc = v * S + q - P;
                if (wc < 0 || wc >= W_in) continue;
                const wVal = W.data[((f * C + c) * KH + p) * KW + q];
                const xVal = X.data[((i * C + c) * H + hr) * W_in + wc];
                acc += wVal * xVal;
              }
            }
          }
          Y[((i * F + f) * OH + u) * OW + v] = acc;
        }
      }
    }
  }

  return { data: Y, n, c: F, h: OH, w: OW };
}

/**
 * Exact backward pass for 2D cross-correlation: computes dX, dW, and db (summed over batch).
 */
export function conv2dBackward(
  X: Tensor4D,
  W: Tensor4D,
  dY: Tensor4D,
  opts: Conv2DOptions = {},
): Conv2DBackward {
  const S = opts.stride ?? 1;
  const P = opts.padding ?? 0;
  const { n, c: C, h: H, w: W_in } = X;
  const { n: F, c: WC, h: KH, w: KW } = W;
  const OH = outputSize(H, KH, P, S);
  const OW = outputSize(W_in, KW, P, S);
  if (WC !== C) throw new Error(`Channel mismatch: X has ${C}, W has ${WC}`);
  if (dY.n !== n || dY.c !== F || dY.h !== OH || dY.w !== OW) {
    throw new Error('dY shape mismatch');
  }

  const dX = new Float64Array(X.data.length);
  const dW = new Float64Array(W.data.length);
  const db = new Float64Array(F);

  for (let i = 0; i < n; i++) {
    for (let f = 0; f < F; f++) {
      for (let u = 0; u < OH; u++) {
        for (let v = 0; v < OW; v++) {
          const g = dY.data[((i * F + f) * OH + u) * OW + v];
          if (g === 0) continue;
          db[f] += g;
          for (let c = 0; c < C; c++) {
            for (let p = 0; p < KH; p++) {
              const hr = u * S + p - P;
              if (hr < 0 || hr >= H) continue;
              for (let q = 0; q < KW; q++) {
                const wc = v * S + q - P;
                if (wc < 0 || wc >= W_in) continue;
                const wIdx = ((f * C + c) * KH + p) * KW + q;
                const xIdx = ((i * C + c) * H + hr) * W_in + wc;
                dW[wIdx] += g * X.data[xIdx];
                dX[xIdx] += g * W.data[wIdx];
              }
            }
          }
        }
      }
    }
  }

  return {
    dX: { data: dX, n, c: C, h: H, w: W_in },
    dW: { data: dW, n: F, c: C, h: KH, w: KW },
    db,
  };
}

/* ------------------------------------------------------------------ im2col / col2im */

export interface Im2ColMatrix {
  /** Row-major (rows × cols) matrix where rows = n * OH * OW and cols = C * KH * KW. */
  data: Float64Array;
  rows: number;
  cols: number;
  oh: number;
  ow: number;
}

/** Extract every sliding patch of X into a row of an (n * OH * OW) × (C * KH * KW) matrix. */
export function im2col(
  X: Tensor4D,
  kH: number,
  kW: number,
  opts: Conv2DOptions = {},
): Im2ColMatrix {
  const S = opts.stride ?? 1;
  const P = opts.padding ?? 0;
  const { n, c: C, h: H, w: W_in } = X;
  const oh = outputSize(H, kH, P, S);
  const ow = outputSize(W_in, kW, P, S);
  const rows = n * oh * ow;
  const cols = C * kH * kW;
  const data = new Float64Array(rows * cols);

  let row = 0;
  for (let i = 0; i < n; i++) {
    for (let u = 0; u < oh; u++) {
      for (let v = 0; v < ow; v++) {
        let col = 0;
        for (let c = 0; c < C; c++) {
          for (let p = 0; p < kH; p++) {
            const hr = u * S + p - P;
            for (let q = 0; q < kW; q++) {
              const wc = v * S + q - P;
              data[row * cols + col] =
                hr >= 0 && hr < H && wc >= 0 && wc < W_in
                  ? X.data[((i * C + c) * H + hr) * W_in + wc]
                  : 0;
              col++;
            }
          }
        }
        row++;
      }
    }
  }

  return { data, rows, cols, oh, ow };
}

/** Adjoint of im2col: scatter-add patch gradients back into an (n, C, H, W) tensor. */
export function col2im(
  colsMat: Im2ColMatrix,
  n: number,
  c: number,
  h: number,
  w: number,
  kH: number,
  kW: number,
  opts: Conv2DOptions = {},
): Tensor4D {
  const S = opts.stride ?? 1;
  const P = opts.padding ?? 0;
  const { oh, ow, cols, data } = colsMat;
  const out = new Float64Array(n * c * h * w);

  let row = 0;
  for (let i = 0; i < n; i++) {
    for (let u = 0; u < oh; u++) {
      for (let v = 0; v < ow; v++) {
        let col = 0;
        for (let ch = 0; ch < c; ch++) {
          for (let p = 0; p < kH; p++) {
            const hr = u * S + p - P;
            for (let q = 0; q < kW; q++) {
              const wc = v * S + q - P;
              if (hr >= 0 && hr < h && wc >= 0 && wc < w) {
                out[((i * c + ch) * h + hr) * w + wc] += data[row * cols + col];
              }
              col++;
            }
          }
        }
        row++;
      }
    }
  }

  return { data: out, n, c, h, w };
}

/** Forward 2D convolution computed via a single matrix multiplication: im2col(X) @ W_mat^T + b. */
export function conv2dIm2colForward(
  X: Tensor4D,
  W: Tensor4D,
  b: Float64Array,
  opts: Conv2DOptions = {},
): Tensor4D {
  const { n, c: C } = X;
  const { n: F, c: WC, h: KH, w: KW } = W;
  if (WC !== C) throw new Error(`Channel mismatch: X has ${C}, W has ${WC}`);
  if (b.length !== F) throw new Error(`Bias length ${b.length} !== filter count ${F}`);

  const colMat = im2col(X, KH, KW, opts);
  const { rows, cols, oh, ow } = colMat;
  // GEMM: outMat[row, f] = b[f] + sum_k colMat[row, k] * W[f, k]
  const Y = new Float64Array(n * F * oh * ow);
  for (let row = 0; row < rows; row++) {
    const i = Math.floor(row / (oh * ow));
    const rem = row % (oh * ow);
    const u = Math.floor(rem / ow);
    const v = rem % ow;
    const rowOff = row * cols;
    for (let f = 0; f < F; f++) {
      const fOff = f * cols;
      let acc = b[f];
      for (let k = 0; k < cols; k++) {
        acc += colMat.data[rowOff + k] * W.data[fOff + k];
      }
      Y[((i * F + f) * oh + u) * ow + v] = acc;
    }
  }

  return { data: Y, n, c: F, h: oh, w: ow };
}

/* ------------------------------------------------------------------ pooling */

/** Non-overlapping (or strided) P×P max pooling forward pass, recording winner indices. */
export function maxPool2dForward(X: Tensor4D, poolSize = 2, stride = poolSize): MaxPool2DResult {
  const { n, c: C, h: H, w: W_in } = X;
  const oh = outputSize(H, poolSize, 0, stride);
  const ow = outputSize(W_in, poolSize, 0, stride);
  const total = n * C * oh * ow;
  const data = new Float64Array(total);
  const argmax = new Int32Array(total);

  for (let i = 0; i < n; i++) {
    for (let c = 0; c < C; c++) {
      for (let u = 0; u < oh; u++) {
        for (let v = 0; v < ow; v++) {
          let best = -Infinity;
          let bestIdx = -1;
          for (let p = 0; p < poolSize; p++) {
            for (let q = 0; q < poolSize; q++) {
              const xIdx = ((i * C + c) * H + (u * stride + p)) * W_in + (v * stride + q);
              const val = X.data[xIdx];
              if (bestIdx < 0 || val > best) {
                best = val;
                bestIdx = xIdx;
              }
            }
          }
          const oIdx = ((i * C + c) * oh + u) * ow + v;
          data[oIdx] = best;
          argmax[oIdx] = bestIdx;
        }
      }
    }
  }

  return { out: { data, n, c: C, h: oh, w: ow }, argmax };
}

/** Max pooling backward pass: route each upstream gradient exclusively to its winning element. */
export function maxPool2dBackward(
  argmax: Int32Array,
  dY: Tensor4D,
  inH: number,
  inW: number,
): Tensor4D {
  const dX = new Float64Array(dY.n * dY.c * inH * inW);
  for (let o = 0; o < dY.data.length; o++) {
    dX[argmax[o]] += dY.data[o];
  }
  return { data: dX, n: dY.n, c: dY.c, h: inH, w: inW };
}

/** Average pooling forward pass over P×P windows. */
export function avgPool2dForward(X: Tensor4D, poolSize = 2, stride = poolSize): Tensor4D {
  const { n, c: C, h: H, w: W_in } = X;
  const oh = outputSize(H, poolSize, 0, stride);
  const ow = outputSize(W_in, poolSize, 0, stride);
  const data = new Float64Array(n * C * oh * ow);
  const inv = 1 / (poolSize * poolSize);

  for (let i = 0; i < n; i++) {
    for (let c = 0; c < C; c++) {
      for (let u = 0; u < oh; u++) {
        for (let v = 0; v < ow; v++) {
          let sum = 0;
          for (let p = 0; p < poolSize; p++) {
            for (let q = 0; q < poolSize; q++) {
              sum += X.data[((i * C + c) * H + (u * stride + p)) * W_in + (v * stride + q)];
            }
          }
          data[((i * C + c) * oh + u) * ow + v] = sum * inv;
        }
      }
    }
  }

  return { data, n, c: C, h: oh, w: ow };
}

/** Average pooling backward pass: distribute each upstream gradient evenly (dY / P^2) across its window. */
export function avgPool2dBackward(
  dY: Tensor4D,
  inH: number,
  inW: number,
  poolSize = 2,
  stride = poolSize,
): Tensor4D {
  const { n, c: C, h: oh, w: ow } = dY;
  const dX = new Float64Array(n * C * inH * inW);
  const inv = 1 / (poolSize * poolSize);

  for (let i = 0; i < n; i++) {
    for (let c = 0; c < C; c++) {
      for (let u = 0; u < oh; u++) {
        for (let v = 0; v < ow; v++) {
          const share = dY.data[((i * C + c) * oh + u) * ow + v] * inv;
          for (let p = 0; p < poolSize; p++) {
            for (let q = 0; q < poolSize; q++) {
              dX[((i * C + c) * inH + (u * stride + p)) * inW + (v * stride + q)] += share;
            }
          }
        }
      }
    }
  }

  return { data: dX, n, c: C, h: inH, w: inW };
}

/* ------------------------------------------------------------------ single-channel 2D presets for ConvKernel */

export type KernelPresetId =
  | 'vertical'
  | 'horizontal'
  | 'blur'
  | 'sharpen'
  | 'learned1'
  | 'learned2'
  | 'learned3'
  | 'learned4'
  | 'learned5'
  | 'learned6';

export type ImagePresetId = 'digit7' | 'digit4' | 'digit0' | 'bars';

const KS = 5;

/** 5×5 hand-designed kernels plus the 6 actual LeNet-5 conv1 filters trained on MNIST. */
export const KERNEL_PRESETS: Record<KernelPresetId, number[][]> = {
  vertical: Array.from({ length: KS }, () => [-1, -2, 0, 2, 1].map((x) => x / 8)),
  horizontal: [-1, -2, 0, 2, 1].map((x) => Array.from({ length: KS }, () => x / 8)),
  blur: Array.from({ length: KS }, () => Array.from({ length: KS }, () => 1 / 25)),
  sharpen: Array.from({ length: KS }, (_, p) =>
    Array.from({ length: KS }, (_, q) => (p === 2 && q === 2 ? 2 - 1 / 25 : -1 / 25)),
  ),
  learned1: bakedFilters.filters[0],
  learned2: bakedFilters.filters[1],
  learned3: bakedFilters.filters[2],
  learned4: bakedFilters.filters[3],
  learned5: bakedFilters.filters[4],
  learned6: bakedFilters.filters[5],
};

function makeBars28(): number[][] {
  const img = Array.from({ length: 28 }, () => Array<number>(28).fill(0));
  // Vertical bar (columns 6..8, rows 3..24) + horizontal bar (rows 18..20, cols 13..25)
  for (let r = 3; r <= 24; r++) {
    for (let c = 6; c <= 8; c++) img[r][c] = 1;
  }
  for (let r = 18; r <= 20; r++) {
    for (let c = 13; c <= 25; c++) img[r][c] = 1;
  }
  return img;
}

const normalizeDigit = (raw: number[][]): number[][] =>
  raw.map((row) => row.map((v) => v / 255));

/** 28×28 input presets: three MNIST test digits (7, 4, 0) plus a clean vertical+horizontal bars test card. */
export const IMAGE_PRESETS: Record<ImagePresetId, number[][]> = {
  digit7: normalizeDigit(bakedFilters.digits[0]),
  digit4: normalizeDigit(bakedFilters.digits[1]),
  digit0: normalizeDigit(bakedFilters.digits[2]),
  bars: makeBars28(),
};

/** Compute a full 2D valid cross-correlation feature map (stride 1, no bias) for a single-channel grid. */
export function convolveGrid2D(img: readonly (readonly number[])[], kernel: readonly (readonly number[])[]): number[][] {
  const H = img.length;
  const W = img[0].length;
  const KH = kernel.length;
  const KW = kernel[0].length;
  const OH = H - KH + 1;
  const OW = W - KW + 1;
  const out: number[][] = [];
  for (let u = 0; u < OH; u++) {
    const row: number[] = [];
    for (let v = 0; v < OW; v++) {
      let s = 0;
      for (let p = 0; p < KH; p++) {
        for (let q = 0; q < KW; q++) {
          s += kernel[p][q] * img[u + p][v + q];
        }
      }
      row.push(s);
    }
    out.push(row);
  }
  return out;
}
