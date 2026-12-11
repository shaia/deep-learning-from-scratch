"""
Module 11 - Pointer Networks: Attention as an Output Pointer Over Variable-Sized
Inputs (Vinyals, Fortunato & Jaitly, NeurIPS 2015).

The Python mirror of topics/11-pointer-networks/c/pointer.c.

Replaces Module 10's fixed-vocabulary softmax W_o:(H -> V) with `PointerHead`,
emitting pointer logits directly over the variable input indices {0..n-1}:

    u[q, i, k] = va^T tanh(d[q, i] W2 + e[k, i] W1)
    P(C_q = k | C_{<q}, P) = softmax_k(mask_visited(u[q, i, :]))

Trains two twins (H = 24, 400 Adam updates) on variable-size 2D Euclidean TSP
instances (n in {4, 5, 6} cities in [0, 1]^2):
  - fixed:   Fixed-vocab Seq2Seq (V = 6) -> struggles at n = 5, IMPOSSIBLE for n > 6.
  - pointer: Pointer Network (PointerHead, 0 params depend on n) -> solves n = 5
             (~0% gap vs nearest-neighbour teacher) and generalises ZERO-SHOT to
             n = 8, 12, 16 with 100% valid permutations under -inf visited masking.

Also includes exact geometric combinatorial tools from Lesson 11.1:
  - `convex_hull_indices` (Andrew's monotone chain)
  - `optimal_tsp_tour` (exact brute-force solver for small n <= 8)
  - `nearest_neighbour_tour` & `tour_length`
  - `masked_softmax` (-inf feasibility masking)

Run directly:
    python topics/11-pointer-networks/python/pointer.py
"""

import itertools
import json
import math
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_REPO, "lib", "python"))

from nanograd import (  # noqa: E402
    LSTM,
    Adam,
    Linear,
    PointerHead,
    SoftmaxCrossEntropy,
    clip_grad_norm,
    xavier_normal,
)
from nanograd.rng import Rng  # noqa: E402


# ============================================================================
# 1. Constants & combinatorial geometry (TSP + 2D Convex Hull)
# ============================================================================

D_IN = 2
N_H = 24
N4 = 4 * N_H
V_MAX = 6
M_BATCH = 32
M_TEST = 128
TOY_SEED = 1
DATA_SEED = 2
TEST_SEED = 3
TOY_STEPS = 400
TOY_LR = 0.015
FORGET_B = 1.0
CLIP = 5.0
MASK_NEG = -1e9
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-8


def nearest_neighbour_tour(pts):
    """Deterministic greedy nearest-neighbour TSP tour starting from leftmost city."""
    n = len(pts)
    vis = [False] * n
    cur = 0
    for j in range(1, n):
        if pts[j][0] < pts[cur][0] or (pts[j][0] == pts[cur][0] and pts[j][1] < pts[cur][1]):
            cur = j
    order = [cur]
    vis[cur] = True
    for _ in range(1, n):
        best_j = -1
        best_d = 1e30
        for j in range(n):
            if vis[j]:
                continue
            dx = pts[j][0] - pts[cur][0]
            dy = pts[j][1] - pts[cur][1]
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_j = j
        order.append(best_j)
        vis[best_j] = True
        cur = best_j
    return order


def tour_length(pts, order) -> float:
    n = len(order)
    total = 0.0
    for t in range(n):
        a = order[t]
        b = order[(t + 1) % n]
        dx = pts[a][0] - pts[b][0]
        dy = pts[a][1] - pts[b][1]
        total += math.sqrt(dx * dx + dy * dy)
    return total


def optimal_tsp_tour(pts):
    """Exact brute-force Euclidean TSP tour (fixes city 0 first; feasible for n <= 8)."""
    n = len(pts)
    if n <= 2:
        return list(range(n)), tour_length(pts, list(range(n)))
    best_ord, best_len = None, float("inf")
    for perm in itertools.permutations(range(1, n)):
        cand = [0, *perm]
        cl = tour_length(pts, cand)
        if cl < best_len:
            best_len = cl
            best_ord = cand
    return best_ord, best_len


def convex_hull_indices(pts):
    """Exact 2D convex hull via Andrew's monotone chain (CCW from leftmost-lowest)."""
    n = len(pts)
    if n <= 1:
        return list(range(n))

    def cross(o, a, b):
        return (pts[a][0] - pts[o][0]) * (pts[b][1] - pts[o][1]) - (
            pts[a][1] - pts[o][1]) * (pts[b][0] - pts[o][0])

    idx = sorted(range(n), key=lambda i: (pts[i][0], pts[i][1]))
    lower = []
    for i in idx:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0.0:
            lower.pop()
        lower.append(i)
    upper = []
    for i in reversed(idx):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0.0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]


def masked_softmax(logits, masked=None, tau: float = 1.0):
    """Numerically stable softmax with exact -inf masking for visited indices."""
    u = np.asarray(logits, dtype=np.float64) / max(1e-8, float(tau))
    if masked is not None:
        m = np.asarray(masked, dtype=bool)
        if np.all(m):
            return np.zeros_like(u)
        u = np.where(m, -np.inf, u)
    mx = np.max(u)
    ex = np.where(np.isfinite(u), np.exp(np.where(np.isfinite(u), u - mx, 0.0)), 0.0)
    return ex / np.sum(ex)


def draw_tsp_batch(r: Rng, m: int, n: int, k_cols: int = None):
    if k_cols is None:
        k_cols = n
    X_enc = np.zeros((n, m, D_IN), dtype=np.float64)
    X_dec = np.zeros((n, m, D_IN), dtype=np.float64)
    TGT = np.zeros((n, m), dtype=np.int64)
    mask = np.zeros((n, m, k_cols), dtype=bool)
    if k_cols > n:
        mask[:, :, n:] = True

    for i in range(m):
        pts = [(r.uniform(), r.uniform()) for _ in range(n)]
        order = nearest_neighbour_tour(pts)
        for j in range(n):
            X_enc[j, i, 0] = pts[j][0]
            X_enc[j, i, 1] = pts[j][1]
        X_dec[0, i, 0] = -1.0
        X_dec[0, i, 1] = -1.0
        for t in range(n):
            TGT[t, i] = order[t]
            if t > 0:
                p = order[t - 1]
                X_dec[t, i, 0] = pts[p][0]
                X_dec[t, i, 1] = pts[p][1]
                mask[t:, i, p] = True
    return X_enc, X_dec, TGT, mask


# ============================================================================
# 2. C-order vectorized primitives (0-ULP mirror of lib/c/nanograd/*.c)
# ============================================================================

_exp = np.frompyfunc(math.exp, 1, 1)
_tanh = np.frompyfunc(math.tanh, 1, 1)
_log = np.frompyfunc(math.log, 1, 1)
_sqrt = np.frompyfunc(math.sqrt, 1, 1)


def _loop_sum(terms, acc):
    out = acc.copy()
    for row in terms:
        out = out + row
    return out


def _csigmoid(Z):
    E = _exp(-np.abs(Z)).astype(np.float64)
    return np.where(Z >= 0.0, 1.0 / (1.0 + E), E / (1.0 + E))


def _ctanh(Z):
    return _tanh(Z).astype(np.float64)


def _lstm_fwd(X, h0, c0, Wx, Wh, b):
    T, m, _ = X.shape
    n = Wh.shape[0]
    G = np.empty((T, m, 4 * n), dtype=np.float64)
    C = np.empty((T, m, n), dtype=np.float64)
    TC = np.empty((T, m, n), dtype=np.float64)
    H = np.empty((T, m, n), dtype=np.float64)
    for t in range(T):
        terms = X[t].T[:, :, None] * Wx[:, None, :]
        hp = H[t - 1] if t > 0 else h0
        if hp is not None:
            terms = np.concatenate([terms, hp.T[:, :, None] * Wh[:, None, :]])
        Z = _loop_sum(terms, np.tile(b, (m, 1)))
        G[t, :, :2 * n] = _csigmoid(Z[:, :2 * n])
        G[t, :, 2 * n:3 * n] = _ctanh(Z[:, 2 * n:3 * n])
        G[t, :, 3 * n:] = _csigmoid(Z[:, 3 * n:])
        i, f, g, o = G[t, :, :n], G[t, :, n:2 * n], G[t, :, 2 * n:3 * n], G[t, :, 3 * n:]
        cp = C[t - 1] if t > 0 else c0
        C[t] = i * g if cp is None else f * cp + i * g
        TC[t] = _ctanh(C[t])
        H[t] = o * TC[t]
    return G, C, TC, H


def _lstm_bwd_end(X, h0, c0, G, C, TC, H, Wx, Wh, dH, dc_end=None, need_h0c0=False):
    T, m, _ = X.shape
    n = Wh.shape[0]
    dZ = np.empty_like(G)
    dC = np.empty_like(C)
    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    db = np.zeros(4 * n, dtype=np.float64)

    for t in range(T - 1, -1, -1):
        flows = (t + 1 < T)
        if flows:
            dh = _loop_sum(np.moveaxis(dZ[t + 1][:, None, :] * Wh[None, :, :], 2, 0), dH[t])
        else:
            dh = dH[t]
        i, f, g, o = G[t, :, :n], G[t, :, n:2 * n], G[t, :, 2 * n:3 * n], G[t, :, 3 * n:]
        dc = dh * o * (1.0 - TC[t] * TC[t])
        if flows:
            dc = dc + dC[t + 1] * G[t + 1, :, n:2 * n]
        elif t == T - 1 and dc_end is not None:
            dc = dc + dc_end
        dC[t] = dc
        cp = C[t - 1] if t > 0 else (np.zeros((m, n), dtype=np.float64) if c0 is None else c0)
        dZ[t, :, :n] = dc * g * (i * (1.0 - i))
        dZ[t, :, n:2 * n] = dc * cp * (f * (1.0 - f))
        dZ[t, :, 2 * n:3 * n] = dc * i * (1.0 - g * g)
        dZ[t, :, 3 * n:] = dh * TC[t] * (o * (1.0 - o))

        dWx = _loop_sum(X[t][:, :, None] * dZ[t][:, None, :], dWx)
        hp = H[t - 1] if t > 0 else h0
        if hp is not None:
            dWh = _loop_sum(hp[:, :, None] * dZ[t][:, None, :], dWh)
        db = _loop_sum(dZ[t], db)

    dh0 = dc0 = None
    if need_h0c0:
        dh0 = _loop_sum(np.moveaxis(dZ[0][:, None, :] * Wh[None, :, :], 2, 0),
                        np.zeros((m, n), dtype=np.float64))
        dc0 = dC[0] * G[0, :, n:2 * n]
    return dh0, dc0, dWx, dWh, db


def _linear_fwd(X, W, b=None):
    m = X.shape[0]
    acc = np.zeros((m, W.shape[1]), dtype=np.float64) if b is None else np.tile(b, (m, 1))
    return _loop_sum(X.T[:, :, None] * W[:, None, :], acc)


def _linear_bwd(X, W, dY):
    m, n_in = X.shape
    n_out = W.shape[1]
    dW = _loop_sum(X[:, :, None] * dY[:, None, :], np.zeros((n_in, n_out), dtype=np.float64))
    db = _loop_sum(dY, np.zeros(n_out, dtype=np.float64))
    dX = _loop_sum(np.moveaxis(dY[:, None, :] * W[None, :, :], 2, 0),
                   np.zeros((m, n_in), dtype=np.float64))
    return dX, dW, db


def _softmax_ce_fwd(logits, Y):
    m, _ = logits.shape
    mx = logits.max(axis=1, keepdims=True)
    E = _exp(logits - mx).astype(np.float64)
    s = _loop_sum(E.T, np.zeros(m, dtype=np.float64))[:, None]
    P = E / s
    losses = -_log(P[np.arange(m), Y] + 1e-12).astype(np.float64)
    total = float(_loop_sum(losses, np.array(0.0)))
    return total / m, P


def _softmax_ce_bwd(P, Y):
    m, _ = P.shape
    dlogits = P.copy()
    dlogits[np.arange(m), Y] -= 1.0
    return dlogits / m


def _pointer_fwd(Q, E, W2, W1, va):
    """Exact loop-order mirror of ng_pointer_forward."""
    Tq, m, _ = Q.shape
    Tk = E.shape[0]
    da = va.shape[0]
    M = np.empty((Tq, Tk, m, da), dtype=np.float64)
    U = np.empty((Tq, m, Tk), dtype=np.float64)
    for q in range(Tq):
        q_terms = Q[q].T[:, :, None] * W2[:, None, :]              # (dq, m, da)
        for k in range(Tk):
            e_terms = E[k].T[:, :, None] * W1[:, None, :]          # (dh, m, da)
            Z = _loop_sum(np.concatenate([q_terms, e_terms], axis=0),
                          np.zeros((m, da), dtype=np.float64))
            tv = _ctanh(Z)
            M[q, k] = tv
            U[q, :, k] = _loop_sum((tv * va[None, :]).T, np.zeros(m, dtype=np.float64))
    return M, U


def _pointer_bwd(Q, E, W2, W1, va, M, dU):
    """Exact loop-order mirror of ng_pointer_backward."""
    Tq, m, dq = Q.shape
    Tk, _, dh = E.shape
    da = va.shape[0]
    dQ = np.zeros_like(Q)
    dE = np.zeros_like(E)
    dW2 = np.zeros_like(W2)
    dW1 = np.zeros_like(W1)
    dva = np.zeros_like(va)

    for q in range(Tq):
        de_ik = dU[q]                                              # (m, Tk)
        tv_ik = np.transpose(M[q], (1, 0, 2))                      # (m, Tk, da)
        dz_ik = (de_ik[:, :, None] * va[None, None, :]) * (1.0 - tv_ik * tv_ik)
        for k in range(Tk):
            dz_k = dz_ik[:, k, :]                                  # (m, da)
            dQ[q] = _loop_sum(dz_k.T[:, :, None] * W2.T[:, None, :], dQ[q])
            dE[k] = _loop_sum(dz_k.T[:, :, None] * W1.T[:, None, :], dE[k])
        # Parameter sums match C's exact (i, k) accumulation order:
        dva = _loop_sum((de_ik[:, :, None] * tv_ik).reshape(m * Tk, da), dva)
        q_ik = np.broadcast_to(Q[q][:, None, :, None], (m, Tk, dq, 1))
        dW2 = _loop_sum((q_ik * dz_ik[:, :, None, :]).reshape(m * Tk, dq, da), dW2)
        e_ik = np.transpose(E, (1, 0, 2))
        dW1 = _loop_sum((e_ik[:, :, :, None] * dz_ik[:, :, None, :]).reshape(m * Tk, dh, da), dW1)
    return dQ, dE, dW2, dW1, dva


def _xavier(r: Rng, n_in: int, n_out: int):
    std = math.sqrt(1.0 / n_in)
    W = np.empty((n_in, n_out), dtype=np.float64)
    flat = W.reshape(-1)
    for j in range(flat.size):
        flat[j] = r.normal() * std
    return W


def _l2_c(arrs):
    s = 0.0
    for a in arrs:
        for v in np.asarray(a, dtype=np.float64).reshape(-1):
            s += float(v) * float(v)
    return math.sqrt(s)


# ============================================================================
# 3. Agreement path: run_fixed_vocab(), run_pointer(), ptr_fingerprint()
# ============================================================================

def _eval_pointer_c(n, use_mask, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va):
    Xe, Xd, TGT, mask = draw_tsp_batch(Rng(TEST_SEED), M_TEST, n, n)
    _, Ce, _, He = _lstm_fwd(Xe, None, None, enc_Wx, enc_Wh, enc_b)
    hT, cT = He[n - 1], Ce[n - 1]
    _, _, _, Hd = _lstm_fwd(Xd, hT, cT, dec_Wx, dec_Wh, dec_b)
    _, U = _pointer_fwd(Hd, He, W2, W1, va)
    U_m = np.where(mask, MASK_NEG, U)
    tf_loss, _ = _softmax_ce_fwd(U_m.reshape(-1, n), TGT.reshape(-1))

    h_cur, c_cur = hT.copy(), cT.copy()
    x_s = np.full((1, M_TEST, D_IN), -1.0, dtype=np.float64)
    vis = np.zeros((M_TEST, n), dtype=bool)
    preds = np.zeros((n, M_TEST), dtype=np.int64)
    for t in range(n):
        _, c_n, _, h_n = _lstm_fwd(x_s, h_cur, c_cur, dec_Wx, dec_Wh, dec_b)
        h_cur, c_cur = h_n[0], c_n[0]
        _, u_s = _pointer_fwd(h_cur[None, :, :], He, W2, W1, va)
        scores = np.where(vis, -1e300, u_s[0]) if use_mask else u_s[0]
        best = scores.argmax(axis=1)
        preds[t] = best
        vis[np.arange(M_TEST), best] = True
        x_s = Xe[best, np.arange(M_TEST)][None, :, :]

    tok_acc = float((preds == TGT).mean())
    exact_acc = float((preds == TGT).all(axis=0).mean())
    valid_ok = 0
    sum_len = 0.0
    sum_ref = 0.0
    for i in range(M_TEST):
        pts = [(float(Xe[j, i, 0]), float(Xe[j, i, 1])) for j in range(n)]
        po = [int(preds[t, i]) for t in range(n)]
        ro = [int(TGT[t, i]) for t in range(n)]
        if len(set(po)) == n:
            valid_ok += 1
        sum_len += tour_length(pts, po)
        sum_ref += tour_length(pts, ro)
    return {
        "tf_loss": tf_loss, "valid_rate": valid_ok / M_TEST,
        "tok_acc": tok_acc, "exact_acc": exact_acc,
        "mean_len": sum_len / M_TEST, "ref_len": sum_ref / M_TEST,
    }


def run_fixed_vocab(steps: int = TOY_STEPS):
    """Bit-exact C-order mirror of run_fixed_vocab() in c/pointer.c."""
    rw = Rng(TOY_SEED)
    enc_Wx = _xavier(rw, D_IN, N4); enc_b = np.zeros(N4, dtype=np.float64)
    enc_Wh = _xavier(rw, N_H, N4)
    dec_Wx = _xavier(rw, D_IN, N4); dec_b = np.zeros(N4, dtype=np.float64)
    dec_Wh = _xavier(rw, N_H, N4)
    enc_b[N_H:2 * N_H] = FORGET_B
    dec_b[N_H:2 * N_H] = FORGET_B
    Why = _xavier(rw, N_H, V_MAX); by = np.zeros(V_MAX, dtype=np.float64)

    params = [enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, Why, by]
    m_buf = [np.zeros_like(a) for a in params]
    v_buf = [np.zeros_like(a) for a in params]
    b1p = b2p = 1.0
    rd = Rng(DATA_SEED)

    for step in range(steps):
        n = 4 + (step % 3)
        Xe, Xd, TGT, mask = draw_tsp_batch(rd, M_BATCH, n, V_MAX)
        Ge, Ce, TCe, He = _lstm_fwd(Xe, None, None, enc_Wx, enc_Wh, enc_b)
        hT, cT = He[n - 1], Ce[n - 1]
        Gd, Cd, TCd, Hd = _lstm_fwd(Xd, hT, cT, dec_Wx, dec_Wh, dec_b)
        U = _linear_fwd(Hd.reshape(-1, N_H), Why, by).reshape(n, M_BATCH, V_MAX)
        U = np.where(mask, MASK_NEG, U)
        _, P = _softmax_ce_fwd(U.reshape(-1, V_MAX), TGT.reshape(-1))
        dU = _softmax_ce_bwd(P, TGT.reshape(-1)).reshape(n, M_BATCH, V_MAX)
        dU = np.where(mask, 0.0, dU)
        dHd, dWhy, dby = _linear_bwd(Hd.reshape(-1, N_H), Why, dU.reshape(-1, V_MAX))
        dHd = dHd.reshape(n, M_BATCH, N_H)
        dh0, dc0, ddec_Wx, ddec_Wh, ddec_b = _lstm_bwd_end(
            Xd, hT, cT, Gd, Cd, TCd, Hd, dec_Wx, dec_Wh, dHd, need_h0c0=True)
        dHe = np.zeros_like(He)
        dHe[n - 1] = dh0
        _, _, denc_Wx, denc_Wh, denc_b = _lstm_bwd_end(
            Xe, None, None, Ge, Ce, TCe, He, enc_Wx, enc_Wh, dHe, dc_end=dc0)
        grads = [denc_Wx, denc_Wh, denc_b, ddec_Wx, ddec_Wh, ddec_b, dWhy, dby]
        gnorm = _l2_c(grads)
        if gnorm > CLIP:
            sc = CLIP / gnorm
            grads = [g * sc for g in grads]
        b1p *= ADAM_B1; b2p *= ADAM_B2
        b1c, b2c = 1.0 - b1p, 1.0 - b2p
        for idx, (param, g) in enumerate(zip(params, grads)):
            m_buf[idx] = ADAM_B1 * m_buf[idx] + (1.0 - ADAM_B1) * g
            v_buf[idx] = ADAM_B2 * v_buf[idx] + (1.0 - ADAM_B2) * (g * g)
            param -= TOY_LR * (m_buf[idx] / b1c) / (_sqrt(v_buf[idx] / b2c).astype(np.float64) + ADAM_EPS)

    n_ev = 5
    Xe_t, Xd_t, TGT_t, mask_t = draw_tsp_batch(Rng(TEST_SEED), M_TEST, n_ev, V_MAX)
    _, Ce_t, _, He_t = _lstm_fwd(Xe_t, None, None, enc_Wx, enc_Wh, enc_b)
    hT, cT = He_t[n_ev - 1], Ce_t[n_ev - 1]
    _, _, _, Hd_t = _lstm_fwd(Xd_t, hT, cT, dec_Wx, dec_Wh, dec_b)
    U_t = _linear_fwd(Hd_t.reshape(-1, N_H), Why, by).reshape(n_ev, M_TEST, V_MAX)
    U_t = np.where(mask_t, MASK_NEG, U_t)
    tf_loss, _ = _softmax_ce_fwd(U_t.reshape(-1, V_MAX), TGT_t.reshape(-1))

    h_cur, c_cur = hT.copy(), cT.copy()
    x_s = np.full((1, M_TEST, D_IN), -1.0, dtype=np.float64)
    vis = np.zeros((M_TEST, V_MAX), dtype=bool)
    vis[:, n_ev:] = True
    preds = np.zeros((n_ev, M_TEST), dtype=np.int64)
    for t in range(n_ev):
        _, c_n, _, h_n = _lstm_fwd(x_s, h_cur, c_cur, dec_Wx, dec_Wh, dec_b)
        h_cur, c_cur = h_n[0], c_n[0]
        u_s = np.where(vis, -1e300, _linear_fwd(h_cur, Why, by))
        best = u_s.argmax(axis=1)
        preds[t] = best
        vis[np.arange(M_TEST), best] = True
        x_s = Xe_t[best, np.arange(M_TEST)][None, :, :]

    sum_len = sum_ref = 0.0
    for i in range(M_TEST):
        pts = [(float(Xe_t[j, i, 0]), float(Xe_t[j, i, 1])) for j in range(n_ev)]
        sum_len += tour_length(pts, [int(preds[t, i]) for t in range(n_ev)])
        sum_ref += tour_length(pts, [int(TGT_t[t, i]) for t in range(n_ev)])
    return [
        ("tf_loss", tf_loss),
        ("tok_n5", float((preds == TGT_t).mean())),
        ("exact_n5", float((preds == TGT_t).all(axis=0).mean())),
        ("len_n5", sum_len / M_TEST),
        ("ref_n5", sum_ref / M_TEST),
        ("wnorm", _l2_c(params)),
    ]


def run_pointer(steps: int = TOY_STEPS):
    """Bit-exact C-order mirror of run_pointer() in c/pointer.c."""
    rw = Rng(TOY_SEED)
    enc_Wx = _xavier(rw, D_IN, N4); enc_b = np.zeros(N4, dtype=np.float64)
    enc_Wh = _xavier(rw, N_H, N4)
    dec_Wx = _xavier(rw, D_IN, N4); dec_b = np.zeros(N4, dtype=np.float64)
    dec_Wh = _xavier(rw, N_H, N4)
    enc_b[N_H:2 * N_H] = FORGET_B
    dec_b[N_H:2 * N_H] = FORGET_B
    W2 = _xavier(rw, N_H, N_H)
    W1 = _xavier(rw, N_H, N_H)
    va = np.array([rw.normal() / math.sqrt(N_H) for _ in range(N_H)], dtype=np.float64)

    params = [enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va]
    m_buf = [np.zeros_like(a) for a in params]
    v_buf = [np.zeros_like(a) for a in params]
    b1p = b2p = 1.0
    rd = Rng(DATA_SEED)

    for step in range(steps):
        n = 4 + (step % 3)
        Xe, Xd, TGT, mask = draw_tsp_batch(rd, M_BATCH, n, n)
        Ge, Ce, TCe, He = _lstm_fwd(Xe, None, None, enc_Wx, enc_Wh, enc_b)
        hT, cT = He[n - 1], Ce[n - 1]
        Gd, Cd, TCd, Hd = _lstm_fwd(Xd, hT, cT, dec_Wx, dec_Wh, dec_b)
        M_p, U = _pointer_fwd(Hd, He, W2, W1, va)
        U_m = np.where(mask, MASK_NEG, U)
        _, P = _softmax_ce_fwd(U_m.reshape(-1, n), TGT.reshape(-1))
        dU = np.where(mask, 0.0, _softmax_ce_bwd(P, TGT.reshape(-1)).reshape(n, M_BATCH, n))
        dHd, dHe, dW2, dW1, dva = _pointer_bwd(Hd, He, W2, W1, va, M_p, dU)
        dh0, dc0, ddec_Wx, ddec_Wh, ddec_b = _lstm_bwd_end(
            Xd, hT, cT, Gd, Cd, TCd, Hd, dec_Wx, dec_Wh, dHd, need_h0c0=True)
        dHe[n - 1] = dHe[n - 1] + dh0
        _, _, denc_Wx, denc_Wh, denc_b = _lstm_bwd_end(
            Xe, None, None, Ge, Ce, TCe, He, enc_Wx, enc_Wh, dHe, dc_end=dc0)

        grads = [denc_Wx, denc_Wh, denc_b, ddec_Wx, ddec_Wh, ddec_b, dW2, dW1, dva]
        gnorm = _l2_c(grads)
        if gnorm > CLIP:
            sc = CLIP / gnorm
            grads = [g * sc for g in grads]
        b1p *= ADAM_B1; b2p *= ADAM_B2
        b1c, b2c = 1.0 - b1p, 1.0 - b2p
        for idx, (param, g) in enumerate(zip(params, grads)):
            m_buf[idx] = ADAM_B1 * m_buf[idx] + (1.0 - ADAM_B1) * g
            v_buf[idx] = ADAM_B2 * v_buf[idx] + (1.0 - ADAM_B2) * (g * g)
            param -= TOY_LR * (m_buf[idx] / b1c) / (_sqrt(v_buf[idx] / b2c).astype(np.float64) + ADAM_EPS)

    u5  = _eval_pointer_c(5,  False, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va)
    m5  = _eval_pointer_c(5,  True,  enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va)
    m8  = _eval_pointer_c(8,  True,  enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va)
    m12 = _eval_pointer_c(12, True,  enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va)
    m16 = _eval_pointer_c(16, True,  enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va)
    return [
        ("tf_loss", m5["tf_loss"]),
        ("valid_unmasked", u5["valid_rate"]),
        ("tok_n5", m5["tok_acc"]),
        ("exact_n5", m5["exact_acc"]),
        ("len_n5", m5["mean_len"]),
        ("len_n8", m8["mean_len"]),
        ("len_n12", m12["mean_len"]),
        ("len_n16", m16["mean_len"]),
        ("ref_n8", m8["ref_len"]),
        ("ref_n12", m12["ref_len"]),
        ("ref_n16", m16["ref_len"]),
        ("wnorm", _l2_c(params)),
    ]


def ptr_fingerprint():
    """Exact mirror of ptr_fingerprint() in c/pointer.c."""
    FQ, FK, FM, FD, FA = 4, 6, 3, 5, 4
    r = Rng(111)

    def draw_signed(shape, scale):
        out = np.empty(shape, dtype=np.float64)
        flat = out.reshape(-1)
        for j in range(flat.size):
            flat[j] = scale * r.signed()
        return out

    Q = draw_signed((FQ, FM, FD), 0.5)
    E = draw_signed((FK, FM, FD), 0.5)
    dU = draw_signed((FQ, FM, FK), 0.5)
    W2 = draw_signed((FD, FA), 0.4)
    W1 = draw_signed((FD, FA), 0.4)
    va = draw_signed((FA,), 0.4)

    M, U = _pointer_fwd(Q, E, W2, W1, va)
    dQ, dE, dW2, dW1, dva = _pointer_bwd(Q, E, W2, W1, va, M, dU)
    return [
        ("u", _l2_c([U])), ("dq", _l2_c([dQ])), ("de", _l2_c([dE])),
        ("dw2", _l2_c([dW2])), ("dw1", _l2_c([dW1])), ("dva", _l2_c([dva])),
    ]


# ============================================================================
# 4. Vectorized nanograd PointerNet & FixedVocabSeq2Seq
# ============================================================================

class PointerNet:
    """Vectorized nanograd Pointer Network (Vinyals, Fortunato & Jaitly 2015)."""

    def __init__(self, d_in: int = D_IN, hidden: int = N_H, seed: int = TOY_SEED,
                 forget_b: float = FORGET_B):
        self.d_in = d_in
        self.hidden = hidden
        rw = Rng(seed)
        self.enc = LSTM(d_in, hidden)
        self.dec = LSTM(d_in, hidden)
        for layer in (self.enc, self.dec):
            xavier_normal(layer.Wx, rw)
            xavier_normal(layer.Wh, rw)
            layer.gate_bias(f=forget_b)
        self.ptr = PointerHead(hidden, hidden, hidden)
        xavier_normal(self.ptr.W2, rw)
        xavier_normal(self.ptr.W1, rw)
        self.ptr.va[...] = np.array([rw.normal() / math.sqrt(hidden) for _ in range(hidden)])
        self.loss_fn = SoftmaxCrossEntropy()

    def params(self):
        return self.enc.params() + self.dec.params() + self.ptr.params()

    def grads(self):
        return self.enc.grads() + self.dec.grads() + self.ptr.grads()

    def forward(self, Xe, Xd, TGT, mask=None):
        n = Xe.shape[0]
        self.He = self.enc.forward(Xe)
        self.Hd = self.dec.forward(Xd, h0=self.He[-1], c0=self.enc.C[-1])
        self.U = self.ptr.forward(self.Hd, self.He)
        self._mask = mask
        U_m = np.where(mask, MASK_NEG, self.U) if mask is not None else self.U
        return self.loss_fn.forward(U_m.reshape(-1, n), TGT.reshape(-1))

    def backward(self):
        tq, m, tk = self.U.shape
        dU = self.loss_fn.backward().reshape(tq, m, tk)
        if self._mask is not None:
            dU = np.where(self._mask, 0.0, dU)
        dHd, dHe = self.ptr.backward(dU)
        self.dec.backward(dHd)
        dHe[-1] = dHe[-1] + self.dec.dh0
        self.enc.backward(dHe, dc_end=self.dec.dc0)

    def decode(self, Xe, use_mask: bool = True):
        n, m, _ = Xe.shape
        He = self.enc.forward(Xe)
        h, c = He[-1], self.enc.C[-1]
        x_cur = np.full((1, m, self.d_in), -1.0, dtype=np.float64)
        vis = np.zeros((m, n), dtype=bool)
        preds = np.zeros((n, m), dtype=np.int64)
        step_probs = np.zeros((n, m, n), dtype=np.float64)
        for t in range(n):
            Hd1 = self.dec.forward(x_cur, h0=h, c0=c)
            h, c = Hd1[0], self.dec.C[0]
            u = self.ptr.forward(Hd1, He)[0]
            for i in range(m):
                step_probs[t, i] = masked_softmax(u[i], vis[i] if use_mask else None)
            scores = np.where(vis, -1e300, u) if use_mask else u
            idx = scores.argmax(axis=1)
            preds[t] = idx
            vis[np.arange(m), idx] = True
            x_cur = Xe[idx, np.arange(m)][None, :, :]
        return preds, step_probs


class FixedVocabSeq2Seq:
    """Fixed-vocabulary Seq2Seq baseline (output head fixed at V_MAX classes)."""

    def __init__(self, d_in: int = D_IN, hidden: int = N_H, vocab: int = V_MAX,
                 seed: int = TOY_SEED, forget_b: float = FORGET_B):
        self.d_in, self.hidden, self.vocab = d_in, hidden, vocab
        rw = Rng(seed)
        self.enc = LSTM(d_in, hidden)
        self.dec = LSTM(d_in, hidden)
        for layer in (self.enc, self.dec):
            xavier_normal(layer.Wx, rw)
            xavier_normal(layer.Wh, rw)
            layer.gate_bias(f=forget_b)
        self.head = Linear(hidden, vocab)
        xavier_normal(self.head.W, rw)
        self.loss_fn = SoftmaxCrossEntropy()

    def params(self):
        return self.enc.params() + self.dec.params() + self.head.params()

    def grads(self):
        return self.enc.grads() + self.dec.grads() + self.head.grads()

    def forward(self, Xe, Xd, TGT, mask=None):
        n, m, _ = Xe.shape
        self.He = self.enc.forward(Xe)
        self.Hd = self.dec.forward(Xd, h0=self.He[-1], c0=self.enc.C[-1])
        self.U = self.head.forward(self.Hd.reshape(-1, self.hidden)).reshape(n, m, self.vocab)
        self._mask = mask
        U_m = np.where(mask, MASK_NEG, self.U) if mask is not None else self.U
        return self.loss_fn.forward(U_m.reshape(-1, self.vocab), TGT.reshape(-1))

    def backward(self):
        n, m, _ = self.U.shape
        dU = self.loss_fn.backward().reshape(n, m, self.vocab)
        if self._mask is not None:
            dU = np.where(self._mask, 0.0, dU)
        dHd = self.head.backward(dU.reshape(-1, self.vocab)).reshape(n, m, self.hidden)
        self.dec.backward(dHd)
        dHe = np.zeros_like(self.He)
        dHe[-1] = self.dec.dh0
        self.enc.backward(dHe, dc_end=self.dec.dc0)

    def decode(self, Xe):
        n, m, _ = Xe.shape
        assert n <= self.vocab, f"Fixed-vocab V={self.vocab} cannot decode n={n}!"
        He = self.enc.forward(Xe)
        h, c = He[-1], self.enc.C[-1]
        x_cur = np.full((1, m, self.d_in), -1.0, dtype=np.float64)
        vis = np.zeros((m, self.vocab), dtype=bool)
        vis[:, n:] = True
        preds = np.zeros((n, m), dtype=np.int64)
        for t in range(n):
            Hd1 = self.dec.forward(x_cur, h0=h, c0=c)
            h, c = Hd1[0], self.dec.C[0]
            u = np.where(vis, -1e300, self.head.forward(h))
            idx = u.argmax(axis=1)
            preds[t] = idx
            vis[np.arange(m), idx] = True
            x_cur = Xe[idx, np.arange(m)][None, :, :]
        return preds


def eval_pointer_net(net: PointerNet, n: int, use_mask: bool = True, seed: int = TEST_SEED):
    Xe, Xd, TGT, mask = draw_tsp_batch(Rng(seed), M_TEST, n, n)
    tf_loss = net.forward(Xe, Xd, TGT, mask)
    preds, probs = net.decode(Xe, use_mask=use_mask)
    valid_ok = 0
    l_pred, l_ref, l_rnd = [], [], []
    for i in range(M_TEST):
        pts = [(float(Xe[j, i, 0]), float(Xe[j, i, 1])) for j in range(n)]
        po = [int(preds[t, i]) for t in range(n)]
        ro = [int(TGT[t, i]) for t in range(n)]
        if len(set(po)) == n:
            valid_ok += 1
        l_pred.append(tour_length(pts, po))
        l_ref.append(tour_length(pts, ro))
        l_rnd.append(tour_length(pts, list(range(n))))
    return {
        "n": n, "tf_loss": float(tf_loss),
        "valid_rate": valid_ok / M_TEST,
        "tok_acc": float((preds == TGT).mean()),
        "exact_acc": float((preds == TGT).all(axis=0).mean()),
        "mean_len": float(np.mean(l_pred)),
        "ref_len": float(np.mean(l_ref)),
        "rand_len": float(np.mean(l_rnd)),
        "gap_pct": float((np.mean(l_pred) / np.mean(l_ref) - 1.0) * 100.0),
        "sample_pts": [[float(Xe[j, 0, 0]), float(Xe[j, 0, 1])] for j in range(n)],
        "sample_pred": [int(preds[t, 0]) for t in range(n)],
        "sample_ref": [int(TGT[t, 0]) for t in range(n)],
        "sample_probs": probs[:, 0, :].tolist(),
    }


def train_pointer(steps: int = TOY_STEPS, record_every: int = 25):
    net = PointerNet()
    opt = Adam(lr=TOY_LR)
    rd = Rng(DATA_SEED)
    history = {"step": [], "len_n5": [], "len_n12": [], "exact_n5": []}
    for step in range(1, steps + 1):
        n = 4 + ((step - 1) % 3)
        Xe, Xd, TGT, mask = draw_tsp_batch(rd, M_BATCH, n, n)
        net.forward(Xe, Xd, TGT, mask)
        net.backward()
        clip_grad_norm(net.grads(), CLIP)
        opt.step(net.params(), net.grads())
        if record_every and (step % record_every == 0 or step == steps):
            e5 = eval_pointer_net(net, 5, True)
            e12 = eval_pointer_net(net, 12, True)
            history["step"].append(step)
            history["len_n5"].append(e5["mean_len"])
            history["len_n12"].append(e12["mean_len"])
            history["exact_n5"].append(e5["exact_acc"])
    wnorm = float(math.sqrt(sum(float(np.sum(p * p)) for p in net.params())))
    return net, history, wnorm


def train_fixed(steps: int = TOY_STEPS):
    net = FixedVocabSeq2Seq()
    opt = Adam(lr=TOY_LR)
    rd = Rng(DATA_SEED)
    for step in range(steps):
        n = 4 + (step % 3)
        Xe, Xd, TGT, mask = draw_tsp_batch(rd, M_BATCH, n, V_MAX)
        net.forward(Xe, Xd, TGT, mask)
        net.backward()
        clip_grad_norm(net.grads(), CLIP)
        opt.step(net.params(), net.grads())
    Xe, Xd, TGT, mask = draw_tsp_batch(Rng(TEST_SEED), M_TEST, 5, V_MAX)
    tf_loss = net.forward(Xe, Xd, TGT, mask)
    preds = net.decode(Xe)
    l_pred, l_ref = [], []
    for i in range(M_TEST):
        pts = [(float(Xe[j, i, 0]), float(Xe[j, i, 1])) for j in range(5)]
        l_pred.append(tour_length(pts, [int(preds[t, i]) for t in range(5)]))
        l_ref.append(tour_length(pts, [int(TGT[t, i]) for t in range(5)]))
    wnorm = float(math.sqrt(sum(float(np.sum(p * p)) for p in net.params())))
    return {
        "tf_loss": float(tf_loss),
        "tok_n5": float((preds == TGT).mean()),
        "exact_n5": float((preds == TGT).all(axis=0).mean()),
        "len_n5": float(np.mean(l_pred)),
        "ref_n5": float(np.mean(l_ref)),
        "gap_n5_pct": float((np.mean(l_pred) / np.mean(l_ref) - 1.0) * 100.0),
        "wnorm": wnorm,
    }


def export_assets(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "anim", "pointer_assets.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fixed_res = train_fixed()
    net, history, wnorm = train_pointer()
    unmasked_n5 = eval_pointer_net(net, 5, use_mask=False)
    sweep = [eval_pointer_net(net, n, use_mask=True) for n in (5, 8, 12, 16)]

    # Deterministic 2D convex hull cloud (n=12) for geometry visual
    rh = Rng(11)
    hull_pts = [[0.12 + 0.76 * rh.uniform(), 0.12 + 0.76 * rh.uniform()] for _ in range(12)]
    hull_idx = convex_hull_indices(hull_pts)

    payload = {
        "config": {"H": N_H, "V_MAX": V_MAX, "TRAIN_N": [4, 5, 6], "STEPS": TOY_STEPS},
        "fixed": fixed_res,
        "pointer": {
            "wnorm": wnorm,
            "unmasked_n5_valid": unmasked_n5["valid_rate"],
            "history": history,
            "sweep": sweep,
        },
        "hull_demo": {"points": hull_pts, "hull": hull_idx},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main():
    fx = dict(run_fixed_vocab())
    pt = dict(run_pointer())
    print(f"FINAL fixed   tf_loss={fx['tf_loss']:.4f} tok_n5={fx['tok_n5']:.3f} exact_n5={fx['exact_n5']:.3f} "
          f"len_n5={fx['len_n5']:.3f} (ref={fx['ref_n5']:.3f})")
    print(f"FINAL pointer tf_loss={pt['tf_loss']:.4f} unmasked_valid={pt['valid_unmasked']:.3f} "
          f"tok_n5={pt['tok_n5']:.3f} exact_n5={pt['exact_n5']:.3f} "
          f"len_n5={pt['len_n5']:.3f} len_n8={pt['len_n8']:.3f} (ref={pt['ref_n8']:.3f}) "
          f"len_n12={pt['len_n12']:.3f} (ref={pt['ref_n12']:.3f}) "
          f"len_n16={pt['len_n16']:.3f} (ref={pt['ref_n16']:.3f})")
    assert pt["exact_n5"] > fx["exact_n5"] + 0.40, "PointerNet must crush fixed-vocab Seq2Seq at n=5"
    assert pt["valid_unmasked"] < 0.20, "Unmasked pointer decoding must expose repeat-visit failure"
    assert pt["len_n8"] < pt["ref_n8"] * 1.10, "Zero-shot n=8 TSP must stay within 10% of teacher"
    assert pt["len_n12"] < pt["ref_n12"] * 1.15, "Zero-shot n=12 TSP must stay within 15% of teacher"
    print("OK: all Module 11 qualitative assertions passed.")


if __name__ == "__main__":
    main()
