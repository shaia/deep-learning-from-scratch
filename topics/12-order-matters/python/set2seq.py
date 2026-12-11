"""
Module 12 - Order Matters: Sequence to Sequence for Sets
(Vinyals, Bengio & Kudlur, ICLR 2016).

The Python mirror of topics/12-order-matters/c/set2seq.c.

Demonstrates both halves of Vinyals, Bengio & Kudlur (2015):
  Part A (Input Symmetry & Multi-Step Process Expressivity):
    2-hop relational set retrieval over unordered sets of n = 6 (key, val) items
    in [-1, 1]^2: predict y = val[argmax(key)] - val[argmin(key)].
    Compares:
      - rnn:      Sequential LSTM encoder -> huge permutation drift (> 0.5)
      - deepsets: Order-free mean pool (P = 0) -> 0 drift, bottlenecked MSE
      - s2s_p1:   Set2Set (P = 1) -> 0 drift, 1 read cannot grab both extremes
      - s2s_p4:   Set2Set (P = 4) -> 0 drift, multi-hop reads slash MSE ~6-8x

  Part B (Output Order Matters -- Read-Process-Write + PointerHead):
    Extract the unordered top-4 subset from n = 6 numbers in [0, 1].
    Compares identical Read-Process-Write models trained on:
      - canonical: descending target order -> tiny loss (~0.036 nats/step)
      - random:    uniformly random target permutation -> hits exact ln(4!)/4
                   = 0.7945 nats/step ordering-entropy wall!

Run directly:
    python topics/12-order-matters/python/set2seq.py
"""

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
    Set2Set,
    SoftmaxCrossEntropy,
    clip_grad_norm,
    xavier_normal,
)
from nanograd.rng import Rng  # noqa: E402


# ============================================================================
# 1. Constants & datasets
# ============================================================================

N_SET = 6
K_SUB = 4
D_IN = 2
N_H = 24
N4 = 4 * N_H
M_BATCH = 32
M_TEST_A = 256
M_TEST_B = 128
TOY_SEED = 1
DATA_SEED = 2
TEST_SEED = 3
STEPS_A = 500
STEPS_B = 350
TOY_LR = 0.015
FORGET_B = 1.0
CLIP = 5.0
ATTN_SCALE = 2.5
MASK_NEG = -1e9
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-8

DEMO_PERM = [3, 0, 5, 2, 4, 1]


def draw_rel_batch(r: Rng, m: int, n: int = N_SET):
    X = np.zeros((n, m, D_IN), dtype=np.float64)
    y = np.zeros((m, 1), dtype=np.float64)
    for i in range(m):
        keys = [r.uniform() * 2.0 - 1.0 for _ in range(n)]
        vals = [r.uniform() * 2.0 - 1.0 for _ in range(n)]
        hi = lo = 0
        for j in range(n):
            X[j, i, 0] = keys[j]
            X[j, i, 1] = vals[j]
            if keys[j] > keys[hi]:
                hi = j
            if keys[j] < keys[lo]:
                lo = j
        y[i, 0] = vals[hi] - vals[lo]
    return X, y


def draw_top4_batch(r: Rng, m: int, random_order: bool = False, n: int = N_SET, k: int = K_SUB):
    Xe = np.zeros((n, m, D_IN), dtype=np.float64)
    Xd = np.zeros((k, m, D_IN), dtype=np.float64)
    TGT = np.zeros((k, m), dtype=np.int64)
    mask = np.zeros((k, m, n), dtype=bool)
    for i in range(m):
        vals = [r.uniform() for _ in range(n)]
        for j in range(n):
            Xe[j, i, 0] = vals[j]
            Xe[j, i, 1] = 1.0 - vals[j]
        idx = list(range(n))
        for a in range(1, n):
            key = idx[a]
            b = a - 1
            while b >= 0 and vals[idx[b]] < vals[key]:
                idx[b + 1] = idx[b]
                b -= 1
            idx[b + 1] = key
        if random_order:
            for s in range(k - 1, 0, -1):
                j = int((s + 1) * r.uniform())
                if j > s:
                    j = s
                idx[s], idx[j] = idx[j], idx[s]
        Xd[0, i] = [-1.0, -1.0]
        for t in range(k):
            TGT[t, i] = idx[t]
            if t > 0:
                p = idx[t - 1]
                Xd[t, i, 0] = vals[p]
                Xd[t, i, 1] = 1.0 - vals[p]
                mask[t:, i, p] = True
    return Xe, Xd, TGT, mask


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
        dh = _loop_sum(np.moveaxis(dZ[t + 1][:, None, :] * Wh[None, :, :], 2, 0), dH[t]) if flows else dH[t]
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


def _linear_bwd(X, W, dY, need_dx=True):
    m, n_in = X.shape
    n_out = W.shape[1]
    dW = _loop_sum(X[:, :, None] * dY[:, None, :], np.zeros((n_in, n_out), dtype=np.float64))
    db = _loop_sum(dY, np.zeros(n_out, dtype=np.float64))
    dX = _loop_sum(np.moveaxis(dY[:, None, :] * W[None, :, :], 2, 0),
                   np.zeros((m, n_in), dtype=np.float64)) if need_dx else None
    return dX, dW, db


def _softmax_ce_fwd(logits, Y):
    m, _ = logits.shape
    mx = logits.max(axis=1, keepdims=True)
    E = _exp(logits - mx).astype(np.float64)
    s = _loop_sum(E.T, np.zeros(m, dtype=np.float64))[:, None]
    P = E / s
    losses = -_log(P[np.arange(m), Y] + 1e-12).astype(np.float64)
    return float(_loop_sum(losses, np.array(0.0))) / m, P


def _softmax_ce_bwd(P, Y):
    m, _ = P.shape
    dlogits = P.copy()
    dlogits[np.arange(m), Y] -= 1.0
    return dlogits / m


def _dot_attn_fwd(Q, H, scale: float):
    Tq, m, d = Q.shape
    Tk = H.shape[0]
    A = np.empty((Tq, m, Tk), dtype=np.float64)
    Ctx = np.empty((Tq, m, d), dtype=np.float64)
    for q in range(Tq):
        E = np.empty((m, Tk), dtype=np.float64)
        for k in range(Tk):
            E[:, k] = scale * _loop_sum((Q[q] * H[k]).T, np.zeros(m, dtype=np.float64))
        mx = E.max(axis=1, keepdims=True)
        ev = _exp(E - mx).astype(np.float64)
        s = _loop_sum(ev.T, np.zeros(m, dtype=np.float64))[:, None]
        aq = ev / s
        A[q] = aq
        Ctx[q] = _loop_sum(aq.T[:, :, None] * H, np.zeros((m, d), dtype=np.float64))
    return A, Ctx


def _dot_attn_bwd(Q, H, A, dCtx, scale: float):
    Tq, m, _ = Q.shape
    Tk = H.shape[0]
    dQ = np.zeros_like(Q)
    dH = np.zeros_like(H)
    for q in range(Tq):
        dA = np.empty((m, Tk), dtype=np.float64)
        for k in range(Tk):
            dA[:, k] = _loop_sum((dCtx[q] * H[k]).T, np.zeros(m, dtype=np.float64))
        baseline = _loop_sum((A[q] * dA).T, np.zeros(m, dtype=np.float64))
        for k in range(Tk):
            de = A[q, :, k] * (dA[:, k] - baseline)
            sde = (scale * de)[:, None]
            dQ[q] = dQ[q] + sde * H[k]
            dH[k] = dH[k] + (A[q, :, k][:, None] * dCtx[q] + sde * Q[q])
    return dQ, dH


def _pointer_fwd(Q, E, W2, W1, va):
    Tq, m, _ = Q.shape
    Tk = E.shape[0]
    da = va.shape[0]
    M = np.empty((Tq, Tk, m, da), dtype=np.float64)
    U = np.empty((Tq, m, Tk), dtype=np.float64)
    for q in range(Tq):
        q_terms = Q[q].T[:, :, None] * W2[:, None, :]
        for k in range(Tk):
            e_terms = E[k].T[:, :, None] * W1[:, None, :]
            Z = _loop_sum(np.concatenate([q_terms, e_terms], axis=0),
                          np.zeros((m, da), dtype=np.float64))
            tv = _ctanh(Z)
            M[q, k] = tv
            U[q, :, k] = _loop_sum((tv * va[None, :]).T, np.zeros(m, dtype=np.float64))
    return M, U


def _pointer_bwd(Q, E, W2, W1, va, M, dU):
    Tq, m, dq = Q.shape
    Tk, _, dh = E.shape
    da = va.shape[0]
    dQ = np.zeros_like(Q)
    dE = np.zeros_like(E)
    dW2 = np.zeros_like(W2)
    dW1 = np.zeros_like(W1)
    dva = np.zeros_like(va)
    for q in range(Tq):
        de_ik = dU[q]
        tv_ik = np.transpose(M[q], (1, 0, 2))
        dz_ik = (de_ik[:, :, None] * va[None, None, :]) * (1.0 - tv_ik * tv_ik)
        for k in range(Tk):
            dz_k = dz_ik[:, k, :]
            dQ[q] = _loop_sum(dz_k.T[:, :, None] * W2.T[:, None, :], dQ[q])
            dE[k] = _loop_sum(dz_k.T[:, :, None] * W1.T[:, None, :], dE[k])
        dva = _loop_sum((de_ik[:, :, None] * tv_ik).reshape(m * Tk, da), dva)
        q_ik = np.broadcast_to(Q[q][:, None, :, None], (m, Tk, dq, 1))
        dW2 = _loop_sum((q_ik * dz_ik[:, :, None, :]).reshape(m * Tk, dq, da), dW2)
        e_ik = np.transpose(E, (1, 0, 2))
        dW1 = _loop_sum((e_ik[:, :, :, None] * dz_ik[:, :, None, :]).reshape(m * Tk, dh, da), dW1)
    return dQ, dE, dW2, dW1, dva


def _set2set_fwd(M, Wx, Wh, b, P: int, scale: float):
    """Exact loop-order mirror of ng_set2set_forward."""
    n, m, d = M.shape
    G = np.empty((P, m, 4 * d), dtype=np.float64)
    C = np.empty((P, m, d), dtype=np.float64)
    Q = np.empty((P, m, d), dtype=np.float64)
    A = np.empty((P, m, n), dtype=np.float64)
    R = np.empty((P, m, d), dtype=np.float64)
    for t in range(P):
        Z = np.tile(b, (m, 1))
        if t > 0:
            terms = np.concatenate([
                R[t - 1].T[:, :, None] * Wx[:, None, :],
                Q[t - 1].T[:, :, None] * Wh[:, None, :],
            ], axis=0)
            Z = _loop_sum(terms, Z)
        G[t, :, :2 * d] = _csigmoid(Z[:, :2 * d])
        G[t, :, 2 * d:3 * d] = _ctanh(Z[:, 2 * d:3 * d])
        G[t, :, 3 * d:] = _csigmoid(Z[:, 3 * d:])
        i, f, g, o = G[t, :, :d], G[t, :, d:2 * d], G[t, :, 2 * d:3 * d], G[t, :, 3 * d:]
        C[t] = i * g if t == 0 else f * C[t - 1] + i * g
        Q[t] = o * _ctanh(C[t])
        at, rt = _dot_attn_fwd(Q[t][None, :, :], M, scale)
        A[t] = at[0]
        R[t] = rt[0]
    return G, C, Q, A, R


def _set2set_bwd(M, Wx, Wh, G, C, Q, A, R, dQo, dRo, dc_end, scale: float):
    """Exact loop-order mirror of ng_set2set_backward."""
    n, m, d = M.shape
    P = Q.shape[0]
    dM = np.zeros_like(M)
    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    db = np.zeros(4 * d, dtype=np.float64)

    dr_next = np.zeros((m, d), dtype=np.float64)
    dq_next = np.zeros((m, d), dtype=np.float64)
    dc_next = np.zeros((m, d), dtype=np.float64) if dc_end is None else dc_end.copy()

    for t in range(P - 1, -1, -1):
        dr_cur = (dRo[t] if dRo is not None else np.zeros((m, d), dtype=np.float64)) + dr_next
        dq_att, dm_step = _dot_attn_bwd(Q[t][None, :, :], M, A[t][None, :, :], dr_cur[None, :, :], scale)
        dM = dM + dm_step
        dq_cur = ((dQo[t] if dQo is not None else np.zeros((m, d), dtype=np.float64)) + dq_att[0]) + dq_next

        i, f, g, o = G[t, :, :d], G[t, :, d:2 * d], G[t, :, 2 * d:3 * d], G[t, :, 3 * d:]
        tc = _ctanh(C[t])
        dc = dq_cur * o * (1.0 - tc * tc) + dc_next
        cp = np.zeros((m, d), dtype=np.float64) if t == 0 else C[t - 1]
        dZ = np.empty((m, 4 * d), dtype=np.float64)
        dZ[:, :d] = dc * g * (i * (1.0 - i))
        dZ[:, d:2 * d] = dc * cp * (f * (1.0 - f))
        dZ[:, 2 * d:3 * d] = dc * i * (1.0 - g * g)
        dZ[:, 3 * d:] = dq_cur * tc * (o * (1.0 - o))
        dc_next = dc * f

        if t > 0:
            dWx = _loop_sum(R[t - 1][:, :, None] * dZ[:, None, :], dWx)
            dWh = _loop_sum(Q[t - 1][:, :, None] * dZ[:, None, :], dWh)
        db = _loop_sum(dZ, db)

        dr_next = _loop_sum(np.moveaxis(dZ[:, None, :] * Wx[None, :, :], 2, 0), np.zeros((m, d), dtype=np.float64))
        dq_next = _loop_sum(np.moveaxis(dZ[:, None, :] * Wh[None, :, :], 2, 0), np.zeros((m, d), dtype=np.float64))
    return dM, dWx, dWh, db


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
# 3. Agreement path: run_part_a(), run_part_b(), s2s_fingerprint()
# ============================================================================

def run_part_a(kind: str, P: int = 0, steps: int = STEPS_A):
    """Bit-exact C-order mirror of run_part_a() in c/set2seq.c."""
    assert kind in ("rnn", "deepsets", "set2set")
    rw, rd = Rng(TOY_SEED), Rng(DATA_SEED)
    feat_dim = 2 * N_H if kind == "set2set" else N_H

    read_W = read_b = enc_Wx = enc_Wh = enc_b = None
    params = []
    if kind == "rnn":
        enc_Wx = _xavier(rw, D_IN, N4); enc_b = np.zeros(N4, dtype=np.float64)
        enc_Wh = _xavier(rw, N_H, N4)
        enc_b[N_H:2 * N_H] = FORGET_B
        params += [enc_Wx, enc_Wh, enc_b]
    elif kind == "deepsets":
        read_W = _xavier(rw, D_IN, N_H); read_b = np.zeros(N_H, dtype=np.float64)
        params += [read_W, read_b]
    else:
        read_W = _xavier(rw, D_IN, N_H); read_b = np.zeros(N_H, dtype=np.float64)
        enc_Wx = _xavier(rw, N_H, N4);   enc_b = np.zeros(N4, dtype=np.float64)
        enc_Wh = _xavier(rw, N_H, N4)
        enc_b[N_H:2 * N_H] = FORGET_B
        params += [read_W, read_b, enc_Wx, enc_Wh, enc_b]
    h1_W = _xavier(rw, feat_dim, N_H); h1_b = np.zeros(N_H, dtype=np.float64)
    h2_W = _xavier(rw, N_H, 1);        h2_b = np.zeros(1, dtype=np.float64)
    params += [h1_W, h1_b, h2_W, h2_b]

    m_buf = [np.zeros_like(a) for a in params]
    v_buf = [np.zeros_like(a) for a in params]
    b1p = b2p = 1.0

    for _ in range(steps):
        X, y = draw_rel_batch(rd, M_BATCH)
        if kind == "rnn":
            Ge, Ce, TCe, He = _lstm_fwd(X, None, None, enc_Wx, enc_Wh, enc_b)
            feat = He[N_SET - 1]
        elif kind == "deepsets":
            Zmem = _linear_fwd(X.reshape(-1, D_IN), read_W, read_b).reshape(N_SET, M_BATCH, N_H)
            Mem = _ctanh(Zmem)
            feat = _loop_sum(Mem, np.zeros((M_BATCH, N_H), dtype=np.float64)) / float(N_SET)
        else:
            Mem = _linear_fwd(X.reshape(-1, D_IN), read_W, read_b).reshape(N_SET, M_BATCH, N_H)
            Gp, Cp, Qp, Ap, Rp = _set2set_fwd(Mem, enc_Wx, enc_Wh, enc_b, P, ATTN_SCALE)
            feat = np.concatenate([Qp[P - 1], Rp[P - 1]], axis=-1)

        z1 = _linear_fwd(feat, h1_W, h1_b)
        h1 = _ctanh(z1)
        pred = _linear_fwd(h1, h2_W, h2_b)
        dpred = 2.0 * (pred - y) / M_BATCH

        dh1, dh2_W, dh2_b = _linear_bwd(h1, h2_W, dpred)
        dz1 = dh1 * (1.0 - h1 * h1)
        dfeat, dh1_W, dh1_b = _linear_bwd(feat, h1_W, dz1)

        if kind == "rnn":
            dHe = np.zeros_like(He)
            dHe[N_SET - 1] = dfeat
            _, _, dWx, dWh, db = _lstm_bwd_end(X, None, None, Ge, Ce, TCe, He, enc_Wx, enc_Wh, dHe)
            grads = [dWx, dWh, db, dh1_W, dh1_b, dh2_W, dh2_b]
        elif kind == "deepsets":
            dMem = np.broadcast_to((dfeat / float(N_SET))[None, :, :], Mem.shape)
            dZmem = dMem * (1.0 - Mem * Mem)
            _, dr_W, dr_b = _linear_bwd(X.reshape(-1, D_IN), read_W, dZmem.reshape(-1, N_H), need_dx=False)
            grads = [dr_W, dr_b, dh1_W, dh1_b, dh2_W, dh2_b]
        else:
            dQo = np.zeros_like(Qp); dRo = np.zeros_like(Rp)
            dQo[P - 1] = dfeat[:, :N_H]; dRo[P - 1] = dfeat[:, N_H:]
            dMem, dWx, dWh, db = _set2set_bwd(Mem, enc_Wx, enc_Wh, Gp, Cp, Qp, Ap, Rp, dQo, dRo, None, ATTN_SCALE)
            _, dr_W, dr_b = _linear_bwd(X.reshape(-1, D_IN), read_W, dMem.reshape(-1, N_H), need_dx=False)
            grads = [dr_W, dr_b, dWx, dWh, db, dh1_W, dh1_b, dh2_W, dh2_b]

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

    Xt, yt = draw_rel_batch(Rng(TEST_SEED), M_TEST_A)
    Xtp = Xt[DEMO_PERM]

    def eval_pass(Xin):
        if kind == "rnn":
            _, _, _, H_ = _lstm_fwd(Xin, None, None, enc_Wx, enc_Wh, enc_b)
            f_ = H_[N_SET - 1]
        elif kind == "deepsets":
            M_ = _ctanh(_linear_fwd(Xin.reshape(-1, D_IN), read_W, read_b).reshape(N_SET, M_TEST_A, N_H))
            f_ = _loop_sum(M_, np.zeros((M_TEST_A, N_H), dtype=np.float64)) / float(N_SET)
        else:
            M_ = _linear_fwd(Xin.reshape(-1, D_IN), read_W, read_b).reshape(N_SET, M_TEST_A, N_H)
            _, _, Q_, _, R_ = _set2set_fwd(M_, enc_Wx, enc_Wh, enc_b, P, ATTN_SCALE)
            f_ = np.concatenate([Q_[P - 1], R_[P - 1]], axis=-1)
        p_ = _linear_fwd(_ctanh(_linear_fwd(f_, h1_W, h1_b)), h2_W, h2_b)
        return p_, f_

    p1, f1 = eval_pass(Xt)
    p2, f2 = eval_pass(Xtp)
    mse = float(sum((float(p1[i, 0]) - float(yt[i, 0])) ** 2 for i in range(M_TEST_A)) / M_TEST_A)
    p_drift = float(sum(abs(float(p1[i, 0]) - float(p2[i, 0])) for i in range(M_TEST_A)) / M_TEST_A)
    s_drift = 0.0
    for i in range(M_TEST_A):
        d2 = 0.0
        for c in range(feat_dim):
            df = float(f1[i, c]) - float(f2[i, c])
            d2 += df * df
        s_drift += math.sqrt(d2)
    s_drift /= M_TEST_A
    return [("mse", mse), ("state_drift", s_drift), ("pred_drift", p_drift), ("wnorm", _l2_c(params))]


def run_part_b(random_order: bool, steps: int = STEPS_B):
    """Bit-exact C-order mirror of run_part_b() in c/set2seq.c."""
    P = 3
    rw, rd = Rng(TOY_SEED), Rng(DATA_SEED)
    read_W = _xavier(rw, D_IN, N_H); read_b = np.zeros(N_H, dtype=np.float64)
    p_Wx = _xavier(rw, N_H, N4);     p_b = np.zeros(N4, dtype=np.float64)
    p_Wh = _xavier(rw, N_H, N4)
    d_Wx = _xavier(rw, D_IN, N4);    d_b = np.zeros(N4, dtype=np.float64)
    d_Wh = _xavier(rw, N_H, N4)
    p_b[N_H:2 * N_H] = FORGET_B;     d_b[N_H:2 * N_H] = FORGET_B
    W2 = _xavier(rw, N_H, N_H);      W1 = _xavier(rw, N_H, N_H)
    va = np.array([rw.normal() / math.sqrt(N_H) for _ in range(N_H)], dtype=np.float64)

    params = [read_W, read_b, p_Wx, p_Wh, p_b, d_Wx, d_Wh, d_b, W2, W1, va]
    m_buf = [np.zeros_like(a) for a in params]
    v_buf = [np.zeros_like(a) for a in params]
    b1p = b2p = 1.0

    for _ in range(steps):
        Xe, Xd, TGT, mask = draw_top4_batch(rd, M_BATCH, random_order=random_order)
        Mem = _linear_fwd(Xe.reshape(-1, D_IN), read_W, read_b).reshape(N_SET, M_BATCH, N_H)
        Gp, Cp, Qp, Ap, Rp = _set2set_fwd(Mem, p_Wx, p_Wh, p_b, P, 1.0)
        h0, c0 = Qp[P - 1], Cp[P - 1]
        Gd, Cd, TCd, Hd = _lstm_fwd(Xd, h0, c0, d_Wx, d_Wh, d_b)
        Mptr, U = _pointer_fwd(Hd, Mem, W2, W1, va)
        U_m = np.where(mask, MASK_NEG, U)
        _, Pr = _softmax_ce_fwd(U_m.reshape(-1, N_SET), TGT.reshape(-1))
        dU = np.where(mask, 0.0, _softmax_ce_bwd(Pr, TGT.reshape(-1)).reshape(K_SUB, M_BATCH, N_SET))

        dHd, dMem_p, dW2, dW1, dva = _pointer_bwd(Hd, Mem, W2, W1, va, Mptr, dU)
        dh0, dc0, dd_Wx, dd_Wh, dd_b = _lstm_bwd_end(Xd, h0, c0, Gd, Cd, TCd, Hd, d_Wx, d_Wh, dHd, need_h0c0=True)
        dQo = np.zeros_like(Qp); dQo[P - 1] = dh0
        dMem_s, dp_Wx, dp_Wh, dp_b = _set2set_bwd(Mem, p_Wx, p_Wh, Gp, Cp, Qp, Ap, Rp, dQo, None, dc0, 1.0)
        _, dr_W, dr_b = _linear_bwd(Xe.reshape(-1, D_IN), read_W, (dMem_p + dMem_s).reshape(-1, N_H), need_dx=False)

        grads = [dr_W, dr_b, dp_Wx, dp_Wh, dp_b, dd_Wx, dd_Wh, dd_b, dW2, dW1, dva]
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

    Xe_t, Xd_t, TGT_t, mask_t = draw_top4_batch(Rng(TEST_SEED), M_TEST_B, random_order=random_order)
    Mem_t = _linear_fwd(Xe_t.reshape(-1, D_IN), read_W, read_b).reshape(N_SET, M_TEST_B, N_H)
    _, Cp_t, Qp_t, _, _ = _set2set_fwd(Mem_t, p_Wx, p_Wh, p_b, P, 1.0)
    h0, c0 = Qp_t[P - 1], Cp_t[P - 1]
    _, _, _, Hd_t = _lstm_fwd(Xd_t, h0, c0, d_Wx, d_Wh, d_b)
    _, U_t = _pointer_fwd(Hd_t, Mem_t, W2, W1, va)
    tf_loss, _ = _softmax_ce_fwd(np.where(mask_t, MASK_NEG, U_t).reshape(-1, N_SET), TGT_t.reshape(-1))

    h_cur, c_cur = h0.copy(), c0.copy()
    x_s = np.full((1, M_TEST_B, D_IN), -1.0, dtype=np.float64)
    vis = np.zeros((M_TEST_B, N_SET), dtype=bool)
    preds = np.zeros((K_SUB, M_TEST_B), dtype=np.int64)
    for t in range(K_SUB):
        _, c_n, _, h_n = _lstm_fwd(x_s, h_cur, c_cur, d_Wx, d_Wh, d_b)
        h_cur, c_cur = h_n[0], c_n[0]
        _, u_s = _pointer_fwd(h_cur[None, :, :], Mem_t, W2, W1, va)
        best = np.where(vis, -1e300, u_s[0]).argmax(axis=1)
        preds[t] = best
        vis[np.arange(M_TEST_B), best] = True
        x_s = Xe_t[best, np.arange(M_TEST_B)][None, :, :]
    seq_exact = float((preds == TGT_t).all(axis=0).mean())
    set_exact = float(np.mean([set(preds[:, i]) == set(TGT_t[:, i]) for i in range(M_TEST_B)]))
    return [
        ("tf_loss", tf_loss), ("seq_nll", tf_loss * K_SUB),
        ("seq_exact", seq_exact), ("set_exact", set_exact), ("wnorm", _l2_c(params)),
    ]


def s2s_fingerprint():
    """Exact mirror of s2s_fingerprint() in c/set2seq.c."""
    FN, FM, FD, FP = 5, 3, 4, 3
    r = Rng(121)

    def draw_s(shape, sc):
        out = np.empty(shape, dtype=np.float64)
        flat = out.reshape(-1)
        for j in range(flat.size):
            flat[j] = sc * r.signed()
        return out

    M = draw_s((FN, FM, FD), 0.5)
    Wx = draw_s((FD, 4 * FD), 0.4)
    Wh = draw_s((FD, 4 * FD), 0.4)
    b = draw_s((4 * FD,), 0.3)
    dQo = draw_s((FP, FM, FD), 0.5)
    dRo = draw_s((FP, FM, FD), 0.5)
    dce = draw_s((FM, FD), 0.5)

    G, C, Q, A, R = _set2set_fwd(M, Wx, Wh, b, FP, 1.5)
    dM, dWx, dWh, db = _set2set_bwd(M, Wx, Wh, G, C, Q, A, R, dQo, dRo, dce, 1.5)
    return [
        ("q", _l2_c([Q])), ("r", _l2_c([R])), ("dm", _l2_c([dM])),
        ("dwx", _l2_c([dWx])), ("dwh", _l2_c([dWh])), ("db", _l2_c([db])),
    ]


# ============================================================================
# 4. Vectorized nanograd models & asset export
# ============================================================================

class SetEncoderRegressor:
    """Vectorized nanograd encoder ('rnn' | 'deepsets' | 'set2set') + 2-layer MLP head."""

    def __init__(self, kind: str = "set2set", P: int = 4, d: int = N_H, seed: int = TOY_SEED):
        assert kind in ("rnn", "deepsets", "set2set")
        self.kind, self.P, self.d = kind, P, d
        rw = Rng(seed)
        feat_dim = 2 * d if kind == "set2set" else d
        self.read = self.enc = self.proc = None
        if kind == "rnn":
            self.enc = LSTM(D_IN, d)
            xavier_normal(self.enc.Wx, rw); xavier_normal(self.enc.Wh, rw); self.enc.gate_bias(f=FORGET_B)
        elif kind == "deepsets":
            self.read = Linear(D_IN, d); xavier_normal(self.read.W, rw)
        else:
            self.read = Linear(D_IN, d); xavier_normal(self.read.W, rw)
            self.proc = Set2Set(d, process_steps=P, scale=ATTN_SCALE)
            xavier_normal(self.proc.Wx, rw); xavier_normal(self.proc.Wh, rw); self.proc.gate_bias(f=FORGET_B)
        self.h1 = Linear(feat_dim, d); xavier_normal(self.h1.W, rw)
        self.h2 = Linear(d, 1);        xavier_normal(self.h2.W, rw)

    def params(self):
        base = self.enc.params() if self.kind == "rnn" else (
            self.read.params() if self.kind == "deepsets" else self.read.params() + self.proc.params())
        return base + self.h1.params() + self.h2.params()

    def grads(self):
        base = self.enc.grads() if self.kind == "rnn" else (
            self.read.grads() if self.kind == "deepsets" else self.read.grads() + self.proc.grads())
        return base + self.h1.grads() + self.h2.grads()

    def encode(self, X):
        n, m, _ = X.shape
        self.A = None
        if self.kind == "rnn":
            self.H = self.enc.forward(X)
            return self.H[-1]
        elif self.kind == "deepsets":
            self.M = np.tanh(self.read.forward(X.reshape(-1, D_IN)).reshape(n, m, self.d))
            return self.M.mean(axis=0)
        else:
            self.M = self.read.forward(X.reshape(-1, D_IN)).reshape(n, m, self.d)
            self.Q, self.R, self.A = self.proc.forward(self.M)
            return np.concatenate([self.Q[-1], self.R[-1]], axis=-1)

    def forward(self, X, y):
        self.X = X
        self.feat = self.encode(X)
        self.h1_act = np.tanh(self.h1.forward(self.feat))
        self.pred = self.h2.forward(self.h1_act)
        self.y = y
        return float(np.mean((self.pred - y) ** 2))

    def backward(self):
        n, m, _ = self.X.shape
        dpred = 2.0 * (self.pred - self.y) / m
        dh1 = self.h2.backward(dpred)
        dfeat = self.h1.backward(dh1 * (1.0 - self.h1_act * self.h1_act))
        if self.kind == "rnn":
            dH = np.zeros_like(self.H); dH[-1] = dfeat
            self.enc.backward(dH)
        elif self.kind == "deepsets":
            dM = np.broadcast_to((dfeat / n)[None, :, :], self.M.shape)
            self.read.backward((dM * (1.0 - self.M * self.M)).reshape(-1, self.d))
        else:
            dQo = np.zeros_like(self.Q); dRo = np.zeros_like(self.R)
            dQo[-1] = dfeat[:, :self.d]; dRo[-1] = dfeat[:, self.d:]
            dM = self.proc.backward(dQo, dRo)
            self.read.backward(dM.reshape(-1, self.d))


def train_part_a(kind: str, P: int = 0, steps: int = STEPS_A, record_every: int = 25):
    net = SetEncoderRegressor(kind=kind, P=P)
    opt = Adam(lr=TOY_LR)
    rd = Rng(DATA_SEED)
    Xt, yt = draw_rel_batch(Rng(TEST_SEED), M_TEST_A)
    Xtp = Xt[DEMO_PERM]
    history = {"step": [], "mse": []}
    for step in range(1, steps + 1):
        X, y = draw_rel_batch(rd, M_BATCH)
        net.forward(X, y); net.backward()
        clip_grad_norm(net.grads(), CLIP)
        opt.step(net.params(), net.grads())
        if record_every and (step % record_every == 0 or step == steps):
            history["step"].append(step)
            history["mse"].append(net.forward(Xt, yt))

    mse = net.forward(Xt, yt)
    p1, f1, A1 = net.pred.copy(), net.feat.copy(), (net.A[:, 0, :].tolist() if net.A is not None else None)
    net.forward(Xtp, yt)
    p2, f2 = net.pred.copy(), net.feat.copy()
    s_drift = float(np.mean(np.linalg.norm(f1 - f2, axis=1)))
    p_drift = float(np.mean(np.abs(p1 - p2)))
    wnorm = float(math.sqrt(sum(float(np.sum(p * p)) for p in net.params())))
    return {
        "kind": kind, "P": P, "mse": mse, "state_drift": s_drift,
        "pred_drift": p_drift, "wnorm": wnorm, "history": history,
        "sample_attn": A1,
        "sample_x": Xt[:, 0, :].tolist(),
        "sample_f1": f1[0, :6].tolist(),
        "sample_f2": f2[0, :6].tolist(),
    }


def train_part_b(random_order: bool, steps: int = STEPS_B, record_every: int = 25):
    P = 3
    rw, rd = Rng(TOY_SEED), Rng(DATA_SEED)
    read = Linear(D_IN, N_H); xavier_normal(read.W, rw)
    proc = Set2Set(N_H, process_steps=P, scale=1.0)
    xavier_normal(proc.Wx, rw); xavier_normal(proc.Wh, rw); proc.gate_bias(f=FORGET_B)
    dec = LSTM(D_IN, N_H)
    xavier_normal(dec.Wx, rw); xavier_normal(dec.Wh, rw); dec.gate_bias(f=FORGET_B)
    ptr = PointerHead(N_H, N_H, N_H)
    xavier_normal(ptr.W2, rw); xavier_normal(ptr.W1, rw)
    ptr.va[...] = np.array([rw.normal() / math.sqrt(N_H) for _ in range(N_H)])
    loss_fn = SoftmaxCrossEntropy()
    opt = Adam(lr=TOY_LR)
    params = read.params() + proc.params() + dec.params() + ptr.params()
    Xt, Xdt, TGTt, mt = draw_top4_batch(Rng(TEST_SEED), M_TEST_B, random_order=random_order)
    history = {"step": [], "tf_loss": []}

    for step in range(1, steps + 1):
        Xe, Xd, TGT, mask = draw_top4_batch(rd, M_BATCH, random_order=random_order)
        Mem = read.forward(Xe.reshape(-1, D_IN)).reshape(N_SET, M_BATCH, N_H)
        Q, _, _ = proc.forward(Mem)
        Hd = dec.forward(Xd, h0=Q[-1], c0=proc.C[-1])
        U = ptr.forward(Hd, Mem)
        loss_fn.forward(np.where(mask, MASK_NEG, U).reshape(-1, N_SET), TGT.reshape(-1))
        dU = np.where(mask, 0.0, loss_fn.backward().reshape(K_SUB, M_BATCH, N_SET))
        dHd, dMem_p = ptr.backward(dU)
        dec.backward(dHd)
        dQo = np.zeros_like(Q); dQo[-1] = dec.dh0
        dMem_s = proc.backward(dQo, None, dc_end=dec.dc0)
        read.backward((dMem_p + dMem_s).reshape(-1, N_H))
        grads = read.grads() + proc.grads() + dec.grads() + ptr.grads()
        clip_grad_norm(grads, CLIP)
        opt.step(params, grads)
        if record_every and (step % record_every == 0 or step == steps):
            Mt = read.forward(Xt.reshape(-1, D_IN)).reshape(N_SET, M_TEST_B, N_H)
            Qt, _, _ = proc.forward(Mt)
            Hdt = dec.forward(Xdt, h0=Qt[-1], c0=proc.C[-1])
            Ut = ptr.forward(Hdt, Mt)
            tl = loss_fn.forward(np.where(mt, MASK_NEG, Ut).reshape(-1, N_SET), TGTt.reshape(-1))
            history["step"].append(step); history["tf_loss"].append(float(tl))

    Mt = read.forward(Xt.reshape(-1, D_IN)).reshape(N_SET, M_TEST_B, N_H)
    Qt, _, _ = proc.forward(Mt)
    Hdt = dec.forward(Xdt, h0=Qt[-1], c0=proc.C[-1])
    Ut = ptr.forward(Hdt, Mt)
    tf_loss = float(loss_fn.forward(np.where(mt, MASK_NEG, Ut).reshape(-1, N_SET), TGTt.reshape(-1)))

    h, c = Qt[-1].copy(), proc.C[-1].copy()
    xs = np.full((1, M_TEST_B, D_IN), -1.0)
    vis = np.zeros((M_TEST_B, N_SET), dtype=bool)
    preds = np.zeros((K_SUB, M_TEST_B), dtype=np.int64)
    for t in range(K_SUB):
        Hd1 = dec.forward(xs, h0=h, c0=c); h, c = Hd1[0], dec.C[0]
        u = np.where(vis, -1e300, ptr.forward(Hd1, Mt)[0])
        best = u.argmax(axis=1); preds[t] = best; vis[np.arange(M_TEST_B), best] = True
        xs = Xt[best, np.arange(M_TEST_B)][None, :, :]
    wnorm = float(math.sqrt(sum(float(np.sum(p * p)) for p in params)))
    return {
        "order": "random" if random_order else "canonical",
        "tf_loss": tf_loss, "seq_nll": tf_loss * K_SUB,
        "seq_exact": float((preds == TGTt).all(axis=0).mean()),
        "set_exact": float(np.mean([set(preds[:, i]) == set(TGTt[:, i]) for i in range(M_TEST_B)])),
        "wnorm": wnorm, "history": history,
    }


def export_assets(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "anim", "set2seq_assets.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part_a = {
        "rnn":      train_part_a("rnn", 0),
        "deepsets": train_part_a("deepsets", 0),
        "s2s_p1":   train_part_a("set2set", 1),
        "s2s_p2":   train_part_a("set2set", 2),
        "s2s_p4":   train_part_a("set2set", 4),
    }
    part_b = {
        "canonical": train_part_b(False),
        "random":    train_part_b(True),
        "entropy_floor_per_step": math.log(math.factorial(K_SUB)) / K_SUB,
    }
    payload = {"config": {"N": N_SET, "K": K_SUB, "H": N_H}, "part_a": part_a, "part_b": part_b}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main():
    a_rnn = dict(run_part_a("rnn", 0))
    a_ds  = dict(run_part_a("deepsets", 0))
    a_p1  = dict(run_part_a("set2set", 1))
    a_p4  = dict(run_part_a("set2set", 4))
    b_can = dict(run_part_b(False))
    b_rnd = dict(run_part_b(True))
    for lbl, d in (("rnn", a_rnn), ("deepsets", a_ds), ("s2s_p1", a_p1), ("s2s_p4", a_p4)):
        print(f"FINAL {lbl:9s} mse={d['mse']:.5f} state_drift={d['state_drift']:.2e} pred_drift={d['pred_drift']:.2e}")
    for lbl, d in (("canonical", b_can), ("random", b_rnd)):
        print(f"FINAL {lbl:9s} tf_loss={d['tf_loss']:.4f} seq_nll={d['seq_nll']:.4f} seq_exact={d['seq_exact']:.3f}")
    assert a_rnn["state_drift"] > 0.25, "Sequential RNN must break permutation invariance"
    assert a_ds["state_drift"] < 1e-13 and a_p4["state_drift"] < 1e-13, "DeepSets and Set2Set must be strictly invariant"
    assert a_p4["mse"] < a_ds["mse"] * 0.35 and a_p4["mse"] < a_p1["mse"] * 0.25, "Multi-step Set2Set must crush P=0 and P=1"
    assert b_rnd["tf_loss"] > math.log(24.0) / 4.0 and b_can["tf_loss"] < 0.15, "Random output order must hit ln(4!)/4 entropy wall"
    print("OK: all Module 12 qualitative assertions passed.")


if __name__ == "__main__":
    main()
