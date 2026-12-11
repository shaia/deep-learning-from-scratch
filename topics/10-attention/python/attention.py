"""
Module 10 - Attention: dynamic context vectors, soft alignments, and breaking
the fixed-vector bottleneck (Bahdanau, Cho & Bengio 2014; Luong et al. 2015).

The Python mirror of topics/10-attention/c/attention.c.

Retains all T encoder states {h_0..h_{T-1}} and computes a fresh dynamic
context vector at every decoder step i:
  e_{ij} = score(s_i, h_j),   alpha_{ij} = softmax_j(e_{ij}),
  c_i = sum_j alpha_{ij} h_j

Trains three twins (H = 24, V = 10, 350 Adam updates) on a non-monotonic
phrase-reordering translation task (T = 10 -> T' = 11, first 6 monotonic +
last 4 reversed, mirroring Bahdanau Fig. 3's anti-diagonal block):
  - seq2seq:  Module 09 bottleneck (no attention)  -> ~0% exact acc
  - luong:    Luong general bilinear (s Wq) . h_j  -> ~100% exact acc, 10/10 align
  - bahdanau: Bahdanau additive va^T tanh(s Wa + h Ua) -> ~100% exact acc, 10/10 align

Run directly:
    python topics/10-attention/python/attention.py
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
    BahdanauAttention,
    DotAttention,
    Linear,
    SoftmaxCrossEntropy,
    clip_grad_norm,
    xavier_normal,
)
from nanograd.rng import Rng  # noqa: E402


# ============================================================================
# 1. Constants & dataset
# ============================================================================

BOS = 0
EOS = 1
N_SYM = 8
V = 2 + N_SYM
N_H = 24
N4 = 4 * N_H
T_SRC = 10
T_DEC = T_SRC + 1
M_BATCH = 32
M_TEST = 128
TOY_SEED = 1
DATA_SEED = 2
TEST_SEED = 3
TOY_STEPS = 350
TOY_LR = 0.015
FORGET_B = 1.0
CLIP = 5.0
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-8

MODES = ("seq2seq", "luong", "bahdanau")


def make_align(src_len: int = T_SRC):
    """First (src_len - 4) monotonic, last 4 reversed (Bahdanau Fig. 3 anti-diagonal)."""
    k = min(4, src_len)
    return list(range(src_len - k)) + list(range(src_len - 1, src_len - k - 1, -1))


ALIGN = make_align(T_SRC)


def draw_batch(r: Rng, m: int, src_len: int = T_SRC):
    align = make_align(src_len)
    t_dec = src_len + 1
    X_enc = np.zeros((src_len, m, V), dtype=np.float64)
    X_dec = np.zeros((t_dec, m, V), dtype=np.float64)
    TGT = np.zeros((t_dec, m), dtype=np.int64)
    for i in range(m):
        seq = [2 + int(N_SYM * r.uniform()) for _ in range(src_len)]
        for t in range(src_len):
            X_enc[t, i, seq[t]] = 1.0
        X_dec[0, i, BOS] = 1.0
        for t, j in enumerate(align):
            ytok = 2 + ((seq[j] - 2 + 1) % N_SYM)
            TGT[t, i] = ytok
            X_dec[t + 1, i, ytok] = 1.0
        TGT[src_len, i] = EOS
    return X_enc, X_dec, TGT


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


def _lstm_bwd_end(X, h0, c0, G, C, TC, H, Wx, Wh, dH, dc_end=None,
                  need_dx=False, need_h0c0=False):
    T, m, n_in = X.shape
    n = Wh.shape[0]
    dZ = np.empty_like(G)
    dC = np.empty_like(C)
    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    db = np.zeros(4 * n, dtype=np.float64)
    dX = np.empty_like(X) if need_dx else None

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
        if need_dx:
            dX[t] = _loop_sum(np.moveaxis(dZ[t][:, None, :] * Wx[None, :, :], 2, 0),
                              np.zeros((m, n_in), dtype=np.float64))

    dh0 = dc0 = None
    if need_h0c0:
        dh0 = _loop_sum(np.moveaxis(dZ[0][:, None, :] * Wh[None, :, :], 2, 0),
                        np.zeros((m, n), dtype=np.float64))
        dc0 = dC[0] * G[0, :, n:2 * n]
    return dZ, dC, dX, dh0, dc0, dWx, dWh, db


def _linear_fwd(X, W, b=None):
    m = X.shape[0]
    acc = np.zeros((m, W.shape[1]), dtype=np.float64) if b is None else np.tile(b, (m, 1))
    return _loop_sum(X.T[:, :, None] * W[:, None, :], acc)


def _linear_bwd(X, W, dY, need_b=True):
    m, n_in = X.shape
    n_out = W.shape[1]
    dW = _loop_sum(X[:, :, None] * dY[:, None, :], np.zeros((n_in, n_out), dtype=np.float64))
    db = _loop_sum(dY, np.zeros(n_out, dtype=np.float64)) if need_b else None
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


def _dot_attn_fwd(Q, H, scale: float):
    """Exact loop-order mirror of ng_dot_attn_forward."""
    Tq, m, d = Q.shape
    Tk = H.shape[0]
    A = np.empty((Tq, m, Tk), dtype=np.float64)
    Ctx = np.empty((Tq, m, d), dtype=np.float64)
    for q in range(Tq):
        # E[i, k] = scale * sum_c Q[q, i, c] * H[k, i, c]
        E = np.empty((m, Tk), dtype=np.float64)
        for k in range(Tk):
            E[:, k] = scale * _loop_sum((Q[q] * H[k]).T, np.zeros(m, dtype=np.float64))
        mx = E.max(axis=1, keepdims=True)
        ev = _exp(E - mx).astype(np.float64)
        s = _loop_sum(ev.T, np.zeros(m, dtype=np.float64))[:, None]
        aq = ev / s
        A[q] = aq
        # Ctx[q, i, c] = sum_k aq[i, k] * H[k, i, c]
        Ctx[q] = _loop_sum(aq.T[:, :, None] * H, np.zeros((m, d), dtype=np.float64))
    return A, Ctx


def _dot_attn_bwd(Q, H, A, dCtx, scale: float):
    """Exact loop-order mirror of ng_dot_attn_backward."""
    Tq, m, d = Q.shape
    Tk = H.shape[0]
    dQ = np.zeros_like(Q)
    dH = np.zeros_like(H)
    for q in range(Tq):
        # dA[i, k] = sum_c dCtx[q, i, c] * H[k, i, c]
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


def _bahdanau_attn_fwd(Q, H, Wa, Ua, va):
    """Exact loop-order mirror of ng_bahdanau_attn_forward."""
    Tq, m, dq = Q.shape
    Tk, _, dh = H.shape
    da = va.shape[0]
    M = np.empty((Tq, Tk, m, da), dtype=np.float64)
    A = np.empty((Tq, m, Tk), dtype=np.float64)
    Ctx = np.empty((Tq, m, dh), dtype=np.float64)
    for q in range(Tq):
        E = np.empty((m, Tk), dtype=np.float64)
        q_terms = Q[q].T[:, :, None] * Wa[:, None, :]              # (dq, m, da)
        for k in range(Tk):
            h_terms = H[k].T[:, :, None] * Ua[:, None, :]          # (dh, m, da)
            Z = _loop_sum(np.concatenate([q_terms, h_terms], axis=0),
                          np.zeros((m, da), dtype=np.float64))
            tv = _ctanh(Z)
            M[q, k] = tv
            E[:, k] = _loop_sum((tv * va[None, :]).T, np.zeros(m, dtype=np.float64))
        mx = E.max(axis=1, keepdims=True)
        ev = _exp(E - mx).astype(np.float64)
        s = _loop_sum(ev.T, np.zeros(m, dtype=np.float64))[:, None]
        aq = ev / s
        A[q] = aq
        Ctx[q] = _loop_sum(aq.T[:, :, None] * H, np.zeros((m, dh), dtype=np.float64))
    return M, A, Ctx


def _bahdanau_attn_bwd(Q, H, Wa, Ua, va, M, A, dCtx):
    """Exact loop-order mirror of ng_bahdanau_attn_backward."""
    Tq, m, dq = Q.shape
    Tk, _, dh = H.shape
    da = va.shape[0]
    dQ = np.zeros_like(Q)
    dH = np.zeros_like(H)
    dWa = np.zeros_like(Wa)
    dUa = np.zeros_like(Ua)
    dva = np.zeros_like(va)

    for q in range(Tq):
        dA = np.empty((m, Tk), dtype=np.float64)
        for k in range(Tk):
            dA[:, k] = _loop_sum((dCtx[q] * H[k]).T, np.zeros(m, dtype=np.float64))
        baseline = _loop_sum((A[q] * dA).T, np.zeros(m, dtype=np.float64))
        de_ik = A[q] * (dA - baseline[:, None])                   # (m, Tk)
        tv_ik = np.transpose(M[q], (1, 0, 2))                     # (m, Tk, da)
        dz_ik = (de_ik[:, :, None] * va[None, None, :]) * (1.0 - tv_ik * tv_ik)
        for k in range(Tk):
            dz_k = dz_ik[:, k, :]                                 # (m, da)
            dH[k] = dH[k] + A[q, :, k:k + 1] * dCtx[q]
            dQ[q] = _loop_sum(dz_k.T[:, :, None] * Wa.T[:, None, :], dQ[q])
            dH[k] = _loop_sum(dz_k.T[:, :, None] * Ua.T[:, None, :], dH[k])
        # Parameter sums match C's exact (i, k) accumulation order:
        dva = _loop_sum((de_ik[:, :, None] * tv_ik).reshape(m * Tk, da), dva)
        q_ik = np.broadcast_to(Q[q][:, None, :, None], (m, Tk, dq, 1))
        dWa = _loop_sum((q_ik * dz_ik[:, :, None, :]).reshape(m * Tk, dq, da), dWa)
        h_ik = np.transpose(H, (1, 0, 2))
        dUa = _loop_sum((h_ik[:, :, :, None] * dz_ik[:, :, None, :]).reshape(m * Tk, dh, da), dUa)
    return dQ, dH, dWa, dUa, dva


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
# 3. Agreement path: run_toy() and attn_fingerprint()
# ============================================================================

def run_toy(mode: str, steps: int = TOY_STEPS):
    """Bit-exact C-order mirror of c/attention.c."""
    assert mode in MODES
    rw = Rng(TOY_SEED)
    enc_Wx = _xavier(rw, V, N4);   enc_b = np.zeros(N4, dtype=np.float64)
    enc_Wh = _xavier(rw, N_H, N4)
    dec_Wx = _xavier(rw, V, N4);   dec_b = np.zeros(N4, dtype=np.float64)
    dec_Wh = _xavier(rw, N_H, N4)
    enc_b[N_H:2 * N_H] = FORGET_B
    dec_b[N_H:2 * N_H] = FORGET_B

    Wq = Wa = Ua = va = None
    if mode == "seq2seq":
        Why = _xavier(rw, N_H, V); by = np.zeros(V, dtype=np.float64)
        params = [enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, Why, by]
    elif mode == "luong":
        Wq = _xavier(rw, N_H, N_H)
        Why = _xavier(rw, 2 * N_H, V); by = np.zeros(V, dtype=np.float64)
        params = [enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, Wq, Why, by]
    else:
        Wa = _xavier(rw, N_H, N_H)
        Ua = _xavier(rw, N_H, N_H)
        va = np.array([rw.normal() * (1.0 / math.sqrt(N_H)) for _ in range(N_H)], dtype=np.float64)
        Why = _xavier(rw, 2 * N_H, V); by = np.zeros(V, dtype=np.float64)
        params = [enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, Wa, Ua, va, Why, by]

    m_buf = [np.zeros_like(a) for a in params]
    v_buf = [np.zeros_like(a) for a in params]
    b1p = 1.0
    b2p = 1.0
    rd = Rng(DATA_SEED)

    for _ in range(steps):
        Xe, Xd, TGT = draw_batch(rd, M_BATCH)
        Ge, Ce, TCe, He = _lstm_fwd(Xe, None, None, enc_Wx, enc_Wh, enc_b)
        hT, cT = He[T_SRC - 1], Ce[T_SRC - 1]
        Gd, Cd, TCd, Hd = _lstm_fwd(Xd, hT, cT, dec_Wx, dec_Wh, dec_b)

        if mode == "seq2seq":
            logits = _linear_fwd(Hd.reshape(-1, N_H), Why, by)
        elif mode == "luong":
            Q = _linear_fwd(Hd.reshape(-1, N_H), Wq).reshape(T_DEC, M_BATCH, N_H)
            A, Ctx = _dot_attn_fwd(Q, He, 1.0)
            CAT = np.concatenate([Hd, Ctx], axis=-1)
            logits = _linear_fwd(CAT.reshape(-1, 2 * N_H), Why, by)
        else:
            M_bah, A, Ctx = _bahdanau_attn_fwd(Hd, He, Wa, Ua, va)
            CAT = np.concatenate([Hd, Ctx], axis=-1)
            logits = _linear_fwd(CAT.reshape(-1, 2 * N_H), Why, by)

        _, P = _softmax_ce_fwd(logits, TGT.reshape(-1))
        dlogits = _softmax_ce_bwd(P, TGT.reshape(-1))

        if mode == "seq2seq":
            dHd, dWhy, dby = _linear_bwd(Hd.reshape(-1, N_H), Why, dlogits)
            dHd = dHd.reshape(T_DEC, M_BATCH, N_H)
            dHe = np.zeros_like(He)
            extra_grads = []
        elif mode == "luong":
            dCAT, dWhy, dby = _linear_bwd(CAT.reshape(-1, 2 * N_H), Why, dlogits)
            dCAT = dCAT.reshape(T_DEC, M_BATCH, 2 * N_H)
            dQ, dHe = _dot_attn_bwd(Q, He, A, dCAT[:, :, N_H:], 1.0)
            dHd_q, dWq, _ = _linear_bwd(Hd.reshape(-1, N_H), Wq, dQ.reshape(-1, N_H), need_b=False)
            dHd = dCAT[:, :, :N_H] + dHd_q.reshape(T_DEC, M_BATCH, N_H)
            extra_grads = [dWq]
        else:
            dCAT, dWhy, dby = _linear_bwd(CAT.reshape(-1, 2 * N_H), Why, dlogits)
            dCAT = dCAT.reshape(T_DEC, M_BATCH, 2 * N_H)
            dQ, dHe, dWa, dUa, dva = _bahdanau_attn_bwd(Hd, He, Wa, Ua, va, M_bah, A, dCAT[:, :, N_H:])
            dHd = dCAT[:, :, :N_H] + dQ
            extra_grads = [dWa, dUa, dva]

        _, _, _, dh0, dc0, ddec_Wx, ddec_Wh, ddec_b = _lstm_bwd_end(
            Xd, hT, cT, Gd, Cd, TCd, Hd, dec_Wx, dec_Wh, dHd, need_dx=False, need_h0c0=True,
        )
        dHe[T_SRC - 1] = dHe[T_SRC - 1] + dh0
        _, _, _, _, _, denc_Wx, denc_Wh, denc_b = _lstm_bwd_end(
            Xe, None, None, Ge, Ce, TCe, He, enc_Wx, enc_Wh, dHe, dc_end=dc0,
        )
        grads = [denc_Wx, denc_Wh, denc_b, ddec_Wx, ddec_Wh, ddec_b] + extra_grads + [dWhy, dby]
        gnorm = _l2_c(grads)
        if gnorm > CLIP:
            scale = CLIP / gnorm
            grads = [g * scale for g in grads]

        b1p *= ADAM_B1
        b2p *= ADAM_B2
        b1c = 1.0 - b1p
        b2c = 1.0 - b2p
        for idx, (param, g) in enumerate(zip(params, grads)):
            m_buf[idx] = ADAM_B1 * m_buf[idx] + (1.0 - ADAM_B1) * g
            v_buf[idx] = ADAM_B2 * v_buf[idx] + (1.0 - ADAM_B2) * (g * g)
            param -= TOY_LR * (m_buf[idx] / b1c) / (_sqrt(v_buf[idx] / b2c).astype(np.float64) + ADAM_EPS)

    # Evaluate on M_TEST
    Xe_t, Xd_t, TGT_t = draw_batch(Rng(TEST_SEED), M_TEST)
    _, Ce_t, _, He_t = _lstm_fwd(Xe_t, None, None, enc_Wx, enc_Wh, enc_b)
    hT, cT = He_t[T_SRC - 1], Ce_t[T_SRC - 1]
    _, _, _, Hd_t = _lstm_fwd(Xd_t, hT, cT, dec_Wx, dec_Wh, dec_b)

    align_acc = 0.0
    mean_ent = 0.0
    if mode == "seq2seq":
        logits_t = _linear_fwd(Hd_t.reshape(-1, N_H), Why, by)
    else:
        if mode == "luong":
            Q_t = _linear_fwd(Hd_t.reshape(-1, N_H), Wq).reshape(T_DEC, M_TEST, N_H)
            A_t, Ctx_t = _dot_attn_fwd(Q_t, He_t, 1.0)
        else:
            _, A_t, Ctx_t = _bahdanau_attn_fwd(Hd_t, He_t, Wa, Ua, va)
        logits_t = _linear_fwd(np.concatenate([Hd_t, Ctx_t], axis=-1).reshape(-1, 2 * N_H), Why, by)
        hit = 0
        ent_sum = 0.0
        for t in range(T_SRC):
            col_avg = A_t[t].sum(axis=0)
            if int(col_avg.argmax()) == ALIGN[t]:
                hit += 1
            for i in range(M_TEST):
                for k in range(T_SRC):
                    av = float(A_t[t, i, k])
                    if av > 1e-12:
                        ent_sum += -av * math.log(av)
        align_acc = hit / T_SRC
        mean_ent = ent_sum / (T_SRC * M_TEST)
    tf_loss, _ = _softmax_ce_fwd(logits_t, TGT_t.reshape(-1))

    # Greedy autoregressive decoding
    h_cur, c_cur = hT.copy(), cT.copy()
    tok = np.full(M_TEST, BOS, dtype=np.int64)
    preds = np.zeros((T_DEC, M_TEST), dtype=np.int64)
    for t in range(T_DEC):
        x_step = np.zeros((1, M_TEST, V), dtype=np.float64)
        x_step[0, np.arange(M_TEST), tok] = 1.0
        _, c_n, _, h_n = _lstm_fwd(x_step, h_cur, c_cur, dec_Wx, dec_Wh, dec_b)
        h_cur, c_cur = h_n[0], c_n[0]
        if mode == "seq2seq":
            log_s = _linear_fwd(h_cur, Why, by)
        elif mode == "luong":
            q_s = _linear_fwd(h_cur, Wq).reshape(1, M_TEST, N_H)
            _, ctx_s = _dot_attn_fwd(q_s, He_t, 1.0)
            log_s = _linear_fwd(np.concatenate([h_cur, ctx_s[0]], axis=-1), Why, by)
        else:
            _, _, ctx_s = _bahdanau_attn_fwd(h_cur[None, :, :], He_t, Wa, Ua, va)
            log_s = _linear_fwd(np.concatenate([h_cur, ctx_s[0]], axis=-1), Why, by)
        tok = log_s.argmax(axis=1)
        preds[t] = tok
    ar_tok = float((preds == TGT_t).mean())
    ar_exact = float((preds == TGT_t).all(axis=0).mean())

    return [
        ("tf_loss", tf_loss), ("ar_tok", ar_tok), ("ar_exact", ar_exact),
        ("align_acc", align_acc), ("entropy", mean_ent), ("wnorm", _l2_c(params)),
    ]


def attn_fingerprint():
    """Exact mirror of attn_fingerprint() in c/attention.c."""
    FQ, FK, FM, FD, FA = 4, 5, 3, 6, 5
    r = Rng(101)

    def draw_signed(shape, scale):
        out = np.empty(shape, dtype=np.float64)
        flat = out.reshape(-1)
        for j in range(flat.size):
            flat[j] = scale * r.signed()
        return out

    Q = draw_signed((FQ, FM, FD), 0.5)
    H = draw_signed((FK, FM, FD), 0.5)
    dCtx = draw_signed((FQ, FM, FD), 0.5)
    Wa = draw_signed((FD, FA), 0.4)
    Ua = draw_signed((FD, FA), 0.4)
    va = draw_signed((FA,), 0.4)

    sc = 1.0 / math.sqrt(FD)
    A1, Ctx1 = _dot_attn_fwd(Q, H, sc)
    dQ1, dH1 = _dot_attn_bwd(Q, H, A1, dCtx, sc)

    M, A2, Ctx2 = _bahdanau_attn_fwd(Q, H, Wa, Ua, va)
    dQ2, dH2, dWa, dUa, dva = _bahdanau_attn_bwd(Q, H, Wa, Ua, va, M, A2, dCtx)

    return [
        ("dot_ctx", _l2_c([Ctx1])), ("dot_dq", _l2_c([dQ1])), ("dot_dh", _l2_c([dH1])),
        ("bah_ctx", _l2_c([Ctx2])), ("bah_dq", _l2_c([dQ2])), ("bah_dh", _l2_c([dH2])),
        ("bah_dwa", _l2_c([dWa])),  ("bah_dua", _l2_c([dUa])), ("bah_dva", _l2_c([dva])),
    ]


# ============================================================================
# 4. Vectorized nanograd AttnSeq2Seq & BiLSTM encoder demo
# ============================================================================

class AttnSeq2Seq:
    """Vectorized nanograd Seq2Seq with mode in ('seq2seq', 'luong', 'bahdanau')."""

    def __init__(self, mode: str = "bahdanau", vocab: int = V, hidden: int = N_H,
                 seed: int = TOY_SEED, forget_b: float = FORGET_B):
        assert mode in MODES
        self.mode = mode
        self.vocab = vocab
        self.hidden = hidden
        rw = Rng(seed)
        self.enc = LSTM(vocab, hidden)
        self.dec = LSTM(vocab, hidden)
        for layer in (self.enc, self.dec):
            xavier_normal(layer.Wx, rw)
            xavier_normal(layer.Wh, rw)
            layer.gate_bias(f=forget_b)
        self.proj = None
        self.attn = None
        if mode == "seq2seq":
            self.head = Linear(hidden, vocab)
        elif mode == "luong":
            self.proj = Linear(hidden, hidden, bias=False)
            xavier_normal(self.proj.W, rw)
            self.attn = DotAttention(scale=1.0)
            self.head = Linear(2 * hidden, vocab)
        else:
            self.attn = BahdanauAttention(hidden, hidden, hidden)
            xavier_normal(self.attn.Wa, rw)
            xavier_normal(self.attn.Ua, rw)
            self.attn.va[...] = np.array([rw.normal() * (1.0 / math.sqrt(hidden)) for _ in range(hidden)])
            self.head = Linear(2 * hidden, vocab)
        xavier_normal(self.head.W, rw)
        self.loss_fn = SoftmaxCrossEntropy()

    def params(self):
        extra = self.proj.params() if self.proj else (self.attn.params() if self.attn else [])
        return self.enc.params() + self.dec.params() + extra + self.head.params()

    def grads(self):
        extra = self.proj.grads() if self.proj else (self.attn.grads() if self.attn else [])
        return self.enc.grads() + self.dec.grads() + extra + self.head.grads()

    def forward(self, X_enc, X_dec, TGT):
        H = self.hidden
        self.He = self.enc.forward(X_enc)
        self.Hd = self.dec.forward(X_dec, h0=self.He[-1], c0=self.enc.C[-1])
        self.A = None
        if self.mode == "seq2seq":
            logits = self.head.forward(self.Hd.reshape(-1, H))
        elif self.mode == "luong":
            t_dec, m, _ = self.Hd.shape
            Q = self.proj.forward(self.Hd.reshape(-1, H)).reshape(t_dec, m, H)
            Ctx, self.A = self.attn.forward(Q, self.He)
            logits = self.head.forward(np.concatenate([self.Hd, Ctx], axis=-1).reshape(-1, 2 * H))
        else:
            Ctx, self.A = self.attn.forward(self.Hd, self.He)
            logits = self.head.forward(np.concatenate([self.Hd, Ctx], axis=-1).reshape(-1, 2 * H))
        return self.loss_fn.forward(logits, TGT.reshape(-1))

    def backward(self, X_enc, X_dec):
        t_dec, m, _ = X_dec.shape
        H = self.hidden
        dlogits = self.loss_fn.backward()
        if self.mode == "seq2seq":
            dHd = self.head.backward(dlogits).reshape(t_dec, m, H)
            dHe = np.zeros_like(self.He)
        elif self.mode == "luong":
            dcat = self.head.backward(dlogits).reshape(t_dec, m, 2 * H)
            dQ, dHe = self.attn.backward(dcat[:, :, H:])
            dHd_q = self.proj.backward(dQ.reshape(-1, H)).reshape(t_dec, m, H)
            dHd = dcat[:, :, :H] + dHd_q
        else:
            dcat = self.head.backward(dlogits).reshape(t_dec, m, 2 * H)
            dQ, dHe = self.attn.backward(dcat[:, :, H:])
            dHd = dcat[:, :, :H] + dQ
        self.dec.backward(dHd)
        dHe[-1] = dHe[-1] + self.dec.dh0
        self.enc.backward(dHe, dc_end=self.dec.dc0)

    def greedy_decode(self, X_enc, max_steps: int):
        _, m, _ = X_enc.shape
        H = self.hidden
        He = self.enc.forward(X_enc)
        h, c = He[-1], self.enc.C[-1]
        tok = np.full(m, BOS, dtype=np.int64)
        preds = np.zeros((max_steps, m), dtype=np.int64)
        for t in range(max_steps):
            x = np.zeros((1, m, self.vocab), dtype=np.float64)
            x[0, np.arange(m), tok] = 1.0
            Hd1 = self.dec.forward(x, h0=h, c0=c)
            h, c = Hd1[0], self.dec.C[0]
            if self.mode == "seq2seq":
                logits = self.head.forward(h)
            elif self.mode == "luong":
                Q1 = self.proj.forward(h).reshape(1, m, H)
                Ctx1, _ = self.attn.forward(Q1, He)
                logits = self.head.forward(np.concatenate([h, Ctx1[0]], axis=-1))
            else:
                Ctx1, _ = self.attn.forward(Hd1, He)
                logits = self.head.forward(np.concatenate([h, Ctx1[0]], axis=-1))
            tok = logits.argmax(axis=1)
            preds[t] = tok
        return preds


def train_attn(mode: str = "bahdanau", src_len: int = T_SRC, hidden: int = N_H,
               steps: int = TOY_STEPS, lr: float = TOY_LR, record_every: int = 25):
    t_dec = src_len + 1
    align = make_align(src_len)
    net = AttnSeq2Seq(mode=mode, vocab=V, hidden=hidden)
    opt = Adam(lr=lr)
    rd = Rng(DATA_SEED)
    Xe_t, Xd_t, TGT_t = draw_batch(Rng(TEST_SEED), M_TEST, src_len=src_len)
    history = {"step": [], "tf_loss": [], "ar_exact": []}

    for step in range(1, steps + 1):
        Xe, Xd, TGT = draw_batch(rd, M_BATCH, src_len=src_len)
        net.forward(Xe, Xd, TGT)
        net.backward(Xe, Xd)
        clip_grad_norm(net.grads(), CLIP)
        opt.step(net.params(), net.grads())
        if record_every and (step % record_every == 0 or step == steps):
            tl = net.forward(Xe_t, Xd_t, TGT_t)
            pr = net.greedy_decode(Xe_t, t_dec)
            history["step"].append(step)
            history["tf_loss"].append(float(tl))
            history["ar_exact"].append(float((pr == TGT_t).all(axis=0).mean()))

    tf_loss = net.forward(Xe_t, Xd_t, TGT_t)
    A_mean = None
    align_acc = 0.0
    mean_ent = 0.0
    if net.A is not None:
        A_src = net.A[:src_len]                                   # (T, M_TEST, T)
        A_mean = A_src.mean(axis=1)                               # (T, T)
        align_acc = float(np.mean(A_mean.argmax(axis=1) == np.array(align)))
        nz = np.where(A_src > 1e-12, -A_src * np.log(np.maximum(A_src, 1e-12)), 0.0)
        mean_ent = float(nz.sum(axis=-1).mean())
    preds = net.greedy_decode(Xe_t, t_dec)
    ar_tok = float((preds == TGT_t).mean())
    ar_exact = float((preds == TGT_t).all(axis=0).mean())
    wnorm = float(math.sqrt(sum(float(np.sum(p * p)) for p in net.params())))
    return {
        "mode": mode, "src_len": src_len, "hidden": hidden,
        "tf_loss": float(tf_loss), "ar_tok": ar_tok, "ar_exact": ar_exact,
        "align_acc": align_acc, "entropy": mean_ent, "wnorm": wnorm,
        "heatmap": A_mean.tolist() if A_mean is not None else None,
        "history": history,
    }


def length_sweep(lengths=(6, 8, 10, 12, 16), hidden: int = N_H, steps: int = TOY_STEPS):
    """Compare plain Seq2Seq collapsing vs Bahdanau attention staying ~100% across T."""
    out = {"lengths": list(lengths), "seq2seq": [], "bahdanau": []}
    for mode in ("seq2seq", "bahdanau"):
        for L in lengths:
            r = train_attn(mode=mode, src_len=L, hidden=hidden, steps=steps, record_every=0)
            out[mode].append({"src_len": L, "tf_loss": r["tf_loss"],
                              "ar_tok": r["ar_tok"], "ar_exact": r["ar_exact"],
                              "align_acc": r["align_acc"]})
    return out


def export_assets(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "anim", "attention_assets.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    twins = {m: train_attn(mode=m, steps=TOY_STEPS, record_every=25) for m in MODES}
    payload = {
        "config": {"V": V, "H": N_H, "T": T_SRC, "STEPS": TOY_STEPS, "ALIGN": ALIGN},
        "twins": twins,
        "sweep": length_sweep(),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main():
    res = {}
    for mode in MODES:
        fp = dict(run_toy(mode))
        res[mode] = fp
        print(
            f"FINAL {mode:8s} "
            f"tf_loss={fp['tf_loss']:.4f} ar_tok={fp['ar_tok']:.3f} "
            f"ar_exact={fp['ar_exact']:.3f} align_acc={fp['align_acc']:.2f} "
            f"entropy={fp['entropy']:.3f}"
        )
    assert res["seq2seq"]["ar_exact"] <= 0.10, "Plain Seq2Seq should hit the fixed-vector bottleneck at T=10, H=24"
    assert res["luong"]["ar_exact"] >= 0.95 and res["luong"]["align_acc"] == 1.0, "Luong must solve reordering & alignment"
    assert res["bahdanau"]["ar_exact"] >= 0.95 and res["bahdanau"]["align_acc"] == 1.0, "Bahdanau must solve reordering & alignment"
    print("OK: all Module 10 qualitative assertions passed.")


if __name__ == "__main__":
    main()
