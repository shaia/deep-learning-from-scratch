"""
Module 08 - RNN Regularization: dropout on non-recurrent connections only.

The Python mirror of topics/08-rnn-regularization/c/rnn_reg.c.

Why did AlexNet's dropout ruin recurrent neural networks? Unroll a stacked LSTM
through depth (layers l = 1..L) and time (t = 1..T):

  - Vertical (non-recurrent) arrows carry activations up between layers.
  - Horizontal (recurrent) arrows carry memory forward through time.

Sampling a fresh dropout mask on the horizontal arrows at every step punches a
new random hole in the memory buffer every tick, so a stored coordinate
survives dt steps with probability (1 - p)^dt -> 0 while inverted-dropout
variance explodes as (1 - p)^(-dt) - 1. Zaremba, Sutskever & Vinyals (2014)
apply dropout ONLY to the vertical arrows, leaving the horizontal recurrent
highway 100% clean. Gal & Ghahramani (2016) regularise the recurrent weights
too by locking ONE mask per sequence across all T steps, holding survival flat
at (1 - p).

nanograd gains `LockedDropout` (`ng_locked_dropout_{forward,backward}`) and
optional recurrent masks `mh`, `mc` on `LSTM` (`ng_lstm_drop_{forward,backward}`)
in both languages.

Four kinds of code live here:

  1. run_toy() -- the bit-exact *agreement* path on the bracket-agreement
     grammar: 2-layer stacked LSTM (L = 2, H = 24), vocab V = 12, sequence
     length T = 11, small training corpus M_TRAIN = 48 (invites overfitting),
     held-out M_VAL = 128. Four twins from the SAME initial weights:
       none        (p = 0.00): memorises train (PPL ~1.38), overfits val (~7.06)
       naive       (p = 0.50): fresh masks on vertical + horizontal h, c -> 0% recall
       zaremba     (p = 0.50): vertical dropout only -> val PPL ~2.67, ~98% recall
       variational (p = 0.35): time-locked vertical + horizontal h -> val PPL ~2.64
     Uses vectorized `_loop_sum` (ascending inner-axis accumulation, as in
     Modules 06-07) and the C library's `math.exp`/`math.tanh`, so C and Python
     agree to ~1e-15 (inside the 1e-9 gate).

  2. reg_fingerprint() -- pins `ng_locked_dropout_*` and `ng_lstm_drop_*` on
     fixed LCG-drawn tensors across C and Python.

  3. Vectorized `nanograd` helpers (`StackedLSTMReg`, `train_stacked`,
     `dropout_sweep`, `survival_experiment`) for the notebook's sweeps & plots.

  4. export_assets() -- writes anim/rnn_reg_assets.json for the Manim scene.

Run directly:
    python topics/08-rnn-regularization/python/rnn_reg.py

Reference: docs/references/papers.md (Module 08) -- Zaremba, Sutskever &
Vinyals (2014), "Recurrent Neural Network Regularization"; Gal & Ghahramani
(2016), "A Theoretically Grounded Application of Dropout in RNNs".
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
    Dropout,
    Linear,
    LockedDropout,
    SoftmaxCrossEntropy,
    clip_grad_norm,
    xavier_normal,
)
from nanograd.rng import Rng  # noqa: E402


# ============================================================================
# 1. Constants & dataset (shared between C-order and vectorized paths)
# ============================================================================

V = 12             # 0..3 open tags, 4..7 inner tokens, 8..11 close tags
N_H = 24           # hidden units per LSTM layer
N4 = 4 * N_H
T_TOY = 11         # 10 steps between opening tag (t=0) and closing target (t=10)
M_TRAIN = 48       # small training corpus (invites memorization)
M_VAL = 128        # held-out validation sequences
TOY_SEED = 1
DATA_SEED = 2
TEST_SEED = 3
DROP_SEED = 4
TOY_STEPS = 320
TOY_LR = 0.015
FORGET_B = 3.0
CLIP = 5.0
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-8

TWINS = ("none", "naive", "zaremba", "variational")
TWIN_P = {"none": 0.0, "naive": 0.50, "zaremba": 0.50, "variational": 0.35}


def make_dataset(seed: int, m: int, T: int = T_TOY):
    """Bracket-agreement grammar: x[0] is an open tag (0..3), x[1..T-1] follow
    a noisy 4-symbol Markov chain (4..7), y[t] = x[t+1] for t < T-1, and
    y[T-1] = 8 + open_tag (matching close tag)."""
    r = Rng(seed)
    X = np.zeros((T, m, V), dtype=np.float64)
    Y = np.zeros((T, m), dtype=np.int64)
    for i in range(m):
        tag = int(4.0 * r.uniform())
        X[0, i, tag] = 1.0
        cur = 4 + ((tag + int(2.0 * r.uniform())) % 4)
        for t in range(1, T):
            X[t, i, cur] = 1.0
            Y[t - 1, i] = cur
            u = r.uniform()
            if u < 0.55:
                cur = 4 + ((cur - 4 + 1) % 4)
            elif u < 0.80:
                cur = 4 + ((cur - 4 + 2) % 4)
            else:
                cur = 4 + int(4.0 * r.uniform())
        Y[T - 1, i] = 8 + tag
    return X, Y


# ============================================================================
# 2. C-order vectorized primitives (0-ULP mirror of lib/c/nanograd/*.c)
# ============================================================================

_exp = np.frompyfunc(math.exp, 1, 1)
_tanh = np.frompyfunc(math.tanh, 1, 1)
_log = np.frompyfunc(math.log, 1, 1)
_sqrt = np.frompyfunc(math.sqrt, 1, 1)


def _loop_sum(terms, acc):
    """Accumulate `terms` along axis 0 onto `acc` in ascending order (exact C
    for-loop associativity, vectorized in C across all remaining axes)."""
    out = acc.copy()
    for row in terms:
        out = out + row
    return out


def _csigmoid(Z):
    E = _exp(-np.abs(Z)).astype(np.float64)
    return np.where(Z >= 0.0, 1.0 / (1.0 + E), E / (1.0 + E))


def _ctanh(Z):
    return _tanh(Z).astype(np.float64)


def _draw_mask(shape, p: float, r: Rng):
    keep = 1.0 - p
    scale = 1.0 / keep
    return np.where(r.random(shape) < keep, scale, 0.0)


def _lstm_drop_fwd(X, h0, c0, Wx, Wh, b, Mh, Mc):
    """Bit-exact loop-order mirror of ng_lstm_drop_forward in lstm.c."""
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
            hp_eff = hp if Mh is None else hp * Mh[t]
            terms = np.concatenate([terms, hp_eff.T[:, :, None] * Wh[:, None, :]])
        Z = _loop_sum(terms, np.tile(b, (m, 1)))
        G[t, :, :2 * n] = _csigmoid(Z[:, :2 * n])
        G[t, :, 2 * n:3 * n] = _ctanh(Z[:, 2 * n:3 * n])
        G[t, :, 3 * n:] = _csigmoid(Z[:, 3 * n:])
        i, f, g, o = G[t, :, :n], G[t, :, n:2 * n], G[t, :, 2 * n:3 * n], G[t, :, 3 * n:]
        cp = C[t - 1] if t > 0 else c0
        if cp is None:
            C[t] = i * g
        else:
            cp_eff = cp if Mc is None else cp * Mc[t]
            C[t] = f * cp_eff + i * g
        TC[t] = _ctanh(C[t])
        H[t] = o * TC[t]
    return G, C, TC, H


def _lstm_drop_bwd(X, h0, c0, G, C, TC, H, Wx, Wh, Mh, Mc, dH,
                   need_dx=True, need_h0c0=False):
    """Bit-exact loop-order mirror of ng_lstm_drop_backward in lstm.c."""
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
            prod = np.moveaxis(dZ[t + 1][:, None, :] * Wh[None, :, :], 2, 0)
            if Mh is not None:
                dh_rec = _loop_sum(prod, np.zeros((m, n), dtype=np.float64))
                dh = dH[t] + dh_rec * Mh[t + 1]
            else:
                dh = _loop_sum(prod, dH[t])
        else:
            dh = dH[t]
        i, f, g, o = G[t, :, :n], G[t, :, n:2 * n], G[t, :, 2 * n:3 * n], G[t, :, 3 * n:]
        dc = dh * o * (1.0 - TC[t] * TC[t])
        if flows:
            dc_rec = dC[t + 1] * G[t + 1, :, n:2 * n]
            if Mc is not None:
                dc_rec = dc_rec * Mc[t + 1]
            dc = dc + dc_rec
        dC[t] = dc
        cp = C[t - 1] if t > 0 else c0
        if cp is None:
            cpv = np.zeros((m, n), dtype=np.float64)
        else:
            cpv = cp if Mc is None else cp * Mc[t]
        dZ[t, :, :n] = dc * g * (i * (1.0 - i))
        dZ[t, :, n:2 * n] = dc * cpv * (f * (1.0 - f))
        dZ[t, :, 2 * n:3 * n] = dc * i * (1.0 - g * g)
        dZ[t, :, 3 * n:] = dh * TC[t] * (o * (1.0 - o))

        dWx = _loop_sum(X[t][:, :, None] * dZ[t][:, None, :], dWx)
        hp = H[t - 1] if t > 0 else h0
        if hp is not None:
            hp_eff = hp if Mh is None else hp * Mh[t]
            dWh = _loop_sum(hp_eff[:, :, None] * dZ[t][:, None, :], dWh)
        db = _loop_sum(dZ[t], db)
        if need_dx:
            dX[t] = _loop_sum(np.moveaxis(dZ[t][:, None, :] * Wx[None, :, :], 2, 0),
                              np.zeros((m, n_in), dtype=np.float64))

    dh0 = dc0 = None
    if need_h0c0:
        dh0 = _loop_sum(np.moveaxis(dZ[0][:, None, :] * Wh[None, :, :], 2, 0),
                        np.zeros((m, n), dtype=np.float64))
        if Mh is not None:
            dh0 = dh0 * Mh[0]
        dc0 = dC[0] * G[0, :, n:2 * n]
        if Mc is not None:
            dc0 = dc0 * Mc[0]
    return dZ, dC, dX, dh0, dc0, dWx, dWh, db


def _linear_fwd(X, W, b):
    """ng_linear_forward in ascending k order."""
    m = X.shape[0]
    return _loop_sum(X.T[:, :, None] * W[:, None, :], np.tile(b, (m, 1)))


def _linear_bwd(X, W, dY):
    """ng_linear_backward in ascending i / o order."""
    m, n_in = X.shape
    n_out = W.shape[1]
    dW = _loop_sum(X[:, :, None] * dY[:, None, :], np.zeros((n_in, n_out), dtype=np.float64))
    db = _loop_sum(dY, np.zeros(n_out, dtype=np.float64))
    dX = _loop_sum(np.moveaxis(dY[:, None, :] * W[None, :, :], 2, 0),
                   np.zeros((m, n_in), dtype=np.float64))
    return dX, dW, db


def _softmax_ce_fwd(logits, Y):
    """ng_softmax_ce_forward with C math.exp and math.log."""
    m, k = logits.shape
    mx = logits.max(axis=1, keepdims=True)
    E = _exp(logits - mx).astype(np.float64)
    s = _loop_sum(E.T, np.zeros(m, dtype=np.float64))[:, None]
    P = E / s
    probs = P[np.arange(m), Y]
    losses = -_log(probs + 1e-12).astype(np.float64)
    total = float(_loop_sum(losses, np.array(0.0)))
    return total / m, P


def _softmax_ce_bwd(P, Y):
    m, k = P.shape
    dlogits = P.copy()
    dlogits[np.arange(m), Y] -= 1.0
    return dlogits / m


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
# 3. Bit-exact agreement path: run_toy() and reg_fingerprint()
# ============================================================================

class ToyStackedLSTM:
    """Bit-exact C-order mirror of c/rnn_reg.c."""

    def __init__(self, twin: str):
        assert twin in TWINS
        self.twin = twin
        self.p = TWIN_P[twin]
        rw = Rng(TOY_SEED)
        self.Wx1 = _xavier(rw, V, N4);   self.b1 = np.zeros(N4, dtype=np.float64)
        self.Wh1 = _xavier(rw, N_H, N4)
        self.Wx2 = _xavier(rw, N_H, N4); self.b2 = np.zeros(N4, dtype=np.float64)
        self.Wh2 = _xavier(rw, N_H, N4)
        self.Why = _xavier(rw, N_H, V);  self.by = np.zeros(V, dtype=np.float64)
        self.b1[N_H:2 * N_H] = FORGET_B
        self.b2[N_H:2 * N_H] = FORGET_B
        self.params = [self.Wx1, self.Wh1, self.b1, self.Wx2, self.Wh2, self.b2, self.Why, self.by]
        self.m_buf = [np.zeros_like(a) for a in self.params]
        self.v_buf = [np.zeros_like(a) for a in self.params]
        self.b1p = 1.0
        self.b2p = 1.0
        self.rd = Rng(DROP_SEED)

    def forward_eval(self, X, Y):
        T, m, _ = X.shape
        _, _, _, H1 = _lstm_drop_fwd(X, None, None, self.Wx1, self.Wh1, self.b1, None, None)
        _, _, _, H2 = _lstm_drop_fwd(H1, None, None, self.Wx2, self.Wh2, self.b2, None, None)
        logits = _linear_fwd(H2.reshape(-1, N_H), self.Why, self.by)
        loss, P = _softmax_ce_fwd(logits, Y.reshape(-1))
        P_last = P.reshape(T, m, V)[T - 1]
        acc = float((P_last.argmax(axis=1) == Y[T - 1]).mean())
        return loss, acc

    def step(self, X, Y):
        T, m, _ = X.shape
        twin, p, rd = self.twin, self.p, self.rd
        mh1 = mc1 = mh2 = mc2 = None
        if twin == "naive":
            mh1 = _draw_mask((T, m, N_H), p, rd)
            mc1 = _draw_mask((T, m, N_H), p, rd)
        elif twin == "variational":
            mh1 = np.broadcast_to(_draw_mask((m, N_H), p, rd)[None, ...], (T, m, N_H))

        G1, C1, TC1, H1 = _lstm_drop_fwd(X, None, None, self.Wx1, self.Wh1, self.b1, mh1, mc1)
        if twin in ("zaremba", "naive"):
            M1 = _draw_mask((T, m, N_H), p, rd)
            H1d = H1 * M1
        elif twin == "variational":
            M1 = _draw_mask((m, N_H), p, rd)[None, ...]
            H1d = H1 * M1
        else:
            M1 = None
            H1d = H1

        if twin == "naive":
            mh2 = _draw_mask((T, m, N_H), p, rd)
            mc2 = _draw_mask((T, m, N_H), p, rd)
        elif twin == "variational":
            mh2 = np.broadcast_to(_draw_mask((m, N_H), p, rd)[None, ...], (T, m, N_H))

        G2, C2, TC2, H2 = _lstm_drop_fwd(H1d, None, None, self.Wx2, self.Wh2, self.b2, mh2, mc2)
        if twin in ("zaremba", "naive"):
            M2 = _draw_mask((T, m, N_H), p, rd)
            H2d = H2 * M2
        elif twin == "variational":
            M2 = _draw_mask((m, N_H), p, rd)[None, ...]
            H2d = H2 * M2
        else:
            M2 = None
            H2d = H2

        logits = _linear_fwd(H2d.reshape(-1, N_H), self.Why, self.by)
        loss, P = _softmax_ce_fwd(logits, Y.reshape(-1))
        dlogits = _softmax_ce_bwd(P, Y.reshape(-1))
        dH2d, dWhy, dby = _linear_bwd(H2d.reshape(-1, N_H), self.Why, dlogits)
        dH2d = dH2d.reshape(T, m, N_H)
        dH2 = dH2d if M2 is None else dH2d * M2

        _, _, dH1d, _, _, dWx2, dWh2, db2 = _lstm_drop_bwd(
            H1d, None, None, G2, C2, TC2, H2, self.Wx2, self.Wh2, mh2, mc2, dH2,
            need_dx=True,
        )
        dH1 = dH1d if M1 is None else dH1d * M1
        _, _, _, _, _, dWx1, dWh1, db1 = _lstm_drop_bwd(
            X, None, None, G1, C1, TC1, H1, self.Wx1, self.Wh1, mh1, mc1, dH1,
            need_dx=False,
        )

        grads = [dWx1, dWh1, db1, dWx2, dWh2, db2, dWhy, dby]
        gnorm = _l2_c(grads)
        if gnorm > CLIP:
            scale = CLIP / gnorm
            grads = [g * scale for g in grads]

        self.b1p *= ADAM_B1
        self.b2p *= ADAM_B2
        b1c = 1.0 - self.b1p
        b2c = 1.0 - self.b2p
        for idx, (param, g) in enumerate(zip(self.params, grads)):
            self.m_buf[idx] = ADAM_B1 * self.m_buf[idx] + (1.0 - ADAM_B1) * g
            self.v_buf[idx] = ADAM_B2 * self.v_buf[idx] + (1.0 - ADAM_B2) * (g * g)
            param -= TOY_LR * (self.m_buf[idx] / b1c) / (_sqrt(self.v_buf[idx] / b2c).astype(np.float64) + ADAM_EPS)
        return loss, grads


def run_toy(twin: str, datasets=None, steps: int = TOY_STEPS):
    """Run one twin in C's exact accumulation order and return its fingerprint."""
    if datasets is None:
        X_tr, Y_tr = make_dataset(DATA_SEED, M_TRAIN)
        X_va, Y_va = make_dataset(TEST_SEED, M_VAL)
    else:
        X_tr, Y_tr, X_va, Y_va = datasets

    net = ToyStackedLSTM(twin)
    for _ in range(steps):
        net.step(X_tr, Y_tr)

    tr_loss, tr_acc = net.forward_eval(X_tr, Y_tr)
    va_loss, va_acc = net.forward_eval(X_va, Y_va)
    wnorm = _l2_c(net.params)
    return [
        ("tr_loss", tr_loss), ("tr_ppl", math.exp(tr_loss)), ("tr_close", tr_acc),
        ("va_loss", va_loss), ("va_ppl", math.exp(va_loss)), ("va_close", va_acc),
        ("wnorm", wnorm),
    ]


def reg_fingerprint():
    """Exact mirror of reg_fingerprint() in c/rnn_reg.c."""
    FT, FM, FI, FH = 5, 3, 4, 5
    FN4 = 4 * FH
    r = Rng(77)

    def draw_signed(shape, scale):
        out = np.empty(shape, dtype=np.float64)
        flat = out.reshape(-1)
        for j in range(flat.size):
            flat[j] = scale * r.signed()
        return out

    X = draw_signed((FT, FM, FI), 0.5)
    h0 = draw_signed((FM, FH), 0.5)
    c0 = draw_signed((FM, FH), 0.5)
    Wx = draw_signed((FI, FN4), 0.4)
    Wh = draw_signed((FH, FN4), 0.4)
    b = draw_signed((FN4,), 0.2)
    dH = draw_signed((FT, FM, FH), 0.5)

    mlock = _draw_mask((FM, FI), 0.4, r)[None, ...]
    Yd = X * mlock
    Mh = np.broadcast_to(_draw_mask((FM, FH), 0.35, r)[None, ...], (FT, FM, FH))
    Mc = _draw_mask((FT, FM, FH), 0.25, r)

    G, C, TC, H = _lstm_drop_fwd(Yd, h0, c0, Wx, Wh, b, Mh, Mc)
    _, _, dX, dh0, dc0, dWx, dWh, db = _lstm_drop_bwd(
        Yd, h0, c0, G, C, TC, H, Wx, Wh, Mh, Mc, dH, need_dx=True, need_h0c0=True,
    )
    dXd = dX * mlock
    return [
        ("yd", _l2_c([Yd])), ("h", _l2_c([H])), ("c", _l2_c([C])),
        ("dxd", _l2_c([dXd])), ("dh0", _l2_c([dh0])), ("dc0", _l2_c([dc0])),
        ("dwx", _l2_c([dWx])), ("dwh", _l2_c([dWh])), ("db", _l2_c([db])),
    ]


# ============================================================================
# 4. Vectorized nanograd stack (fast sweeps, curves, and Manim assets)
# ============================================================================

class StackedLSTMReg:
    """2-layer stacked LSTM with configurable dropout regime using nanograd."""

    def __init__(self, mode="zaremba", p=0.5, hidden=N_H, seed=TOY_SEED, drop_seed=DROP_SEED):
        assert mode in TWINS
        self.mode = mode
        self.p = 0.0 if mode == "none" else float(p)
        self.hidden = hidden
        rw = Rng(seed)
        self.l1 = LSTM(V, hidden)
        self.l2 = LSTM(hidden, hidden)
        self.head = Linear(hidden, V)
        for layer in (self.l1, self.l2):
            xavier_normal(layer.Wx, rw)
            xavier_normal(layer.Wh, rw)
            layer.gate_bias(f=FORGET_B)
        xavier_normal(self.head.W, rw)
        self.rd = Rng(drop_seed)
        if mode == "variational":
            self.d1 = LockedDropout(self.p, self.rd)
            self.d2 = LockedDropout(self.p, self.rd)
        else:
            self.d1 = Dropout(self.p, self.rd)
            self.d2 = Dropout(self.p, self.rd)
        self.loss_fn = SoftmaxCrossEntropy()

    def params(self):
        return self.l1.params() + self.l2.params() + self.head.params()

    def grads(self):
        return self.l1.grads() + self.l2.grads() + self.head.grads()

    def forward(self, X, Y, training=True):
        T, m, _ = X.shape
        H = self.hidden
        self.d1.training = training
        self.d2.training = training

        mh1 = mc1 = mh2 = mc2 = None
        if training and self.p > 0.0 and self.mode == "naive":
            keep = 1.0 - self.p
            mh1 = (self.rd.random((T, m, H)) < keep) / keep
            mc1 = (self.rd.random((T, m, H)) < keep) / keep
        elif training and self.p > 0.0 and self.mode == "variational":
            keep = 1.0 - self.p
            mh1 = (self.rd.random((m, H)) < keep) / keep

        h1 = self.l1.forward(X, mh=mh1, mc=mc1)
        h1d = self.d1.forward(h1)

        if training and self.p > 0.0 and self.mode == "naive":
            keep = 1.0 - self.p
            mh2 = (self.rd.random((T, m, H)) < keep) / keep
            mc2 = (self.rd.random((T, m, H)) < keep) / keep
        elif training and self.p > 0.0 and self.mode == "variational":
            keep = 1.0 - self.p
            mh2 = (self.rd.random((m, H)) < keep) / keep

        h2 = self.l2.forward(h1d, mh=mh2, mc=mc2)
        h2d = self.d2.forward(h2)
        logits = self.head.forward(h2d.reshape(-1, H))
        loss = self.loss_fn.forward(logits, Y.reshape(-1))
        P_last = self.loss_fn.P.reshape(T, m, V)[T - 1]
        close_acc = float((P_last.argmax(axis=1) == Y[T - 1]).mean())
        return loss, close_acc

    def backward(self, T, m):
        dlogits = self.loss_fn.backward()
        dh2d = self.head.backward(dlogits).reshape(T, m, self.hidden)
        dh2 = self.d2.backward(dh2d)
        dh1d = self.l2.backward(dh2)
        dh1 = self.d1.backward(dh1d)
        self.l1.backward(dh1)


def train_stacked(mode, p=None, steps=TOY_STEPS, lr=TOY_LR, record_every=10,
                  datasets=None):
    """Train one vectorized StackedLSTMReg and record train/val PPL trajectories."""
    if p is None:
        p = TWIN_P[mode]
    if datasets is None:
        X_tr, Y_tr = make_dataset(DATA_SEED, M_TRAIN)
        X_va, Y_va = make_dataset(TEST_SEED, M_VAL)
    else:
        X_tr, Y_tr, X_va, Y_va = datasets
    T, m_tr, _ = X_tr.shape
    net = StackedLSTMReg(mode=mode, p=p)
    opt = Adam(lr=lr)
    history = {"step": [], "tr_ppl": [], "va_ppl": [], "va_close": []}

    for step in range(1, steps + 1):
        net.forward(X_tr, Y_tr, training=True)
        net.backward(T, m_tr)
        clip_grad_norm(net.grads(), CLIP)
        opt.step(net.params(), net.grads())
        if record_every and (step % record_every == 0 or step == steps):
            tr_l, _ = net.forward(X_tr, Y_tr, training=False)
            va_l, va_a = net.forward(X_va, Y_va, training=False)
            history["step"].append(step)
            history["tr_ppl"].append(float(math.exp(tr_l)))
            history["va_ppl"].append(float(math.exp(va_l)))
            history["va_close"].append(va_a)

    tr_loss, tr_acc = net.forward(X_tr, Y_tr, training=False)
    va_loss, va_acc = net.forward(X_va, Y_va, training=False)
    wnorm = float(math.sqrt(sum(float(np.sum(param * param)) for param in net.params())))
    return {
        "mode": mode, "p": float(p),
        "tr_loss": tr_loss, "tr_ppl": float(math.exp(tr_loss)), "tr_close": tr_acc,
        "va_loss": va_loss, "va_ppl": float(math.exp(va_loss)), "va_close": va_acc,
        "wnorm": wnorm, "history": history,
    }


def survival_experiment(p=0.5, max_dt=15, units=2000, seed=42):
    """Measure Monte Carlo memory survival & signal variance over dt = 0..max_dt
    for an identity memory cell c_t = c_{t-1} under Zaremba, Naive, and Variational."""
    rng = np.random.default_rng(seed)
    dts = list(range(max_dt + 1))
    keep = 1.0 - p
    scale = 1.0 / keep

    naive_sig = np.ones(units, dtype=np.float64)
    var_mask = (rng.random(units) < keep).astype(np.float64) * scale
    var_sig = np.ones(units, dtype=np.float64)

    out = {
        "p": p, "dts": dts,
        "zaremba_theory": [1.0 for _ in dts],
        "naive_theory": [keep ** dt for dt in dts],
        "variational_theory": [1.0 if dt == 0 else keep for dt in dts],
        "naive_mc": [], "variational_mc": [], "zaremba_mc": [1.0 for _ in dts],
        "naive_var_theory": [(keep ** (-dt)) - 1.0 for dt in dts],
        "naive_var_mc": [],
    }
    for dt in dts:
        if dt > 0:
            step_mask = (rng.random(units) < keep).astype(np.float64) * scale
            naive_sig = naive_sig * step_mask
            var_sig = var_mask.copy()
        out["naive_mc"].append(float((naive_sig != 0.0).mean()))
        out["variational_mc"].append(float((var_sig != 0.0).mean()))
        out["naive_var_mc"].append(float(np.var(naive_sig)))
    return out


def dropout_sweep(ps=(0.0, 0.2, 0.35, 0.5, 0.65, 0.8), steps=TOY_STEPS):
    """Sweep dropout rate p across Zaremba, Variational, and Naive regimes."""
    datasets = (*make_dataset(DATA_SEED, M_TRAIN), *make_dataset(TEST_SEED, M_VAL))
    results = {"ps": list(ps), "zaremba": [], "variational": [], "naive": []}
    for mode in ("zaremba", "variational", "naive"):
        for p in ps:
            r = train_stacked("none" if p == 0.0 else mode, p=p, steps=steps,
                              record_every=0, datasets=datasets)
            results[mode].append({
                "p": float(p), "tr_ppl": r["tr_ppl"],
                "va_ppl": r["va_ppl"], "va_close": r["va_close"],
            })
    return results


def export_assets(path=None):
    """Export all measured curves & tables to anim/rnn_reg_assets.json."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "anim", "rnn_reg_assets.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    datasets = (*make_dataset(DATA_SEED, M_TRAIN), *make_dataset(TEST_SEED, M_VAL))
    twins = {}
    for mode in TWINS:
        twins[mode] = train_stacked(mode, steps=TOY_STEPS, record_every=10, datasets=datasets)
    payload = {
        "config": {"V": V, "H": N_H, "T": T_TOY, "M_TRAIN": M_TRAIN, "M_VAL": M_VAL, "STEPS": TOY_STEPS},
        "survival": survival_experiment(p=0.5, max_dt=15),
        "twins": twins,
        "sweep": dropout_sweep(),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main():
    datasets = (*make_dataset(DATA_SEED, M_TRAIN), *make_dataset(TEST_SEED, M_VAL))
    res = {}
    for twin in TWINS:
        fp = dict(run_toy(twin, datasets=datasets))
        res[twin] = fp
        print(
            f"FINAL {twin:11s} "
            f"tr_loss={fp['tr_loss']:.4f} tr_ppl={fp['tr_ppl']:.2f} tr_close={fp['tr_close']:.3f}  "
            f"va_loss={fp['va_loss']:.4f} va_ppl={fp['va_ppl']:.2f} va_close={fp['va_close']:.3f}"
        )
    assert res["zaremba"]["va_ppl"] < res["none"]["va_ppl"] * 0.5, "Zaremba must dramatically beat unregularised val PPL"
    assert res["zaremba"]["va_close"] >= 0.90, "Zaremba must preserve long-range closing tag"
    assert res["naive"]["va_close"] <= 0.25, "Naive per-step recurrent dropout must collapse long-range memory"
    assert res["variational"]["va_ppl"] < res["none"]["va_ppl"] * 0.5, "Variational must beat unregularised val PPL"
    print("OK: all Module 08 qualitative assertions passed.")


if __name__ == "__main__":
    main()
