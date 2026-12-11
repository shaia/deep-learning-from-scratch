"""
Module 09 - Seq2Seq: encoder-decoder, thought vectors, source reversal,
exposure bias, and beam search.

The Python mirror of topics/09-seq2seq/c/seq2seq.c.

Sutskever, Vinyals & Le (2014) and Cho et al. (2014) mapped variable-length
input sequences (x_1..x_T) to variable-length target sequences (y_1..y_{T'}) by
wiring two LSTMs end-to-end:

  1. Encoder reads x_1..x_T into a fixed-size thought vector v = (h_T, c_T).
  2. Decoder starts from (h_0^dec, c_0^dec) = (h_T^enc, c_T^enc) and emits
     y_1..y_{T'} autoregressively from <bos> until <eos>.
  3. Backpropagation flows from every target token through the decoder, into
     BOTH dh0_dec and dc0_dec (via `LSTM.backward(..., dc_end=dec.dc0)` /
     `ng_lstm_backward_end`), and all the way back through the encoder.

Four kinds of code live here:

  1. run_toy() -- the bit-exact *agreement* path on the monotonic Caesar-shift
     (+1 mod 8) translation task (V = 10, H = 40, T = 8 -> T_DEC = 9, 350 Adam
     updates of batch 32). Two twins from the SAME initial weights & batches:
       forward   encoder reads x_0..x_{T-1}   (min lag = T = 8)
       reversed  encoder reads x_{T-1}..x_0   (min lag = 1, avg lag = 8)
     Uses `_loop_sum` and C's `math.exp`/`math.tanh`/`math.log` so C and Python
     agree to ~1e-15 (inside the 1e-9 gate) across teacher-forced loss/acc,
     greedy autoregressive acc (exposure bias), and beam search (B = 4).

  2. encdec_fingerprint() and greedy_trap() -- pin `ng_lstm_backward_end` and
     Lesson 9.1 Example 2's greedy trap (B=1 -> 0.24 vs B=2 -> 0.36).

  3. Vectorized `nanograd` `Seq2Seq`, `beam_search`, `lag_stats`, and
     `length_bottleneck_sweep` for fast notebook curves & sweeps.

  4. export_assets() -- writes anim/seq2seq_assets.json for the Manim scene.

Run directly:
    python topics/09-seq2seq/python/seq2seq.py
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
V = 2 + N_SYM      # 10: <bos>, <eos>, 8 symbols (2..9)
N_H = 40           # thought-vector / hidden width
N4 = 4 * N_H
T_SRC = 8          # source sequence length
T_DEC = T_SRC + 1  # target sequence length including <eos>
M_BATCH = 32
M_TEST = 128
BEAM_W = 4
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

ORDERS = ("forward", "reversed")


def draw_batch(r: Rng, m: int, reverse: bool = False, src_len: int = T_SRC):
    """Draw m monotonic Caesar-shift (+1 mod 8) sequence pairs from `r`."""
    t_dec = src_len + 1
    X_enc = np.zeros((src_len, m, V), dtype=np.float64)
    X_dec = np.zeros((t_dec, m, V), dtype=np.float64)
    TGT = np.zeros((t_dec, m), dtype=np.int64)
    for i in range(m):
        seq = [2 + int(N_SYM * r.uniform()) for _ in range(src_len)]
        for t in range(src_len):
            enc_tok = seq[src_len - 1 - t] if reverse else seq[t]
            X_enc[t, i, enc_tok] = 1.0
        X_dec[0, i, BOS] = 1.0
        for t in range(src_len):
            ytok = 2 + ((seq[t] - 2 + 1) % N_SYM)
            TGT[t, i] = ytok
            X_dec[t + 1, i, ytok] = 1.0
        TGT[src_len, i] = EOS
    return X_enc, X_dec, TGT


# ============================================================================
# 2. Analytical helpers: Source-reversal lags & exact Beam Search
# ============================================================================

def lag_stats(src_len: int, order: str):
    """Aligned source-to-target temporal distances under forward vs reversed source."""
    if order == "forward":
        lags = [src_len] * src_len
    elif order == "reversed":
        lags = [2 * i + 1 for i in range(src_len)]
    else:
        raise ValueError(order)
    return {
        "lags": lags,
        "min_lag": min(lags),
        "max_lag": max(lags),
        "avg_lag": sum(lags) / len(lags),
    }


def beam_search_graph(next_log_probs, beam_width: int, eos_id: int,
                      max_steps: int, length_alpha: float = 0.0):
    """Exact beam search over an arbitrary prefix->log_probs callable."""
    B = max(1, int(beam_width))
    norm = lambda lp, ln: lp / (max(1, ln) ** length_alpha)
    beam = [{"tokens": [], "logp": 0.0, "score": 0.0, "ended": False}]

    for _ in range(max_steps):
        cands = []
        any_active = False
        for hyp in beam:
            if hyp["ended"]:
                cands.append(hyp)
                continue
            any_active = True
            lps = next_log_probs(hyp["tokens"])
            for tok, lp in enumerate(lps):
                if not math.isfinite(lp) or lp <= -1e8:
                    continue
                ntoks = hyp["tokens"] + [tok]
                nlp = hyp["logp"] + float(lp)
                cands.append({
                    "tokens": ntoks,
                    "logp": nlp,
                    "score": norm(nlp, len(ntoks)),
                    "ended": (tok == eos_id),
                })
        if not any_active:
            break
        cands.sort(key=lambda h: h["score"], reverse=True)
        beam = cands[:B]
    return beam


def greedy_trap_log_probs(prefix):
    """Lesson 9.1 Example 2: vocab {0:<eos>, 1:A, 2:B, 3:C}."""
    neg = -1e9
    if len(prefix) == 0:
        return [neg, math.log(0.6), math.log(0.4), neg]
    if len(prefix) == 1:
        if prefix[0] == 1:
            return [neg, neg, math.log(0.4), math.log(0.36)]
        if prefix[0] == 2:
            return [neg, math.log(0.1), neg, math.log(0.9)]
    return [0.0, neg, neg, neg]


def greedy_trap():
    """Run Lesson 9.1 Example 2 under B=1 (greedy) vs B=2 (beam)."""
    b1 = beam_search_graph(greedy_trap_log_probs, beam_width=1, eos_id=0, max_steps=3)[0]
    b2 = beam_search_graph(greedy_trap_log_probs, beam_width=2, eos_id=0, max_steps=3)[0]
    return [("greedy_lp", b1["logp"]), ("beam2_lp", b2["logp"])]


# ============================================================================
# 3. C-order vectorized primitives (0-ULP mirror of lib/c/nanograd/*.c)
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


def _linear_fwd(X, W, b):
    m = X.shape[0]
    return _loop_sum(X.T[:, :, None] * W[:, None, :], np.tile(b, (m, 1)))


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


def _log_softmax_1d(logits):
    mx = float(logits[0])
    for c in range(1, len(logits)):
        if logits[c] > mx:
            mx = float(logits[c])
    s = 0.0
    for c in range(len(logits)):
        s += math.exp(float(logits[c]) - mx)
    lse = mx + math.log(s)
    return [float(logits[c]) - lse for c in range(len(logits))]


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
# 4. Bit-exact agreement path: ToySeq2Seq, run_toy(), encdec_fingerprint()
# ============================================================================

class ToySeq2Seq:
    """Bit-exact C-order mirror of c/seq2seq.c."""

    def __init__(self):
        rw = Rng(TOY_SEED)
        self.enc_Wx = _xavier(rw, V, N4);   self.enc_b = np.zeros(N4, dtype=np.float64)
        self.enc_Wh = _xavier(rw, N_H, N4)
        self.dec_Wx = _xavier(rw, V, N4);   self.dec_b = np.zeros(N4, dtype=np.float64)
        self.dec_Wh = _xavier(rw, N_H, N4)
        self.Why = _xavier(rw, N_H, V);     self.by = np.zeros(V, dtype=np.float64)
        self.enc_b[N_H:2 * N_H] = FORGET_B
        self.dec_b[N_H:2 * N_H] = FORGET_B
        self.params = [
            self.enc_Wx, self.enc_Wh, self.enc_b,
            self.dec_Wx, self.dec_Wh, self.dec_b,
            self.Why, self.by,
        ]
        self.m_buf = [np.zeros_like(a) for a in self.params]
        self.v_buf = [np.zeros_like(a) for a in self.params]
        self.b1p = 1.0
        self.b2p = 1.0

    def step(self, X_enc, X_dec, TGT):
        t_src, m, _ = X_enc.shape
        t_dec = X_dec.shape[0]
        Ge, Ce, TCe, He = _lstm_fwd(X_enc, None, None, self.enc_Wx, self.enc_Wh, self.enc_b)
        hT, cT = He[t_src - 1], Ce[t_src - 1]
        Gd, Cd, TCd, Hd = _lstm_fwd(X_dec, hT, cT, self.dec_Wx, self.dec_Wh, self.dec_b)
        logits = _linear_fwd(Hd.reshape(-1, N_H), self.Why, self.by)
        loss, P = _softmax_ce_fwd(logits, TGT.reshape(-1))

        dlogits = _softmax_ce_bwd(P, TGT.reshape(-1))
        dHd, dWhy, dby = _linear_bwd(Hd.reshape(-1, N_H), self.Why, dlogits)
        dHd = dHd.reshape(t_dec, m, N_H)
        _, _, _, dh0, dc0, ddec_Wx, ddec_Wh, ddec_b = _lstm_bwd_end(
            X_dec, hT, cT, Gd, Cd, TCd, Hd, self.dec_Wx, self.dec_Wh, dHd,
            need_dx=False, need_h0c0=True,
        )
        dHe = np.zeros_like(He)
        dHe[t_src - 1] = dh0
        _, _, _, _, _, denc_Wx, denc_Wh, denc_b = _lstm_bwd_end(
            X_enc, None, None, Ge, Ce, TCe, He, self.enc_Wx, self.enc_Wh, dHe,
            dc_end=dc0, need_dx=False, need_h0c0=False,
        )
        grads = [denc_Wx, denc_Wh, denc_b, ddec_Wx, ddec_Wh, ddec_b, dWhy, dby]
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
        return loss

    def decode_beam_one(self, h_init, c_init, B: int, t_dec: int = T_DEC):
        beam = [{"tokens": [], "ended": False, "logp": 0.0,
                 "h": h_init[None, :].copy(), "c": c_init[None, :].copy()}]
        for step in range(t_dec):
            cands = []
            for hyp in beam:
                if hyp["ended"]:
                    cands.append(hyp)
                    continue
                x_one = np.zeros((1, 1, V), dtype=np.float64)
                prev_tok = BOS if step == 0 else hyp["tokens"][step - 1]
                x_one[0, 0, prev_tok] = 1.0
                _, C_n, _, H_n = _lstm_fwd(x_one, hyp["h"], hyp["c"],
                                           self.dec_Wx, self.dec_Wh, self.dec_b)
                h_n, c_n = H_n[0], C_n[0]
                logits = _linear_fwd(h_n, self.Why, self.by)[0]
                lp = _log_softmax_1d(logits)
                for tok in range(V):
                    cands.append({
                        "tokens": hyp["tokens"] + [tok],
                        "ended": (tok == EOS),
                        "logp": hyp["logp"] + lp[tok],
                        "h": h_n, "c": c_n,
                    })
            # Match C's partial selection sort (strict `>` keeps earlier index on ties)
            keep = min(len(cands), B)
            out = []
            for k in range(keep):
                best = k
                for j in range(k + 1, len(cands)):
                    if cands[j]["logp"] > cands[best]["logp"]:
                        best = j
                cands[k], cands[best] = cands[best], cands[k]
                out.append(cands[k])
            beam = out
        toks = beam[0]["tokens"]
        return toks + [EOS] * (t_dec - len(toks))

    def evaluate(self, X_enc, X_dec, TGT, beam_w: int = BEAM_W):
        t_src, m, _ = X_enc.shape
        t_dec = X_dec.shape[0]
        _, Ce, _, He = _lstm_fwd(X_enc, None, None, self.enc_Wx, self.enc_Wh, self.enc_b)
        hT, cT = He[t_src - 1], Ce[t_src - 1]
        _, _, _, Hd = _lstm_fwd(X_dec, hT, cT, self.dec_Wx, self.dec_Wh, self.dec_b)
        logits = _linear_fwd(Hd.reshape(-1, N_H), self.Why, self.by)
        tf_loss, P = _softmax_ce_fwd(logits, TGT.reshape(-1))
        tf_tok = float((P.argmax(axis=1) == TGT.reshape(-1)).mean())

        ar_tok_ok = 0
        ar_exact_ok = 0
        beam_exact_ok = 0
        for i in range(m):
            pred_g = self.decode_beam_one(hT[i], cT[i], 1, t_dec)
            pred_b = self.decode_beam_one(hT[i], cT[i], beam_w, t_dec)
            tgt_i = TGT[:, i].tolist()
            eq_g = 1
            eq_b = 1
            for t in range(t_dec):
                if pred_g[t] == tgt_i[t]:
                    ar_tok_ok += 1
                else:
                    eq_g = 0
                if pred_b[t] != tgt_i[t]:
                    eq_b = 0
            ar_exact_ok += eq_g
            beam_exact_ok += eq_b

        return [
            ("tf_loss", tf_loss),
            ("tf_tok", tf_tok),
            ("ar_tok", ar_tok_ok / (t_dec * m)),
            ("ar_exact", ar_exact_ok / m),
            ("beam_exact", beam_exact_ok / m),
            ("wnorm", _l2_c(self.params)),
        ]


def run_toy(order: str, steps: int = TOY_STEPS):
    assert order in ORDERS
    reverse = (order == "reversed")
    net = ToySeq2Seq()
    rd = Rng(DATA_SEED)
    for _ in range(steps):
        X_enc, X_dec, TGT = draw_batch(rd, M_BATCH, reverse=reverse)
        net.step(X_enc, X_dec, TGT)
    rt = Rng(TEST_SEED)
    X_enc_t, X_dec_t, TGT_t = draw_batch(rt, M_TEST, reverse=reverse)
    return net.evaluate(X_enc_t, X_dec_t, TGT_t)


def encdec_fingerprint():
    """Exact mirror of encdec_fingerprint() in c/seq2seq.c."""
    FT, FM, FI, FH = 4, 3, 4, 5
    FN4 = 4 * FH
    r = Rng(91)

    def draw_signed(shape, scale):
        out = np.empty(shape, dtype=np.float64)
        flat = out.reshape(-1)
        for j in range(flat.size):
            flat[j] = scale * r.signed()
        return out

    Xe = draw_signed((FT, FM, FI), 0.5)
    Xd = draw_signed((FT, FM, FI), 0.5)
    Wxe = draw_signed((FI, FN4), 0.4)
    Whe = draw_signed((FH, FN4), 0.4)
    be = draw_signed((FN4,), 0.2)
    Wxd = draw_signed((FI, FN4), 0.4)
    Whd = draw_signed((FH, FN4), 0.4)
    bd = draw_signed((FN4,), 0.2)
    dHd = draw_signed((FT, FM, FH), 0.5)

    Ge, Ce, TCe, He = _lstm_fwd(Xe, None, None, Wxe, Whe, be)
    hT, cT = He[FT - 1], Ce[FT - 1]
    Gd, Cd, TCd, Hd = _lstm_fwd(Xd, hT, cT, Wxd, Whd, bd)
    _, _, _, dh0, dc0, _, _, _ = _lstm_bwd_end(
        Xd, hT, cT, Gd, Cd, TCd, Hd, Wxd, Whd, dHd, need_dx=False, need_h0c0=True,
    )
    dHe = np.zeros_like(He)
    dHe[FT - 1] = dh0
    _, _, dXe, _, _, dWxe, dWhe, dbe = _lstm_bwd_end(
        Xe, None, None, Ge, Ce, TCe, He, Wxe, Whe, dHe, dc_end=dc0, need_dx=True,
    )
    return [
        ("hd", _l2_c([Hd])), ("dh0", _l2_c([dh0])), ("dc0", _l2_c([dc0])),
        ("dxe", _l2_c([dXe])), ("dwxe", _l2_c([dWxe])),
        ("dwhe", _l2_c([dWhe])), ("dbe", _l2_c([dbe])),
    ]


# ============================================================================
# 5. Vectorized nanograd Seq2Seq (fast sweeps, curves, and Manim assets)
# ============================================================================

class Seq2Seq:
    """Encoder-Decoder LSTM wired through the thought vector (h_T, c_T)."""

    def __init__(self, vocab: int = V, hidden: int = N_H, seed: int = TOY_SEED,
                 forget_b: float = FORGET_B):
        self.vocab = vocab
        self.hidden = hidden
        rw = Rng(seed)
        self.enc = LSTM(vocab, hidden)
        self.dec = LSTM(vocab, hidden)
        self.head = Linear(hidden, vocab)
        for layer in (self.enc, self.dec):
            xavier_normal(layer.Wx, rw)
            xavier_normal(layer.Wh, rw)
            layer.gate_bias(f=forget_b)
        xavier_normal(self.head.W, rw)
        self.loss_fn = SoftmaxCrossEntropy()

    def params(self):
        return self.enc.params() + self.dec.params() + self.head.params()

    def grads(self):
        return self.enc.grads() + self.dec.grads() + self.head.grads()

    def forward(self, X_enc, X_dec, TGT):
        self.H_enc = self.enc.forward(X_enc)
        hT, cT = self.H_enc[-1], self.enc.C[-1]
        self.H_dec = self.dec.forward(X_dec, h0=hT, c0=cT)
        logits = self.head.forward(self.H_dec.reshape(-1, self.hidden))
        return self.loss_fn.forward(logits, TGT.reshape(-1))

    def backward(self, X_enc, X_dec):
        t_dec, m, _ = X_dec.shape
        dlogits = self.loss_fn.backward()
        dH_dec = self.head.backward(dlogits).reshape(t_dec, m, self.hidden)
        self.dec.backward(dH_dec)
        dH_enc = np.zeros_like(self.H_enc)
        dH_enc[-1] = self.dec.dh0
        self.enc.backward(dH_enc, dc_end=self.dec.dc0)

    def greedy_decode(self, X_enc, max_steps: int):
        _, m, _ = X_enc.shape
        H_enc = self.enc.forward(X_enc)
        h, c = H_enc[-1], self.enc.C[-1]
        preds = np.zeros((max_steps, m), dtype=np.int64)
        tok = np.full(m, BOS, dtype=np.int64)
        for t in range(max_steps):
            x = np.zeros((1, m, self.vocab), dtype=np.float64)
            x[0, np.arange(m), tok] = 1.0
            H_d = self.dec.forward(x, h0=h, c0=c)
            h, c = H_d[0], self.dec.C[0]
            tok = self.head.forward(h).argmax(axis=1)
            preds[t] = tok
        return preds

    def beam_decode_one(self, h_init, c_init, B: int, max_steps: int):
        beam = [{"tokens": [], "ended": False, "logp": 0.0,
                 "h": h_init[None, :].copy(), "c": c_init[None, :].copy()}]
        for step in range(max_steps):
            cands = []
            for hyp in beam:
                if hyp["ended"]:
                    cands.append(hyp)
                    continue
                x = np.zeros((1, 1, self.vocab), dtype=np.float64)
                prev_tok = BOS if step == 0 else hyp["tokens"][step - 1]
                x[0, 0, prev_tok] = 1.0
                H_d = self.dec.forward(x, h0=hyp["h"], c0=hyp["c"])
                h_n, c_n = H_d[0], self.dec.C[0]
                logits = self.head.forward(h_n)[0]
                mx = logits.max()
                lp = logits - (mx + np.log(np.exp(logits - mx).sum()))
                for tok in range(self.vocab):
                    cands.append({
                        "tokens": hyp["tokens"] + [tok],
                        "ended": (tok == EOS),
                        "logp": hyp["logp"] + float(lp[tok]),
                        "h": h_n, "c": c_n,
                    })
            cands.sort(key=lambda h: h["logp"], reverse=True)
            beam = cands[:B]
        toks = beam[0]["tokens"]
        return toks + [EOS] * (max_steps - len(toks))


def train_seq2seq(order: str = "reversed", src_len: int = T_SRC, hidden: int = N_H,
                  steps: int = TOY_STEPS, lr: float = TOY_LR, record_every: int = 25,
                  run_beam: bool = True):
    """Train one vectorized nanograd Seq2Seq and return final metrics + history."""
    reverse = (order == "reversed")
    t_dec = src_len + 1
    net = Seq2Seq(vocab=V, hidden=hidden)
    opt = Adam(lr=lr)
    rd = Rng(DATA_SEED)
    rt_fixed = Rng(TEST_SEED)
    X_enc_t, X_dec_t, TGT_t = draw_batch(rt_fixed, M_TEST, reverse=reverse, src_len=src_len)

    history = {"step": [], "tf_loss": [], "ar_exact": []}
    for step in range(1, steps + 1):
        X_enc, X_dec, TGT = draw_batch(rd, M_BATCH, reverse=reverse, src_len=src_len)
        net.forward(X_enc, X_dec, TGT)
        net.backward(X_enc, X_dec)
        clip_grad_norm(net.grads(), CLIP)
        opt.step(net.params(), net.grads())
        if record_every and (step % record_every == 0 or step == steps):
            tf_l = net.forward(X_enc_t, X_dec_t, TGT_t)
            preds = net.greedy_decode(X_enc_t, t_dec)
            history["step"].append(step)
            history["tf_loss"].append(float(tf_l))
            history["ar_exact"].append(float((preds == TGT_t).all(axis=0).mean()))

    tf_loss = net.forward(X_enc_t, X_dec_t, TGT_t)
    tf_tok = float((net.loss_fn.P.argmax(axis=1) == TGT_t.reshape(-1)).mean())
    preds = net.greedy_decode(X_enc_t, t_dec)
    ar_tok = float((preds == TGT_t).mean())
    ar_exact = float((preds == TGT_t).all(axis=0).mean())

    beam_exact = ar_exact
    if run_beam:
        H_enc_t = net.enc.forward(X_enc_t)
        hT, cT = H_enc_t[-1], net.enc.C[-1]
        ok = 0
        for i in range(M_TEST):
            pb = net.beam_decode_one(hT[i], cT[i], BEAM_W, t_dec)
            if pb == TGT_t[:, i].tolist():
                ok += 1
        beam_exact = ok / M_TEST

    wnorm = float(math.sqrt(sum(float(np.sum(p * p)) for p in net.params())))
    return {
        "order": order, "src_len": src_len, "hidden": hidden,
        "tf_loss": float(tf_loss), "tf_tok": tf_tok,
        "ar_tok": ar_tok, "ar_exact": ar_exact, "beam_exact": beam_exact,
        "wnorm": wnorm, "history": history,
    }


def length_bottleneck_sweep(lengths=(4, 6, 8, 10, 12), hidden=N_H, steps=TOY_STEPS):
    """Measure exact-sequence accuracy vs source length T for forward vs reversed."""
    out = {"lengths": list(lengths), "forward": [], "reversed": []}
    for order in ORDERS:
        for L in lengths:
            r = train_seq2seq(order=order, src_len=L, hidden=hidden,
                              steps=steps, record_every=0, run_beam=False)
            out[order].append({
                "src_len": L, "tf_loss": r["tf_loss"],
                "tf_tok": r["tf_tok"], "ar_tok": r["ar_tok"], "ar_exact": r["ar_exact"],
            })
    return out


def export_assets(path=None):
    """Export all measured curves & tables to anim/seq2seq_assets.json."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "anim", "seq2seq_assets.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    twins = {order: train_seq2seq(order=order, steps=TOY_STEPS, record_every=25, run_beam=True)
             for order in ORDERS}
    payload = {
        "config": {"V": V, "H": N_H, "T": T_SRC, "STEPS": TOY_STEPS, "BEAM_W": BEAM_W},
        "lags": {order: lag_stats(8, order) for order in ORDERS},
        "twins": twins,
        "sweep": length_bottleneck_sweep(),
        "trap": dict(greedy_trap()),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main():
    res = {}
    for order in ORDERS:
        fp = dict(run_toy(order))
        res[order] = fp
        print(
            f"FINAL {order:8s} "
            f"tf_loss={fp['tf_loss']:.4f} tf_tok={fp['tf_tok']:.3f}  "
            f"ar_tok={fp['ar_tok']:.3f} ar_exact={fp['ar_exact']:.3f} beam4_exact={fp['beam_exact']:.3f}"
        )
    assert res["reversed"]["ar_exact"] > res["forward"]["ar_exact"], "Reversed source must beat forward source"
    assert res["reversed"]["tf_loss"] < res["forward"]["tf_loss"], "Reversed source must achieve lower test loss"
    assert res["forward"]["tf_tok"] > res["forward"]["ar_tok"], "Exposure bias: teacher-forced tok acc > autoregressive tok acc"
    trap = dict(greedy_trap())
    assert trap["beam2_lp"] > trap["greedy_lp"], "Beam B=2 must beat greedy on the greedy trap"
    print("OK: all Module 09 qualitative assertions passed.")


if __name__ == "__main__":
    main()
