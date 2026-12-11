"""
Soft Attention -- Module 10's addition to nanograd (Bahdanau, Cho & Bengio 2014;
Luong, Pham & Manning 2015).

Retains all Tk encoder annotations H:(Tk, m, dh) and lets each decoder query
Q:(Tq, m, dq) compute a fresh, differentiable context vector:

    e[q, i, k] = score(Q[q, i], H[k, i])
    A[q, i, :] = softmax(e[q, i, :])          (sum_k A = 1)
    Ctx[q, i]  = sum_k A[q, i, k] * H[k, i]

Provides two scorers:
  - DotAttention(scale=1.0):       e = scale * (Q . H)   (Luong 2015; scale=1/sqrt(d) for Transformers)
  - BahdanauAttention(dq, dh, da): e = va^T tanh(Q Wa + H Ua)  (Bahdanau 2014)
"""

import numpy as np


def _softmax_last(E):
    mx = E.max(axis=-1, keepdims=True)
    ex = np.exp(E - mx)
    return ex / ex.sum(axis=-1, keepdims=True)


class DotAttention:
    """Luong dot-product (or scaled dot-product) cross-attention."""

    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)

    def forward(self, Q, H):
        """Q:(Tq, m, d), H:(Tk, m, d) -> (Ctx:(Tq, m, d), A:(Tq, m, Tk))."""
        self.Q, self.H = Q, H
        # E[q, i, k] = scale * sum_c Q[q, i, c] * H[k, i, c]
        E = self.scale * np.einsum("qid,kid->qik", Q, H)
        self.A = _softmax_last(E)
        Ctx = np.einsum("qik,kid->qid", self.A, H)
        return Ctx, self.A

    def backward(self, dCtx):
        """Given dCtx:(Tq, m, d), returns (dQ:(Tq, m, d), dH:(Tk, m, d))."""
        Q, H, A = self.Q, self.H, self.A
        dA = np.einsum("qid,kid->qik", dCtx, H)
        baseline = np.sum(A * dA, axis=-1, keepdims=True)
        dE = A * (dA - baseline)
        s_dE = self.scale * dE
        dQ = np.einsum("qik,kid->qid", s_dE, H)
        dH = np.einsum("qik,qid->kid", A, dCtx) + np.einsum("qik,qid->kid", s_dE, Q)
        return dQ, dH

    def params(self): return []
    def grads(self): return []


class BahdanauAttention:
    """Bahdanau, Cho & Bengio (2014) additive MLP attention:
    e[q, i, k] = va^T tanh(Q[q, i] Wa + H[k, i] Ua)."""

    def __init__(self, dq: int, dh: int, da: int):
        self.Wa = np.zeros((dq, da), dtype=np.float64)
        self.Ua = np.zeros((dh, da), dtype=np.float64)
        self.va = np.zeros((da,), dtype=np.float64)
        self.dWa = np.zeros_like(self.Wa)
        self.dUa = np.zeros_like(self.Ua)
        self.dva = np.zeros_like(self.va)

    def forward(self, Q, H):
        """Q:(Tq, m, dq), H:(Tk, m, dh) -> (Ctx:(Tq, m, dh), A:(Tq, m, Tk))."""
        self.Q, self.H = Q, H
        Wq = Q @ self.Wa                   # (Tq, m, da)
        Uh = H @ self.Ua                   # (Tk, m, da)
        self.M = np.tanh(Wq[:, None, :, :] + Uh[None, :, :, :])   # (Tq, Tk, m, da)
        E = np.einsum("qkia,a->qik", self.M, self.va)
        self.A = _softmax_last(E)
        Ctx = np.einsum("qik,kid->qid", self.A, H)
        return Ctx, self.A

    def backward(self, dCtx):
        """Given dCtx:(Tq, m, dh), sets dWa/dUa/dva and returns (dQ, dH)."""
        Q, H, M, A = self.Q, self.H, self.M, self.A
        dA = np.einsum("qid,kid->qik", dCtx, H)
        baseline = np.sum(A * dA, axis=-1, keepdims=True)
        dE = A * (dA - baseline)                                  # (Tq, m, Tk)
        # M is (Tq, Tk, m, da); align dE to (Tq, Tk, m, 1)
        dE_t = np.transpose(dE, (0, 2, 1))                        # (Tq, Tk, m)
        self.dva = np.einsum("qki,qkia->a", dE_t, M)
        dZ = dE_t[:, :, :, None] * self.va[None, None, None, :] * (1.0 - M * M)
        dZ_q = dZ.sum(axis=1)                                     # (Tq, m, da)
        dZ_k = dZ.sum(axis=0)                                     # (Tk, m, da)
        self.dWa = Q.reshape(-1, Q.shape[-1]).T @ dZ_q.reshape(-1, dZ_q.shape[-1])
        self.dUa = H.reshape(-1, H.shape[-1]).T @ dZ_k.reshape(-1, dZ_k.shape[-1])
        dQ = dZ_q @ self.Wa.T
        dH = np.einsum("qik,qid->kid", A, dCtx) + dZ_k @ self.Ua.T
        return dQ, dH

    def params(self): return [self.Wa, self.Ua, self.va]
    def grads(self): return [self.dWa, self.dUa, self.dva]


class PointerHead:
    """Vinyals, Fortunato & Jaitly (2015) Pointer Network head:
    U[q, i, k] = va^T tanh(Q[q, i] W2 + E[k, i] W1) over variable input size Tk."""

    def __init__(self, dq: int, dh: int, da: int):
        self.W2 = np.zeros((dq, da), dtype=np.float64)
        self.W1 = np.zeros((dh, da), dtype=np.float64)
        self.va = np.zeros((da,), dtype=np.float64)
        self.dW2 = np.zeros_like(self.W2)
        self.dW1 = np.zeros_like(self.W1)
        self.dva = np.zeros_like(self.va)

    def forward(self, Q, E):
        """Q:(Tq, m, dq), E:(Tk, m, dh) -> raw pointer logits U:(Tq, m, Tk)."""
        self.Q, self.E = Q, E
        QW = Q @ self.W2                                          # (Tq, m, da)
        EW = E @ self.W1                                          # (Tk, m, da)
        self.M = np.tanh(QW[:, None, :, :] + EW[None, :, :, :])   # (Tq, Tk, m, da)
        return np.einsum("qkia,a->qik", self.M, self.va)

    def backward(self, dU):
        """Given dU:(Tq, m, Tk), sets dW2/dW1/dva and returns (dQ, dE)."""
        Q, E, M = self.Q, self.E, self.M
        dU_t = np.transpose(dU, (0, 2, 1))                        # (Tq, Tk, m)
        self.dva = np.einsum("qki,qkia->a", dU_t, M)
        dZ = dU_t[:, :, :, None] * self.va[None, None, None, :] * (1.0 - M * M)
        dZ_q = dZ.sum(axis=1)                                     # (Tq, m, da)
        dZ_k = dZ.sum(axis=0)                                     # (Tk, m, da)
        self.dW2 = Q.reshape(-1, Q.shape[-1]).T @ dZ_q.reshape(-1, dZ_q.shape[-1])
        self.dW1 = E.reshape(-1, E.shape[-1]).T @ dZ_k.reshape(-1, dZ_k.shape[-1])
        dQ = dZ_q @ self.W2.T
        dE = dZ_k @ self.W1.T
        return dQ, dE

    def params(self): return [self.W2, self.W1, self.va]
    def grads(self): return [self.dW2, self.dW1, self.dva]


def _sigmoid(Z):
    E = np.exp(-np.abs(Z))
    return np.where(Z >= 0.0, 1.0 / (1.0 + E), E / (1.0 + E))


class Set2Set:
    """Vinyals, Bengio & Kudlur (2015) Read-Process (Set2Set) block over an
    unordered memory bank M:(n, m, d).

    Runs P iterative content-addressable attention reads:
        (q_t, c_t) = LSTMCell(r_{t-1}, q_{t-1}, c_{t-1})   (r_{-1} = q_{-1} = c_{-1} = 0)
        r_t, a_t   = DotAttention(scale).forward(q_t, M)
    Output q* = [q_{P-1}; r_{P-1}] is strictly permutation-invariant in M.
    """

    def __init__(self, d: int, process_steps: int = 3, scale: float = None):
        self.d = d
        self.P = process_steps
        self.scale = (1.0 / np.sqrt(d)) if scale is None else float(scale)
        self.Wx = np.zeros((d, 4 * d), dtype=np.float64)
        self.Wh = np.zeros((d, 4 * d), dtype=np.float64)
        self.b = np.zeros(4 * d, dtype=np.float64)
        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db = np.zeros_like(self.b)

    def gate_bias(self, f: float = 1.0):
        self.b[self.d:2 * self.d] = f

    def forward(self, M):
        """M:(n, m, d) -> (Q:(P, m, d), R:(P, m, d), A:(P, m, n))."""
        n, m, d = M.shape
        P = self.P
        G = np.empty((P, m, 4 * d), dtype=np.float64)
        C = np.empty((P, m, d), dtype=np.float64)
        Q = np.empty((P, m, d), dtype=np.float64)
        A = np.empty((P, m, n), dtype=np.float64)
        R = np.empty((P, m, d), dtype=np.float64)

        dot = DotAttention(scale=self.scale)
        for t in range(P):
            Z = np.broadcast_to(self.b, (m, 4 * d)).copy()
            if t > 0:
                Z = Z + R[t - 1] @ self.Wx + Q[t - 1] @ self.Wh
            G[t, :, :2 * d] = _sigmoid(Z[:, :2 * d])
            G[t, :, 2 * d:3 * d] = np.tanh(Z[:, 2 * d:3 * d])
            G[t, :, 3 * d:] = _sigmoid(Z[:, 3 * d:])
            i, f, g, o = G[t, :, :d], G[t, :, d:2 * d], G[t, :, 2 * d:3 * d], G[t, :, 3 * d:]
            C[t] = i * g if t == 0 else f * C[t - 1] + i * g
            Q[t] = o * np.tanh(C[t])
            rt, at = dot.forward(Q[t][None, :, :], M)
            R[t] = rt[0]
            A[t] = at[0]

        self.M, self.G, self.C, self.Q, self.A, self.R = M, G, C, Q, A, R
        return Q, R, A

    def backward(self, dQ_out=None, dR_out=None, dc_end=None):
        """Given optional dQ_out:(P,m,d), dR_out:(P,m,d), dc_end:(m,d), sets
        dWx/dWh/db and returns dM:(n,m,d)."""
        M, G, C, Q, A, R = self.M, self.G, self.C, self.Q, self.A, self.R
        n, m, d = M.shape
        P = self.P
        dM = np.zeros_like(M)
        self.dWx = np.zeros_like(self.Wx)
        self.dWh = np.zeros_like(self.Wh)
        self.db = np.zeros_like(self.b)

        dr_next = np.zeros((m, d), dtype=np.float64)
        dq_next = np.zeros((m, d), dtype=np.float64)
        dc_next = np.zeros((m, d), dtype=np.float64) if dc_end is None else dc_end.copy()
        dot = DotAttention(scale=self.scale)

        for t in range(P - 1, -1, -1):
            dr = dr_next if dR_out is None else (dR_out[t] + dr_next)
            dot.Q, dot.H, dot.A = Q[t][None, :, :], M, A[t][None, :, :]
            dq_att, dm_step = dot.backward(dr[None, :, :])
            dM += dm_step

            dq = dq_att[0] + dq_next
            if dQ_out is not None:
                dq = dq + dQ_out[t]

            i, f, g, o = G[t, :, :d], G[t, :, d:2 * d], G[t, :, 2 * d:3 * d], G[t, :, 3 * d:]
            tc = np.tanh(C[t])
            dc = dq * o * (1.0 - tc * tc) + dc_next
            cp = np.zeros((m, d), dtype=np.float64) if t == 0 else C[t - 1]
            dZ = np.empty((m, 4 * d), dtype=np.float64)
            dZ[:, :d] = dc * g * (i * (1.0 - i))
            dZ[:, d:2 * d] = dc * cp * (f * (1.0 - f))
            dZ[:, 2 * d:3 * d] = dc * i * (1.0 - g * g)
            dZ[:, 3 * d:] = dq * tc * (o * (1.0 - o))
            dc_next = dc * f

            if t > 0:
                self.dWx += R[t - 1].T @ dZ
                self.dWh += Q[t - 1].T @ dZ
            self.db += dZ.sum(axis=0)

            dr_next = dZ @ self.Wx.T
            dq_next = dZ @ self.Wh.T

        return dM

    def params(self): return [self.Wx, self.Wh, self.b]
    def grads(self): return [self.dWx, self.dWh, self.db]
