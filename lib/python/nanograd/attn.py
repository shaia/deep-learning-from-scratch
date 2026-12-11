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
