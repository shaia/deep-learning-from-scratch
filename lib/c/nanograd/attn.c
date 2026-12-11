/* nanograd soft attention (Module 10) -- Luong dot-product and Bahdanau
 * additive cross-attention over time-major sequence tensors.
 *
 *   Q:[Tq, m, dq]  (decoder queries)
 *   H:[Tk, m, dh]  (encoder annotations / keys & values)
 *   -> A:[Tq, m, Tk]    (softmax alignment weights, sum_k A[q,i,k] == 1)
 *   -> Ctx:[Tq, m, dh]  (dynamic context vectors, Ctx[q,i] = sum_k A[q,i,k] H[k,i])
 *
 * Every sum runs in ascending index order so the C-order Python mirror matches
 * to the last bit. All buffers are caller-owned; nothing is allocated here. */
#include "nanograd.h"

#include <math.h>

/* ---- Luong / Scaled Dot-Product Attention (dq == dh == d) --------------- */
void ng_dot_attn_forward(const double *Q, const double *H,
                         double *A, double *Ctx,
                         int Tq, int Tk, int m, int d, double scale) {
    for (int q = 0; q < Tq; q++) {
        const double *qq = Q + (long)q * m * d;
        double *aq = A + (long)q * m * Tk;
        double *cq = Ctx + (long)q * m * d;
        for (int i = 0; i < m; i++) {
            const double *qi = qq + i * d;
            double *ai = aq + i * Tk;
            /* 1. Alignment scores e[k] = scale * dot(qi, H[k,i]) */
            double mx = -1e300;
            for (int k = 0; k < Tk; k++) {
                const double *hk = H + ((long)k * m + i) * d;
                double s = 0.0;
                for (int c = 0; c < d; c++) s += qi[c] * hk[c];
                double e = scale * s;
                ai[k] = e;
                if (e > mx) mx = e;
            }
            /* 2. Stable softmax over k = 0..Tk-1 */
            double sum = 0.0;
            for (int k = 0; k < Tk; k++) {
                double ev = exp(ai[k] - mx);
                ai[k] = ev;
                sum += ev;
            }
            for (int k = 0; k < Tk; k++) ai[k] /= sum;
            /* 3. Dynamic context vector Ctx[q,i,c] = sum_k A[q,i,k] * H[k,i,c] */
            double *ci = cq + i * d;
            for (int c = 0; c < d; c++) {
                double acc = 0.0;
                for (int k = 0; k < Tk; k++)
                    acc += ai[k] * H[((long)k * m + i) * d + c];
                ci[c] = acc;
            }
        }
    }
}

void ng_dot_attn_backward(const double *Q, const double *H, const double *A,
                          const double *dCtx, double *dQ, double *dH,
                          int Tq, int Tk, int m, int d, double scale) {
    for (int j = 0; j < Tq * m * d; j++) dQ[j] = 0.0;
    for (int j = 0; j < Tk * m * d; j++) dH[j] = 0.0;

    for (int q = 0; q < Tq; q++) {
        const double *qq = Q + (long)q * m * d;
        const double *aq = A + (long)q * m * Tk;
        const double *dcq = dCtx + (long)q * m * d;
        double *dqq = dQ + (long)q * m * d;
        for (int i = 0; i < m; i++) {
            const double *qi = qq + i * d;
            const double *ai = aq + i * Tk;
            const double *dci = dcq + i * d;
            double *dqi = dqq + i * d;

            /* Compute baseline = sum_k A[k] * dA[k] where dA[k] = dot(dci, H[k,i]). */
            double baseline = 0.0;
            for (int k = 0; k < Tk; k++) {
                const double *hk = H + ((long)k * m + i) * d;
                double da = 0.0;
                for (int c = 0; c < d; c++) da += dci[c] * hk[c];
                baseline += ai[k] * da;
            }
            for (int k = 0; k < Tk; k++) {
                const double *hk = H + ((long)k * m + i) * d;
                double *dhk = dH + ((long)k * m + i) * d;
                double da = 0.0;
                for (int c = 0; c < d; c++) da += dci[c] * hk[c];
                double de = ai[k] * (da - baseline);
                double sde = scale * de;
                for (int c = 0; c < d; c++) {
                    dqi[c] += sde * hk[c];
                    dhk[c] += ai[k] * dci[c] + sde * qi[c];
                }
            }
        }
    }
}

/* ---- Bahdanau Additive Attention: e[q,i,k] = va^T tanh(Q Wa + H Ua) ----- */
/* Caller provides scratch `M:[Tq*Tk*m*da]` to cache tanh(Wq + Uh) for backward. */
void ng_bahdanau_attn_forward(const double *Q, const double *H,
                              const double *Wa, const double *Ua, const double *va,
                              double *M, double *A, double *Ctx,
                              int Tq, int Tk, int m, int dq, int dh, int da) {
    for (int q = 0; q < Tq; q++) {
        const double *qq = Q + (long)q * m * dq;
        double *aq = A + (long)q * m * Tk;
        double *cq = Ctx + (long)q * m * dh;
        for (int i = 0; i < m; i++) {
            const double *qi = qq + i * dq;
            double *ai = aq + i * Tk;
            double mx = -1e300;
            for (int k = 0; k < Tk; k++) {
                const double *hk = H + ((long)k * m + i) * dh;
                double *mk = M + (((long)q * Tk + k) * m + i) * da;
                double score = 0.0;
                for (int a = 0; a < da; a++) {
                    double s = 0.0;
                    for (int c = 0; c < dq; c++) s += qi[c] * Wa[c * da + a];
                    for (int c = 0; c < dh; c++) s += hk[c] * Ua[c * da + a];
                    double tv = tanh(s);
                    mk[a] = tv;
                    score += tv * va[a];
                }
                ai[k] = score;
                if (score > mx) mx = score;
            }
            double sum = 0.0;
            for (int k = 0; k < Tk; k++) {
                double ev = exp(ai[k] - mx);
                ai[k] = ev;
                sum += ev;
            }
            for (int k = 0; k < Tk; k++) ai[k] /= sum;
            double *ci = cq + i * dh;
            for (int c = 0; c < dh; c++) {
                double acc = 0.0;
                for (int k = 0; k < Tk; k++)
                    acc += ai[k] * H[((long)k * m + i) * dh + c];
                ci[c] = acc;
            }
        }
    }
}

void ng_bahdanau_attn_backward(const double *Q, const double *H,
                               const double *Wa, const double *Ua, const double *va,
                               const double *M, const double *A, const double *dCtx,
                               double *dQ, double *dH,
                               double *dWa, double *dUa, double *dva,
                               int Tq, int Tk, int m, int dq, int dh, int da) {
    for (int j = 0; j < Tq * m * dq; j++) dQ[j] = 0.0;
    for (int j = 0; j < Tk * m * dh; j++) dH[j] = 0.0;
    for (int j = 0; j < dq * da;     j++) dWa[j] = 0.0;
    for (int j = 0; j < dh * da;     j++) dUa[j] = 0.0;
    for (int a = 0; a < da;          a++) dva[a] = 0.0;

    for (int q = 0; q < Tq; q++) {
        const double *qq = Q + (long)q * m * dq;
        const double *aq = A + (long)q * m * Tk;
        const double *dcq = dCtx + (long)q * m * dh;
        double *dqq = dQ + (long)q * m * dq;
        for (int i = 0; i < m; i++) {
            const double *qi = qq + i * dq;
            const double *ai = aq + i * Tk;
            const double *dci = dcq + i * dh;
            double *dqi = dqq + i * dq;

            double baseline = 0.0;
            for (int k = 0; k < Tk; k++) {
                const double *hk = H + ((long)k * m + i) * dh;
                double da_k = 0.0;
                for (int c = 0; c < dh; c++) da_k += dci[c] * hk[c];
                baseline += ai[k] * da_k;
            }
            for (int k = 0; k < Tk; k++) {
                const double *hk = H + ((long)k * m + i) * dh;
                const double *mk = M + (((long)q * Tk + k) * m + i) * da;
                double *dhk = dH + ((long)k * m + i) * dh;
                double da_k = 0.0;
                for (int c = 0; c < dh; c++) da_k += dci[c] * hk[c];
                double de = ai[k] * (da_k - baseline);

                for (int c = 0; c < dh; c++) dhk[c] += ai[k] * dci[c];
                for (int a = 0; a < da; a++) {
                    double tv = mk[a];
                    dva[a] += de * tv;
                    double dz = de * va[a] * (1.0 - tv * tv);
                    for (int c = 0; c < dq; c++) {
                        dWa[c * da + a] += qi[c] * dz;
                        dqi[c] += dz * Wa[c * da + a];
                    }
                    for (int c = 0; c < dh; c++) {
                        dUa[c * da + a] += hk[c] * dz;
                        dhk[c] += dz * Ua[c * da + a];
                    }
                }
            }
        }
    }
}
