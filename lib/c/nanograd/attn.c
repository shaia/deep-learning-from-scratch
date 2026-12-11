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
#include <stdlib.h>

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

/* ---- Pointer Network Head (Module 11): U[q,i,k] = va^T tanh(Q W2 + E W1) */
void ng_pointer_forward(const double *Q, const double *E,
                        const double *W2, const double *W1, const double *va,
                        double *M, double *U,
                        int Tq, int Tk, int m, int dq, int dh, int da) {
    for (int q = 0; q < Tq; q++) {
        const double *qq = Q + (long)q * m * dq;
        double *uq = U + (long)q * m * Tk;
        for (int i = 0; i < m; i++) {
            const double *qi = qq + i * dq;
            double *ui = uq + i * Tk;
            for (int k = 0; k < Tk; k++) {
                const double *ek = E + ((long)k * m + i) * dh;
                double *mk = M + (((long)q * Tk + k) * m + i) * da;
                double score = 0.0;
                for (int a = 0; a < da; a++) {
                    double s = 0.0;
                    for (int c = 0; c < dq; c++) s += qi[c] * W2[c * da + a];
                    for (int c = 0; c < dh; c++) s += ek[c] * W1[c * da + a];
                    double tv = tanh(s);
                    mk[a] = tv;
                    score += tv * va[a];
                }
                ui[k] = score;
            }
        }
    }
}

void ng_pointer_backward(const double *Q, const double *E,
                         const double *W2, const double *W1, const double *va,
                         const double *M, const double *dU,
                         double *dQ, double *dE,
                         double *dW2, double *dW1, double *dva,
                         int Tq, int Tk, int m, int dq, int dh, int da) {
    for (int j = 0; j < Tq * m * dq; j++) dQ[j] = 0.0;
    for (int j = 0; j < Tk * m * dh; j++) dE[j] = 0.0;
    for (int j = 0; j < dq * da;     j++) dW2[j] = 0.0;
    for (int j = 0; j < dh * da;     j++) dW1[j] = 0.0;
    for (int a = 0; a < da;          a++) dva[a] = 0.0;

    for (int q = 0; q < Tq; q++) {
        const double *qq = Q + (long)q * m * dq;
        const double *duq = dU + (long)q * m * Tk;
        double *dqq = dQ + (long)q * m * dq;
        for (int i = 0; i < m; i++) {
            const double *qi = qq + i * dq;
            const double *dui = duq + i * Tk;
            double *dqi = dqq + i * dq;
            for (int k = 0; k < Tk; k++) {
                const double *ek = E + ((long)k * m + i) * dh;
                const double *mk = M + (((long)q * Tk + k) * m + i) * da;
                double *dek = dE + ((long)k * m + i) * dh;
                double de = dui[k];
                for (int a = 0; a < da; a++) {
                    double tv = mk[a];
                    dva[a] += de * tv;
                    double dz = de * va[a] * (1.0 - tv * tv);
                    for (int c = 0; c < dq; c++) {
                        dW2[c * da + a] += qi[c] * dz;
                        dqi[c] += dz * W2[c * da + a];
                    }
                    for (int c = 0; c < dh; c++) {
                        dW1[c * da + a] += ek[c] * dz;
                        dek[c] += dz * W1[c * da + a];
                    }
                }
            }
        }
    }
}

/* ---- Set2Set Process Block (Module 12 -- Vinyals, Bengio & Kudlur 2015) -- */
static double s2s_sig(double z) {
    if (z >= 0.0) return 1.0 / (1.0 + exp(-z));
    double e = exp(z);
    return e / (1.0 + e);
}

void ng_set2set_forward(const double *M, const double *Wx, const double *Wh,
                        const double *b, double *G, double *C, double *Q,
                        double *A, double *R,
                        int n, int m, int d, int P, double scale) {
    int d4 = 4 * d;
    for (int t = 0; t < P; t++) {
        const double *r_prev = (t > 0) ? (R + (long)(t - 1) * m * d) : NULL;
        const double *q_prev = (t > 0) ? (Q + (long)(t - 1) * m * d) : NULL;
        const double *c_prev = (t > 0) ? (C + (long)(t - 1) * m * d) : NULL;
        double *gt = G + (long)t * m * d4;
        double *ct = C + (long)t * m * d;
        double *qt = Q + (long)t * m * d;
        double *at = A + (long)t * m * n;
        double *rt = R + (long)t * m * d;

        /* 1. Process LSTM cell: (q_t, c_t) = LSTMCell(r_{t-1}, q_{t-1}, c_{t-1}) */
        for (int i = 0; i < m; i++) {
            double *gi = gt + i * d4;
            double *ci = ct + i * d;
            double *qi = qt + i * d;
            const double *rp = r_prev ? (r_prev + i * d) : NULL;
            const double *qp = q_prev ? (q_prev + i * d) : NULL;
            const double *cp = c_prev ? (c_prev + i * d) : NULL;
            for (int j = 0; j < d4; j++) {
                double z = b[j];
                if (rp) for (int k = 0; k < d; k++) z += rp[k] * Wx[k * d4 + j];
                if (qp) for (int k = 0; k < d; k++) z += qp[k] * Wh[k * d4 + j];
                gi[j] = (j >= 2 * d && j < 3 * d) ? tanh(z) : s2s_sig(z);
            }
            for (int j = 0; j < d; j++) {
                double ig = gi[j], fg = gi[d + j], gg = gi[2 * d + j], og = gi[3 * d + j];
                double cval = cp ? (fg * cp[j] + ig * gg) : (ig * gg);
                ci[j] = cval;
                qi[j] = og * tanh(cval);
            }
        }

        /* 2. Commutative content-addressable attention over M:[n, m, d] */
        ng_dot_attn_forward(qt, M, at, rt, 1, n, m, d, scale);
    }
}

void ng_set2set_backward(const double *M, const double *Wx, const double *Wh,
                         const double *G, const double *C, const double *Q,
                         const double *A, const double *R,
                         const double *dQ_out, const double *dR_out,
                         const double *dc_end,
                         double *dM, double *dWx, double *dWh, double *db,
                         int n, int m, int d, int P, double scale) {
    int d4 = 4 * d;
    for (int j = 0; j < n * m * d; j++) dM[j] = 0.0;
    for (int j = 0; j < d * d4;    j++) { dWx[j] = 0.0; dWh[j] = 0.0; }
    for (int j = 0; j < d4;        j++) db[j] = 0.0;

    /* Scratch for one step's running gradients (stack-free via small dynamic allocs
     * only if needed? No: caller-style static-free loop with minimal heap scratch). */
    double *dr_next = (double *)calloc((size_t)m * d,  sizeof(double));
    double *dq_next = (double *)calloc((size_t)m * d,  sizeof(double));
    double *dc_next = (double *)calloc((size_t)m * d,  sizeof(double));
    double *dr_cur  = (double *)calloc((size_t)m * d,  sizeof(double));
    double *dq_cur  = (double *)calloc((size_t)m * d,  sizeof(double));
    double *dq_att  = (double *)calloc((size_t)m * d,  sizeof(double));
    double *dm_step = (double *)calloc((size_t)n * m * d, sizeof(double));
    double *dz      = (double *)calloc((size_t)m * d4, sizeof(double));

    if (dc_end) {
        for (int j = 0; j < m * d; j++) dc_next[j] = dc_end[j];
    }

    for (int t = P - 1; t >= 0; t--) {
        const double *gt = G + (long)t * m * d4;
        const double *ct = C + (long)t * m * d;
        const double *qt = Q + (long)t * m * d;
        const double *at = A + (long)t * m * n;
        const double *r_prev = (t > 0) ? (R + (long)(t - 1) * m * d) : NULL;
        const double *q_prev = (t > 0) ? (Q + (long)(t - 1) * m * d) : NULL;
        const double *c_prev = (t > 0) ? (C + (long)(t - 1) * m * d) : NULL;

        /* Total dR_t = dR_out[t] + dr_next (from step t+1 LSTM input) */
        for (int j = 0; j < m * d; j++)
            dr_cur[j] = (dR_out ? dR_out[(long)t * m * d + j] : 0.0) + dr_next[j];

        /* Backprop through content-addressable dot attention at step t */
        ng_dot_attn_backward(qt, M, at, dr_cur, dq_att, dm_step, 1, n, m, d, scale);
        for (int j = 0; j < n * m * d; j++) dM[j] += dm_step[j];

        /* Total dQ_t = dQ_out[t] + dq_att + dq_next (from step t+1 LSTM hidden) */
        for (int j = 0; j < m * d; j++)
            dq_cur[j] = (dQ_out ? dQ_out[(long)t * m * d + j] : 0.0) + dq_att[j] + dq_next[j];

        /* Backprop through LSTM cell at step t */
        for (int i = 0; i < m; i++) {
            const double *gi = gt + i * d4;
            const double *ci = ct + i * d;
            const double *cp = c_prev ? (c_prev + i * d) : NULL;
            const double *dqi = dq_cur + i * d;
            double *dzi = dz + i * d4;
            for (int j = 0; j < d; j++) {
                double ig = gi[j], fg = gi[d + j], gg = gi[2 * d + j], og = gi[3 * d + j];
                double tc = tanh(ci[j]);
                double dc = dqi[j] * og * (1.0 - tc * tc) + dc_next[i * d + j];
                double cpj = cp ? cp[j] : 0.0;
                dzi[j]         = dc * gg  * (ig * (1.0 - ig));
                dzi[d + j]     = dc * cpj * (fg * (1.0 - fg));
                dzi[2 * d + j] = dc * ig  * (1.0 - gg * gg);
                dzi[3 * d + j] = dqi[j] * tc * (og * (1.0 - og));
                dc_next[i * d + j] = dc * fg;
            }
        }

        /* Parameter gradients (outer i, inner k, j -- matching ng_lstm_backward) */
        for (int i = 0; i < m; i++) {
            const double *dzi = dz + i * d4;
            if (r_prev) {
                const double *rp = r_prev + i * d;
                for (int k = 0; k < d; k++)
                    for (int j = 0; j < d4; j++) dWx[k * d4 + j] += rp[k] * dzi[j];
            }
            if (q_prev) {
                const double *qp = q_prev + i * d;
                for (int k = 0; k < d; k++)
                    for (int j = 0; j < d4; j++) dWh[k * d4 + j] += qp[k] * dzi[j];
            }
            for (int j = 0; j < d4; j++) db[j] += dzi[j];
        }

        /* Propagate dr_next (to R[t-1]) and dq_next (to Q[t-1]) */
        for (int i = 0; i < m; i++) {
            const double *dzi = dz + i * d4;
            for (int k = 0; k < d; k++) {
                double sr = 0.0, sq = 0.0;
                for (int j = 0; j < d4; j++) {
                    sr += dzi[j] * Wx[k * d4 + j];
                    sq += dzi[j] * Wh[k * d4 + j];
                }
                dr_next[i * d + k] = sr;
                dq_next[i * d + k] = sq;
            }
        }
    }

    free(dr_next); free(dq_next); free(dc_next);
    free(dr_cur); free(dq_cur); free(dq_att); free(dm_step); free(dz);
}
