/*
 * Module 11 -- Pointer Networks: Attention as an Output Pointer Over
 * Variable-Sized Inputs (Vinyals, Fortunato & Jaitly, NeurIPS 2015).
 *
 * Replaces Module 10's fixed-vocabulary output layer W_o:(H -> V) with
 * `ng_pointer_forward` / `ng_pointer_backward`, emitting logits directly over
 * the variable-length input indices {0..n-1}:
 *
 *   u[q, i, k] = v^T tanh(d[q, i] W2 + e[k, i] W1)
 *   P(C_q = k | C_{<q}, P) = softmax_k(mask_visited(u[q, i, :]))
 *
 * Trains two twins (H = 24, 400 Adam updates) on variable-size 2D Euclidean
 * TSP instances (n in {4, 5, 6} cities in [0, 1]^2):
 *   - fixed:   Fixed-vocab Seq2Seq (V = 6) -> struggles at n = 5, IMPOSSIBLE
 *              for n > 6 (cannot even emit index >= 6).
 *   - pointer: Pointer Network (PointerHead, 0 params depend on n) -> solves
 *              n = 5 (~0% gap vs nearest-neighbour teacher) and generalises
 *              ZERO-SHOT to n = 8, 12, 16 with 100% valid permutations under
 *              -inf visited masking (vs 0% valid without masking).
 *
 * Build (from repo root):
 *   clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
 *     topics/11-pointer-networks/c/pointer.c \
 *     lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
 *     lib/c/nanograd/optim.c lib/c/nanograd/lstm.c lib/c/nanograd/attn.c \
 *     -o pointer -lm && ./pointer
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nanograd.h"

#define D_IN       2
#define N_H        24
#define N4         (4 * N_H)
#define V_MAX      6
#define N_MAX      16
#define M_BATCH    32
#define M_TEST     128
#define TOY_SEED   1
#define DATA_SEED  2
#define TEST_SEED  3
#define TOY_STEPS  400
#define TOY_LR     0.015
#define FORGET_B   1.0
#define CLIP       5.0
#define MASK_NEG   (-1e9)
#define ADAM_B1    0.9
#define ADAM_B2    0.999
#define ADAM_EPS   1e-8

static double *dalloc(size_t n) {
    double *p = (double *)calloc(n ? n : 1, sizeof(double));
    if (!p) { fprintf(stderr, "oom\n"); exit(1); }
    return p;
}

static int *ialloc(size_t n) {
    int *p = (int *)calloc(n ? n : 1, sizeof(int));
    if (!p) { fprintf(stderr, "oom\n"); exit(1); }
    return p;
}

static double l2_arrays(double *const *arrs, const int *lens, int k) {
    double s = 0.0;
    for (int a = 0; a < k; a++)
        for (int j = 0; j < lens[a]; j++) s += arrs[a][j] * arrs[a][j];
    return sqrt(s);
}

static void nn_tour(const double *px, const double *py, int n, int *order) {
    int vis[N_MAX];
    for (int j = 0; j < n; j++) vis[j] = 0;
    int cur = 0;
    for (int j = 1; j < n; j++) {
        if (px[j] < px[cur] || (px[j] == px[cur] && py[j] < py[cur])) cur = j;
    }
    order[0] = cur;
    vis[cur] = 1;
    for (int step = 1; step < n; step++) {
        int best_j = -1;
        double best_d = 1e30;
        for (int j = 0; j < n; j++) {
            if (vis[j]) continue;
            double dx = px[j] - px[cur];
            double dy = py[j] - py[cur];
            double d = dx * dx + dy * dy;
            if (d < best_d) { best_d = d; best_j = j; }
        }
        order[step] = best_j;
        vis[best_j] = 1;
        cur = best_j;
    }
}

static double tour_length(const double *px, const double *py, const int *order, int n) {
    double total = 0.0;
    for (int t = 0; t < n; t++) {
        int a = order[t];
        int b = order[(t + 1) % n];
        double dx = px[a] - px[b];
        double dy = py[a] - py[b];
        total += sqrt(dx * dx + dy * dy);
    }
    return total;
}

/* Draws m 2D Euclidean TSP instances of size n.
 * X_enc:[n, m, 2], X_dec:[n, m, 2], TGT:[n, m], mask:[n, m, k_cols] (1=masked). */
static void draw_tsp_batch(NgRng *r, int m, int n, int k_cols,
                           double *X_enc, double *X_dec, int *TGT, int *mask) {
    memset(mask, 0, (size_t)n * m * k_cols * sizeof(int));
    double px[N_MAX], py[N_MAX];
    int order[N_MAX];

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            px[j] = ng_rng_uniform(r);
            py[j] = ng_rng_uniform(r);
            X_enc[((long)j * m + i) * D_IN + 0] = px[j];
            X_enc[((long)j * m + i) * D_IN + 1] = py[j];
        }
        nn_tour(px, py, n, order);
        X_dec[((long)0 * m + i) * D_IN + 0] = -1.0;
        X_dec[((long)0 * m + i) * D_IN + 1] = -1.0;
        for (int t = 0; t < n; t++) {
            TGT[(long)t * m + i] = order[t];
            for (int c = n; c < k_cols; c++)
                mask[((long)t * m + i) * k_cols + c] = 1;
            if (t > 0) {
                int p = order[t - 1];
                X_dec[((long)t * m + i) * D_IN + 0] = px[p];
                X_dec[((long)t * m + i) * D_IN + 1] = py[p];
                for (int q = t; q < n; q++)
                    mask[((long)q * m + i) * k_cols + p] = 1;
            }
        }
    }
}

typedef struct {
    double tf_loss;
    double valid_rate;
    double tok_acc;
    double exact_acc;
    double mean_len;
    double ref_len;
} EvalStats;

static EvalStats eval_pointer_at(
    int n, int use_mask,
    const double *enc_Wx, const double *enc_Wh, const double *enc_b,
    const double *dec_Wx, const double *dec_Wh, const double *dec_b,
    const double *W2, const double *W1, const double *va
) {
    NgRng rt;
    ng_rng_seed(&rt, TEST_SEED);
    double *Xe = dalloc((size_t)n * M_TEST * D_IN);
    double *Xd = dalloc((size_t)n * M_TEST * D_IN);
    int *TGT = ialloc((size_t)n * M_TEST);
    int *mask = ialloc((size_t)n * M_TEST * n);
    draw_tsp_batch(&rt, M_TEST, n, n, Xe, Xd, TGT, mask);

    double *Ge = dalloc((size_t)n * M_TEST * N4);
    double *Ce = dalloc((size_t)n * M_TEST * N_H);
    double *He = dalloc((size_t)n * M_TEST * N_H);
    double *Gd = dalloc((size_t)n * M_TEST * N4);
    double *Cd = dalloc((size_t)n * M_TEST * N_H);
    double *Hd = dalloc((size_t)n * M_TEST * N_H);
    double *M_p = dalloc((size_t)n * n * M_TEST * N_H);
    double *U   = dalloc((size_t)n * M_TEST * n);
    double *P   = dalloc((size_t)n * M_TEST * n);

    ng_lstm_forward(Xe, NULL, NULL, enc_Wx, enc_Wh, enc_b, Ge, Ce, He, n, M_TEST, D_IN, N_H);
    const double *hT = He + (long)(n - 1) * M_TEST * N_H;
    const double *cT = Ce + (long)(n - 1) * M_TEST * N_H;
    ng_lstm_forward(Xd, hT, cT, dec_Wx, dec_Wh, dec_b, Gd, Cd, Hd, n, M_TEST, D_IN, N_H);
    ng_pointer_forward(Hd, He, W2, W1, va, M_p, U, n, n, M_TEST, N_H, N_H, N_H);
    for (int j = 0; j < n * M_TEST * n; j++)
        if (mask[j]) U[j] = MASK_NEG;
    double tf_loss = ng_softmax_ce_forward(U, TGT, P, n * M_TEST, n);

    /* Autoregressive decoding */
    double *h_cur = dalloc((size_t)M_TEST * N_H);
    double *c_cur = dalloc((size_t)M_TEST * N_H);
    double *x_s   = dalloc((size_t)M_TEST * D_IN);
    double *g_s   = dalloc((size_t)M_TEST * N4);
    double *h_n   = dalloc((size_t)M_TEST * N_H);
    double *c_n   = dalloc((size_t)M_TEST * N_H);
    double *m_s   = dalloc((size_t)n * M_TEST * N_H);
    double *u_s   = dalloc((size_t)M_TEST * n);
    int *vis      = ialloc((size_t)M_TEST * n);
    int *preds    = ialloc((size_t)n * M_TEST);

    memcpy(h_cur, hT, (size_t)M_TEST * N_H * sizeof(double));
    memcpy(c_cur, cT, (size_t)M_TEST * N_H * sizeof(double));
    for (int i = 0; i < M_TEST; i++) {
        x_s[i * D_IN + 0] = -1.0;
        x_s[i * D_IN + 1] = -1.0;
    }

    for (int t = 0; t < n; t++) {
        ng_lstm_forward(x_s, h_cur, c_cur, dec_Wx, dec_Wh, dec_b, g_s, c_n, h_n, 1, M_TEST, D_IN, N_H);
        memcpy(h_cur, h_n, (size_t)M_TEST * N_H * sizeof(double));
        memcpy(c_cur, c_n, (size_t)M_TEST * N_H * sizeof(double));
        ng_pointer_forward(h_cur, He, W2, W1, va, m_s, u_s, 1, n, M_TEST, N_H, N_H, N_H);
        for (int i = 0; i < M_TEST; i++) {
            int best = -1;
            double bv = -1e300;
            for (int k = 0; k < n; k++) {
                if (use_mask && vis[i * n + k]) continue;
                double v = u_s[i * n + k];
                if (best < 0 || v > bv) { bv = v; best = k; }
            }
            preds[(long)t * M_TEST + i] = best;
            vis[i * n + best] = 1;
            x_s[i * D_IN + 0] = Xe[((long)best * M_TEST + i) * D_IN + 0];
            x_s[i * D_IN + 1] = Xe[((long)best * M_TEST + i) * D_IN + 1];
        }
    }

    int tok_ok = 0, exact_ok = 0, valid_ok = 0;
    double sum_len = 0.0, sum_ref = 0.0;
    double px[N_MAX], py[N_MAX];
    int p_ord[N_MAX], r_ord[N_MAX], seen[N_MAX];
    for (int i = 0; i < M_TEST; i++) {
        for (int j = 0; j < n; j++) {
            px[j] = Xe[((long)j * M_TEST + i) * D_IN + 0];
            py[j] = Xe[((long)j * M_TEST + i) * D_IN + 1];
            seen[j] = 0;
        }
        int all_ok = 1, is_valid = 1;
        for (int t = 0; t < n; t++) {
            int pr = preds[(long)t * M_TEST + i];
            int tg = TGT[(long)t * M_TEST + i];
            p_ord[t] = pr;
            r_ord[t] = tg;
            if (pr == tg) tok_ok++; else all_ok = 0;
            if (pr < 0 || pr >= n || seen[pr]) is_valid = 0;
            else seen[pr] = 1;
        }
        if (all_ok) exact_ok++;
        if (is_valid) valid_ok++;
        sum_len += tour_length(px, py, p_ord, n);
        sum_ref += tour_length(px, py, r_ord, n);
    }

    EvalStats st;
    st.tf_loss = tf_loss;
    st.valid_rate = (double)valid_ok / M_TEST;
    st.tok_acc = (double)tok_ok / (n * M_TEST);
    st.exact_acc = (double)exact_ok / M_TEST;
    st.mean_len = sum_len / M_TEST;
    st.ref_len = sum_ref / M_TEST;

    free(Xe); free(Xd); free(TGT); free(mask);
    free(Ge); free(Ce); free(He); free(Gd); free(Cd); free(Hd);
    free(M_p); free(U); free(P);
    free(h_cur); free(c_cur); free(x_s); free(g_s); free(h_n); free(c_n);
    free(m_s); free(u_s); free(vis); free(preds);
    return st;
}

static void run_fixed_vocab(void) {
    NgRng rw;
    ng_rng_seed(&rw, TOY_SEED);
    double *enc_Wx = dalloc(D_IN * N4), *enc_Wh = dalloc(N_H * N4), *enc_b = dalloc(N4);
    double *dec_Wx = dalloc(D_IN * N4), *dec_Wh = dalloc(N_H * N4), *dec_b = dalloc(N4);
    double *Why = dalloc(N_H * V_MAX),  *by = dalloc(V_MAX);

    ng_init_linear(enc_Wx, enc_b, D_IN, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(enc_Wh, NULL,  N_H,  N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(dec_Wx, dec_b, D_IN, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(dec_Wh, NULL,  N_H,  N4, &rw, NG_INIT_XAVIER);
    for (int j = N_H; j < 2 * N_H; j++) { enc_b[j] = FORGET_B; dec_b[j] = FORGET_B; }
    ng_init_linear(Why, by, N_H, V_MAX, &rw, NG_INIT_XAVIER);

    double *denc_Wx = dalloc(D_IN * N4), *denc_Wh = dalloc(N_H * N4), *denc_b = dalloc(N4);
    double *ddec_Wx = dalloc(D_IN * N4), *ddec_Wh = dalloc(N_H * N4), *ddec_b = dalloc(N4);
    double *dWhy = dalloc(N_H * V_MAX),  *dby = dalloc(V_MAX);

    double *P[8] = { enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, Why, by };
    double *G[8] = { denc_Wx, denc_Wh, denc_b, ddec_Wx, ddec_Wh, ddec_b, dWhy, dby };
    int     L[8] = { D_IN * N4, N_H * N4, N4, D_IN * N4, N_H * N4, N4, N_H * V_MAX, V_MAX };
    double *M1[8], *V2[8];
    for (int k = 0; k < 8; k++) { M1[k] = dalloc(L[k]); V2[k] = dalloc(L[k]); }

    double *Xe = dalloc(V_MAX * M_BATCH * D_IN), *Xd = dalloc(V_MAX * M_BATCH * D_IN);
    int *TGT = ialloc(V_MAX * M_BATCH), *mask = ialloc(V_MAX * M_BATCH * V_MAX);
    double *Ge = dalloc(V_MAX * M_BATCH * N4), *Ce = dalloc(V_MAX * M_BATCH * N_H), *He = dalloc(V_MAX * M_BATCH * N_H);
    double *Gd = dalloc(V_MAX * M_BATCH * N4), *Cd = dalloc(V_MAX * M_BATCH * N_H), *Hd = dalloc(V_MAX * M_BATCH * N_H);
    double *U  = dalloc(V_MAX * M_BATCH * V_MAX), *Pr = dalloc(V_MAX * M_BATCH * V_MAX), *dU = dalloc(V_MAX * M_BATCH * V_MAX);
    double *dHd = dalloc(V_MAX * M_BATCH * N_H), *dHe = dalloc(V_MAX * M_BATCH * N_H);
    double *dZd = dalloc(V_MAX * M_BATCH * N4), *dCd = dalloc(V_MAX * M_BATCH * N_H);
    double *dZe = dalloc(V_MAX * M_BATCH * N4), *dCe = dalloc(V_MAX * M_BATCH * N_H);
    double *dh0 = dalloc(M_BATCH * N_H), *dc0 = dalloc(M_BATCH * N_H);

    NgRng rd;
    ng_rng_seed(&rd, DATA_SEED);
    double b1p = 1.0, b2p = 1.0;

    for (int step = 0; step < TOY_STEPS; step++) {
        int n = 4 + (step % 3);
        draw_tsp_batch(&rd, M_BATCH, n, V_MAX, Xe, Xd, TGT, mask);
        ng_lstm_forward(Xe, NULL, NULL, enc_Wx, enc_Wh, enc_b, Ge, Ce, He, n, M_BATCH, D_IN, N_H);
        const double *hT = He + (long)(n - 1) * M_BATCH * N_H;
        const double *cT = Ce + (long)(n - 1) * M_BATCH * N_H;
        ng_lstm_forward(Xd, hT, cT, dec_Wx, dec_Wh, dec_b, Gd, Cd, Hd, n, M_BATCH, D_IN, N_H);
        ng_linear_forward(Hd, Why, by, U, n * M_BATCH, N_H, V_MAX);
        for (int j = 0; j < n * M_BATCH * V_MAX; j++) if (mask[j]) U[j] = MASK_NEG;
        ng_softmax_ce_forward(U, TGT, Pr, n * M_BATCH, V_MAX);
        ng_softmax_ce_backward(Pr, TGT, dU, n * M_BATCH, V_MAX);
        for (int j = 0; j < n * M_BATCH * V_MAX; j++) if (mask[j]) dU[j] = 0.0;
        ng_linear_backward(Hd, Why, dU, dHd, dWhy, dby, n * M_BATCH, N_H, V_MAX);
        ng_lstm_backward_end(Xd, hT, cT, Gd, Cd, Hd, dec_Wx, dec_Wh, dHd, NULL,
                             dZd, dCd, NULL, dh0, dc0, ddec_Wx, ddec_Wh, ddec_b,
                             n, M_BATCH, D_IN, N_H, 0, 0);
        memset(dHe, 0, (size_t)n * M_BATCH * N_H * sizeof(double));
        memcpy(dHe + (long)(n - 1) * M_BATCH * N_H, dh0, (size_t)M_BATCH * N_H * sizeof(double));
        ng_lstm_backward_end(Xe, NULL, NULL, Ge, Ce, He, enc_Wx, enc_Wh, dHe, dc0,
                             dZe, dCe, NULL, NULL, NULL, denc_Wx, denc_Wh, denc_b,
                             n, M_BATCH, D_IN, N_H, 0, 0);

        double gnorm = l2_arrays(G, L, 8);
        if (gnorm > CLIP) {
            double sc = CLIP / gnorm;
            for (int k = 0; k < 8; k++)
                for (int j = 0; j < L[k]; j++) G[k][j] *= sc;
        }
        b1p *= ADAM_B1; b2p *= ADAM_B2;
        for (int k = 0; k < 8; k++)
            ng_adam_step(P[k], G[k], M1[k], V2[k], L[k], TOY_LR,
                         ADAM_B1, ADAM_B2, ADAM_EPS, 0.0, 1.0 - b1p, 1.0 - b2p);
    }

    /* Evaluate fixed-vocab twin at n = 5 (cannot even run at n > 6!) */
    const int n_ev = 5;
    NgRng rt;
    ng_rng_seed(&rt, TEST_SEED);
    double *Xe_t = dalloc(n_ev * M_TEST * D_IN), *Xd_t = dalloc(n_ev * M_TEST * D_IN);
    int *TGT_t = ialloc(n_ev * M_TEST), *mask_t = ialloc(n_ev * M_TEST * V_MAX);
    draw_tsp_batch(&rt, M_TEST, n_ev, V_MAX, Xe_t, Xd_t, TGT_t, mask_t);

    double *Ge_t = dalloc(n_ev * M_TEST * N4), *Ce_t = dalloc(n_ev * M_TEST * N_H), *He_t = dalloc(n_ev * M_TEST * N_H);
    double *Gd_t = dalloc(n_ev * M_TEST * N4), *Cd_t = dalloc(n_ev * M_TEST * N_H), *Hd_t = dalloc(n_ev * M_TEST * N_H);
    double *U_t  = dalloc(n_ev * M_TEST * V_MAX), *P_t = dalloc(n_ev * M_TEST * V_MAX);
    ng_lstm_forward(Xe_t, NULL, NULL, enc_Wx, enc_Wh, enc_b, Ge_t, Ce_t, He_t, n_ev, M_TEST, D_IN, N_H);
    const double *hT = He_t + (long)(n_ev - 1) * M_TEST * N_H;
    const double *cT = Ce_t + (long)(n_ev - 1) * M_TEST * N_H;
    ng_lstm_forward(Xd_t, hT, cT, dec_Wx, dec_Wh, dec_b, Gd_t, Cd_t, Hd_t, n_ev, M_TEST, D_IN, N_H);
    ng_linear_forward(Hd_t, Why, by, U_t, n_ev * M_TEST, N_H, V_MAX);
    for (int j = 0; j < n_ev * M_TEST * V_MAX; j++) if (mask_t[j]) U_t[j] = MASK_NEG;
    double tf_loss = ng_softmax_ce_forward(U_t, TGT_t, P_t, n_ev * M_TEST, V_MAX);

    double *h_cur = dalloc(M_TEST * N_H), *c_cur = dalloc(M_TEST * N_H);
    double *x_s = dalloc(M_TEST * D_IN), *g_s = dalloc(M_TEST * N4);
    double *h_n = dalloc(M_TEST * N_H), *c_n = dalloc(M_TEST * N_H), *u_s = dalloc(M_TEST * V_MAX);
    int *vis = ialloc(M_TEST * V_MAX), *preds = ialloc(n_ev * M_TEST);
    memcpy(h_cur, hT, (size_t)M_TEST * N_H * sizeof(double));
    memcpy(c_cur, cT, (size_t)M_TEST * N_H * sizeof(double));
    for (int i = 0; i < M_TEST; i++) {
        x_s[i * D_IN + 0] = -1.0; x_s[i * D_IN + 1] = -1.0;
        for (int c = n_ev; c < V_MAX; c++) vis[i * V_MAX + c] = 1;
    }
    for (int t = 0; t < n_ev; t++) {
        ng_lstm_forward(x_s, h_cur, c_cur, dec_Wx, dec_Wh, dec_b, g_s, c_n, h_n, 1, M_TEST, D_IN, N_H);
        memcpy(h_cur, h_n, (size_t)M_TEST * N_H * sizeof(double));
        memcpy(c_cur, c_n, (size_t)M_TEST * N_H * sizeof(double));
        ng_linear_forward(h_cur, Why, by, u_s, M_TEST, N_H, V_MAX);
        for (int i = 0; i < M_TEST; i++) {
            int best = -1; double bv = -1e300;
            for (int k = 0; k < V_MAX; k++) {
                if (vis[i * V_MAX + k]) continue;
                if (best < 0 || u_s[i * V_MAX + k] > bv) { bv = u_s[i * V_MAX + k]; best = k; }
            }
            preds[(long)t * M_TEST + i] = best;
            vis[i * V_MAX + best] = 1;
            x_s[i * D_IN + 0] = Xe_t[((long)best * M_TEST + i) * D_IN + 0];
            x_s[i * D_IN + 1] = Xe_t[((long)best * M_TEST + i) * D_IN + 1];
        }
    }
    int tok_ok = 0, exact_ok = 0;
    double sum_len = 0.0, sum_ref = 0.0;
    double px[N_MAX], py[N_MAX]; int po[N_MAX], ro[N_MAX];
    for (int i = 0; i < M_TEST; i++) {
        for (int j = 0; j < n_ev; j++) {
            px[j] = Xe_t[((long)j * M_TEST + i) * D_IN + 0];
            py[j] = Xe_t[((long)j * M_TEST + i) * D_IN + 1];
        }
        int all = 1;
        for (int t = 0; t < n_ev; t++) {
            po[t] = preds[(long)t * M_TEST + i]; ro[t] = TGT_t[(long)t * M_TEST + i];
            if (po[t] == ro[t]) tok_ok++; else all = 0;
        }
        if (all) exact_ok++;
        sum_len += tour_length(px, py, po, n_ev);
        sum_ref += tour_length(px, py, ro, n_ev);
    }

    printf("FINAL fixed tf_loss=%.17g tok_n5=%.17g exact_n5=%.17g len_n5=%.17g ref_n5=%.17g wnorm=%.17g\n",
           tf_loss, (double)tok_ok / (n_ev * M_TEST), (double)exact_ok / M_TEST,
           sum_len / M_TEST, sum_ref / M_TEST, l2_arrays(P, L, 8));

    for (int k = 0; k < 8; k++) { free(P[k]); free(G[k]); free(M1[k]); free(V2[k]); }
    free(Xe); free(Xd); free(TGT); free(mask); free(Ge); free(Ce); free(He);
    free(Gd); free(Cd); free(Hd); free(U); free(Pr); free(dU); free(dHd); free(dHe);
    free(dZd); free(dCd); free(dZe); free(dCe); free(dh0); free(dc0);
    free(Xe_t); free(Xd_t); free(TGT_t); free(mask_t); free(Ge_t); free(Ce_t); free(He_t);
    free(Gd_t); free(Cd_t); free(Hd_t); free(U_t); free(P_t);
    free(h_cur); free(c_cur); free(x_s); free(g_s); free(h_n); free(c_n); free(u_s); free(vis); free(preds);
}

static void run_pointer(void) {
    NgRng rw;
    ng_rng_seed(&rw, TOY_SEED);
    double *enc_Wx = dalloc(D_IN * N4), *enc_Wh = dalloc(N_H * N4), *enc_b = dalloc(N4);
    double *dec_Wx = dalloc(D_IN * N4), *dec_Wh = dalloc(N_H * N4), *dec_b = dalloc(N4);
    double *W2 = dalloc(N_H * N_H), *W1 = dalloc(N_H * N_H), *va = dalloc(N_H);

    ng_init_linear(enc_Wx, enc_b, D_IN, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(enc_Wh, NULL,  N_H,  N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(dec_Wx, dec_b, D_IN, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(dec_Wh, NULL,  N_H,  N4, &rw, NG_INIT_XAVIER);
    for (int j = N_H; j < 2 * N_H; j++) { enc_b[j] = FORGET_B; dec_b[j] = FORGET_B; }
    ng_init_linear(W2, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
    ng_init_linear(W1, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
    for (int a = 0; a < N_H; a++) va[a] = ng_rng_normal(&rw) / sqrt((double)N_H);

    double *denc_Wx = dalloc(D_IN * N4), *denc_Wh = dalloc(N_H * N4), *denc_b = dalloc(N4);
    double *ddec_Wx = dalloc(D_IN * N4), *ddec_Wh = dalloc(N_H * N4), *ddec_b = dalloc(N4);
    double *dW2 = dalloc(N_H * N_H), *dW1 = dalloc(N_H * N_H), *dva = dalloc(N_H);

    double *P[9] = { enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va };
    double *G[9] = { denc_Wx, denc_Wh, denc_b, ddec_Wx, ddec_Wh, ddec_b, dW2, dW1, dva };
    int     L[9] = { D_IN * N4, N_H * N4, N4, D_IN * N4, N_H * N4, N4, N_H * N_H, N_H * N_H, N_H };
    double *M1[9], *V2[9];
    for (int k = 0; k < 9; k++) { M1[k] = dalloc(L[k]); V2[k] = dalloc(L[k]); }

    double *Xe = dalloc(V_MAX * M_BATCH * D_IN), *Xd = dalloc(V_MAX * M_BATCH * D_IN);
    int *TGT = ialloc(V_MAX * M_BATCH), *mask = ialloc(V_MAX * M_BATCH * V_MAX);
    double *Ge = dalloc(V_MAX * M_BATCH * N4), *Ce = dalloc(V_MAX * M_BATCH * N_H), *He = dalloc(V_MAX * M_BATCH * N_H);
    double *Gd = dalloc(V_MAX * M_BATCH * N4), *Cd = dalloc(V_MAX * M_BATCH * N_H), *Hd = dalloc(V_MAX * M_BATCH * N_H);
    double *M_p = dalloc((size_t)V_MAX * V_MAX * M_BATCH * N_H);
    double *U  = dalloc(V_MAX * M_BATCH * V_MAX), *Pr = dalloc(V_MAX * M_BATCH * V_MAX), *dU = dalloc(V_MAX * M_BATCH * V_MAX);
    double *dHd = dalloc(V_MAX * M_BATCH * N_H), *dHe = dalloc(V_MAX * M_BATCH * N_H);
    double *dZd = dalloc(V_MAX * M_BATCH * N4), *dCd = dalloc(V_MAX * M_BATCH * N_H);
    double *dZe = dalloc(V_MAX * M_BATCH * N4), *dCe = dalloc(V_MAX * M_BATCH * N_H);
    double *dh0 = dalloc(M_BATCH * N_H), *dc0 = dalloc(M_BATCH * N_H);

    NgRng rd;
    ng_rng_seed(&rd, DATA_SEED);
    double b1p = 1.0, b2p = 1.0;

    for (int step = 0; step < TOY_STEPS; step++) {
        int n = 4 + (step % 3);
        draw_tsp_batch(&rd, M_BATCH, n, n, Xe, Xd, TGT, mask);
        ng_lstm_forward(Xe, NULL, NULL, enc_Wx, enc_Wh, enc_b, Ge, Ce, He, n, M_BATCH, D_IN, N_H);
        const double *hT = He + (long)(n - 1) * M_BATCH * N_H;
        const double *cT = Ce + (long)(n - 1) * M_BATCH * N_H;
        ng_lstm_forward(Xd, hT, cT, dec_Wx, dec_Wh, dec_b, Gd, Cd, Hd, n, M_BATCH, D_IN, N_H);
        ng_pointer_forward(Hd, He, W2, W1, va, M_p, U, n, n, M_BATCH, N_H, N_H, N_H);
        for (int j = 0; j < n * M_BATCH * n; j++) if (mask[j]) U[j] = MASK_NEG;
        ng_softmax_ce_forward(U, TGT, Pr, n * M_BATCH, n);
        ng_softmax_ce_backward(Pr, TGT, dU, n * M_BATCH, n);
        for (int j = 0; j < n * M_BATCH * n; j++) if (mask[j]) dU[j] = 0.0;
        ng_pointer_backward(Hd, He, W2, W1, va, M_p, dU, dHd, dHe, dW2, dW1, dva,
                            n, n, M_BATCH, N_H, N_H, N_H);
        ng_lstm_backward_end(Xd, hT, cT, Gd, Cd, Hd, dec_Wx, dec_Wh, dHd, NULL,
                             dZd, dCd, NULL, dh0, dc0, ddec_Wx, ddec_Wh, ddec_b,
                             n, M_BATCH, D_IN, N_H, 0, 0);
        double *dhe_last = dHe + (long)(n - 1) * M_BATCH * N_H;
        for (int j = 0; j < M_BATCH * N_H; j++) dhe_last[j] += dh0[j];
        ng_lstm_backward_end(Xe, NULL, NULL, Ge, Ce, He, enc_Wx, enc_Wh, dHe, dc0,
                             dZe, dCe, NULL, NULL, NULL, denc_Wx, denc_Wh, denc_b,
                             n, M_BATCH, D_IN, N_H, 0, 0);

        double gnorm = l2_arrays(G, L, 9);
        if (gnorm > CLIP) {
            double sc = CLIP / gnorm;
            for (int k = 0; k < 9; k++)
                for (int j = 0; j < L[k]; j++) G[k][j] *= sc;
        }
        b1p *= ADAM_B1; b2p *= ADAM_B2;
        for (int k = 0; k < 9; k++)
            ng_adam_step(P[k], G[k], M1[k], V2[k], L[k], TOY_LR,
                         ADAM_B1, ADAM_B2, ADAM_EPS, 0.0, 1.0 - b1p, 1.0 - b2p);
    }

    EvalStats u5  = eval_pointer_at(5,  0, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va);
    EvalStats m5  = eval_pointer_at(5,  1, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va);
    EvalStats m8  = eval_pointer_at(8,  1, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va);
    EvalStats m12 = eval_pointer_at(12, 1, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va);
    EvalStats m16 = eval_pointer_at(16, 1, enc_Wx, enc_Wh, enc_b, dec_Wx, dec_Wh, dec_b, W2, W1, va);

    printf("FINAL pointer tf_loss=%.17g valid_unmasked=%.17g tok_n5=%.17g exact_n5=%.17g "
           "len_n5=%.17g len_n8=%.17g len_n12=%.17g len_n16=%.17g "
           "ref_n8=%.17g ref_n12=%.17g ref_n16=%.17g wnorm=%.17g\n",
           m5.tf_loss, u5.valid_rate, m5.tok_acc, m5.exact_acc,
           m5.mean_len, m8.mean_len, m12.mean_len, m16.mean_len,
           m8.ref_len, m12.ref_len, m16.ref_len, l2_arrays(P, L, 9));

    for (int k = 0; k < 9; k++) { free(P[k]); free(G[k]); free(M1[k]); free(V2[k]); }
    free(Xe); free(Xd); free(TGT); free(mask); free(Ge); free(Ce); free(He);
    free(Gd); free(Cd); free(Hd); free(M_p); free(U); free(Pr); free(dU);
    free(dHd); free(dHe); free(dZd); free(dCd); free(dZe); free(dCe); free(dh0); free(dc0);
}

static void ptr_fingerprint(void) {
    const int FQ = 4, FK = 6, FM = 3, FD = 5, FA = 4;
    NgRng r;
    ng_rng_seed(&r, 111);
    double *Q = dalloc(FQ * FM * FD), *E = dalloc(FK * FM * FD);
    double *W2 = dalloc(FD * FA), *W1 = dalloc(FD * FA), *va = dalloc(FA);
    double *M = dalloc(FQ * FK * FM * FA), *U = dalloc(FQ * FM * FK), *dU = dalloc(FQ * FM * FK);
    double *dQ = dalloc(FQ * FM * FD), *dE = dalloc(FK * FM * FD);
    double *dW2 = dalloc(FD * FA), *dW1 = dalloc(FD * FA), *dva = dalloc(FA);

    for (int j = 0; j < FQ * FM * FD; j++) Q[j] = 0.5 * ng_rng_signed(&r);
    for (int j = 0; j < FK * FM * FD; j++) E[j] = 0.5 * ng_rng_signed(&r);
    for (int j = 0; j < FQ * FM * FK; j++) dU[j] = 0.5 * ng_rng_signed(&r);
    for (int j = 0; j < FD * FA; j++) W2[j] = 0.4 * ng_rng_signed(&r);
    for (int j = 0; j < FD * FA; j++) W1[j] = 0.4 * ng_rng_signed(&r);
    for (int a = 0; a < FA; a++) va[a] = 0.4 * ng_rng_signed(&r);

    ng_pointer_forward(Q, E, W2, W1, va, M, U, FQ, FK, FM, FD, FD, FA);
    ng_pointer_backward(Q, E, W2, W1, va, M, dU, dQ, dE, dW2, dW1, dva,
                        FQ, FK, FM, FD, FD, FA);

    double *aU[1] = { U }, *adQ[1] = { dQ }, *adE[1] = { dE };
    double *adW2[1] = { dW2 }, *adW1[1] = { dW1 }, *adva[1] = { dva };
    int lU[1] = { FQ * FM * FK }, lQ[1] = { FQ * FM * FD }, lE[1] = { FK * FM * FD };
    int lW[1] = { FD * FA }, lv[1] = { FA };
    printf("FINAL ptr u=%.17g dq=%.17g de=%.17g dw2=%.17g dw1=%.17g dva=%.17g\n",
           l2_arrays(aU, lU, 1), l2_arrays(adQ, lQ, 1), l2_arrays(adE, lE, 1),
           l2_arrays(adW2, lW, 1), l2_arrays(adW1, lW, 1), l2_arrays(adva, lv, 1));

    free(Q); free(E); free(W2); free(W1); free(va);
    free(M); free(U); free(dU); free(dQ); free(dE); free(dW2); free(dW1); free(dva);
}

int main(void) {
    run_fixed_vocab();
    run_pointer();
    ptr_fingerprint();
    return 0;
}
