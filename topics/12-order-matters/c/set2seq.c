/*
 * Module 12 -- Order Matters: Sequence to Sequence for Sets
 * (Vinyals, Bengio & Kudlur, ICLR 2016).
 *
 * Demonstrates both halves of the paper from scratch in C11:
 *
 * Part A (Input Symmetry & Multi-Step Process Expressivity):
 *   2-hop relational set retrieval over unordered sets of n = 6 (key, val)
 *   items in [-1, 1]^2: predict y = val[argmax(key)] - val[argmin(key)].
 *   Compares 4 encoders (d = 24, 500 Adam updates):
 *     - rnn:       Sequential LSTM encoder -> huge permutation drift (> 0.5)
 *     - deepsets:  Order-free mean pool (P = 0) -> 0 drift, bottlenecked MSE
 *     - s2s_p1:    Set2Set (P = 1) -> 0 drift, 1 read cannot grab both extremes
 *     - s2s_p4:    Set2Set (P = 4) -> 0 drift, multi-hop reads slash MSE ~6-8x
 *
 * Part B (Output Order Matters -- Read-Process-Write + PointerHead):
 *   Extract the unordered top-4 subset from n = 6 items in [0, 1].
 *   Compares identical Read-Process-Write models trained on:
 *     - canonical: fixed descending target order -> tiny loss (~0.036)
 *     - random:    uniformly random target permutation -> hits exact ln(4!)/4
 *                  = 0.7945 nats/step ordering-entropy wall!
 *
 * Plus `FINAL s2s` primitive fingerprint for `ng_set2set_{forward,backward}`.
 *
 * Build (from repo root):
 *   clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
 *     topics/12-order-matters/c/set2seq.c \
 *     lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
 *     lib/c/nanograd/optim.c lib/c/nanograd/lstm.c lib/c/nanograd/attn.c \
 *     -o set2seq -lm && ./set2seq
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nanograd.h"

#define N_SET       6
#define K_SUB       4
#define D_IN        2
#define N_H         24
#define N4          (4 * N_H)
#define M_BATCH     32
#define M_TEST_A    256
#define M_TEST_B    128
#define TOY_SEED    1
#define DATA_SEED   2
#define TEST_SEED   3
#define STEPS_A     500
#define STEPS_B     350
#define TOY_LR      0.015
#define FORGET_B    1.0
#define CLIP        5.0
#define ATTN_SCALE  2.5
#define MASK_NEG    (-1e9)
#define ADAM_B1     0.9
#define ADAM_B2     0.999
#define ADAM_EPS    1e-8

static const int DEMO_PERM[N_SET] = { 3, 0, 5, 2, 4, 1 };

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

/* ---- Part A dataset: 2-hop key-value retrieval -------------------------- */
static void draw_rel_batch(NgRng *r, int m, double *X, double *y) {
    double keys[N_SET], vals[N_SET];
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < N_SET; j++) keys[j] = ng_rng_uniform(r) * 2.0 - 1.0;
        for (int j = 0; j < N_SET; j++) vals[j] = ng_rng_uniform(r) * 2.0 - 1.0;
        int hi = 0, lo = 0;
        for (int j = 0; j < N_SET; j++) {
            X[((long)j * m + i) * D_IN + 0] = keys[j];
            X[((long)j * m + i) * D_IN + 1] = vals[j];
            if (keys[j] > keys[hi]) hi = j;
            if (keys[j] < keys[lo]) lo = j;
        }
        y[i] = vals[hi] - vals[lo];
    }
}

static void permute_set(const double *X, double *Xp, int m) {
    for (int j = 0; j < N_SET; j++) {
        int src = DEMO_PERM[j];
        memcpy(Xp + (long)j * m * D_IN, X + (long)src * m * D_IN,
               (size_t)m * D_IN * sizeof(double));
    }
}

typedef enum { ENC_RNN, ENC_DEEPSETS, ENC_SET2SET } EncKind;

static void run_part_a(const char *label, EncKind kind, int P) {
    NgRng rw, rd, rt;
    ng_rng_seed(&rw, TOY_SEED);
    ng_rng_seed(&rd, DATA_SEED);

    int feat_dim = (kind == ENC_SET2SET) ? (2 * N_H) : N_H;
    double *enc_Wx = NULL, *enc_Wh = NULL, *enc_b = NULL;
    double *read_W = NULL, *read_b = NULL;
    double *h1_W = dalloc(feat_dim * N_H), *h1_b = dalloc(N_H);
    double *h2_W = dalloc(N_H * 1),        *h2_b = dalloc(1);

    double *P_arr[9], *G_arr[9];
    int L_arr[9];
    int np = 0;

    if (kind == ENC_RNN) {
        enc_Wx = dalloc(D_IN * N4); enc_Wh = dalloc(N_H * N4); enc_b = dalloc(N4);
        ng_init_linear(enc_Wx, enc_b, D_IN, N4, &rw, NG_INIT_XAVIER);
        ng_init_linear(enc_Wh, NULL,  N_H,  N4, &rw, NG_INIT_XAVIER);
        for (int j = N_H; j < 2 * N_H; j++) enc_b[j] = FORGET_B;
        P_arr[np] = enc_Wx; L_arr[np++] = D_IN * N4;
        P_arr[np] = enc_Wh; L_arr[np++] = N_H * N4;
        P_arr[np] = enc_b;  L_arr[np++] = N4;
    } else if (kind == ENC_DEEPSETS) {
        read_W = dalloc(D_IN * N_H); read_b = dalloc(N_H);
        ng_init_linear(read_W, read_b, D_IN, N_H, &rw, NG_INIT_XAVIER);
        P_arr[np] = read_W; L_arr[np++] = D_IN * N_H;
        P_arr[np] = read_b; L_arr[np++] = N_H;
    } else {
        read_W = dalloc(D_IN * N_H); read_b = dalloc(N_H);
        enc_Wx = dalloc(N_H * N4);   enc_Wh = dalloc(N_H * N4); enc_b = dalloc(N4);
        ng_init_linear(read_W, read_b, D_IN, N_H, &rw, NG_INIT_XAVIER);
        ng_init_linear(enc_Wx, enc_b,  N_H,  N4,  &rw, NG_INIT_XAVIER);
        ng_init_linear(enc_Wh, NULL,   N_H,  N4,  &rw, NG_INIT_XAVIER);
        for (int j = N_H; j < 2 * N_H; j++) enc_b[j] = FORGET_B;
        P_arr[np] = read_W; L_arr[np++] = D_IN * N_H;
        P_arr[np] = read_b; L_arr[np++] = N_H;
        P_arr[np] = enc_Wx; L_arr[np++] = N_H * N4;
        P_arr[np] = enc_Wh; L_arr[np++] = N_H * N4;
        P_arr[np] = enc_b;  L_arr[np++] = N4;
    }
    ng_init_linear(h1_W, h1_b, feat_dim, N_H, &rw, NG_INIT_XAVIER);
    ng_init_linear(h2_W, h2_b, N_H, 1,        &rw, NG_INIT_XAVIER);
    P_arr[np] = h1_W; L_arr[np++] = feat_dim * N_H;
    P_arr[np] = h1_b; L_arr[np++] = N_H;
    P_arr[np] = h2_W; L_arr[np++] = N_H;
    P_arr[np] = h2_b; L_arr[np++] = 1;

    double *M1[9], *V2[9];
    for (int k = 0; k < np; k++) {
        G_arr[k] = dalloc(L_arr[k]);
        M1[k] = dalloc(L_arr[k]);
        V2[k] = dalloc(L_arr[k]);
    }

    int P_alloc = P > 0 ? P : 1;
    double *X = dalloc(N_SET * M_BATCH * D_IN), *y = dalloc(M_BATCH);
    double *Ge = dalloc(N_SET * M_BATCH * N4), *Ce = dalloc(N_SET * M_BATCH * N_H), *He = dalloc(N_SET * M_BATCH * N_H);
    double *dZe = dalloc(N_SET * M_BATCH * N4), *dCe = dalloc(N_SET * M_BATCH * N_H), *dHe = dalloc(N_SET * M_BATCH * N_H);
    double *Mem = dalloc(N_SET * M_BATCH * N_H), *dMem = dalloc(N_SET * M_BATCH * N_H), *Zmem = dalloc(N_SET * M_BATCH * N_H);
    double *Gp = dalloc(P_alloc * M_BATCH * N4), *Cp = dalloc(P_alloc * M_BATCH * N_H);
    double *Qp = dalloc(P_alloc * M_BATCH * N_H), *Ap = dalloc(P_alloc * M_BATCH * N_SET), *Rp = dalloc(P_alloc * M_BATCH * N_H);
    double *dQo = dalloc(P_alloc * M_BATCH * N_H), *dRo = dalloc(P_alloc * M_BATCH * N_H);
    double *feat = dalloc(M_BATCH * feat_dim), *dfeat = dalloc(M_BATCH * feat_dim);
    double *z1 = dalloc(M_BATCH * N_H), *h1 = dalloc(M_BATCH * N_H), *dh1 = dalloc(M_BATCH * N_H), *dz1 = dalloc(M_BATCH * N_H);
    double *pred = dalloc(M_BATCH), *dpred = dalloc(M_BATCH);

    double b1p = 1.0, b2p = 1.0;
    for (int step = 0; step < STEPS_A; step++) {
        draw_rel_batch(&rd, M_BATCH, X, y);
        if (kind == ENC_RNN) {
            ng_lstm_forward(X, NULL, NULL, enc_Wx, enc_Wh, enc_b, Ge, Ce, He, N_SET, M_BATCH, D_IN, N_H);
            memcpy(feat, He + (long)(N_SET - 1) * M_BATCH * N_H, (size_t)M_BATCH * N_H * sizeof(double));
        } else if (kind == ENC_DEEPSETS) {
            ng_linear_forward(X, read_W, read_b, Zmem, N_SET * M_BATCH, D_IN, N_H);
            ng_tanh_forward(Zmem, Mem, N_SET * M_BATCH * N_H);
            memset(feat, 0, (size_t)M_BATCH * N_H * sizeof(double));
            for (int j = 0; j < N_SET; j++)
                for (int q = 0; q < M_BATCH * N_H; q++)
                    feat[q] += Mem[(long)j * M_BATCH * N_H + q];
            for (int q = 0; q < M_BATCH * N_H; q++) feat[q] /= (double)N_SET;
        } else {
            ng_linear_forward(X, read_W, read_b, Mem, N_SET * M_BATCH, D_IN, N_H);
            ng_set2set_forward(Mem, enc_Wx, enc_Wh, enc_b, Gp, Cp, Qp, Ap, Rp,
                               N_SET, M_BATCH, N_H, P, ATTN_SCALE);
            const double *ql = Qp + (long)(P - 1) * M_BATCH * N_H;
            const double *rl = Rp + (long)(P - 1) * M_BATCH * N_H;
            for (int i = 0; i < M_BATCH; i++) {
                memcpy(feat + i * feat_dim,       ql + i * N_H, (size_t)N_H * sizeof(double));
                memcpy(feat + i * feat_dim + N_H, rl + i * N_H, (size_t)N_H * sizeof(double));
            }
        }

        ng_linear_forward(feat, h1_W, h1_b, z1, M_BATCH, feat_dim, N_H);
        ng_tanh_forward(z1, h1, M_BATCH * N_H);
        ng_linear_forward(h1, h2_W, h2_b, pred, M_BATCH, N_H, 1);
        for (int i = 0; i < M_BATCH; i++) dpred[i] = 2.0 * (pred[i] - y[i]) / M_BATCH;

        int g_h2w = np - 2, g_h2b = np - 1, g_h1w = np - 4, g_h1b = np - 3;
        ng_linear_backward(h1, h2_W, dpred, dh1, G_arr[g_h2w], G_arr[g_h2b], M_BATCH, N_H, 1);
        ng_tanh_backward(h1, dh1, dz1, M_BATCH * N_H);
        ng_linear_backward(feat, h1_W, dz1, dfeat, G_arr[g_h1w], G_arr[g_h1b], M_BATCH, feat_dim, N_H);

        if (kind == ENC_RNN) {
            memset(dHe, 0, (size_t)N_SET * M_BATCH * N_H * sizeof(double));
            memcpy(dHe + (long)(N_SET - 1) * M_BATCH * N_H, dfeat, (size_t)M_BATCH * N_H * sizeof(double));
            ng_lstm_backward_end(X, NULL, NULL, Ge, Ce, He, enc_Wx, enc_Wh, dHe, NULL,
                                 dZe, dCe, NULL, NULL, NULL, G_arr[0], G_arr[1], G_arr[2],
                                 N_SET, M_BATCH, D_IN, N_H, 0, 0);
        } else if (kind == ENC_DEEPSETS) {
            for (int j = 0; j < N_SET; j++)
                for (int q = 0; q < M_BATCH * N_H; q++)
                    dMem[(long)j * M_BATCH * N_H + q] = dfeat[q] / (double)N_SET;
            ng_tanh_backward(Mem, dMem, Zmem, N_SET * M_BATCH * N_H);
            ng_linear_backward(X, read_W, Zmem, NULL, G_arr[0], G_arr[1], N_SET * M_BATCH, D_IN, N_H);
        } else {
            memset(dQo, 0, (size_t)P * M_BATCH * N_H * sizeof(double));
            memset(dRo, 0, (size_t)P * M_BATCH * N_H * sizeof(double));
            double *dql = dQo + (long)(P - 1) * M_BATCH * N_H;
            double *drl = dRo + (long)(P - 1) * M_BATCH * N_H;
            for (int i = 0; i < M_BATCH; i++) {
                memcpy(dql + i * N_H, dfeat + i * feat_dim,       (size_t)N_H * sizeof(double));
                memcpy(drl + i * N_H, dfeat + i * feat_dim + N_H, (size_t)N_H * sizeof(double));
            }
            ng_set2set_backward(Mem, enc_Wx, enc_Wh, Gp, Cp, Qp, Ap, Rp, dQo, dRo, NULL,
                                dMem, G_arr[2], G_arr[3], G_arr[4],
                                N_SET, M_BATCH, N_H, P, ATTN_SCALE);
            ng_linear_backward(X, read_W, dMem, NULL, G_arr[0], G_arr[1], N_SET * M_BATCH, D_IN, N_H);
        }

        double gnorm = l2_arrays(G_arr, L_arr, np);
        if (gnorm > CLIP) {
            double sc = CLIP / gnorm;
            for (int k = 0; k < np; k++)
                for (int j = 0; j < L_arr[k]; j++) G_arr[k][j] *= sc;
        }
        b1p *= ADAM_B1; b2p *= ADAM_B2;
        for (int k = 0; k < np; k++)
            ng_adam_step(P_arr[k], G_arr[k], M1[k], V2[k], L_arr[k], TOY_LR,
                         ADAM_B1, ADAM_B2, ADAM_EPS, 0.0, 1.0 - b1p, 1.0 - b2p);
    }

    /* Evaluate on original Xt and permuted Xt_p */
    ng_rng_seed(&rt, TEST_SEED);
    double *Xt = dalloc(N_SET * M_TEST_A * D_IN), *Xtp = dalloc(N_SET * M_TEST_A * D_IN), *yt = dalloc(M_TEST_A);
    draw_rel_batch(&rt, M_TEST_A, Xt, yt);
    permute_set(Xt, Xtp, M_TEST_A);

    double *f1 = dalloc(M_TEST_A * feat_dim), *f2 = dalloc(M_TEST_A * feat_dim);
    double *p1 = dalloc(M_TEST_A), *p2 = dalloc(M_TEST_A);
    double *Ge_t = dalloc(N_SET * M_TEST_A * N4), *Ce_t = dalloc(N_SET * M_TEST_A * N_H), *He_t = dalloc(N_SET * M_TEST_A * N_H);
    double *Mem_t = dalloc(N_SET * M_TEST_A * N_H), *Zm_t = dalloc(N_SET * M_TEST_A * N_H);
    double *Gp_t = dalloc(P_alloc * M_TEST_A * N4), *Cp_t = dalloc(P_alloc * M_TEST_A * N_H);
    double *Qp_t = dalloc(P_alloc * M_TEST_A * N_H), *Ap_t = dalloc(P_alloc * M_TEST_A * N_SET), *Rp_t = dalloc(P_alloc * M_TEST_A * N_H);
    double *z1_t = dalloc(M_TEST_A * N_H), *h1_t = dalloc(M_TEST_A * N_H);

    for (int pass = 0; pass < 2; pass++) {
        const double *Xin = (pass == 0) ? Xt : Xtp;
        double *fout = (pass == 0) ? f1 : f2;
        double *pout = (pass == 0) ? p1 : p2;
        if (kind == ENC_RNN) {
            ng_lstm_forward(Xin, NULL, NULL, enc_Wx, enc_Wh, enc_b, Ge_t, Ce_t, He_t, N_SET, M_TEST_A, D_IN, N_H);
            memcpy(fout, He_t + (long)(N_SET - 1) * M_TEST_A * N_H, (size_t)M_TEST_A * N_H * sizeof(double));
        } else if (kind == ENC_DEEPSETS) {
            ng_linear_forward(Xin, read_W, read_b, Zm_t, N_SET * M_TEST_A, D_IN, N_H);
            ng_tanh_forward(Zm_t, Mem_t, N_SET * M_TEST_A * N_H);
            memset(fout, 0, (size_t)M_TEST_A * N_H * sizeof(double));
            for (int j = 0; j < N_SET; j++)
                for (int q = 0; q < M_TEST_A * N_H; q++)
                    fout[q] += Mem_t[(long)j * M_TEST_A * N_H + q];
            for (int q = 0; q < M_TEST_A * N_H; q++) fout[q] /= (double)N_SET;
        } else {
            ng_linear_forward(Xin, read_W, read_b, Mem_t, N_SET * M_TEST_A, D_IN, N_H);
            ng_set2set_forward(Mem_t, enc_Wx, enc_Wh, enc_b, Gp_t, Cp_t, Qp_t, Ap_t, Rp_t,
                               N_SET, M_TEST_A, N_H, P, ATTN_SCALE);
            const double *ql = Qp_t + (long)(P - 1) * M_TEST_A * N_H;
            const double *rl = Rp_t + (long)(P - 1) * M_TEST_A * N_H;
            for (int i = 0; i < M_TEST_A; i++) {
                memcpy(fout + i * feat_dim,       ql + i * N_H, (size_t)N_H * sizeof(double));
                memcpy(fout + i * feat_dim + N_H, rl + i * N_H, (size_t)N_H * sizeof(double));
            }
        }
        ng_linear_forward(fout, h1_W, h1_b, z1_t, M_TEST_A, feat_dim, N_H);
        ng_tanh_forward(z1_t, h1_t, M_TEST_A * N_H);
        ng_linear_forward(h1_t, h2_W, h2_b, pout, M_TEST_A, N_H, 1);
    }

    double mse = 0.0, s_drift = 0.0, p_drift = 0.0;
    for (int i = 0; i < M_TEST_A; i++) {
        double e = p1[i] - yt[i];
        mse += e * e;
        p_drift += fabs(p1[i] - p2[i]);
        double d2 = 0.0;
        for (int c = 0; c < feat_dim; c++) {
            double df = f1[i * feat_dim + c] - f2[i * feat_dim + c];
            d2 += df * df;
        }
        s_drift += sqrt(d2);
    }
    printf("FINAL %s mse=%.17g state_drift=%.17g pred_drift=%.17g wnorm=%.17g\n",
           label, mse / M_TEST_A, s_drift / M_TEST_A, p_drift / M_TEST_A,
           l2_arrays(P_arr, L_arr, np));

    for (int k = 0; k < np; k++) { free(P_arr[k]); free(G_arr[k]); free(M1[k]); free(V2[k]); }
    free(X); free(y); free(Ge); free(Ce); free(He); free(dZe); free(dCe); free(dHe);
    free(Mem); free(dMem); free(Zmem); free(Gp); free(Cp); free(Qp); free(Ap); free(Rp);
    free(dQo); free(dRo); free(feat); free(dfeat); free(z1); free(h1); free(dh1); free(dz1);
    free(pred); free(dpred);
    free(Xt); free(Xtp); free(yt); free(f1); free(f2); free(p1); free(p2);
    free(Ge_t); free(Ce_t); free(He_t); free(Mem_t); free(Zm_t);
    free(Gp_t); free(Cp_t); free(Qp_t); free(Ap_t); free(Rp_t); free(z1_t); free(h1_t);
}

/* ---- Part B: Output Order Matters (Top-4 unordered subset of n=6) ------- */
static void draw_top4_batch(NgRng *r, int m, int random_order,
                            double *Xe, double *Xd, int *TGT, int *mask) {
    memset(mask, 0, (size_t)K_SUB * m * N_SET * sizeof(int));
    double vals[N_SET];
    int idx[N_SET];
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < N_SET; j++) {
            vals[j] = ng_rng_uniform(r);
            Xe[((long)j * m + i) * D_IN + 0] = vals[j];
            Xe[((long)j * m + i) * D_IN + 1] = 1.0 - vals[j];
            idx[j] = j;
        }
        /* Insertion sort descending by vals (stable deterministic tie-break) */
        for (int a = 1; a < N_SET; a++) {
            int key = idx[a];
            int b = a - 1;
            while (b >= 0 && vals[idx[b]] < vals[key]) {
                idx[b + 1] = idx[b];
                b--;
            }
            idx[b + 1] = key;
        }
        if (random_order) {
            for (int s = K_SUB - 1; s > 0; s--) {
                int j = (int)((double)(s + 1) * ng_rng_uniform(r));
                if (j > s) j = s;
                int tmp = idx[s]; idx[s] = idx[j]; idx[j] = tmp;
            }
        }
        Xd[((long)0 * m + i) * D_IN + 0] = -1.0;
        Xd[((long)0 * m + i) * D_IN + 1] = -1.0;
        for (int t = 0; t < K_SUB; t++) {
            TGT[(long)t * m + i] = idx[t];
            if (t > 0) {
                int p = idx[t - 1];
                Xd[((long)t * m + i) * D_IN + 0] = vals[p];
                Xd[((long)t * m + i) * D_IN + 1] = 1.0 - vals[p];
                for (int q = t; q < K_SUB; q++)
                    mask[((long)q * m + i) * N_SET + p] = 1;
            }
        }
    }
}

static void run_part_b(const char *label, int random_order) {
    const int P = 3;
    NgRng rw, rd, rt;
    ng_rng_seed(&rw, TOY_SEED);
    ng_rng_seed(&rd, DATA_SEED);

    double *read_W = dalloc(D_IN * N_H), *read_b = dalloc(N_H);
    double *p_Wx = dalloc(N_H * N4), *p_Wh = dalloc(N_H * N4), *p_b = dalloc(N4);
    double *d_Wx = dalloc(D_IN * N4), *d_Wh = dalloc(N_H * N4), *d_b = dalloc(N4);
    double *W2 = dalloc(N_H * N_H), *W1 = dalloc(N_H * N_H), *va = dalloc(N_H);

    ng_init_linear(read_W, read_b, D_IN, N_H, &rw, NG_INIT_XAVIER);
    ng_init_linear(p_Wx, p_b, N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(p_Wh, NULL, N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(d_Wx, d_b, D_IN, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(d_Wh, NULL, N_H, N4, &rw, NG_INIT_XAVIER);
    for (int j = N_H; j < 2 * N_H; j++) { p_b[j] = FORGET_B; d_b[j] = FORGET_B; }
    ng_init_linear(W2, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
    ng_init_linear(W1, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
    for (int a = 0; a < N_H; a++) va[a] = ng_rng_normal(&rw) / sqrt((double)N_H);

    double *P_arr[11] = { read_W, read_b, p_Wx, p_Wh, p_b, d_Wx, d_Wh, d_b, W2, W1, va };
    int     L_arr[11] = { D_IN*N_H, N_H, N_H*N4, N_H*N4, N4, D_IN*N4, N_H*N4, N4, N_H*N_H, N_H*N_H, N_H };
    double *G_arr[11], *M1[11], *V2[11];
    for (int k = 0; k < 11; k++) {
        G_arr[k] = dalloc(L_arr[k]); M1[k] = dalloc(L_arr[k]); V2[k] = dalloc(L_arr[k]);
    }

    double *Xe = dalloc(N_SET * M_BATCH * D_IN), *Xd = dalloc(K_SUB * M_BATCH * D_IN);
    int *TGT = ialloc(K_SUB * M_BATCH), *mask = ialloc(K_SUB * M_BATCH * N_SET);
    double *Mem = dalloc(N_SET * M_BATCH * N_H), *dMem_p = dalloc(N_SET * M_BATCH * N_H), *dMem_s = dalloc(N_SET * M_BATCH * N_H);
    double *Gp = dalloc(P * M_BATCH * N4), *Cp = dalloc(P * M_BATCH * N_H), *Qp = dalloc(P * M_BATCH * N_H);
    double *Ap = dalloc(P * M_BATCH * N_SET), *Rp = dalloc(P * M_BATCH * N_H);
    double *Gd = dalloc(K_SUB * M_BATCH * N4), *Cd = dalloc(K_SUB * M_BATCH * N_H), *Hd = dalloc(K_SUB * M_BATCH * N_H);
    double *Mptr = dalloc((size_t)K_SUB * N_SET * M_BATCH * N_H);
    double *U = dalloc(K_SUB * M_BATCH * N_SET), *Pr = dalloc(K_SUB * M_BATCH * N_SET), *dU = dalloc(K_SUB * M_BATCH * N_SET);
    double *dHd = dalloc(K_SUB * M_BATCH * N_H), *dZd = dalloc(K_SUB * M_BATCH * N4), *dCd = dalloc(K_SUB * M_BATCH * N_H);
    double *dh0 = dalloc(M_BATCH * N_H), *dc0 = dalloc(M_BATCH * N_H), *dQo = dalloc(P * M_BATCH * N_H);

    double b1p = 1.0, b2p = 1.0;
    for (int step = 0; step < STEPS_B; step++) {
        draw_top4_batch(&rd, M_BATCH, random_order, Xe, Xd, TGT, mask);
        ng_linear_forward(Xe, read_W, read_b, Mem, N_SET * M_BATCH, D_IN, N_H);
        ng_set2set_forward(Mem, p_Wx, p_Wh, p_b, Gp, Cp, Qp, Ap, Rp, N_SET, M_BATCH, N_H, P, 1.0);
        const double *h0 = Qp + (long)(P - 1) * M_BATCH * N_H;
        const double *c0 = Cp + (long)(P - 1) * M_BATCH * N_H;
        ng_lstm_forward(Xd, h0, c0, d_Wx, d_Wh, d_b, Gd, Cd, Hd, K_SUB, M_BATCH, D_IN, N_H);
        ng_pointer_forward(Hd, Mem, W2, W1, va, Mptr, U, K_SUB, N_SET, M_BATCH, N_H, N_H, N_H);
        for (int j = 0; j < K_SUB * M_BATCH * N_SET; j++) if (mask[j]) U[j] = MASK_NEG;
        ng_softmax_ce_forward(U, TGT, Pr, K_SUB * M_BATCH, N_SET);
        ng_softmax_ce_backward(Pr, TGT, dU, K_SUB * M_BATCH, N_SET);
        for (int j = 0; j < K_SUB * M_BATCH * N_SET; j++) if (mask[j]) dU[j] = 0.0;

        ng_pointer_backward(Hd, Mem, W2, W1, va, Mptr, dU, dHd, dMem_p,
                            G_arr[8], G_arr[9], G_arr[10], K_SUB, N_SET, M_BATCH, N_H, N_H, N_H);
        ng_lstm_backward_end(Xd, h0, c0, Gd, Cd, Hd, d_Wx, d_Wh, dHd, NULL,
                             dZd, dCd, NULL, dh0, dc0, G_arr[5], G_arr[6], G_arr[7],
                             K_SUB, M_BATCH, D_IN, N_H, 0, 0);
        memset(dQo, 0, (size_t)P * M_BATCH * N_H * sizeof(double));
        memcpy(dQo + (long)(P - 1) * M_BATCH * N_H, dh0, (size_t)M_BATCH * N_H * sizeof(double));
        ng_set2set_backward(Mem, p_Wx, p_Wh, Gp, Cp, Qp, Ap, Rp, dQo, NULL, dc0,
                            dMem_s, G_arr[2], G_arr[3], G_arr[4], N_SET, M_BATCH, N_H, P, 1.0);
        for (int j = 0; j < N_SET * M_BATCH * N_H; j++) dMem_p[j] += dMem_s[j];
        ng_linear_backward(Xe, read_W, dMem_p, NULL, G_arr[0], G_arr[1], N_SET * M_BATCH, D_IN, N_H);

        double gnorm = l2_arrays(G_arr, L_arr, 11);
        if (gnorm > CLIP) {
            double sc = CLIP / gnorm;
            for (int k = 0; k < 11; k++)
                for (int j = 0; j < L_arr[k]; j++) G_arr[k][j] *= sc;
        }
        b1p *= ADAM_B1; b2p *= ADAM_B2;
        for (int k = 0; k < 11; k++)
            ng_adam_step(P_arr[k], G_arr[k], M1[k], V2[k], L_arr[k], TOY_LR,
                         ADAM_B1, ADAM_B2, ADAM_EPS, 0.0, 1.0 - b1p, 1.0 - b2p);
    }

    ng_rng_seed(&rt, TEST_SEED);
    double *Xe_t = dalloc(N_SET * M_TEST_B * D_IN), *Xd_t = dalloc(K_SUB * M_TEST_B * D_IN);
    int *TGT_t = ialloc(K_SUB * M_TEST_B), *mask_t = ialloc(K_SUB * M_TEST_B * N_SET);
    draw_top4_batch(&rt, M_TEST_B, random_order, Xe_t, Xd_t, TGT_t, mask_t);

    double *Mem_t = dalloc(N_SET * M_TEST_B * N_H);
    double *Gp_t = dalloc(P * M_TEST_B * N4), *Cp_t = dalloc(P * M_TEST_B * N_H), *Qp_t = dalloc(P * M_TEST_B * N_H);
    double *Ap_t = dalloc(P * M_TEST_B * N_SET), *Rp_t = dalloc(P * M_TEST_B * N_H);
    double *Gd_t = dalloc(K_SUB * M_TEST_B * N4), *Cd_t = dalloc(K_SUB * M_TEST_B * N_H), *Hd_t = dalloc(K_SUB * M_TEST_B * N_H);
    double *Mptr_t = dalloc((size_t)K_SUB * N_SET * M_TEST_B * N_H);
    double *U_t = dalloc(K_SUB * M_TEST_B * N_SET), *P_t = dalloc(K_SUB * M_TEST_B * N_SET);

    ng_linear_forward(Xe_t, read_W, read_b, Mem_t, N_SET * M_TEST_B, D_IN, N_H);
    ng_set2set_forward(Mem_t, p_Wx, p_Wh, p_b, Gp_t, Cp_t, Qp_t, Ap_t, Rp_t, N_SET, M_TEST_B, N_H, P, 1.0);
    const double *h0 = Qp_t + (long)(P - 1) * M_TEST_B * N_H;
    const double *c0 = Cp_t + (long)(P - 1) * M_TEST_B * N_H;
    ng_lstm_forward(Xd_t, h0, c0, d_Wx, d_Wh, d_b, Gd_t, Cd_t, Hd_t, K_SUB, M_TEST_B, D_IN, N_H);
    ng_pointer_forward(Hd_t, Mem_t, W2, W1, va, Mptr_t, U_t, K_SUB, N_SET, M_TEST_B, N_H, N_H, N_H);
    for (int j = 0; j < K_SUB * M_TEST_B * N_SET; j++) if (mask_t[j]) U_t[j] = MASK_NEG;
    double tf_loss = ng_softmax_ce_forward(U_t, TGT_t, P_t, K_SUB * M_TEST_B, N_SET);

    /* Greedy masked decode: check both exact sequence match & unordered subset match */
    double *h_cur = dalloc(M_TEST_B * N_H), *c_cur = dalloc(M_TEST_B * N_H);
    double *x_s = dalloc(M_TEST_B * D_IN), *g_s = dalloc(M_TEST_B * N4);
    double *h_n = dalloc(M_TEST_B * N_H), *c_n = dalloc(M_TEST_B * N_H);
    double *m_s = dalloc((size_t)N_SET * M_TEST_B * N_H), *u_s = dalloc(M_TEST_B * N_SET);
    int *vis = ialloc(M_TEST_B * N_SET), *preds = ialloc(K_SUB * M_TEST_B);
    memcpy(h_cur, h0, (size_t)M_TEST_B * N_H * sizeof(double));
    memcpy(c_cur, c0, (size_t)M_TEST_B * N_H * sizeof(double));
    for (int i = 0; i < M_TEST_B; i++) { x_s[i * D_IN] = -1.0; x_s[i * D_IN + 1] = -1.0; }
    for (int t = 0; t < K_SUB; t++) {
        ng_lstm_forward(x_s, h_cur, c_cur, d_Wx, d_Wh, d_b, g_s, c_n, h_n, 1, M_TEST_B, D_IN, N_H);
        memcpy(h_cur, h_n, (size_t)M_TEST_B * N_H * sizeof(double));
        memcpy(c_cur, c_n, (size_t)M_TEST_B * N_H * sizeof(double));
        ng_pointer_forward(h_cur, Mem_t, W2, W1, va, m_s, u_s, 1, N_SET, M_TEST_B, N_H, N_H, N_H);
        for (int i = 0; i < M_TEST_B; i++) {
            int best = -1; double bv = -1e300;
            for (int k = 0; k < N_SET; k++) {
                if (vis[i * N_SET + k]) continue;
                if (best < 0 || u_s[i * N_SET + k] > bv) { bv = u_s[i * N_SET + k]; best = k; }
            }
            preds[(long)t * M_TEST_B + i] = best;
            vis[i * N_SET + best] = 1;
            x_s[i * D_IN + 0] = Xe_t[((long)best * M_TEST_B + i) * D_IN + 0];
            x_s[i * D_IN + 1] = Xe_t[((long)best * M_TEST_B + i) * D_IN + 1];
        }
    }
    int seq_ok = 0, set_ok = 0;
    for (int i = 0; i < M_TEST_B; i++) {
        int all_seq = 1, pmask = 0, tmask = 0;
        for (int t = 0; t < K_SUB; t++) {
            int pr = preds[(long)t * M_TEST_B + i], tg = TGT_t[(long)t * M_TEST_B + i];
            if (pr != tg) all_seq = 0;
            pmask |= (1 << pr); tmask |= (1 << tg);
        }
        if (all_seq) seq_ok++;
        if (pmask == tmask) set_ok++;
    }
    printf("FINAL %s tf_loss=%.17g seq_nll=%.17g seq_exact=%.17g set_exact=%.17g wnorm=%.17g\n",
           label, tf_loss, tf_loss * K_SUB, (double)seq_ok / M_TEST_B,
           (double)set_ok / M_TEST_B, l2_arrays(P_arr, L_arr, 11));

    for (int k = 0; k < 11; k++) { free(P_arr[k]); free(G_arr[k]); free(M1[k]); free(V2[k]); }
    free(Xe); free(Xd); free(TGT); free(mask); free(Mem); free(dMem_p); free(dMem_s);
    free(Gp); free(Cp); free(Qp); free(Ap); free(Rp); free(Gd); free(Cd); free(Hd);
    free(Mptr); free(U); free(Pr); free(dU); free(dHd); free(dZd); free(dCd); free(dh0); free(dc0); free(dQo);
    free(Xe_t); free(Xd_t); free(TGT_t); free(mask_t); free(Mem_t);
    free(Gp_t); free(Cp_t); free(Qp_t); free(Ap_t); free(Rp_t);
    free(Gd_t); free(Cd_t); free(Hd_t); free(Mptr_t); free(U_t); free(P_t);
    free(h_cur); free(c_cur); free(x_s); free(g_s); free(h_n); free(c_n); free(m_s); free(u_s); free(vis); free(preds);
}

static void s2s_fingerprint(void) {
    const int FN = 5, FM = 3, FD = 4, FP = 3;
    NgRng r;
    ng_rng_seed(&r, 121);
    double *M = dalloc(FN * FM * FD);
    double *Wx = dalloc(FD * 4 * FD), *Wh = dalloc(FD * 4 * FD), *b = dalloc(4 * FD);
    double *G = dalloc(FP * FM * 4 * FD), *C = dalloc(FP * FM * FD), *Q = dalloc(FP * FM * FD);
    double *A = dalloc(FP * FM * FN), *R = dalloc(FP * FM * FD);
    double *dQo = dalloc(FP * FM * FD), *dRo = dalloc(FP * FM * FD), *dce = dalloc(FM * FD);
    double *dM = dalloc(FN * FM * FD), *dWx = dalloc(FD * 4 * FD), *dWh = dalloc(FD * 4 * FD), *db = dalloc(4 * FD);

    for (int j = 0; j < FN * FM * FD; j++) M[j]   = 0.5 * ng_rng_signed(&r);
    for (int j = 0; j < FD * 4 * FD; j++)  Wx[j]  = 0.4 * ng_rng_signed(&r);
    for (int j = 0; j < FD * 4 * FD; j++)  Wh[j]  = 0.4 * ng_rng_signed(&r);
    for (int j = 0; j < 4 * FD; j++)       b[j]   = 0.3 * ng_rng_signed(&r);
    for (int j = 0; j < FP * FM * FD; j++) dQo[j] = 0.5 * ng_rng_signed(&r);
    for (int j = 0; j < FP * FM * FD; j++) dRo[j] = 0.5 * ng_rng_signed(&r);
    for (int j = 0; j < FM * FD; j++)      dce[j] = 0.5 * ng_rng_signed(&r);

    ng_set2set_forward(M, Wx, Wh, b, G, C, Q, A, R, FN, FM, FD, FP, 1.5);
    ng_set2set_backward(M, Wx, Wh, G, C, Q, A, R, dQo, dRo, dce, dM, dWx, dWh, db, FN, FM, FD, FP, 1.5);

    double *aQ[1] = { Q }, *aR[1] = { R }, *adM[1] = { dM }, *adWx[1] = { dWx }, *adWh[1] = { dWh }, *adb[1] = { db };
    int lQ[1] = { FP * FM * FD }, lM[1] = { FN * FM * FD }, lW[1] = { FD * 4 * FD }, lb[1] = { 4 * FD };
    printf("FINAL s2s q=%.17g r=%.17g dm=%.17g dwx=%.17g dwh=%.17g db=%.17g\n",
           l2_arrays(aQ, lQ, 1), l2_arrays(aR, lQ, 1), l2_arrays(adM, lM, 1),
           l2_arrays(adWx, lW, 1), l2_arrays(adWh, lW, 1), l2_arrays(adb, lb, 1));

    free(M); free(Wx); free(Wh); free(b); free(G); free(C); free(Q); free(A); free(R);
    free(dQo); free(dRo); free(dce); free(dM); free(dWx); free(dWh); free(db);
}

int main(void) {
    run_part_a("rnn",      ENC_RNN,      0);
    run_part_a("deepsets", ENC_DEEPSETS, 0);
    run_part_a("s2s_p1",   ENC_SET2SET,  1);
    run_part_a("s2s_p4",   ENC_SET2SET,  4);
    run_part_b("canonical", 0);
    run_part_b("random",    1);
    s2s_fingerprint();
    return 0;
}
