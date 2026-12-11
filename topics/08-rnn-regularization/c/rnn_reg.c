/* ============================================================================
 * Module 08 — RNN Regularization (Zaremba 2014 · Gal & Ghahramani 2016)
 *
 * Why did AlexNet's dropout ruin recurrent neural networks? Unroll a stacked
 * LSTM through depth (layers l = 1..L) and time (t = 1..T):
 *
 *   - Vertical (non-recurrent) arrows carry activations up between layers.
 *   - Horizontal (recurrent) arrows carry memory forward through time.
 *
 * Sampling a fresh dropout mask on the horizontal arrows at every step punches
 * a new random hole in the memory buffer on every tick, so a stored coordinate
 * survives dt steps with probability (1 - p)^dt -> 0. Zaremba, Sutskever &
 * Vinyals (2014) apply dropout ONLY to the vertical arrows, keeping the
 * horizontal highway 100% clean. Gal & Ghahramani (2016) regularise the
 * recurrent weights too by locking ONE mask per sequence across all T steps,
 * holding survival flat at (1 - p).
 *
 * nanograd gained `ng_locked_dropout_{forward,backward}` and recurrent-masked
 * `ng_lstm_drop_{forward,backward}` in lib/c/nanograd. This program trains
 * four identical 2-layer stacked LSTMs (L = 2, H = 24) on a small bracket-
 * agreement sequence language-modelling task (M_TRAIN = 48 sequences of
 * length T = 11, M_VAL = 128 validation sequences, vocab V = 12):
 *
 *   - Token 0 is an opening tag A..D (0..3).
 *   - Tokens 1..10 follow a noisy 4-symbol Markov grammar (4..7).
 *   - The target at step 10 is the matching closing tag a..d (8..11),
 *     requiring the network to carry the opening tag across 10 steps while
 *     predicting noisy intermediate tokens without memorizing the 48 training
 *     sequences.
 *
 * Four twins, from the SAME initial weights (TOY_SEED = 1):
 *   none         p = 0.00   no dropout (memorizes train; high val perplexity)
 *   naive        p = 0.50   fresh per-step dropout on vertical + horizontal h,c
 *   zaremba      p = 0.50   vertical non-recurrent dropout only (horizontal clean)
 *   variational  p = 0.35   time-locked dropout on vertical + horizontal h
 *
 * Every op runs in the exact order of python/rnn_reg.py (ToyStackedLSTM) from
 * the same 64-bit LCG streams, so C <-> Python agree inside 1e-9. One extra
 * FINAL line (`reg`) fingerprints `ng_locked_dropout_*` and `ng_lstm_drop_*`
 * on fixed LCG tensors.
 *
 * Build (standalone, from repo root; Windows: omit -lm):
 *   clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
 *     topics/08-rnn-regularization/c/rnn_reg.c \
 *     lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
 *     lib/c/nanograd/optim.c lib/c/nanograd/lstm.c -o rnn_reg
 * Or via CMake:  cmake -B build && cmake --build build
 *
 * Reference: docs/references/papers.md (Module 08) -- Zaremba, Sutskever &
 * Vinyals (2014), "Recurrent Neural Network Regularization"; Gal & Ghahramani
 * (2016), "A Theoretically Grounded Application of Dropout in RNNs".
 * ==========================================================================*/
#include "nanograd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V         12          /* 0..3 open tags, 4..7 inner tokens, 8..11 close */
#define N_H       24          /* hidden units per LSTM layer                    */
#define N4        (4 * N_H)   /* four gate blocks [i | f | g | o]               */
#define T_TOY     11          /* sequence length (10 steps between open & close)*/
#define M_TRAIN   48          /* small training corpus (invites overfitting)    */
#define M_VAL     128         /* held-out validation sequences                  */
#define TOY_SEED  1           /* weight draws                                   */
#define DATA_SEED 2           /* training corpus                                */
#define TEST_SEED 3           /* validation corpus                              */
#define DROP_SEED 4           /* dropout mask stream                            */
#define TOY_STEPS 320
#define TOY_LR    0.015
#define FORGET_B  3.0         /* open forget gate so long-range memory is ready */
#define CLIP      5.0
#define ADAM_B1   0.9
#define ADAM_B2   0.999
#define ADAM_EPS  1e-8

typedef enum { TWIN_NONE, TWIN_NAIVE, TWIN_ZAREMBA, TWIN_VARIATIONAL } Twin;
static const char *const TWIN_NAME[] = {"none", "naive", "zaremba", "variational"};
static const double      TWIN_P[]    = {0.0, 0.50, 0.50, 0.35};

/* Flat contiguous parameter struct for a 2-layer stacked LSTM + linear head. */
typedef struct {
    double Wx1[V * N4],   Wh1[N_H * N4], b1[N4];
    double Wx2[N_H * N4], Wh2[N_H * N4], b2[N4];
    double Why[N_H * V],  by[V];
} StackedParams;

typedef struct {
    StackedParams p, g, m, v;
} Net;

/* Reusable workspace sized for M_VAL (the larger batch). */
typedef struct {
    double X_tr[T_TOY * M_TRAIN * V];
    int    Y_tr[T_TOY * M_TRAIN];
    double X_va[T_TOY * M_VAL * V];
    int    Y_va[T_TOY * M_VAL];

    double G1[T_TOY * M_VAL * N4],  C1[T_TOY * M_VAL * N_H], H1[T_TOY * M_VAL * N_H];
    double H1d[T_TOY * M_VAL * N_H];
    double G2[T_TOY * M_VAL * N4],  C2[T_TOY * M_VAL * N_H], H2[T_TOY * M_VAL * N_H];
    double H2d[T_TOY * M_VAL * N_H];
    double LOGITS[T_TOY * M_VAL * V], P[T_TOY * M_VAL * V];

    /* Dropout masks (training uses M_TRAIN). */
    double M1[T_TOY * M_TRAIN * N_H], M2[T_TOY * M_TRAIN * N_H];
    double M1_lock[M_TRAIN * N_H],    M2_lock[M_TRAIN * N_H];
    double Mh1[T_TOY * M_TRAIN * N_H], Mc1[T_TOY * M_TRAIN * N_H];
    double Mh2[T_TOY * M_TRAIN * N_H], Mc2[T_TOY * M_TRAIN * N_H];

    /* Backward buffers (training uses M_TRAIN). */
    double DLOGITS[T_TOY * M_TRAIN * V];
    double DH2d[T_TOY * M_TRAIN * N_H], DH2[T_TOY * M_TRAIN * N_H];
    double DZ2[T_TOY * M_TRAIN * N4],   DC2[T_TOY * M_TRAIN * N_H];
    double DH1d[T_TOY * M_TRAIN * N_H], DH1[T_TOY * M_TRAIN * N_H];
    double DZ1[T_TOY * M_TRAIN * N4],   DC1[T_TOY * M_TRAIN * N_H];
} Work;

/* Bracket-agreement grammar:
 *   x[0] = open tag in 0..3; x[1..T-1] = noisy 4-symbol Markov chain in 4..7;
 *   y[t] = x[t+1] for t < T-1, and y[T-1] = 8 + open tag (closing tag). */
static void make_dataset(uint64_t seed, int m, double *X, int *Y) {
    NgRng r;
    ng_rng_seed(&r, seed);
    memset(X, 0, sizeof(double) * (size_t)(T_TOY * m * V));
    for (int i = 0; i < m; i++) {
        int tag = (int)(4.0 * ng_rng_uniform(&r));
        X[(0 * m + i) * V + tag] = 1.0;
        int cur = 4 + ((tag + (int)(2.0 * ng_rng_uniform(&r))) % 4);
        for (int t = 1; t < T_TOY; t++) {
            X[(t * m + i) * V + cur] = 1.0;
            Y[(t - 1) * m + i] = cur;
            double u = ng_rng_uniform(&r);
            if (u < 0.55)      cur = 4 + ((cur - 4 + 1) % 4);
            else if (u < 0.80) cur = 4 + ((cur - 4 + 2) % 4);
            else               cur = 4 + (int)(4.0 * ng_rng_uniform(&r));
        }
        Y[(T_TOY - 1) * m + i] = 8 + tag;
    }
}

/* Fill a flat inverted-dropout mask of length n in ascending order. */
static void draw_mask(double *mask, int n, double p, NgRng *r) {
    const double keep = 1.0 - p;
    const double scale = 1.0 / keep;
    for (int j = 0; j < n; j++)
        mask[j] = (ng_rng_uniform(r) < keep) ? scale : 0.0;
}

/* Draw ONE (m x N_H) mask and tile it across all T_TOY steps (variational). */
static void draw_locked_mask(double *dst, int T, int m, int n, double p, NgRng *r) {
    const int mn = m * n;
    draw_mask(dst, mn, p, r);
    for (int t = 1; t < T; t++)
        memcpy(dst + (long)t * mn, dst, sizeof(double) * (size_t)mn);
}

static void init_net(Net *net) {
    memset(net, 0, sizeof *net);
    NgRng rw;
    ng_rng_seed(&rw, TOY_SEED);
    ng_init_linear(net->p.Wx1, net->p.b1, V,   N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.Wh1, NULL,      N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.Wx2, net->p.b2, N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.Wh2, NULL,      N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.Why, net->p.by, N_H, V,  &rw, NG_INIT_XAVIER);
    for (int j = 0; j < N_H; j++) {
        net->p.b1[N_H + j] = FORGET_B;
        net->p.b2[N_H + j] = FORGET_B;
    }
}

/* Forward pass for training (train=1) or clean evaluation (train=0). */
static double forward(const Net *net, Work *w, Twin twin, double p,
                      const double *X, const int *Y, int m, int train, NgRng *rd) {
    const int n_all = T_TOY * m * N_H;
    const double *mh1 = NULL, *mc1 = NULL, *mh2 = NULL, *mc2 = NULL;

    if (train && twin == TWIN_NAIVE) {
        draw_mask(w->Mh1, n_all, p, rd);
        draw_mask(w->Mc1, n_all, p, rd);
        mh1 = w->Mh1; mc1 = w->Mc1;
    } else if (train && twin == TWIN_VARIATIONAL) {
        draw_locked_mask(w->Mh1, T_TOY, m, N_H, p, rd);
        mh1 = w->Mh1;
    }

    ng_lstm_drop_forward(X, NULL, NULL, net->p.Wx1, net->p.Wh1, net->p.b1,
                         mh1, mc1, w->G1, w->C1, w->H1, T_TOY, m, V, N_H);

    const double *l2_in = w->H1;
    if (train && (twin == TWIN_ZAREMBA || twin == TWIN_NAIVE)) {
        ng_dropout_forward(w->H1, w->H1d, w->M1, n_all, p, rd);
        l2_in = w->H1d;
    } else if (train && twin == TWIN_VARIATIONAL) {
        ng_locked_dropout_forward(w->H1, w->H1d, w->M1_lock, T_TOY, m, N_H, p, rd);
        l2_in = w->H1d;
    }

    if (train && twin == TWIN_NAIVE) {
        draw_mask(w->Mh2, n_all, p, rd);
        draw_mask(w->Mc2, n_all, p, rd);
        mh2 = w->Mh2; mc2 = w->Mc2;
    } else if (train && twin == TWIN_VARIATIONAL) {
        draw_locked_mask(w->Mh2, T_TOY, m, N_H, p, rd);
        mh2 = w->Mh2;
    }

    ng_lstm_drop_forward(l2_in, NULL, NULL, net->p.Wx2, net->p.Wh2, net->p.b2,
                         mh2, mc2, w->G2, w->C2, w->H2, T_TOY, m, N_H, N_H);

    const double *head_in = w->H2;
    if (train && (twin == TWIN_ZAREMBA || twin == TWIN_NAIVE)) {
        ng_dropout_forward(w->H2, w->H2d, w->M2, n_all, p, rd);
        head_in = w->H2d;
    } else if (train && twin == TWIN_VARIATIONAL) {
        ng_locked_dropout_forward(w->H2, w->H2d, w->M2_lock, T_TOY, m, N_H, p, rd);
        head_in = w->H2d;
    }

    ng_linear_forward(head_in, net->p.Why, net->p.by, w->LOGITS, T_TOY * m, N_H, V);
    return ng_softmax_ce_forward(w->LOGITS, Y, w->P, T_TOY * m, V);
}

static void backward(Net *net, Work *w, Twin twin) {
    const int m = M_TRAIN;
    const int n_all = T_TOY * m * N_H;
    const double *head_in = (twin == TWIN_NONE) ? w->H2 : w->H2d;
    const double *l2_in   = (twin == TWIN_NONE) ? w->H1 : w->H1d;
    const double *mh1 = (twin == TWIN_NAIVE || twin == TWIN_VARIATIONAL) ? w->Mh1 : NULL;
    const double *mc1 = (twin == TWIN_NAIVE) ? w->Mc1 : NULL;
    const double *mh2 = (twin == TWIN_NAIVE || twin == TWIN_VARIATIONAL) ? w->Mh2 : NULL;
    const double *mc2 = (twin == TWIN_NAIVE) ? w->Mc2 : NULL;

    ng_softmax_ce_backward(w->P, w->Y_tr, w->DLOGITS, T_TOY * m, V);
    ng_linear_backward(head_in, net->p.Why, w->DLOGITS, w->DH2d,
                       net->g.Why, net->g.by, T_TOY * m, N_H, V);

    const double *dh2 = w->DH2d;
    if (twin == TWIN_ZAREMBA || twin == TWIN_NAIVE) {
        ng_dropout_backward(w->M2, w->DH2d, w->DH2, n_all);
        dh2 = w->DH2;
    } else if (twin == TWIN_VARIATIONAL) {
        ng_locked_dropout_backward(w->M2_lock, w->DH2d, w->DH2, T_TOY, m, N_H);
        dh2 = w->DH2;
    }

    ng_lstm_drop_backward(l2_in, NULL, NULL, w->G2, w->C2, w->H2,
                          net->p.Wx2, net->p.Wh2, mh2, mc2, dh2,
                          w->DZ2, w->DC2, w->DH1d, NULL, NULL,
                          net->g.Wx2, net->g.Wh2, net->g.b2,
                          T_TOY, m, N_H, N_H, 0, 0);

    const double *dh1 = w->DH1d;
    if (twin == TWIN_ZAREMBA || twin == TWIN_NAIVE) {
        ng_dropout_backward(w->M1, w->DH1d, w->DH1, n_all);
        dh1 = w->DH1;
    } else if (twin == TWIN_VARIATIONAL) {
        ng_locked_dropout_backward(w->M1_lock, w->DH1d, w->DH1, T_TOY, m, N_H);
        dh1 = w->DH1;
    }

    ng_lstm_drop_backward(w->X_tr, NULL, NULL, w->G1, w->C1, w->H1,
                          net->p.Wx1, net->p.Wh1, mh1, mc1, dh1,
                          w->DZ1, w->DC1, NULL, NULL, NULL,
                          net->g.Wx1, net->g.Wh1, net->g.b1,
                          T_TOY, m, V, N_H, 0, 0);
}

static double closing_acc(const Work *w, const int *Y, int m) {
    int correct = 0;
    const double *P_last = w->P + (long)(T_TOY - 1) * m * V;
    const int    *Y_last = Y    + (long)(T_TOY - 1) * m;
    for (int i = 0; i < m; i++) {
        int best = 0;
        for (int c = 1; c < V; c++)
            if (P_last[i * V + c] > P_last[i * V + best]) best = c;
        if (best == Y_last[i]) correct++;
    }
    return (double)correct / (double)m;
}

static double l2_norm(const double *a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * a[i];
    return sqrt(s);
}

static void run_twin(Twin twin, Work *w) {
    Net *net = (Net *)malloc(sizeof *net);
    init_net(net);
    const int n_p = (int)(sizeof(StackedParams) / sizeof(double));
    const double p = TWIN_P[twin];
    NgRng rd;
    ng_rng_seed(&rd, DROP_SEED);
    double b1p = 1.0, b2p = 1.0;

    for (int step = 0; step < TOY_STEPS; step++) {
        forward(net, w, twin, p, w->X_tr, w->Y_tr, M_TRAIN, 1, &rd);
        backward(net, w, twin);
        ng_clip_grad_norm((double *)&net->g, n_p, CLIP);
        b1p *= ADAM_B1;
        b2p *= ADAM_B2;
        ng_adam_step((double *)&net->p, (double *)&net->g,
                     (double *)&net->m, (double *)&net->v,
                     n_p, TOY_LR, ADAM_B1, ADAM_B2, ADAM_EPS, 0.0,
                     1.0 - b1p, 1.0 - b2p);
    }

    double tr_loss = forward(net, w, twin, p, w->X_tr, w->Y_tr, M_TRAIN, 0, &rd);
    double tr_acc  = closing_acc(w, w->Y_tr, M_TRAIN);
    double va_loss = forward(net, w, twin, p, w->X_va, w->Y_va, M_VAL,   0, &rd);
    double va_acc  = closing_acc(w, w->Y_va, M_VAL);
    double wnorm   = l2_norm((const double *)&net->p, n_p);

    printf("FINAL %s tr_loss=%.17g tr_ppl=%.17g tr_close=%.17g "
           "va_loss=%.17g va_ppl=%.17g va_close=%.17g wnorm=%.17g\n",
           TWIN_NAME[twin], tr_loss, exp(tr_loss), tr_acc,
           va_loss, exp(va_loss), va_acc, wnorm);
    free(net);
}

/* Fixed-tensor fingerprint pinning ng_locked_dropout_* and ng_lstm_drop_*
 * (with both Mh and Mc, plus h0, c0, dX, dh0, dc0) directly against Python. */
static void reg_fingerprint(void) {
    enum { FT = 5, FM = 3, FI = 4, FH = 5, FN4 = 4 * FH };
    double X[FT * FM * FI], Yd[FT * FM * FI], mlock[FM * FI], dXd[FT * FM * FI];
    double h0[FM * FH], c0[FM * FH], Wx[FI * FN4], Wh[FH * FN4], b[FN4];
    double Mh[FT * FM * FH], Mc[FT * FM * FH];
    double G[FT * FM * FN4], C[FT * FM * FH], H[FT * FM * FH], dH[FT * FM * FH];
    double dZ[FT * FM * FN4], dC[FT * FM * FH], dX[FT * FM * FI];
    double dh0[FM * FH], dc0[FM * FH], dWx[FI * FN4], dWh[FH * FN4], db[FN4];

    NgRng r;
    ng_rng_seed(&r, 77);
    for (int i = 0; i < FT * FM * FI; i++) X[i]  = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FM * FH;      i++) h0[i] = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FM * FH;      i++) c0[i] = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FI * FN4;     i++) Wx[i] = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FH * FN4;     i++) Wh[i] = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FN4;          i++) b[i]  = 0.2 * ng_rng_signed(&r);
    for (int i = 0; i < FT * FM * FH; i++) dH[i] = 0.5 * ng_rng_signed(&r);

    ng_locked_dropout_forward(X, Yd, mlock, FT, FM, FI, 0.4, &r);
    draw_locked_mask(Mh, FT, FM, FH, 0.35, &r);
    draw_mask(Mc, FT * FM * FH, 0.25, &r);

    ng_lstm_drop_forward(Yd, h0, c0, Wx, Wh, b, Mh, Mc, G, C, H, FT, FM, FI, FH);
    ng_lstm_drop_backward(Yd, h0, c0, G, C, H, Wx, Wh, Mh, Mc, dH,
                          dZ, dC, dX, dh0, dc0, dWx, dWh, db,
                          FT, FM, FI, FH, 0, 0);
    ng_locked_dropout_backward(mlock, dX, dXd, FT, FM, FI);

    printf("FINAL reg yd=%.17g h=%.17g c=%.17g dxd=%.17g dh0=%.17g dc0=%.17g "
           "dwx=%.17g dwh=%.17g db=%.17g\n",
           l2_norm(Yd, FT * FM * FI), l2_norm(H, FT * FM * FH), l2_norm(C, FT * FM * FH),
           l2_norm(dXd, FT * FM * FI), l2_norm(dh0, FM * FH), l2_norm(dc0, FM * FH),
           l2_norm(dWx, FI * FN4), l2_norm(dWh, FH * FN4), l2_norm(db, FN4));
}

int main(void) {
    Work *w = (Work *)malloc(sizeof *w);
    if (!w) return 1;
    make_dataset(DATA_SEED, M_TRAIN, w->X_tr, w->Y_tr);
    make_dataset(TEST_SEED, M_VAL,   w->X_va, w->Y_va);

    for (int t = 0; t < 4; t++)
        run_twin((Twin)t, w);
    reg_fingerprint();

    free(w);
    return 0;
}
