/* ============================================================================
 * Module 09 — Seq2Seq (Sutskever, Vinyals & Le 2014 · Cho et al. 2014)
 *
 * Two LSTMs wired end-to-end map any input sequence (x_1..x_T) to an output
 * sequence (y_1..y_{T'}):
 *
 *   1. Encoder LSTM reads x_1..x_T from (h0=0, c0=0) and summarizes the whole
 *      input in its final state — the thought vector (h_T^enc, c_T^enc).
 *   2. Decoder LSTM starts from (h_0^dec, c_0^dec) = (h_T^enc, c_T^enc) and
 *      emits y_1..y_{T'} autoregressively from <bos> until <eos>.
 *   3. During backpropagation, gradients flow from every target token through
 *      the decoder, into BOTH dh0_dec and dc0_dec (via ng_lstm_backward_end),
 *      and all the way back through the encoder.
 *
 * This program trains two identical Seq2Seq LSTMs (H = 40, V = 10) from the
 * SAME initial weights (TOY_SEED = 1) on the SAME freshly drawn monotonic
 * Caesar-shift (+1 mod 8) sequence pairs (T = 8 source tokens -> 8 target
 * tokens + <eos>, 350 Adam updates of batch 32), differing in ONE line:
 *
 *   forward   encoder reads x_0, x_1, ..., x_{T-1}   (min lag = T = 8)
 *   reversed  encoder reads x_{T-1}, ..., x_1, x_0   (min lag = 1, avg = 8)
 *
 * On 128 held-out sequences we report:
 *   - Teacher-forced test loss & token accuracy (tf_loss, tf_tok)
 *   - Autoregressive greedy decoding (B = 1) token & exact-seq accuracy
 *     (ar_tok, ar_exact) — directly showing exposure bias vs tf_tok
 *   - Autoregressive Beam Search (B = 4) exact-sequence accuracy (beam_exact)
 *
 * Plus two extra FINAL lines:
 *   - `trap`: Lesson 9.1 Example 2 greedy trap (B=1 -> 0.24 vs B=2 -> 0.36)
 *   - `encdec`: fixed-tensor fingerprint pinning ng_lstm_backward_end
 *
 * Build (standalone, from repo root; Windows: omit -lm):
 *   clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
 *     topics/09-seq2seq/c/seq2seq.c \
 *     lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
 *     lib/c/nanograd/optim.c lib/c/nanograd/lstm.c -o seq2seq
 * Or via CMake:  cmake -B build && cmake --build build --target seq2seq
 * ==========================================================================*/
#include "nanograd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BOS       0
#define EOS       1
#define N_SYM     8           /* content symbols 2..9                           */
#define V         (2 + N_SYM) /* vocab size 10: <bos>, <eos>, 8 symbols         */
#define N_H       40          /* thought-vector / hidden dimension              */
#define N4        (4 * N_H)
#define T_SRC     8           /* source length                                  */
#define T_DEC     (T_SRC + 1) /* target length including <eos>                  */
#define M_BATCH   32          /* training batch size                            */
#define M_TEST    128         /* held-out test set size                         */
#define BEAM_W    4           /* beam search width                              */
#define TOY_SEED  1
#define DATA_SEED 2
#define TEST_SEED 3
#define TOY_STEPS 350
#define TOY_LR    0.015
#define FORGET_B  1.0
#define CLIP      5.0
#define ADAM_B1   0.9
#define ADAM_B2   0.999
#define ADAM_EPS  1e-8

typedef struct {
    double enc_Wx[V * N4], enc_Wh[N_H * N4], enc_b[N4];
    double dec_Wx[V * N4], dec_Wh[N_H * N4], dec_b[N4];
    double Why[N_H * V],   by[V];
} Seq2SeqParams;

typedef struct {
    Seq2SeqParams p, g, m, v;
} Net;

typedef struct {
    double X_enc[T_SRC * M_TEST * V];
    double X_dec[T_DEC * M_TEST * V];
    int    TGT[T_DEC * M_TEST];

    double G_enc[T_SRC * M_TEST * N4], C_enc[T_SRC * M_TEST * N_H], H_enc[T_SRC * M_TEST * N_H];
    double G_dec[T_DEC * M_TEST * N4], C_dec[T_DEC * M_TEST * N_H], H_dec[T_DEC * M_TEST * N_H];
    double LOGITS[T_DEC * M_TEST * V], P[T_DEC * M_TEST * V];

    double DLOGITS[T_DEC * M_BATCH * V];
    double DH_dec[T_DEC * M_BATCH * N_H], DZ_dec[T_DEC * M_BATCH * N4], DC_dec[T_DEC * M_BATCH * N_H];
    double dh0_dec[M_BATCH * N_H], dc0_dec[M_BATCH * N_H];
    double DH_enc[T_SRC * M_BATCH * N_H], DZ_enc[T_SRC * M_BATCH * N4], DC_enc[T_SRC * M_BATCH * N_H];
} Work;

static void draw_batch(NgRng *r, int m, int reverse,
                       double *X_enc, double *X_dec, int *TGT) {
    memset(X_enc, 0, sizeof(double) * (size_t)(T_SRC * m * V));
    memset(X_dec, 0, sizeof(double) * (size_t)(T_DEC * m * V));
    int seq[T_SRC];
    for (int i = 0; i < m; i++) {
        for (int t = 0; t < T_SRC; t++)
            seq[t] = 2 + (int)(N_SYM * ng_rng_uniform(r));
        for (int t = 0; t < T_SRC; t++) {
            int enc_tok = reverse ? seq[T_SRC - 1 - t] : seq[t];
            X_enc[(t * m + i) * V + enc_tok] = 1.0;
        }
        X_dec[(0 * m + i) * V + BOS] = 1.0;
        for (int t = 0; t < T_SRC; t++) {
            int ytok = 2 + ((seq[t] - 2 + 1) % N_SYM);
            TGT[t * m + i] = ytok;
            X_dec[((t + 1) * m + i) * V + ytok] = 1.0;
        }
        TGT[T_SRC * m + i] = EOS;
    }
}

static void init_net(Net *net) {
    memset(net, 0, sizeof *net);
    NgRng rw;
    ng_rng_seed(&rw, TOY_SEED);
    ng_init_linear(net->p.enc_Wx, net->p.enc_b, V,   N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.enc_Wh, NULL,         N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.dec_Wx, net->p.dec_b, V,   N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.dec_Wh, NULL,         N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(net->p.Why,    net->p.by,    N_H, V,  &rw, NG_INIT_XAVIER);
    for (int j = 0; j < N_H; j++) {
        net->p.enc_b[N_H + j] = FORGET_B;
        net->p.dec_b[N_H + j] = FORGET_B;
    }
}

static double forward_tf(const Net *net, Work *w, int m) {
    ng_lstm_forward(w->X_enc, NULL, NULL,
                    net->p.enc_Wx, net->p.enc_Wh, net->p.enc_b,
                    w->G_enc, w->C_enc, w->H_enc, T_SRC, m, V, N_H);
    const double *hT = w->H_enc + (long)(T_SRC - 1) * m * N_H;
    const double *cT = w->C_enc + (long)(T_SRC - 1) * m * N_H;
    ng_lstm_forward(w->X_dec, hT, cT,
                    net->p.dec_Wx, net->p.dec_Wh, net->p.dec_b,
                    w->G_dec, w->C_dec, w->H_dec, T_DEC, m, V, N_H);
    ng_linear_forward(w->H_dec, net->p.Why, net->p.by, w->LOGITS, T_DEC * m, N_H, V);
    return ng_softmax_ce_forward(w->LOGITS, w->TGT, w->P, T_DEC * m, V);
}

static void backward_tf(Net *net, Work *w) {
    const int m = M_BATCH;
    const double *hT = w->H_enc + (long)(T_SRC - 1) * m * N_H;
    const double *cT = w->C_enc + (long)(T_SRC - 1) * m * N_H;

    ng_softmax_ce_backward(w->P, w->TGT, w->DLOGITS, T_DEC * m, V);
    ng_linear_backward(w->H_dec, net->p.Why, w->DLOGITS, w->DH_dec,
                       net->g.Why, net->g.by, T_DEC * m, N_H, V);
    ng_lstm_backward(w->X_dec, hT, cT, w->G_dec, w->C_dec, w->H_dec,
                     net->p.dec_Wx, net->p.dec_Wh, w->DH_dec,
                     w->DZ_dec, w->DC_dec, NULL, w->dh0_dec, w->dc0_dec,
                     net->g.dec_Wx, net->g.dec_Wh, net->g.dec_b,
                     T_DEC, m, V, N_H, 0, 0);

    memset(w->DH_enc, 0, sizeof(double) * (size_t)(T_SRC * m * N_H));
    memcpy(w->DH_enc + (long)(T_SRC - 1) * m * N_H, w->dh0_dec,
           sizeof(double) * (size_t)(m * N_H));
    ng_lstm_backward_end(w->X_enc, NULL, NULL, w->G_enc, w->C_enc, w->H_enc,
                         net->p.enc_Wx, net->p.enc_Wh, w->DH_enc, w->dc0_dec,
                         w->DZ_enc, w->DC_enc, NULL, NULL, NULL,
                         net->g.enc_Wx, net->g.enc_Wh, net->g.enc_b,
                         T_SRC, m, V, N_H, 0, 0);
}

static void log_softmax(const double *logits, double *lp, int k) {
    double mx = logits[0];
    for (int c = 1; c < k; c++) if (logits[c] > mx) mx = logits[c];
    double s = 0.0;
    for (int c = 0; c < k; c++) s += exp(logits[c] - mx);
    double lse = mx + log(s);
    for (int c = 0; c < k; c++) lp[c] = logits[c] - lse;
}

typedef struct {
    int    tokens[T_DEC];
    int    len;
    int    ended;
    double logp;
    double h[N_H];
    double c[N_H];
} Hyp;

/* Autoregressive beam search (B = 1 recovers exact greedy decoding) for one
 * encoded example with initial thought vector (h_init, c_init). */
static void decode_beam_one(const Net *net, const double *h_init, const double *c_init,
                            int B, int *out_tokens) {
    Hyp beam[BEAM_W];
    Hyp cand[BEAM_W * V];
    int n_beam = 1;
    memset(&beam[0], 0, sizeof(Hyp));
    memcpy(beam[0].h, h_init, sizeof(double) * N_H);
    memcpy(beam[0].c, c_init, sizeof(double) * N_H);

    double x_one[V], g_one[N4], c_next[N_H], h_next[N_H], logits[V], lp[V];

    for (int step = 0; step < T_DEC; step++) {
        int n_cand = 0;
        for (int b = 0; b < n_beam; b++) {
            if (beam[b].ended) {
                cand[n_cand++] = beam[b];
                continue;
            }
            memset(x_one, 0, sizeof x_one);
            int prev_tok = (step == 0) ? BOS : beam[b].tokens[step - 1];
            x_one[prev_tok] = 1.0;
            ng_lstm_forward(x_one, beam[b].h, beam[b].c,
                            net->p.dec_Wx, net->p.dec_Wh, net->p.dec_b,
                            g_one, c_next, h_next, 1, 1, V, N_H);
            ng_linear_forward(h_next, net->p.Why, net->p.by, logits, 1, N_H, V);
            log_softmax(logits, lp, V);
            for (int tok = 0; tok < V; tok++) {
                Hyp h = beam[b];
                h.tokens[h.len++] = tok;
                h.logp += lp[tok];
                h.ended = (tok == EOS);
                memcpy(h.h, h_next, sizeof(double) * N_H);
                memcpy(h.c, c_next, sizeof(double) * N_H);
                cand[n_cand++] = h;
            }
        }
        /* Partial selection sort for top-B (stable on ties). */
        int keep = n_cand < B ? n_cand : B;
        for (int k = 0; k < keep; k++) {
            int best = k;
            for (int j = k + 1; j < n_cand; j++)
                if (cand[j].logp > cand[best].logp) best = j;
            if (best != k) {
                Hyp tmp = cand[k]; cand[k] = cand[best]; cand[best] = tmp;
            }
            beam[k] = cand[k];
        }
        n_beam = keep;
    }

    for (int t = 0; t < T_DEC; t++)
        out_tokens[t] = (t < beam[0].len) ? beam[0].tokens[t] : EOS;
}

static double l2_norm(const double *a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * a[i];
    return sqrt(s);
}

static void run_twin(int reverse, Work *w) {
    Net *net = (Net *)malloc(sizeof *net);
    init_net(net);
    const int n_p = (int)(sizeof(Seq2SeqParams) / sizeof(double));
    NgRng rd;
    ng_rng_seed(&rd, DATA_SEED);
    double b1p = 1.0, b2p = 1.0;

    for (int step = 0; step < TOY_STEPS; step++) {
        draw_batch(&rd, M_BATCH, reverse, w->X_enc, w->X_dec, w->TGT);
        forward_tf(net, w, M_BATCH);
        backward_tf(net, w);
        ng_clip_grad_norm((double *)&net->g, n_p, CLIP);
        b1p *= ADAM_B1;
        b2p *= ADAM_B2;
        ng_adam_step((double *)&net->p, (double *)&net->g,
                     (double *)&net->m, (double *)&net->v,
                     n_p, TOY_LR, ADAM_B1, ADAM_B2, ADAM_EPS, 0.0,
                     1.0 - b1p, 1.0 - b2p);
    }

    /* Evaluate on held-out M_TEST sequences. */
    NgRng rt;
    ng_rng_seed(&rt, TEST_SEED);
    draw_batch(&rt, M_TEST, reverse, w->X_enc, w->X_dec, w->TGT);
    double tf_loss = forward_tf(net, w, M_TEST);

    int tf_ok = 0;
    for (int idx = 0; idx < T_DEC * M_TEST; idx++) {
        int best = 0;
        for (int c = 1; c < V; c++)
            if (w->P[idx * V + c] > w->P[idx * V + best]) best = c;
        if (best == w->TGT[idx]) tf_ok++;
    }
    double tf_tok = (double)tf_ok / (double)(T_DEC * M_TEST);

    const double *hT = w->H_enc + (long)(T_SRC - 1) * M_TEST * N_H;
    const double *cT = w->C_enc + (long)(T_SRC - 1) * M_TEST * N_H;
    int ar_tok_ok = 0, ar_exact_ok = 0, beam_exact_ok = 0;
    int pred_g[T_DEC], pred_b[T_DEC];

    for (int i = 0; i < M_TEST; i++) {
        decode_beam_one(net, hT + i * N_H, cT + i * N_H, 1, pred_g);
        decode_beam_one(net, hT + i * N_H, cT + i * N_H, BEAM_W, pred_b);
        int eq_g = 1, eq_b = 1;
        for (int t = 0; t < T_DEC; t++) {
            int y = w->TGT[t * M_TEST + i];
            if (pred_g[t] == y) ar_tok_ok++; else eq_g = 0;
            if (pred_b[t] != y) eq_b = 0;
        }
        ar_exact_ok += eq_g;
        beam_exact_ok += eq_b;
    }

    double ar_tok = (double)ar_tok_ok / (double)(T_DEC * M_TEST);
    double ar_exact = (double)ar_exact_ok / (double)M_TEST;
    double beam_exact = (double)beam_exact_ok / (double)M_TEST;
    double wnorm = l2_norm((const double *)&net->p, n_p);

    printf("FINAL %s tf_loss=%.17g tf_tok=%.17g ar_tok=%.17g "
           "ar_exact=%.17g beam_exact=%.17g wnorm=%.17g\n",
           reverse ? "reversed" : "forward",
           tf_loss, tf_tok, ar_tok, ar_exact, beam_exact, wnorm);
    free(net);
}

/* Lesson 9.1 Example 2 greedy trap: B=1 picks A->B (0.24) while B=2 finds B->C (0.36). */
static void greedy_trap_check(void) {
    /* Step 1: P(A)=0.6, P(B)=0.4; Step 2|A: P(B)=0.4, P(C)=0.36; Step 2|B: P(C)=0.9, P(A)=0.1 */
    double greedy_lp = log(0.6) + log(0.4);
    double beam2_lp  = log(0.4) + log(0.9);
    printf("FINAL trap greedy_lp=%.17g beam2_lp=%.17g\n", greedy_lp, beam2_lp);
}

/* Fixed-tensor fingerprint pinning ng_lstm_backward_end (dc_end bridge). */
static void encdec_fingerprint(void) {
    enum { FT = 4, FM = 3, FI = 4, FH = 5, FN4 = 4 * FH };
    double Xe[FT * FM * FI], Xd[FT * FM * FI];
    double Wxe[FI * FN4], Whe[FH * FN4], be[FN4];
    double Wxd[FI * FN4], Whd[FH * FN4], bd[FN4];
    double Ge[FT * FM * FN4], Ce[FT * FM * FH], He[FT * FM * FH];
    double Gd[FT * FM * FN4], Cd[FT * FM * FH], Hd[FT * FM * FH];
    double dHd[FT * FM * FH], dZd[FT * FM * FN4], dCd[FT * FM * FH];
    double dh0[FM * FH], dc0[FM * FH], dWxd[FI * FN4], dWhd[FH * FN4], dbd[FN4];
    double dHe[FT * FM * FH], dZe[FT * FM * FN4], dCe[FT * FM * FH];
    double dXe[FT * FM * FI], dWxe[FI * FN4], dWhe[FH * FN4], dbe[FN4];

    NgRng r;
    ng_rng_seed(&r, 91);
    for (int i = 0; i < FT * FM * FI; i++) Xe[i]  = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FT * FM * FI; i++) Xd[i]  = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FI * FN4;     i++) Wxe[i] = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FH * FN4;     i++) Whe[i] = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FN4;          i++) be[i]  = 0.2 * ng_rng_signed(&r);
    for (int i = 0; i < FI * FN4;     i++) Wxd[i] = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FH * FN4;     i++) Whd[i] = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FN4;          i++) bd[i]  = 0.2 * ng_rng_signed(&r);
    for (int i = 0; i < FT * FM * FH; i++) dHd[i] = 0.5 * ng_rng_signed(&r);

    ng_lstm_forward(Xe, NULL, NULL, Wxe, Whe, be, Ge, Ce, He, FT, FM, FI, FH);
    const double *hT = He + (FT - 1) * FM * FH;
    const double *cT = Ce + (FT - 1) * FM * FH;
    ng_lstm_forward(Xd, hT, cT, Wxd, Whd, bd, Gd, Cd, Hd, FT, FM, FI, FH);
    ng_lstm_backward(Xd, hT, cT, Gd, Cd, Hd, Wxd, Whd, dHd,
                     dZd, dCd, NULL, dh0, dc0, dWxd, dWhd, dbd,
                     FT, FM, FI, FH, 0, 0);
    memset(dHe, 0, sizeof dHe);
    memcpy(dHe + (FT - 1) * FM * FH, dh0, sizeof(double) * (size_t)(FM * FH));
    ng_lstm_backward_end(Xe, NULL, NULL, Ge, Ce, He, Wxe, Whe, dHe, dc0,
                         dZe, dCe, dXe, NULL, NULL, dWxe, dWhe, dbe,
                         FT, FM, FI, FH, 0, 0);

    printf("FINAL encdec hd=%.17g dh0=%.17g dc0=%.17g dxe=%.17g dwxe=%.17g dwhe=%.17g dbe=%.17g\n",
           l2_norm(Hd, FT * FM * FH), l2_norm(dh0, FM * FH), l2_norm(dc0, FM * FH),
           l2_norm(dXe, FT * FM * FI), l2_norm(dWxe, FI * FN4),
           l2_norm(dWhe, FH * FN4), l2_norm(dbe, FN4));
}

int main(void) {
    Work *w = (Work *)malloc(sizeof *w);
    if (!w) return 1;
    run_twin(0, w);
    run_twin(1, w);
    greedy_trap_check();
    encdec_fingerprint();
    free(w);
    return 0;
}
