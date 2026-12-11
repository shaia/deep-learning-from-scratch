/* ============================================================================
 * Module 10 — Attention (Bahdanau, Cho & Bengio 2014 · Luong et al. 2015)
 *
 * Module 09's plain Seq2Seq compresses the whole source sentence into a single
 * fixed-size thought vector v = (h_T, c_T), collapsing on longer sequences and
 * non-monotonic reorderings. Soft attention keeps ALL T encoder annotations
 * {h_0..h_{T-1}} and computes a fresh dynamic context vector at every decoder
 * step i:
 *
 *   e_{ij} = score(s_i, h_j),   alpha_{ij} = softmax_j(e_{ij}),
 *   c_i = sum_j alpha_{ij} h_j
 *
 * nanograd gained `ng_dot_attn_{forward,backward}` and
 * `ng_bahdanau_attn_{forward,backward}` in lib/c/nanograd/attn.c. This program
 * trains three twins (H = 24, V = 10, 350 Adam updates of batch 32) on a
 * non-monotonic phrase-reordering translation task (T = 10 -> T' = 11):
 *   - First 6 tokens (0..5) translate monotonically (+1 mod 8): main diagonal.
 *   - Last 4 tokens (6..9) reverse (9, 8, 7, 6): 4x4 anti-diagonal block
 *     (mirroring Bahdanau Fig. 3 "European Economic Area" <-> "zone economique
 *     europeenne"), followed by <eos>.
 *
 * Three twins from identical encoder/decoder weights (TOY_SEED = 1):
 *   seq2seq   plain Module 09 bottleneck (no attention)  -> ~0% exact acc
 *   luong     Luong general bilinear (s W_a) . h_j       -> ~100% exact acc
 *   bahdanau  Bahdanau additive v_a^T tanh(s Wa + h Ua)  -> ~100% exact acc
 *
 * Both attention twins learn the exact [0,1,2,3,4,5,9,8,7,6] alignment peaks
 * end-to-end with zero alignment supervision. One extra FINAL line (`attn`)
 * fingerprints both attention primitives directly on fixed LCG tensors.
 *
 * Build (standalone, from repo root; Windows: omit -lm):
 *   clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
 *     topics/10-attention/c/attention.c \
 *     lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
 *     lib/c/nanograd/optim.c lib/c/nanograd/lstm.c lib/c/nanograd/attn.c -o attention
 * Or via CMake:  cmake -B build && cmake --build build --target attention
 * ==========================================================================*/
#include "nanograd.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BOS       0
#define EOS       1
#define N_SYM     8
#define V         (2 + N_SYM)
#define N_H       24
#define N4        (4 * N_H)
#define T_SRC     10
#define T_DEC     (T_SRC + 1)
#define M_BATCH   32
#define M_TEST    128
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

static const int ALIGN[T_SRC] = {0, 1, 2, 3, 4, 5, 9, 8, 7, 6};

typedef enum { MODE_SEQ2SEQ, MODE_LUONG, MODE_BAHDANAU } Mode;
static const char *const MODE_NAME[] = {"seq2seq", "luong", "bahdanau"};

typedef struct {
    double enc_Wx[V * N4], enc_Wh[N_H * N4], enc_b[N4];
    double dec_Wx[V * N4], dec_Wh[N_H * N4], dec_b[N4];
    double Why[N_H * V],   by[V];
} Seq2SeqParams;

typedef struct {
    double enc_Wx[V * N4], enc_Wh[N_H * N4], enc_b[N4];
    double dec_Wx[V * N4], dec_Wh[N_H * N4], dec_b[N4];
    double Wq[N_H * N_H];
    double Why[2 * N_H * V], by[V];
} LuongParams;

typedef struct {
    double enc_Wx[V * N4], enc_Wh[N_H * N4], enc_b[N4];
    double dec_Wx[V * N4], dec_Wh[N_H * N4], dec_b[N4];
    double Wa[N_H * N_H],  Ua[N_H * N_H],    va[N_H];
    double Why[2 * N_H * V], by[V];
} BahdanauParams;

/* Unified workspace sized for M_TEST. */
typedef struct {
    double X_enc[T_SRC * M_TEST * V];
    double X_dec[T_DEC * M_TEST * V];
    int    TGT[T_DEC * M_TEST];

    double G_enc[T_SRC * M_TEST * N4], C_enc[T_SRC * M_TEST * N_H], H_enc[T_SRC * M_TEST * N_H];
    double G_dec[T_DEC * M_TEST * N4], C_dec[T_DEC * M_TEST * N_H], H_dec[T_DEC * M_TEST * N_H];
    double Q[T_DEC * M_TEST * N_H];
    double M_bah[T_DEC * T_SRC * M_TEST * N_H];
    double A[T_DEC * M_TEST * T_SRC];
    double Ctx[T_DEC * M_TEST * N_H];
    double CAT[T_DEC * M_TEST * 2 * N_H];
    double LOGITS[T_DEC * M_TEST * V], P[T_DEC * M_TEST * V];

    /* Backward buffers (M_BATCH) */
    double DLOGITS[T_DEC * M_BATCH * V];
    double DCAT[T_DEC * M_BATCH * 2 * N_H];
    double DH_dec_head[T_DEC * M_BATCH * N_H], DCtx[T_DEC * M_BATCH * N_H];
    double DQ[T_DEC * M_BATCH * N_H], DH_dec_q[T_DEC * M_BATCH * N_H];
    double DH_dec[T_DEC * M_BATCH * N_H];
    double DZ_dec[T_DEC * M_BATCH * N4], DC_dec[T_DEC * M_BATCH * N_H];
    double dh0_dec[M_BATCH * N_H], dc0_dec[M_BATCH * N_H];
    double DH_enc[T_SRC * M_BATCH * N_H];
    double DZ_enc[T_SRC * M_BATCH * N4], DC_enc[T_SRC * M_BATCH * N_H];
} Work;

static void draw_batch(NgRng *r, int m, double *X_enc, double *X_dec, int *TGT) {
    memset(X_enc, 0, sizeof(double) * (size_t)(T_SRC * m * V));
    memset(X_dec, 0, sizeof(double) * (size_t)(T_DEC * m * V));
    int seq[T_SRC];
    for (int i = 0; i < m; i++) {
        for (int t = 0; t < T_SRC; t++) {
            seq[t] = 2 + (int)(N_SYM * ng_rng_uniform(r));
            X_enc[(t * m + i) * V + seq[t]] = 1.0;
        }
        X_dec[(0 * m + i) * V + BOS] = 1.0;
        for (int t = 0; t < T_SRC; t++) {
            int ytok = 2 + ((seq[ALIGN[t]] - 2 + 1) % N_SYM);
            TGT[t * m + i] = ytok;
            X_dec[((t + 1) * m + i) * V + ytok] = 1.0;
        }
        TGT[T_SRC * m + i] = EOS;
    }
}

static void concat_hd_ctx(const double *Hd, const double *Ctx, double *CAT, int rows) {
    for (int r = 0; r < rows; r++) {
        memcpy(CAT + r * 2 * N_H,       Hd  + r * N_H, sizeof(double) * N_H);
        memcpy(CAT + r * 2 * N_H + N_H, Ctx + r * N_H, sizeof(double) * N_H);
    }
}

static void split_dcat(const double *DCAT, double *dHd, double *dCtx, int rows) {
    for (int r = 0; r < rows; r++) {
        memcpy(dHd  + r * N_H, DCAT + r * 2 * N_H,       sizeof(double) * N_H);
        memcpy(dCtx + r * N_H, DCAT + r * 2 * N_H + N_H, sizeof(double) * N_H);
    }
}

static double l2_norm(const double *a, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * a[i];
    return sqrt(s);
}

static void run_mode(Mode mode, Work *w) {
    int n_p = 0;
    if (mode == MODE_SEQ2SEQ)       n_p = (int)(sizeof(Seq2SeqParams)  / sizeof(double));
    else if (mode == MODE_LUONG)    n_p = (int)(sizeof(LuongParams)    / sizeof(double));
    else                            n_p = (int)(sizeof(BahdanauParams) / sizeof(double));

    double *pbuf = (double *)calloc((size_t)n_p, sizeof(double));
    double *gbuf = (double *)calloc((size_t)n_p, sizeof(double));
    double *mbuf = (double *)calloc((size_t)n_p, sizeof(double));
    double *vbuf = (double *)calloc((size_t)n_p, sizeof(double));

    /* Pointers into pbuf / gbuf (enc & dec share exact prefix layout). */
    Seq2SeqParams  *sp = (Seq2SeqParams *)pbuf,  *sg = (Seq2SeqParams *)gbuf;
    LuongParams    *lp = (LuongParams *)pbuf,    *lg = (LuongParams *)gbuf;
    BahdanauParams *bp = (BahdanauParams *)pbuf, *bg = (BahdanauParams *)gbuf;

    NgRng rw;
    ng_rng_seed(&rw, TOY_SEED);
    ng_init_linear(sp->enc_Wx, sp->enc_b, V,   N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(sp->enc_Wh, NULL,      N_H, N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(sp->dec_Wx, sp->dec_b, V,   N4, &rw, NG_INIT_XAVIER);
    ng_init_linear(sp->dec_Wh, NULL,      N_H, N4, &rw, NG_INIT_XAVIER);
    for (int j = 0; j < N_H; j++) {
        sp->enc_b[N_H + j] = FORGET_B;
        sp->dec_b[N_H + j] = FORGET_B;
    }
    if (mode == MODE_SEQ2SEQ) {
        ng_init_linear(sp->Why, sp->by, N_H, V, &rw, NG_INIT_XAVIER);
    } else if (mode == MODE_LUONG) {
        ng_init_linear(lp->Wq, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
        ng_init_linear(lp->Why, lp->by, 2 * N_H, V, &rw, NG_INIT_XAVIER);
    } else {
        ng_init_linear(bp->Wa, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
        ng_init_linear(bp->Ua, NULL, N_H, N_H, &rw, NG_INIT_XAVIER);
        double vstd = 1.0 / sqrt((double)N_H);
        for (int a = 0; a < N_H; a++) bp->va[a] = ng_rng_normal(&rw) * vstd;
        ng_init_linear(bp->Why, bp->by, 2 * N_H, V, &rw, NG_INIT_XAVIER);
    }

    NgRng rd;
    ng_rng_seed(&rd, DATA_SEED);
    double b1p = 1.0, b2p = 1.0;

    for (int step = 0; step < TOY_STEPS; step++) {
        draw_batch(&rd, M_BATCH, w->X_enc, w->X_dec, w->TGT);
        ng_lstm_forward(w->X_enc, NULL, NULL, sp->enc_Wx, sp->enc_Wh, sp->enc_b,
                        w->G_enc, w->C_enc, w->H_enc, T_SRC, M_BATCH, V, N_H);
        const double *hT = w->H_enc + (long)(T_SRC - 1) * M_BATCH * N_H;
        const double *cT = w->C_enc + (long)(T_SRC - 1) * M_BATCH * N_H;
        ng_lstm_forward(w->X_dec, hT, cT, sp->dec_Wx, sp->dec_Wh, sp->dec_b,
                        w->G_dec, w->C_dec, w->H_dec, T_DEC, M_BATCH, V, N_H);

        if (mode == MODE_SEQ2SEQ) {
            ng_linear_forward(w->H_dec, sp->Why, sp->by, w->LOGITS, T_DEC * M_BATCH, N_H, V);
        } else if (mode == MODE_LUONG) {
            ng_linear_forward(w->H_dec, lp->Wq, NULL, w->Q, T_DEC * M_BATCH, N_H, N_H);
            ng_dot_attn_forward(w->Q, w->H_enc, w->A, w->Ctx, T_DEC, T_SRC, M_BATCH, N_H, 1.0);
            concat_hd_ctx(w->H_dec, w->Ctx, w->CAT, T_DEC * M_BATCH);
            ng_linear_forward(w->CAT, lp->Why, lp->by, w->LOGITS, T_DEC * M_BATCH, 2 * N_H, V);
        } else {
            ng_bahdanau_attn_forward(w->H_dec, w->H_enc, bp->Wa, bp->Ua, bp->va,
                                     w->M_bah, w->A, w->Ctx,
                                     T_DEC, T_SRC, M_BATCH, N_H, N_H, N_H);
            concat_hd_ctx(w->H_dec, w->Ctx, w->CAT, T_DEC * M_BATCH);
            ng_linear_forward(w->CAT, bp->Why, bp->by, w->LOGITS, T_DEC * M_BATCH, 2 * N_H, V);
        }
        ng_softmax_ce_forward(w->LOGITS, w->TGT, w->P, T_DEC * M_BATCH, V);

        /* Backward */
        ng_softmax_ce_backward(w->P, w->TGT, w->DLOGITS, T_DEC * M_BATCH, V);
        if (mode == MODE_SEQ2SEQ) {
            ng_linear_backward(w->H_dec, sp->Why, w->DLOGITS, w->DH_dec,
                               sg->Why, sg->by, T_DEC * M_BATCH, N_H, V);
            memset(w->DH_enc, 0, sizeof(double) * (size_t)(T_SRC * M_BATCH * N_H));
        } else if (mode == MODE_LUONG) {
            ng_linear_backward(w->CAT, lp->Why, w->DLOGITS, w->DCAT,
                               lg->Why, lg->by, T_DEC * M_BATCH, 2 * N_H, V);
            split_dcat(w->DCAT, w->DH_dec_head, w->DCtx, T_DEC * M_BATCH);
            ng_dot_attn_backward(w->Q, w->H_enc, w->A, w->DCtx, w->DQ, w->DH_enc,
                                 T_DEC, T_SRC, M_BATCH, N_H, 1.0);
            ng_linear_backward(w->H_dec, lp->Wq, w->DQ, w->DH_dec_q,
                               lg->Wq, NULL, T_DEC * M_BATCH, N_H, N_H);
            ng_add(w->DH_dec_head, w->DH_dec_q, w->DH_dec, T_DEC * M_BATCH * N_H);
        } else {
            ng_linear_backward(w->CAT, bp->Why, w->DLOGITS, w->DCAT,
                               bg->Why, bg->by, T_DEC * M_BATCH, 2 * N_H, V);
            split_dcat(w->DCAT, w->DH_dec_head, w->DCtx, T_DEC * M_BATCH);
            ng_bahdanau_attn_backward(w->H_dec, w->H_enc, bp->Wa, bp->Ua, bp->va,
                                      w->M_bah, w->A, w->DCtx, w->DQ, w->DH_enc,
                                      bg->Wa, bg->Ua, bg->va,
                                      T_DEC, T_SRC, M_BATCH, N_H, N_H, N_H);
            ng_add(w->DH_dec_head, w->DQ, w->DH_dec, T_DEC * M_BATCH * N_H);
        }

        ng_lstm_backward(w->X_dec, hT, cT, w->G_dec, w->C_dec, w->H_dec,
                         sp->dec_Wx, sp->dec_Wh, w->DH_dec,
                         w->DZ_dec, w->DC_dec, NULL, w->dh0_dec, w->dc0_dec,
                         sg->dec_Wx, sg->dec_Wh, sg->dec_b,
                         T_DEC, M_BATCH, V, N_H, 0, 0);
        ng_add(w->DH_enc + (long)(T_SRC - 1) * M_BATCH * N_H, w->dh0_dec,
               w->DH_enc + (long)(T_SRC - 1) * M_BATCH * N_H, M_BATCH * N_H);
        ng_lstm_backward_end(w->X_enc, NULL, NULL, w->G_enc, w->C_enc, w->H_enc,
                             sp->enc_Wx, sp->enc_Wh, w->DH_enc, w->dc0_dec,
                             w->DZ_enc, w->DC_enc, NULL, NULL, NULL,
                             sg->enc_Wx, sg->enc_Wh, sg->enc_b,
                             T_SRC, M_BATCH, V, N_H, 0, 0);

        ng_clip_grad_norm(gbuf, n_p, CLIP);
        b1p *= ADAM_B1;
        b2p *= ADAM_B2;
        ng_adam_step(pbuf, gbuf, mbuf, vbuf, n_p, TOY_LR,
                     ADAM_B1, ADAM_B2, ADAM_EPS, 0.0, 1.0 - b1p, 1.0 - b2p);
    }

    /* Evaluate on M_TEST held-out sequences */
    NgRng rt;
    ng_rng_seed(&rt, TEST_SEED);
    draw_batch(&rt, M_TEST, w->X_enc, w->X_dec, w->TGT);
    ng_lstm_forward(w->X_enc, NULL, NULL, sp->enc_Wx, sp->enc_Wh, sp->enc_b,
                    w->G_enc, w->C_enc, w->H_enc, T_SRC, M_TEST, V, N_H);
    const double *hT = w->H_enc + (long)(T_SRC - 1) * M_TEST * N_H;
    const double *cT = w->C_enc + (long)(T_SRC - 1) * M_TEST * N_H;
    ng_lstm_forward(w->X_dec, hT, cT, sp->dec_Wx, sp->dec_Wh, sp->dec_b,
                    w->G_dec, w->C_dec, w->H_dec, T_DEC, M_TEST, V, N_H);

    double align_acc = 0.0, mean_ent = 0.0;
    if (mode == MODE_SEQ2SEQ) {
        ng_linear_forward(w->H_dec, sp->Why, sp->by, w->LOGITS, T_DEC * M_TEST, N_H, V);
    } else {
        if (mode == MODE_LUONG) {
            ng_linear_forward(w->H_dec, lp->Wq, NULL, w->Q, T_DEC * M_TEST, N_H, N_H);
            ng_dot_attn_forward(w->Q, w->H_enc, w->A, w->Ctx, T_DEC, T_SRC, M_TEST, N_H, 1.0);
            concat_hd_ctx(w->H_dec, w->Ctx, w->CAT, T_DEC * M_TEST);
            ng_linear_forward(w->CAT, lp->Why, lp->by, w->LOGITS, T_DEC * M_TEST, 2 * N_H, V);
        } else {
            ng_bahdanau_attn_forward(w->H_dec, w->H_enc, bp->Wa, bp->Ua, bp->va,
                                     w->M_bah, w->A, w->Ctx,
                                     T_DEC, T_SRC, M_TEST, N_H, N_H, N_H);
            concat_hd_ctx(w->H_dec, w->Ctx, w->CAT, T_DEC * M_TEST);
            ng_linear_forward(w->CAT, bp->Why, bp->by, w->LOGITS, T_DEC * M_TEST, 2 * N_H, V);
        }
        int hit = 0;
        for (int t = 0; t < T_SRC; t++) {
            double col_avg[T_SRC];
            for (int k = 0; k < T_SRC; k++) col_avg[k] = 0.0;
            for (int i = 0; i < M_TEST; i++) {
                const double *ai = w->A + ((long)t * M_TEST + i) * T_SRC;
                for (int k = 0; k < T_SRC; k++) {
                    col_avg[k] += ai[k];
                    if (ai[k] > 1e-12) mean_ent += -ai[k] * log(ai[k]);
                }
            }
            int best = 0;
            for (int k = 1; k < T_SRC; k++) if (col_avg[k] > col_avg[best]) best = k;
            if (best == ALIGN[t]) hit++;
        }
        align_acc = (double)hit / (double)T_SRC;
        mean_ent /= (double)(T_SRC * M_TEST);
    }
    double tf_loss = ng_softmax_ce_forward(w->LOGITS, w->TGT, w->P, T_DEC * M_TEST, V);

    /* Autoregressive greedy decoding on M_TEST */
    double h_cur[M_TEST * N_H], c_cur[M_TEST * N_H], x_step[M_TEST * V];
    double g_step[M_TEST * N4], c_next[M_TEST * N_H], h_next[M_TEST * N_H];
    double q_step[M_TEST * N_H], m_step[T_SRC * M_TEST * N_H], a_step[M_TEST * T_SRC];
    double ctx_step[M_TEST * N_H], cat_step[M_TEST * 2 * N_H], log_step[M_TEST * V];
    int tok[M_TEST], eq[M_TEST];
    memcpy(h_cur, hT, sizeof h_cur);
    memcpy(c_cur, cT, sizeof c_cur);
    for (int i = 0; i < M_TEST; i++) { tok[i] = BOS; eq[i] = 1; }

    int ar_tok_ok = 0;
    for (int t = 0; t < T_DEC; t++) {
        memset(x_step, 0, sizeof x_step);
        for (int i = 0; i < M_TEST; i++) x_step[i * V + tok[i]] = 1.0;
        ng_lstm_forward(x_step, h_cur, c_cur, sp->dec_Wx, sp->dec_Wh, sp->dec_b,
                        g_step, c_next, h_next, 1, M_TEST, V, N_H);
        memcpy(h_cur, h_next, sizeof h_cur);
        memcpy(c_cur, c_next, sizeof c_cur);
        if (mode == MODE_SEQ2SEQ) {
            ng_linear_forward(h_cur, sp->Why, sp->by, log_step, M_TEST, N_H, V);
        } else if (mode == MODE_LUONG) {
            ng_linear_forward(h_cur, lp->Wq, NULL, q_step, M_TEST, N_H, N_H);
            ng_dot_attn_forward(q_step, w->H_enc, a_step, ctx_step, 1, T_SRC, M_TEST, N_H, 1.0);
            concat_hd_ctx(h_cur, ctx_step, cat_step, M_TEST);
            ng_linear_forward(cat_step, lp->Why, lp->by, log_step, M_TEST, 2 * N_H, V);
        } else {
            ng_bahdanau_attn_forward(h_cur, w->H_enc, bp->Wa, bp->Ua, bp->va,
                                     m_step, a_step, ctx_step,
                                     1, T_SRC, M_TEST, N_H, N_H, N_H);
            concat_hd_ctx(h_cur, ctx_step, cat_step, M_TEST);
            ng_linear_forward(cat_step, bp->Why, bp->by, log_step, M_TEST, 2 * N_H, V);
        }
        for (int i = 0; i < M_TEST; i++) {
            int best = 0;
            for (int c = 1; c < V; c++)
                if (log_step[i * V + c] > log_step[i * V + best]) best = c;
            tok[i] = best;
            if (best == w->TGT[t * M_TEST + i]) ar_tok_ok++; else eq[i] = 0;
        }
    }
    int ar_exact_ok = 0;
    for (int i = 0; i < M_TEST; i++) ar_exact_ok += eq[i];

    printf("FINAL %s tf_loss=%.17g ar_tok=%.17g ar_exact=%.17g align_acc=%.17g entropy=%.17g wnorm=%.17g\n",
           MODE_NAME[mode], tf_loss, (double)ar_tok_ok / (double)(T_DEC * M_TEST),
           (double)ar_exact_ok / (double)M_TEST, align_acc, mean_ent, l2_norm(pbuf, n_p));

    free(pbuf); free(gbuf); free(mbuf); free(vbuf);
}

/* Fixed-tensor fingerprint pinning ng_dot_attn_* and ng_bahdanau_attn_*. */
static void attn_fingerprint(void) {
    enum { FQ = 4, FK = 5, FM = 3, FD = 6, FA = 5 };
    double Q[FQ * FM * FD], H[FK * FM * FD], dCtx[FQ * FM * FD];
    double A1[FQ * FM * FK], Ctx1[FQ * FM * FD], dQ1[FQ * FM * FD], dH1[FK * FM * FD];
    double Wa[FD * FA], Ua[FD * FA], va[FA], M[FQ * FK * FM * FA];
    double A2[FQ * FM * FK], Ctx2[FQ * FM * FD], dQ2[FQ * FM * FD], dH2[FK * FM * FD];
    double dWa[FD * FA], dUa[FD * FA], dva[FA];

    NgRng r;
    ng_rng_seed(&r, 101);
    for (int i = 0; i < FQ * FM * FD; i++) Q[i]    = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FK * FM * FD; i++) H[i]    = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FQ * FM * FD; i++) dCtx[i] = 0.5 * ng_rng_signed(&r);
    for (int i = 0; i < FD * FA;      i++) Wa[i]   = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FD * FA;      i++) Ua[i]   = 0.4 * ng_rng_signed(&r);
    for (int i = 0; i < FA;           i++) va[i]   = 0.4 * ng_rng_signed(&r);

    ng_dot_attn_forward(Q, H, A1, Ctx1, FQ, FK, FM, FD, 1.0 / sqrt((double)FD));
    ng_dot_attn_backward(Q, H, A1, dCtx, dQ1, dH1, FQ, FK, FM, FD, 1.0 / sqrt((double)FD));

    ng_bahdanau_attn_forward(Q, H, Wa, Ua, va, M, A2, Ctx2, FQ, FK, FM, FD, FD, FA);
    ng_bahdanau_attn_backward(Q, H, Wa, Ua, va, M, A2, dCtx, dQ2, dH2, dWa, dUa, dva,
                              FQ, FK, FM, FD, FD, FA);

    printf("FINAL attn dot_ctx=%.17g dot_dq=%.17g dot_dh=%.17g "
           "bah_ctx=%.17g bah_dq=%.17g bah_dh=%.17g bah_dwa=%.17g bah_dua=%.17g bah_dva=%.17g\n",
           l2_norm(Ctx1, FQ * FM * FD), l2_norm(dQ1, FQ * FM * FD), l2_norm(dH1, FK * FM * FD),
           l2_norm(Ctx2, FQ * FM * FD), l2_norm(dQ2, FQ * FM * FD), l2_norm(dH2, FK * FM * FD),
           l2_norm(dWa, FD * FA), l2_norm(dUa, FD * FA), l2_norm(dva, FA));
}

int main(void) {
    Work *w = (Work *)malloc(sizeof *w);
    if (!w) return 1;
    run_mode(MODE_SEQ2SEQ, w);
    run_mode(MODE_LUONG, w);
    run_mode(MODE_BAHDANAU, w);
    attn_fingerprint();
    free(w);
    return 0;
}
