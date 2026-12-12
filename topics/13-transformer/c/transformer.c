/* Module 13. Each position reads a weighted mixture of earlier characters
 * and itself. A small causal decoder after Vaswani et al. (2017). */
#include "nanograd.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { T = 8, D = 8, HEADS = 2, WIDTH = D / HEADS, VOCAB = 4, FF = 2*D,
       N = T*D, STEPS = 80 };
/* A single Adam vector holds the eight matrices in Python dictionary order. */
enum { EMB = 0, QUERY = VOCAB*D, KEY = QUERY+D*D, VALUE = KEY+D*D,
       OUT = VALUE+D*D, UP = OUT+D*D, DOWN = UP+D*FF, READ = DOWN+FF*D,
       PARAMS = READ+D*VOCAB };

typedef struct {
    double x[N], q[N], k[N], v[N], a[HEADS][T][T], z[N];
    double h[N], inv1[T], r[T*FF], y[N], inv2[T], prob[T*VOCAB];
} Cache;

/* Post-residual LayerNorm, in place. Each token has independent statistics. */
static void normalize(double *x, double *inv) {
    for (int i = 0; i < T; i++, x += D) {
        double mean = 0, var = 0;
        for (int k = 0; k < D; k++) mean += x[k] / D;
        for (int k = 0; k < D; k++) {
            x[k] -= mean;
            var += x[k]*x[k] / D;
        }
        inv[i] = 1 / sqrt(var + 1e-5);
        for (int k = 0; k < D; k++) x[k] *= inv[i];
    }
}

/* Differentiate the mean and the inverse standard deviation. */
static void norm_backward(double *dy, const double *y, const double *inv) {
    for (int i = 0; i < T; i++, dy += D, y += D) {
        double mean = 0, dot = 0;
        for (int k = 0; k < D; k++) {
            mean += dy[k] / D;
            dot += dy[k]*y[k] / D;
        }
        for (int k = 0; k < D; k++) dy[k] = inv[i]*(dy[k] - mean - y[k]*dot);
    }
}

/* The head occupies WIDTH adjacent columns of each T x D matrix.
 * Stopping at j=i implements the causal mask before softmax. */
static void attention(Cache *c) {
    memset(c->z, 0, sizeof c->z);
    for (int h = 0; h < HEADS; h++) {
        for (int i = 0; i < T; i++) {
            double *a = c->a[h][i];
            double largest = -INFINITY, sum = 0;
            for (int j = 0; j <= i; j++) {
                double dot = 0;
                for (int k = h*WIDTH; k < (h+1)*WIDTH; k++)
                    dot += c->q[i*D+k] * c->k[j*D+k];
                a[j] = dot / sqrt(WIDTH);
                largest = fmax(largest, a[j]);
            }
            for (int j = 0; j <= i; j++) sum += (a[j] = exp(a[j]-largest));
            for (int j = 0; j <= i; j++) {
                a[j] /= sum;
                for (int k = h*WIDTH; k < (h+1)*WIDTH; k++)
                    c->z[i*D+k] += a[j] * c->v[j*D+k];
            }
        }
    }
}

/* Input ids[0:T], labels ids[1:T+1]. Cache all activations for backward. */
static double forward(const double *p, const int *ids, Cache *c) {
    for (int i = 0; i < T; i++) {
        for (int k = 0; k < D; k += 2) {
            double angle = i / pow(10000., (double)k/D);
            c->x[i*D+k] = p[ids[i]*D+k] + sin(angle);
            c->x[i*D+k+1] = p[ids[i]*D+k+1] + cos(angle);
        }
    }
    ng_linear_forward(c->x, p+QUERY, NULL, c->q, T, D, D);
    ng_linear_forward(c->x, p+KEY, NULL, c->k, T, D, D);
    ng_linear_forward(c->x, p+VALUE, NULL, c->v, T, D, D);
    attention(c);
    ng_linear_forward(c->z, p+OUT, NULL, c->h, T, D, D);
    ng_add(c->x, c->h, c->h, N);
    normalize(c->h, c->inv1);
    ng_linear_forward(c->h, p+UP, NULL, c->r, T, D, FF);
    ng_relu_forward(c->r, c->r, T*FF);
    ng_linear_forward(c->r, p+DOWN, NULL, c->y, T, FF, D);
    ng_add(c->h, c->y, c->y, N);
    normalize(c->y, c->inv2);
    double logits[T*VOCAB];
    ng_linear_forward(c->y, p+READ, NULL, logits, T, D, VOCAB);
    return ng_softmax_ce_forward(logits, ids+1, c->prob, T, VOCAB);
}

/* Each key and value receives contributions from all later queries. */
static void attention_backward(const Cache *c, const double *dz,
                               double *dq, double *dk, double *dv) {
    for (int h = 0; h < HEADS; h++) {
        for (int i = 0; i < T; i++) {
            const double *a = c->a[h][i];
            double da[T] = {0}, mean = 0;
            for (int j = 0; j <= i; j++) {
                for (int k = h*WIDTH; k < (h+1)*WIDTH; k++) {
                    da[j] += dz[i*D+k] * c->v[j*D+k];
                    dv[j*D+k] += a[j] * dz[i*D+k];
                }
                mean += da[j]*a[j];
            }
            for (int j = 0; j <= i; j++) {
                double ds = a[j]*(da[j]-mean) / sqrt(WIDTH);
                for (int k = h*WIDTH; k < (h+1)*WIDTH; k++) {
                    dq[i*D+k] += ds * c->k[j*D+k];
                    dk[j*D+k] += ds * c->q[i*D+k];
                }
            }
        }
    }
}

/* Reverse both residual branches and scatter-add into shared embedding rows. */
static void backward(const double *p, const int *ids, const Cache *c, double *g) {
    double dl[T*VOCAB], du[N], dr[T*FF], dx[N], dz[N], branch[N];
    double dq[N] = {0}, dk[N] = {0}, dv[N] = {0};
    ng_softmax_ce_backward(c->prob, ids+1, dl, T, VOCAB);
    ng_linear_backward(c->y, p+READ, dl, du, g+READ, NULL, T, D, VOCAB);
    norm_backward(du, c->y, c->inv2);
    ng_linear_backward(c->r, p+DOWN, du, dr, g+DOWN, NULL, T, FF, D);
    ng_relu_backward(c->r, dr, dr, T*FF);
    ng_linear_backward(c->h, p+UP, dr, dx, g+UP, NULL, T, D, FF);
    ng_add(dx, du, dx, N);
    norm_backward(dx, c->h, c->inv1);
    ng_linear_backward(c->z, p+OUT, dx, dz, g+OUT, NULL, T, D, D);
    attention_backward(c, dz, dq, dk, dv);
    const double *grads[] = {dq, dk, dv};
    const int offsets[] = {QUERY, KEY, VALUE};
    for (int b = 0; b < 3; b++) {
        int off = offsets[b];
        ng_linear_backward(c->x, p+off, grads[b], branch, g+off, NULL, T, D, D);
        ng_add(dx, branch, dx, N);
    }
    memset(g+EMB, 0, VOCAB*D*sizeof(double));
    for (int i = 0; i < T; i++)
        for (int k = 0; k < D; k++) g[ids[i]*D+k] += dx[i*D+k];
}

int main(int argc, char **argv) {
    const int ids[T+1] = {0,1,0,2,0,1,0,3,0};  /* abacabada */
    double p[PARAMS], g[PARAMS], m[PARAMS] = {0}, v[PARAMS] = {0};
    Cache c = {0};
    NgRng rng;
    ng_rng_seed(&rng, 13);
    for (int i = 0; i < PARAMS; i++) p[i] = ng_rng_signed(&rng)*sqrt(3./D);
    int dump = argc == 2 && strcmp(argv[1], "--dump") == 0;
    for (int step = 0; step <= STEPS; step++) {
        double loss = forward(p, ids, &c);
        if (dump || step % 10 == 0) printf("step %d %.17g\n", step, loss);
        if (step == STEPS) break;
        backward(p, ids, &c, g);
        if (dump && step == 0)
            for (int i = 0; i < PARAMS; i++) printf("grad %d %.17g\n", i, g[i]);
        ng_adam_step(p, g, m, v, PARAMS, .03, .9, .999, 1e-8, 0,
                     1-pow(.9, step+1), 1-pow(.999, step+1));
    }
    printf("Predictions: ");
    for (int i = 0; i < T; i++) {
        int best = 0;
        for (int j = 1; j < VOCAB; j++)
            if (c.prob[i*VOCAB+j] > c.prob[i*VOCAB+best]) best = j;
        putchar("abcd"[best]);
    }
    puts("");
    return 0;
}
