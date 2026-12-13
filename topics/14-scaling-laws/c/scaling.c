/* Module 14. Compare different model widths at the same training budget.
 * Kaplan et al. (2020), Hoffmann et al. (2022). A controlled bigram lab. */
#include "nanograd.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { V = 16, BATCH = 64, MAX_WIDTH = 16, MAX_N = 2*V*MAX_WIDTH,
       RUNS = 4, POINTS = 7, START = 6*MAX_N*BATCH*4 };

/* The successor has probability .7. Each of the 15 alternatives gets .02. */
static void sample(NgRng *rng, int *y) {
    for (int i = 0; i < BATCH; i++) {
        double u = ng_rng_uniform(rng);
        int offset = u < .7 ? 0 : 1 + (int)((u-.7)*(V-1)/.3);
        y[i] = (i+1+offset) % V;
    }
}

/* The first V*w parameters are context embeddings. The rest form the
 * w-by-V output matrix. Repeated contexts add into the same gradient row. */
static void gradient(const double *p, int w, const int *y, double *g) {
    double h[BATCH*MAX_WIDTH], dh[BATCH*MAX_WIDTH];
    double logits[BATCH*V], prob[BATCH*V], dz[BATCH*V];
    for (int i = 0; i < BATCH; i++)
        memcpy(h+i*w, p+(i%V)*w, w*sizeof(double));
    ng_linear_forward(h, p+V*w, NULL, logits, BATCH, w, V);
    ng_softmax_ce_forward(logits, y, prob, BATCH, V);
    ng_softmax_ce_backward(prob, y, dz, BATCH, V);
    ng_linear_backward(h, p+V*w, dz, dh, g+V*w, NULL, BATCH, w, V);
    memset(g, 0, V*w*sizeof(double));
    for (int i = 0; i < BATCH; i++)
        for (int k = 0; k < w; k++) g[(i%V)*w+k] += dh[i*w+k];
}

/* Compute exact population cross-entropy. With no model, use the teacher
 * as its own predictor to recover the irreducible entropy E. */
static double evaluate(const double *p, int w) {
    double logits[V*V], prob[V*V], loss = 0;
    if (p) {
        int labels[V] = {0};
        ng_linear_forward(p, p+V*w, NULL, logits, V, w, V);
        ng_softmax_ce_forward(logits, labels, prob, V, V);
    }
    for (int i = 0; i < V; i++) {
        for (int j = 0; j < V; j++) {
            double target = j == (i+1)%V ? .7 : .3/(V-1);
            loss -= target * log(p ? prob[i*V+j] : target) / V;
        }
    }
    return loss;
}

/* Restart the data stream at every width. Compare checkpoints with equal
 * 6ND, where D counts training tokens processed, including repetitions. */
static void train(int w, double *best, int dump) {
    int n = 2*V*w, step = 0;
    double p[MAX_N], g[MAX_N], m[MAX_N] = {0}, v[MAX_N] = {0};
    NgRng init, data;
    ng_rng_seed(&init, 14);
    ng_rng_seed(&data, 2020);
    for (int i = 0; i < n; i++) p[i] = .3*ng_rng_signed(&init);
    for (int j = 0; j < POINTS; j++) {
        int budget = START << j;
        while (step < budget/(6*n*BATCH)) {
            int y[BATCH];
            sample(&data, y);
            gradient(p, w, y, g);
            if (dump && step == 0)
                for (int i = 0; i < n; i++) printf("grad %d %.17g\n", w, g[i]);
            step++;
            ng_adam_step(p, g, m, v, n, .03, .9, .999, 1e-8, 0,
                         1-pow(.9, step), 1-pow(.999, step));
        }
        double loss = evaluate(p, w);
        best[j] = fmin(best[j], loss);
        printf("loss %d %d %d %.17g\n", w, budget, step*BATCH, loss);
    }
}

/* Regress log(best-E) on log C. A slope of -gamma means each doubling
 * multiplies the fitted excess loss by 2^(-gamma). */
static void fit_power(const double *best, double floor_loss) {
    double x[POINTS], y[POINTS], mx = 0, my = 0;
    for (int j = 0; j < POINTS; j++) {
        x[j] = log(START << j);
        y[j] = log(best[j]-floor_loss);
        mx += x[j]/POINTS;
        my += y[j]/POINTS;
    }
    double xx = 0, xy = 0, yy = 0;
    for (int j = 0; j < POINTS; j++) {
        double dx = x[j]-mx, dy = y[j]-my;
        xx += dx*dx;
        xy += dx*dy;
        yy += dy*dy;
    }
    double gamma = -xy/xx;
    printf("fit %.17g %.17g %.17g\n", exp(my+gamma*mx), gamma, xy*xy/(xx*yy));
}

/* Continuous optimum of the lesson's separate Chinchilla loss model. */
static void optimal(double compute) {
    double n = pow(.34*406.4/(.28*410.7)*pow(compute/6, .28), 1/(.34+.28));
    printf("optimal %.17g %.17g\n", n, compute/(6*n));
}

int main(int argc, char **argv) {
    double best[POINTS], floor_loss = evaluate(NULL, 0);
    for (int j = 0; j < POINTS; j++) best[j] = INFINITY;
    printf("floor %.17g\n", floor_loss);
    for (int i = 0; i < RUNS; i++)
        train(1 << (i+1), best, argc == 2 && strcmp(argv[1], "--dump") == 0);
    fit_power(best, floor_loss);
    optimal(5.76e23);
    return 0;
}
