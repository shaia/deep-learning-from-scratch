"""Module 14. Measure a compute frontier and fit excess loss in log space."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]
sys.path.insert(0, str(ROOT / "lib/python"))
from nanograd import Adam, Rng

V = 16
WIDTHS = (2, 4, 8, 16)
BATCH = 64
BUDGETS = 6 * (2 * V * max(WIDTHS)) * BATCH * 4 * 2**np.arange(7)


def teacher():
    """Each input predicts its successor 70% of the time. The rest share 30%."""
    p = np.full((V, V), .3 / (V-1))
    p[np.arange(V), (np.arange(V)+1) % V] = .7
    return p


def sample(rng):
    """Balance contexts within each batch and sample the next token independently."""
    x = np.arange(BATCH) % V
    u = rng.random(BATCH)
    offset = np.where(u < .7, 0, 1 + ((u-.7) * (V-1)/.3).astype(int))
    return x, (x + 1 + offset) % V


def initialize(width, seed=14):
    rng = Rng(seed)
    return [(rng.random(shape)*2-1) * .3 for shape in ((V, width), (width, V))]


def log_probs(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def loss_grad(params, x, y):
    """Factor the bigram logit matrix into two thin trainable matrices."""
    left, right = params
    h = left[x]
    logp = log_probs(h @ right)
    targets = np.arange(len(x)), y
    loss = -logp[targets].mean()
    dz = np.exp(logp)
    dz[targets] -= 1
    dz /= len(x)
    dl = np.zeros_like(left)
    np.add.at(dl, x, dz @ right.T)
    return loss, [dl, h.T @ dz]


def sweep():
    """Each column is one fixed 6ND budget. All widths see the same data prefix."""
    truth = teacher()
    floor = -(truth * np.log(truth)).sum() / V
    losses = np.empty((len(WIDTHS), len(BUDGETS)))
    for row, width in enumerate(WIDTHS):
        params = initialize(width)
        n = sum(w.size for w in params)
        rng, opt = Rng(2020), Adam(lr=.03)
        step = 0
        for col, budget in enumerate(BUDGETS):
            assert budget % (6*n*BATCH) == 0
            while step < budget // (6*n*BATCH):
                _, grads = loss_grad(params, *sample(rng))
                opt.step(params, grads)
                step += 1
            # Integrate over every context and next token instead of resampling.
            logp = log_probs(params[0] @ params[1])
            losses[row, col] = -(truth * logp).sum() / V
    return floor, losses


def fit_power(compute, loss, floor):
    """OLS for log(L-E) = log K - gamma log C. Return K, gamma and log-space R²."""
    c, gap = np.asarray(compute, float), np.asarray(loss, float) - floor
    if (c.ndim != 1 or c.shape != gap.shape or len(c) < 2 or
            not np.all(np.isfinite(c)) or not np.all(np.isfinite(gap)) or
            np.any(c <= 0) or np.any(gap <= 0)):
        raise ValueError("Need paired positive budgets and positive excess losses")
    x, y = np.log(c), np.log(gap)
    dx, dy = x - x.mean(), y - y.mean()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Both log variables must vary")
    gamma = -(dx @ dy) / (dx @ dx)
    residual = dy + gamma * dx
    return np.exp(y.mean() + gamma*x.mean()), gamma, 1 - residual @ residual / (dy @ dy)


def optimal(compute, a=406.4, b=410.7, alpha=.34, beta=.28):
    """Continuous optimum of E + a/N^alpha + b/D^beta under C = 6ND."""
    if min(compute, a, b, alpha, beta) <= 0:
        raise ValueError("Budget and law parameters must be positive")
    n = (alpha*a / (beta*b) * (compute/6)**beta)**(1/(alpha+beta))
    return n, compute/(6*n)


def text_sweep():
    """Reuse Module 13. Compare validation loss after equal token counts."""
    sys.path[:0] = [str(ROOT / "data"), str(TOPIC.parent / "13-transformer/python")]
    from get_shakespeare import load_shakespeare
    import transformer as tr

    train, val, chars = load_shakespeare()
    windows = np.linspace(0, len(val)-33, 128, dtype=int)
    rows = []
    for width in (8, 16, 32):
        p = tr.initialize(len(chars), width)
        n = sum(w.size for w in p.values())
        opt = Adam(lr=.004)
        rng = np.random.default_rng(14)
        for step in range(1, 1025):
            i = rng.integers(len(train)-32)
            _, grads = tr.loss_grad(p, train[i:i+33], heads=2)
            opt.step(list(p.values()), [grads[k] for k in p])
            if step in (64, 256, 1024):
                loss = np.mean([tr.loss_grad(p, val[j:j+33], heads=2)[0] for j in windows])
                rows.append((width, n, 32*step, 6*n*32*step, float(loss)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    floor, losses = sweep()
    fit = fit_power(BUDGETS, losses.min(axis=0), floor)
    print("Floor", floor, "  K, gamma, R^2", tuple(map(float, fit)))
    print("Widths x budgets (nats/token)\n", losses.round(4))
    print("Winning widths", np.array(WIDTHS)[losses.argmin(axis=0)])
    print("N*, D* at C=5.76e23", optimal(5.76e23))
    if args.export:
        data = dict(widths=WIDTHS, budgets=BUDGETS.tolist(), floor=floor,
                    losses=losses.tolist(), fit=fit)
        (TOPIC / "anim/assets.json").write_text(json.dumps(data, indent=2) + "\n")
    if args.text:
        print("width, N, D, 6ND, validation loss")
        for row in text_sweep():
            print(*row)
