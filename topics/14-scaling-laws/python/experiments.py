"""Controlled sweeps for the Module 14 notebook. All losses are nats per token."""
import numpy as np
from scaling import (Adam, Rng, BATCH, BUDGETS, V, WIDTHS, initialize, loss_grad,
                     sample, teacher, log_probs, fit_power, ROOT, TOPIC)

TOKENS = BATCH * 2**np.arange(2, 12)
SEEDS = tuple(range(8))


def panel(seed):
    """Cross widths with token counts. Couple the random stream across widths."""
    truth = teacher()
    grid = np.empty((len(WIDTHS), len(TOKENS)))
    for i, width in enumerate(WIDTHS):
        data = Rng(2020 + seed)
        p = initialize(width, seed=14 + seed)
        opt = Adam(lr=.03)
        step = 0
        for j, count in enumerate(TOKENS):
            while step*BATCH < count:
                _, g = loss_grad(p, *sample(data))
                opt.step(p, g)
                step += 1
            grid[i,j] = -(truth * log_probs(p[0] @ p[1])).sum() / V
    return grid


def matched(grid):
    """Select exact equal-compute diagonals, preserving any leading seed axis."""
    indices = np.arange(len(BUDGETS))[None,:] + np.arange(len(WIDTHS))[::-1,None]
    assert np.all(6 * (2*V*np.array(WIDTHS)[:,None]) * TOKENS[indices] == BUDGETS)
    return grid[..., np.arange(len(WIDTHS))[:,None], indices]


def bootstrap(grids, floor, draws=1000):
    """Resample whole seeds. Select a width after averaging within each draw."""
    rng = np.random.default_rng(14)
    indices = rng.integers(len(grids), size=(draws, len(grids)))
    means = matched(grids)[indices].mean(axis=1)
    curves = means.min(axis=1)
    slopes = [fit_power(BUDGETS, row, floor)[1] for row in curves]
    return np.quantile(curves, [.025, .975], axis=0), np.quantile(slopes, [.025, .975])


def surface(n, d, e, a, b, alpha, beta):
    return e + a*n**(-alpha) + b*d**(-beta)


def fit_surface(n, d, loss):
    """Profile out E,A,B by least squares at each candidate exponent pair.

    Use a coarse grid followed by local refinements. Enforce physical signs.
    This pedagogical fit minimizes squared error in nats, without robust weighting.
    """
    n, d, y = [np.asarray(v, dtype=float).ravel() for v in (n, d, loss)]
    if (n.size < 6 or not n.shape == d.shape == y.shape or
            any(np.any(v <= 0) or not np.isfinite(v).all() for v in (n,d,y)) or
            min(len(np.unique(n)), len(np.unique(d))) < 3):
        raise ValueError("Need positive observations spanning at least three sizes per axis")
    if np.linalg.matrix_rank(np.column_stack((np.ones_like(n), np.log(n), np.log(d)))) < 3:
        raise ValueError("Vary the budget as well as the allocation")
    best, params = np.inf, None
    candidates = np.arange(.05, 2.01, .05)
    alphas = betas = candidates
    for step in (.01, .002, .0004, .00008, .000016, None):
        for alpha in alphas:
            for beta in betas:
                design = np.column_stack((np.ones_like(n), n**(-alpha), d**(-beta)))
                coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
                if rank != 3 or np.any(coef <= 0):
                    continue
                error = np.mean((y - design @ coef)**2)
                if error < best:
                    best = error
                    params = (*coef, alpha, beta)
        if params is None:
            raise ValueError("No positive fit within the search range")
        if step:
            offsets = np.arange(-5, 6)*step
            alphas, betas = [np.clip(v+offsets, .05, 2) for v in params[-2:]]
    return np.array(params)


def schedule(step, horizon, peak=.004):
    """Cosine from peak to 10% of peak. Updates use zero-based indices."""
    if not 0 <= step < horizon:
        raise ValueError("Update outside the training horizon")
    return peak * (.55 + .45*np.cos(np.pi*step/max(1, horizon-1)))


def text_budgets(budgets=(60_000_000, 150_000_000, 300_000_000),
                 widths=(8, 12, 16, 24, 32, 48)):
    """Train paired short and long cosine schedules on identical text prefixes.

    Return target budget, width, parameter count, tokens, realized compute,
    loss with the 2x horizon, and loss with the matched horizon.
    """
    import sys
    sys.path[:0] = [str(ROOT / "data"), str(TOPIC.parent / "13-transformer/python")]
    from get_shakespeare import load_shakespeare
    import transformer as tr

    train, val, chars = load_shakespeare()
    starts = np.linspace(0, len(val)-33, 128, dtype=int)
    windows = [val[i:i+33] for i in starts]
    rows = []
    for budget in budgets:
        for width in widths:
            n = sum(w.size for w in tr.initialize(len(chars), width).values())
            steps = max(1, round(budget/(6*n*32)))
            indices = np.random.default_rng(14).integers(len(train)-32, size=steps)
            scores = []
            for horizon in (2*steps, steps):
                p = tr.initialize(len(chars), width)
                opt = Adam()
                for i, start in enumerate(indices):
                    opt.lr = schedule(i, horizon)
                    _, g = tr.loss_grad(p, train[start:start+33])
                    opt.step(list(p.values()), [g[k] for k in p])
                scores.append(np.mean([tr.loss_grad(p, seq)[0] for seq in windows]))
            rows.append([budget, width, n, 32*steps, 6*n*32*steps, *scores])
    return np.array(rows)


if __name__ == "__main__":
    truth = teacher()
    floor = -(truth*np.log(truth)).sum()/V
    grids = np.stack([panel(seed) for seed in SEEDS])
    print("Mean equal-budget loss", matched(grids).mean(0))
    print("Bootstrap intervals", bootstrap(grids, floor))
    n,d = np.meshgrid(2*V*np.array(WIDTHS), TOKENS, indexing="ij")
    print("Surface fit", fit_surface(n, d, grids.mean(0)))
    print("Text trials", text_budgets())
