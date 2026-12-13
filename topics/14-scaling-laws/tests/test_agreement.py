"""Module 14 regression tests. Use --text for the Tiny Shakespeare experiment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOPIC / "python"), str(TOPIC / "tests")]
import scaling as s
import experiments as exp
from check_utils import eval_numerical_gradient


def run_c():
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc and os.name == "nt":
        cc = r"C:\Program Files\LLVM\bin\clang.exe"
    assert cc, "Install Clang or GCC"
    lib = s.ROOT / "lib/c/nanograd"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / ("scaling.exe" if os.name == "nt" else "scaling")
        subprocess.run([cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-I", lib,
                        TOPIC / "c/scaling.c", lib / "nn.c", lib / "rng.c", lib / "optim.c",
                        "-o", exe, *([] if os.name == "nt" else ["-lm"])], cwd=tmp, check=True)
        output = subprocess.check_output([exe, "--dump"], text=True)
    rows = {}
    for line in output.splitlines():
        key, *values = line.split()
        rows.setdefault(key, []).append(list(map(float, values)))
    return {key: np.array(values) for key, values in rows.items()}


def test_sweep():
    rows = run_c()
    floor, losses = s.sweep()
    fit = s.fit_power(s.BUDGETS, losses.min(0), floor)
    np.testing.assert_allclose(rows["floor"][0, 0], floor, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rows["fit"][0], fit, rtol=1e-9)
    np.testing.assert_allclose(rows["optimal"][0], s.optimal(5.76e23), rtol=1e-12)
    w, c, d, loss = rows["loss"].T
    np.testing.assert_array_equal(w, np.repeat(s.WIDTHS, len(s.BUDGETS)))
    np.testing.assert_array_equal(c, np.tile(s.BUDGETS, len(s.WIDTHS)))
    np.testing.assert_array_equal(c, 6*(2*s.V*w)*d)
    np.testing.assert_allclose(loss, losses.ravel(), atol=1e-9, rtol=0)
    assert np.all(losses > floor) and losses[:, -1].min() < 1.5
    assert fit[1] > 0 and fit[2] > .9
    data = json.loads((TOPIC / "anim/assets.json").read_text())
    for key, expected in dict(widths=s.WIDTHS, budgets=s.BUDGETS, floor=floor,
                              losses=losses, fit=fit).items():
        np.testing.assert_allclose(data[key], expected, atol=1e-10, rtol=1e-9)

    x, y = s.sample(s.Rng(2020))
    for width in s.WIDTHS:
        params = s.initialize(width)
        _, grads = s.loss_grad(params, x, y)
        c_grad = rows["grad"][rows["grad"][:, 0] == width, 1]
        np.testing.assert_allclose(c_grad, np.concatenate([g.ravel() for g in grads]),
                                   atol=1e-12, rtol=0)
        for p, g in zip(params, grads):
            numeric = eval_numerical_gradient(lambda _: s.loss_grad(params, x, y)[0], p)
            np.testing.assert_allclose(g, numeric, atol=1e-8, rtol=0)


def test_laws():
    c = np.geomspace(10, 1e6, 11)
    np.testing.assert_allclose(s.fit_power(c, 1.5+3*c**(-.21), 1.5), (3, .21, 1), rtol=1e-12)
    for x, y in [([0, 2], [2, 3]), ([1, 2], [1, 2]), ([1, 1], [2, 3]),
                 ([1, 2], [3, 3]), ([1, 2], [np.nan, 2]), ([1], [2, 3])]:
        with np.testing.assert_raises(ValueError):
            s.fit_power(x, y, 1)
    for budget in (1e18, 5.76e23, 1e25):
        n, d = s.optimal(budget)
        np.testing.assert_allclose(6*n*d, budget, rtol=1e-14)
        np.testing.assert_allclose(.34*406.4/n**.34, .28*410.7/d**.28, rtol=1e-12)
        ratios = np.array([.5, 1, 2])
        costs = 406.4/(n*ratios)**.34 + 410.7/(d/ratios)**.28
        assert costs[1] < min(costs[0], costs[2])


def test_experiments():
    floor, baseline = s.sweep()
    grids = np.stack([exp.panel(seed) for seed in exp.SEEDS])
    paired = exp.matched(grids)
    np.testing.assert_allclose(paired[0], baseline, atol=1e-12, rtol=0)
    assert paired[0, :, 2].argmin() == 2
    assert paired.mean(0)[:, 2].argmin() == 3
    band, interval = exp.bootstrap(grids, floor)
    assert np.all(band[0] <= band[1])
    np.testing.assert_allclose(interval, [.766, .805], atol=.001)
    _, repeated = exp.bootstrap(np.repeat(grids[:1], 3, axis=0), floor, 25)
    np.testing.assert_allclose(repeated, s.fit_power(s.BUDGETS, baseline.min(0), floor)[1])

    n, d = np.meshgrid(np.geomspace(1e7, 1e11, 9), np.geomspace(1e8, 1e12, 9))
    params = [1.69, 406.4, 410.7, .34, .28]
    y = exp.surface(n, d, *params)
    keep = n <= 1e10
    recovered = exp.fit_surface(n[keep], d[keep], y[keep])
    np.testing.assert_allclose(recovered, params, rtol=1e-7)
    np.testing.assert_allclose(exp.surface(n[~keep], d[~keep], *recovered), y[~keep])
    with np.testing.assert_raises(ValueError):
        exp.fit_surface(n, 1e22/n, y)
    sizes, counts = np.meshgrid(2*s.V*np.array(s.WIDTHS), exp.TOKENS, indexing='ij')
    estimated = exp.fit_surface(sizes, counts, grids.mean(0))
    assert 1.17 < estimated[0] < 1.18 < floor
    np.testing.assert_allclose([exp.schedule(i, 101, 1.) for i in (0, 50, 100)], [1, .55, .1])
    with np.testing.assert_raises(ValueError):
        exp.schedule(101, 101)


if __name__ == "__main__":
    test_sweep()
    test_laws()
    test_experiments()
    print("PASS: gradients, budgets, losses, assets, fit and allocation")
    if "--text" in sys.argv:
        runs = np.array(s.text_sweep())
        assert runs.shape == (9, 5)
        np.testing.assert_array_equal(runs[:, 3], 6*runs[:, 1]*runs[:, 2])
        losses = runs[:, -1].reshape(3, 3)
        assert (losses[:, -1] < losses[:, 0]).all() and losses[-1, -1] < 2.7
        print("PASS: Tiny Shakespeare validation losses\n", losses)
        trials = exp.text_budgets()
        assert trials.shape == (18, 7)
        target, width, n, d, realized, long, short = trials.T
        np.testing.assert_array_equal(n, 8*width**2 + 130*width)
        np.testing.assert_array_equal(realized, 6*n*d)
        assert (abs(realized-target) <= 6*n*16).all()
        assert np.isfinite(trials).all() and np.all(trials[:, -2:] < np.log(65))
        assert long[-6] < short[-6] and long[-1] > short[-1]
        print("PASS: 36 paired schedule trials")
