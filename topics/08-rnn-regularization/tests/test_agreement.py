"""
Agreement + gradient tests for Module 08 (RNN Regularization).

Three gates, all required to pass:

1. C <-> Python agreement. Compile topics/08-rnn-regularization/c/rnn_reg.c
   (linking nanograd: rng, nn, init, optim, lstm), run it, parse its FINAL
   lines, run the C-order Python mirror (python/rnn_reg.py) on the same seeds,
   and assert every tracked metric matches within 1e-9 across all four twins
   (none, naive, zaremba, variational) plus the fixed-tensor `reg` fingerprint
   for `ng_locked_dropout_*` and `ng_lstm_drop_*`.

2. Finite-difference gradient checks (frozen masks!).
   - `LockedDropout`: forward/backward with frozen mask against finite diffs,
     plus time-invariance of the mask across t = 0..T-1 and eval identity.
   - `LSTM` with recurrent masks `mh` (locked) and `mc` (fresh per-step):
     dX, dh0, dc0, dWx, dWh, db against centered finite differences.
   - End-to-end 2-layer `StackedLSTMReg` under all three dropout modes
     (zaremba, variational, naive) with frozen masks: every single parameter
     gradient (Wx1, Wh1, b1, Wx2, Wh2, b2, Why, by).

3. Vectorized `nanograd` (`train_stacked`) vs C-order mirror (`run_toy`).
   Both Python paths must agree on all four twins within 1e-9.

Run:
    python topics/08-rnn-regularization/tests/test_agreement.py
"""

import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOPIC = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(TOPIC))
C_DIR = os.path.join(TOPIC, "c")
PY_DIR = os.path.join(TOPIC, "python")
LIB_C = os.path.join(REPO, "lib", "c", "nanograd")
LIB_PY = os.path.join(REPO, "lib", "python")

TOL = 1e-9
GRAD_TOL = 1e-6

sys.path.insert(0, PY_DIR)
sys.path.insert(0, LIB_PY)
sys.path.insert(0, HERE)
import rnn_reg as py  # noqa: E402
from check_utils import (  # noqa: E402
    eval_numerical_gradient,
    eval_numerical_gradient_array,
    rel_error,
)
from nanograd import LSTM, Dropout, LockedDropout, Rng  # noqa: E402

C_SOURCES = ("rng.c", "nn.c", "init.c", "optim.c", "lstm.c")


def compile_c() -> str:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        print("SKIP: no C compiler (clang/gcc/cc) found on PATH")
        sys.exit(0)
    out_dir = tempfile.mkdtemp(prefix="rnn_reg_")
    atexit.register(shutil.rmtree, out_dir, ignore_errors=True)
    exe = os.path.join(out_dir, "rnn_reg.exe" if os.name == "nt" else "rnn_reg")
    sources = [os.path.join(C_DIR, "rnn_reg.c")] + [
        os.path.join(LIB_C, f) for f in C_SOURCES]
    cmd = [cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-I", LIB_C, *sources, "-o", exe]
    if os.name != "nt":
        cmd.append("-lm")
    subprocess.run(cmd, check=True)
    return exe


def parse_c_output(text: str):
    results = {}
    for line in text.splitlines():
        m = re.match(r"FINAL (\w+) (.*)", line)
        if not m:
            continue
        pairs = dict(re.findall(r"(\w+)=(\S+)", m.group(2)))
        results[m.group(1)] = {k: float(v) for k, v in pairs.items()}
    return results


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def compare(label, c_vals, py_pairs, tol=TOL):
    py_fp = dict(py_pairs)
    missing = sorted(set(py_fp) - set(c_vals))
    assert not missing, f"FINAL {label} missing keys {missing}"
    ok = True
    for name, pv in py_fp.items():
        cv = c_vals[name]
        good = close(cv, pv, tol=tol)
        print(f"  {name:10s}  C={cv:.17g}  Py={pv:.17g}  {'ok' if good else 'MISMATCH'}")
        if not good:
            print(f"    -> diff={abs(cv - pv):.3e}")
        ok = ok and good
    return ok


def check_agreement():
    exe = compile_c()
    proc = subprocess.run([exe], capture_output=True, text=True, check=True)
    c = parse_c_output(proc.stdout)
    for key in py.TWINS + ("reg",):
        assert key in c, f"missing FINAL {key} line:\n{proc.stdout}"

    datasets = (*py.make_dataset(py.DATA_SEED, py.M_TRAIN),
                *py.make_dataset(py.TEST_SEED, py.M_VAL))
    ok = True
    for twin in py.TWINS:
        print(f"== C <-> Python agreement (2-layer stacked LSTM: {twin}, p={py.TWIN_P[twin]:.2f}) ==")
        ok &= compare(twin, c[twin], py.run_toy(twin, datasets=datasets))
    print("== C <-> Python agreement (LockedDropout + recurrent-masked LSTM fingerprint) ==")
    ok &= compare("reg", c["reg"], py.reg_fingerprint())
    if ok:
        print(f"  -> all values agree within tol={TOL:g}")
    return ok


def _grad_line(name, analytic, numeric, tol=GRAD_TOL):
    err = rel_error(analytic, numeric)
    good = err < tol
    print(f"  {name:42s} rel_error={err:.3e}  {'ok' if good else 'MISMATCH'}")
    return good


def check_gradients():
    print("\n== finite-difference gradient check (LockedDropout & recurrent-masked LSTM) ==")
    ok = True
    rng = np.random.default_rng(0)

    # (a) LockedDropout: frozen mask gradient check + time-locking invariant + eval identity.
    T, m, n_in, n_h = 6, 3, 4, 5
    X = rng.standard_normal((T, m, n_in))
    dY = rng.standard_normal((T, m, n_in))
    ld = LockedDropout(p=0.4, rng=Rng(12))
    Y = ld.forward(X)
    assert ld.mask.shape == (1, m, n_in), "LockedDropout mask must broadcast along time axis"
    dX = ld.backward(dY)
    frozen_mask = ld.mask.copy()
    num_dX = eval_numerical_gradient_array(lambda x: x * frozen_mask, X, dY)
    ok &= _grad_line("LockedDropout dX (frozen mask)", dX, num_dX)
    ld.training = False
    assert np.array_equal(ld.forward(X), X), "LockedDropout must be identity in eval mode"

    # (b) LSTM with BOTH locked Mh and per-step Mc masks: dX, dh0, dc0, dWx, dWh, db.
    layer = LSTM(n_in, n_h)
    for param in layer.params():
        param[...] = rng.standard_normal(param.shape) * 0.5
    h0 = rng.standard_normal((m, n_h)) * 0.5
    c0 = rng.standard_normal((m, n_h)) * 0.5
    mh = (rng.random((m, n_h)) < 0.65).astype(np.float64) / 0.65
    mc = (rng.random((T, m, n_h)) < 0.75).astype(np.float64) / 0.75
    dH = rng.standard_normal((T, m, n_h))

    layer.forward(X, h0=h0, c0=c0, mh=mh, mc=mc)
    dX_l = layer.backward(dH)

    ok &= _grad_line("LSTM(mh, mc) dX", dX_l,
                     eval_numerical_gradient_array(lambda x: layer.forward(x, h0, c0, mh, mc), X, dH))
    ok &= _grad_line("LSTM(mh, mc) dh0", layer.dh0,
                     eval_numerical_gradient_array(lambda h: layer.forward(X, h, c0, mh, mc), h0, dH))
    ok &= _grad_line("LSTM(mh, mc) dc0", layer.dc0,
                     eval_numerical_gradient_array(lambda c: layer.forward(X, h0, c, mh, mc), c0, dH))
    for pname, param, grad in zip(("Wx", "Wh", "b"), layer.params(), layer.grads()):
        ok &= _grad_line(f"LSTM(mh, mc) d{pname}", grad,
                         eval_numerical_gradient_array(lambda _: layer.forward(X, h0, c0, mh, mc), param, dH))

    # (c) End-to-end 2-layer StackedLSTMReg under zaremba, variational, and naive with frozen masks.
    X_s, Y_s = py.make_dataset(9, 4, T=5)
    for mode in ("zaremba", "variational", "naive"):
        net = py.StackedLSTMReg(mode=mode, p=0.4, hidden=6, seed=5, drop_seed=11)
        # Snapshot the exact masks by resetting rd to a fixed seed before every eval.
        def loss_only(_):
            net.rd = Rng(11)
            net.d1.rng = net.rd
            net.d2.rng = net.rd
            L, _ = net.forward(X_s, Y_s, training=True)
            return L

        net.rd = Rng(11)
        net.d1.rng = net.rd
        net.d2.rng = net.rd
        net.forward(X_s, Y_s, training=True)
        net.backward(5, 4)
        worst = 0.0
        for param, grad in zip(net.params(), net.grads()):
            num = eval_numerical_gradient(loss_only, param)
            vec_err = float(np.linalg.norm(grad - num) / max(1e-12, np.linalg.norm(grad)))
            worst = max(worst, vec_err)
        good = worst < GRAD_TOL
        print(f"  StackedLSTMReg ({mode:11s}) all 8 params worst |a-n|/|a|={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    return ok


def check_vectorized_vs_c_order():
    """Gate 3: vectorized nanograd vs C-order ToyStackedLSTM on initial loss,
    gradients, and 5 Adam steps for every twin (matching Module 07's gate 3)."""
    print("\n== nanograd (NumPy) vs C-order mirror (5 Adam steps, all 4 twins) ==")
    X_tr, Y_tr = py.make_dataset(py.DATA_SEED, py.M_TRAIN)
    X_va, Y_va = py.make_dataset(py.TEST_SEED, py.M_VAL)
    datasets = (X_tr, Y_tr, X_va, Y_va)
    ok = True
    for twin in py.TWINS:
        c_ord = dict(py.run_toy(twin, datasets=datasets, steps=5))
        vec = py.train_stacked(twin, steps=5, record_every=0, datasets=datasets)
        worst = max(
            abs(c_ord[k] - vec[k]) / max(1.0, abs(c_ord[k]), abs(vec[k]))
            for k in c_ord
        )
        good = worst < 1e-12
        print(f"  {twin:11s} worst rel_diff after 5 steps={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good
    return ok


def main():
    a = check_agreement()
    g = check_gradients()
    v = check_vectorized_vs_c_order()
    if a and g and v:
        print("\nOK")
        sys.exit(0)
    print("\nFAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
