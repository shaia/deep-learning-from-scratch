"""
Agreement + gradient tests for Module 09 (Seq2Seq).

Four gates, all required to pass:

1. C <-> Python agreement. Compile topics/09-seq2seq/c/seq2seq.c (linking
   nanograd), run it, parse its FINAL lines, run python/seq2seq.py on the same
   seeds, and assert every metric matches within 1e-9 across `forward`,
   `reversed`, `trap` (greedy vs beam B=2), and `encdec` (ng_lstm_backward_end).

2. Finite-difference gradient check of `LSTM.backward(..., dc_end=...)` AND
   full end-to-end `Seq2Seq` (all 8 parameter tensors: encoder Wx/Wh/b,
   decoder Wx/Wh/b, head W/b) proving gradients flow cleanly through both
   h_T^enc and c_T^enc.

3. Vectorized `nanograd` (`Seq2Seq`) vs C-order mirror (`ToySeq2Seq`) over
   5 Adam steps for both `forward` and `reversed` (< 1e-12).

4. Source-reversal lag theorem and exact Beam Search checks (B=1 vs B=2 on the
   greedy trap, length normalisation alpha).

Run:
    python topics/09-seq2seq/tests/test_agreement.py
"""

import atexit
import math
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
import seq2seq as py  # noqa: E402
from check_utils import (  # noqa: E402
    eval_numerical_gradient,
    eval_numerical_gradient_array,
    rel_error,
)
from nanograd import LSTM, Rng  # noqa: E402

C_SOURCES = ("rng.c", "nn.c", "init.c", "optim.c", "lstm.c")


def compile_c() -> str:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        print("SKIP: no C compiler (clang/gcc/cc) found on PATH")
        sys.exit(0)
    out_dir = tempfile.mkdtemp(prefix="seq2seq_")
    atexit.register(shutil.rmtree, out_dir, ignore_errors=True)
    exe = os.path.join(out_dir, "seq2seq.exe" if os.name == "nt" else "seq2seq")
    sources = [os.path.join(C_DIR, "seq2seq.c")] + [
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
        print(f"  {name:11s} C={cv:.17g}  Py={pv:.17g}  {'ok' if good else 'MISMATCH'}")
        if not good:
            print(f"    -> diff={abs(cv - pv):.3e}")
        ok = ok and good
    return ok


def check_agreement():
    exe = compile_c()
    proc = subprocess.run([exe], capture_output=True, text=True, check=True)
    c = parse_c_output(proc.stdout)
    for key in ("forward", "reversed", "trap", "encdec"):
        assert key in c, f"missing FINAL {key} line:\n{proc.stdout}"

    ok = True
    for order in py.ORDERS:
        print(f"== C <-> Python agreement (Seq2Seq Caesar-shift, T={py.T_SRC}, {order}) ==")
        ok &= compare(order, c[order], py.run_toy(order))
    print("== C <-> Python agreement (Greedy trap B=1 vs B=2) ==")
    ok &= compare("trap", c["trap"], py.greedy_trap())
    print("== C <-> Python agreement (ng_lstm_backward_end encoder-decoder bridge) ==")
    ok &= compare("encdec", c["encdec"], py.encdec_fingerprint())
    if ok:
        print(f"  -> all values agree within tol={TOL:g}")
    return ok


def check_gradients():
    print("\n== finite-difference gradient check (dc_end bridge & full Seq2Seq) ==")
    ok = True
    rng = np.random.default_rng(0)

    # (a) Standalone LSTM with non-zero dc_end (gradient entering final cell c_{T-1})
    T, m, n_in, n_h = 5, 3, 4, 5
    layer = LSTM(n_in, n_h)
    for p in layer.params():
        p[...] = rng.standard_normal(p.shape) * 0.5
    X = rng.standard_normal((T, m, n_in))
    h0 = rng.standard_normal((m, n_h)) * 0.5
    c0 = rng.standard_normal((m, n_h)) * 0.5
    dH = rng.standard_normal((T, m, n_h))
    dc_end = rng.standard_normal((m, n_h))

    def scalar_loss(_):
        H = layer.forward(X, h0=h0, c0=c0)
        return float(np.sum(H * dH) + np.sum(layer.C[-1] * dc_end))

    layer.forward(X, h0=h0, c0=c0)
    dX = layer.backward(dH, dc_end=dc_end)
    for name, ana, arr in [
        ("LSTM(dc_end) dX",  dX,        X),
        ("LSTM(dc_end) dh0", layer.dh0, h0),
        ("LSTM(dc_end) dc0", layer.dc0, c0),
        ("LSTM(dc_end) dWx", layer.dWx, layer.Wx),
        ("LSTM(dc_end) dWh", layer.dWh, layer.Wh),
        ("LSTM(dc_end) db",  layer.db,  layer.b),
    ]:
        num = eval_numerical_gradient(scalar_loss, arr)
        err = rel_error(ana, num)
        good = err < GRAD_TOL
        print(f"  {name:38s} rel_error={err:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    # (b) Full end-to-end Seq2Seq (encoder + decoder + head, all 8 parameter tensors)
    net = py.Seq2Seq(vocab=py.V, hidden=8, seed=7)
    X_enc, X_dec, TGT = py.draw_batch(Rng(19), 4, reverse=True, src_len=4)
    net.forward(X_enc, X_dec, TGT)
    net.backward(X_enc, X_dec)

    names = ("enc.Wx", "enc.Wh", "enc.b", "dec.Wx", "dec.Wh", "dec.b", "head.W", "head.b")
    worst = 0.0
    for name, param, grad in zip(names, net.params(), net.grads()):
        num = eval_numerical_gradient(lambda _: net.forward(X_enc, X_dec, TGT), param)
        ve = float(np.linalg.norm(grad - num) / max(1e-12, np.linalg.norm(grad)))
        worst = max(worst, ve)
    good = worst < GRAD_TOL
    print(f"  Seq2Seq end-to-end (all 8 params)      worst |a-n|/|a|={worst:.3e}  {'ok' if good else 'MISMATCH'}")
    ok &= good
    return ok


def check_vectorized_vs_c_order():
    print("\n== nanograd (NumPy) vs C-order mirror (5 Adam steps, forward & reversed) ==")
    ok = True
    for order in py.ORDERS:
        c_ord = dict(py.run_toy(order, steps=5))
        vec = py.train_seq2seq(order=order, steps=5, record_every=0, run_beam=True)
        worst = max(
            abs(c_ord[k] - vec[k]) / max(1.0, abs(c_ord[k]), abs(vec[k]))
            for k in c_ord
        )
        good = worst < 1e-12
        print(f"  {order:10s} worst rel_diff after 5 steps={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good
    return ok


def check_theory():
    print("\n== Lag theorem & Beam search checks ==")
    for T in (1, 6, 12, 30):
        f = py.lag_stats(T, "forward")
        r = py.lag_stats(T, "reversed")
        assert f["min_lag"] == T and f["avg_lag"] == T
        assert r["min_lag"] == 1 and r["max_lag"] == 2 * T - 1 and abs(r["avg_lag"] - T) < 1e-12
    b1 = py.beam_search_graph(py.greedy_trap_log_probs, 1, 0, 3)[0]
    b2 = py.beam_search_graph(py.greedy_trap_log_probs, 2, 0, 3)[0]
    assert b1["tokens"] == [1, 2, 0] and abs(math.exp(b1["logp"]) - 0.24) < 1e-12
    assert b2["tokens"] == [2, 3, 0] and abs(math.exp(b2["logp"]) - 0.36) < 1e-12
    print("  lag theorem (T=1,6,12,30) & greedy trap (0.24 -> 0.36)  ok")
    return True


def main():
    a = check_agreement()
    g = check_gradients()
    v = check_vectorized_vs_c_order()
    t = check_theory()
    if a and g and v and t:
        print("\nOK")
        sys.exit(0)
    print("\nFAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
