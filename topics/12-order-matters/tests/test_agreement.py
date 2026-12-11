"""
Agreement + gradient tests for Module 12 (Order Matters: Seq2Seq for Sets).

Four gates, all required to pass:
1. C <-> Python agreement: compile topics/12-order-matters/c/set2seq.c, run it,
   parse FINAL lines (`rnn`, `deepsets`, `s2s_p1`, `s2s_p4`, `canonical`,
   `random`, `s2s`), and assert 17-digit agreement within 1e-9 against
   python/set2seq.py.
2. Finite-difference gradient checks:
   - `Set2Set` (`dM`, `dWx`, `dWh`, `db`) with `dQ_out`, `dR_out`, and `dc_end`
   - Full end-to-end `SetEncoderRegressor(kind="set2set", P=3)` (all 9 params)
3. Vectorized `nanograd` vs C-order mirror over 5 Adam steps (`< 1e-12`).
4. Permutation invariance, equivariance, and ordering-entropy invariants
   (Lesson 12.1 Examples 1, 2, 3).

Run:
    python topics/12-order-matters/tests/test_agreement.py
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
import set2seq as py  # noqa: E402
from check_utils import (  # noqa: E402
    eval_numerical_gradient,
    eval_numerical_gradient_array,
    rel_error,
)
from nanograd import Rng, Set2Set  # noqa: E402

C_SOURCES = ("rng.c", "nn.c", "init.c", "optim.c", "lstm.c", "attn.c")


def compile_c() -> str:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        print("SKIP: no C compiler (clang/gcc/cc) found on PATH")
        sys.exit(0)
    out_dir = tempfile.mkdtemp(prefix="s2s_")
    atexit.register(shutil.rmtree, out_dir, ignore_errors=True)
    exe = os.path.join(out_dir, "set2seq.exe" if os.name == "nt" else "set2seq")
    sources = [os.path.join(C_DIR, "set2seq.c")] + [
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
        print(f"  {name:14s}  C={cv:.17g}  Py={pv:.17g}  {'ok' if good else 'MISMATCH'}")
        if not good:
            print(f"    -> diff={abs(cv - pv):.3e}")
        ok = ok and good
    return ok


def check_agreement():
    exe = compile_c()
    proc = subprocess.run([exe], capture_output=True, text=True, check=True)
    c = parse_c_output(proc.stdout)
    for key in ("rnn", "deepsets", "s2s_p1", "s2s_p4", "canonical", "random", "s2s"):
        assert key in c, f"missing FINAL {key} line:\n{proc.stdout}"

    ok = True
    for label, kind, P in (("rnn", "rnn", 0), ("deepsets", "deepsets", 0),
                           ("s2s_p1", "set2set", 1), ("s2s_p4", "set2set", 4)):
        print(f"== C <-> Python agreement (Part A: {label}) ==")
        ok &= compare(label, c[label], py.run_part_a(kind, P))
    for label, rnd in (("canonical", False), ("random", True)):
        print(f"== C <-> Python agreement (Part B output order: {label}) ==")
        ok &= compare(label, c[label], py.run_part_b(rnd))
    print("== C <-> Python agreement (Set2Set primitive fingerprint) ==")
    ok &= compare("s2s", c["s2s"], py.s2s_fingerprint())
    if ok:
        print(f"  -> all values agree within tol={TOL:g}")
    return ok


def check_gradients():
    print("\n== finite-difference gradient check (Set2Set & end-to-end SetEncoderRegressor) ==")
    ok = True
    rng = np.random.default_rng(12)
    n, m, d, P = 5, 3, 4, 3
    M = rng.standard_normal((n, m, d)) * 0.5
    dQo = rng.standard_normal((P, m, d))
    dRo = rng.standard_normal((P, m, d))
    dce = rng.standard_normal((m, d))

    s2s = Set2Set(d, process_steps=P, scale=1.5)
    for p in s2s.params():
        p[...] = rng.standard_normal(p.shape) * 0.4

    def scalar_f(_):
        Q, R, _ = s2s.forward(M)
        return float(np.sum(Q * dQo) + np.sum(R * dRo) + np.sum(s2s.C[-1] * dce))

    s2s.forward(M)
    dM = s2s.backward(dQo, dRo, dc_end=dce)
    for name, ana, arr in (
        ("Set2Set dM",  dM,      M),
        ("Set2Set dWx", s2s.dWx, s2s.Wx),
        ("Set2Set dWh", s2s.dWh, s2s.Wh),
        ("Set2Set db",  s2s.db,  s2s.b),
    ):
        num = eval_numerical_gradient(scalar_f, arr)
        err = rel_error(ana, num)
        good = err < GRAD_TOL
        print(f"  {name:34s} rel_error={err:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    X, y = py.draw_rel_batch(Rng(17), 4)
    net = py.SetEncoderRegressor(kind="set2set", P=3, d=6, seed=9)
    net.forward(X, y)
    net.backward()
    worst = max(
        float(np.linalg.norm(g - eval_numerical_gradient(lambda _: net.forward(X, y), p))
              / max(1e-12, np.linalg.norm(g)))
        for p, g in zip(net.params(), net.grads())
    )
    good = worst < GRAD_TOL
    print(f"  SetEncoderRegressor all {len(net.params()):2d} params  worst |a-n|/|a|={worst:.3e}  {'ok' if good else 'MISMATCH'}")
    ok &= good
    return ok


def check_vectorized_vs_c_order():
    print("\n== nanograd (NumPy) vs C-order mirror (5 Adam steps) ==")
    ok = True
    for label, kind, P in (("rnn", "rnn", 0), ("deepsets", "deepsets", 0), ("s2s_p4", "set2set", 4)):
        c_ord = dict(py.run_part_a(kind, P, steps=5))
        vec = py.train_part_a(kind, P, steps=5, record_every=0)
        worst = max(abs(c_ord[k] - vec[k]) / max(1.0, abs(c_ord[k]), abs(vec[k])) for k in c_ord)
        good = worst < 1e-12
        print(f"  {label:10s} worst rel_diff after 5 steps={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good
    for label, rnd in (("canonical", False), ("random", True)):
        c_ord = dict(py.run_part_b(rnd, steps=5))
        vec = py.train_part_b(rnd, steps=5, record_every=0)
        worst = max(abs(c_ord[k] - vec[k]) / max(1.0, abs(c_ord[k]), abs(vec[k])) for k in c_ord)
        good = worst < 1e-12
        print(f"  {label:10s} worst rel_diff after 5 steps={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good
    return ok


def check_invariants():
    print("\n== permutation invariance, equivariance & entropy invariants (Examples 1-3) ==")
    # Example 1: scalar RNN h_t = tanh(x_t + 0.5 h_{t-1}) on {1.0, -0.5}
    h12 = math.tanh(-0.5 + 0.5 * math.tanh(1.0))
    h21 = math.tanh(1.0 + 0.5 * math.tanh(-0.5))
    assert abs(abs(h12 - h21) - 0.7649) < 1e-3
    # Example 2: Set2Set attention equivariance & readout invariance on [1, 2, 0] vs [0, 2, 1]
    rng = np.random.default_rng(7)
    M = rng.standard_normal((6, 2, 8)) * 0.7
    s2s = Set2Set(8, process_steps=5, scale=2.0)
    for p in s2s.params():
        p[...] = rng.standard_normal(p.shape) * 0.4
    Q1, R1, A1 = s2s.forward(M)
    Q2, R2, A2 = s2s.forward(M[py.DEMO_PERM])
    assert np.max(np.abs(Q1 - Q2)) < 1e-14 and np.max(np.abs(R1 - R2)) < 1e-14
    assert np.max(np.abs(A1[:, :, py.DEMO_PERM] - A2)) < 1e-14
    # Example 3: ordering-entropy penalty ln(m!)
    assert math.isclose(math.log(math.factorial(4)), 3.1780538303479458, abs_tol=1e-12)
    assert math.isclose(math.log(math.factorial(8)), 10.60460290274525, abs_tol=1e-12)
    print("  Example 1 (RNN drift 0.765), Example 2 (Set2Set drift <1e-14), Example 3 (ln m!)  ok")
    return True


def main():
    a = check_agreement()
    g = check_gradients()
    v = check_vectorized_vs_c_order()
    inv = check_invariants()
    if a and g and v and inv:
        print("\nOK")
        sys.exit(0)
    print("\nFAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
