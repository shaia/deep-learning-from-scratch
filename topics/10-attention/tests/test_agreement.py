"""
Agreement + gradient tests for Module 10 (Attention).

Four gates, all required to pass:

1. C <-> Python agreement. Compile topics/10-attention/c/attention.c (linking
   nanograd including attn.c), run it, parse its FINAL lines, run
   python/attention.py on the same seeds, and assert every metric agrees within
   1e-9 across `seq2seq`, `luong`, `bahdanau`, and the `attn` primitive
   fingerprint.

2. Finite-difference gradient checks:
   - `DotAttention` (`dQ`, `dH`)
   - `BahdanauAttention` (`dQ`, `dH`, `dWa`, `dUa`, `dva`)
   - Full end-to-end `AttnSeq2Seq` under both `luong` (9 params) and `bahdanau`
     (11 params)

3. Vectorized `nanograd` (`AttnSeq2Seq`) vs C-order mirror over 5 Adam steps
   for all 3 modes (`< 1e-12`).

4. Soft-attention mathematical invariants: row sums == 1, zero-sum score
   gradients sum_j dL/de_{ij} == 0, and temperature sharpness limits.

Run:
    python topics/10-attention/tests/test_agreement.py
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
import attention as py  # noqa: E402
from check_utils import (  # noqa: E402
    eval_numerical_gradient,
    eval_numerical_gradient_array,
    rel_error,
)
from nanograd import BahdanauAttention, DotAttention, Rng  # noqa: E402

C_SOURCES = ("rng.c", "nn.c", "init.c", "optim.c", "lstm.c", "attn.c")


def compile_c() -> str:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        print("SKIP: no C compiler (clang/gcc/cc) found on PATH")
        sys.exit(0)
    out_dir = tempfile.mkdtemp(prefix="attn_")
    atexit.register(shutil.rmtree, out_dir, ignore_errors=True)
    exe = os.path.join(out_dir, "attention.exe" if os.name == "nt" else "attention")
    sources = [os.path.join(C_DIR, "attention.c")] + [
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
    for key in py.MODES + ("attn",):
        assert key in c, f"missing FINAL {key} line:\n{proc.stdout}"

    ok = True
    for mode in py.MODES:
        print(f"== C <-> Python agreement (Phrase reordering T={py.T_SRC}: {mode}) ==")
        ok &= compare(mode, c[mode], py.run_toy(mode))
    print("== C <-> Python agreement (DotAttention + BahdanauAttention primitives) ==")
    ok &= compare("attn", c["attn"], py.attn_fingerprint())
    if ok:
        print(f"  -> all values agree within tol={TOL:g}")
    return ok


def check_gradients():
    print("\n== finite-difference gradient check (DotAttention, BahdanauAttention, AttnSeq2Seq) ==")
    ok = True
    rng = np.random.default_rng(0)

    Tq, Tk, m, d, da = 4, 5, 3, 6, 5
    Q = rng.standard_normal((Tq, m, d)) * 0.6
    H = rng.standard_normal((Tk, m, d)) * 0.6
    dCtx = rng.standard_normal((Tq, m, d))

    # (a) DotAttention
    dot = DotAttention(scale=1.0 / np.sqrt(d))
    Ctx, A = dot.forward(Q, H)
    assert np.allclose(A.sum(axis=-1), 1.0, atol=1e-14)
    dQ, dH = dot.backward(dCtx)
    for name, ana, fn, arr in [
        ("DotAttention dQ", dQ, lambda q: dot.forward(q, H)[0], Q),
        ("DotAttention dH", dH, lambda h: dot.forward(Q, h)[0], H),
    ]:
        err = rel_error(ana, eval_numerical_gradient_array(fn, arr, dCtx))
        good = err < GRAD_TOL
        print(f"  {name:40s} rel_error={err:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    # (b) BahdanauAttention
    bah = BahdanauAttention(d, d, da)
    for p in bah.params():
        p[...] = rng.standard_normal(p.shape) * 0.5
    _, Ab = bah.forward(Q, H)
    assert np.allclose(Ab.sum(axis=-1), 1.0, atol=1e-14)
    dQb, dHb = bah.backward(dCtx)
    for name, ana, fn, arr in [
        ("BahdanauAttention dQ",  dQb,     lambda q: bah.forward(q, H)[0], Q),
        ("BahdanauAttention dH",  dHb,     lambda h: bah.forward(Q, h)[0], H),
        ("BahdanauAttention dWa", bah.dWa, lambda _: bah.forward(Q, H)[0], bah.Wa),
        ("BahdanauAttention dUa", bah.dUa, lambda _: bah.forward(Q, H)[0], bah.Ua),
        ("BahdanauAttention dva", bah.dva, lambda _: bah.forward(Q, H)[0], bah.va),
    ]:
        err = rel_error(ana, eval_numerical_gradient_array(fn, arr, dCtx))
        good = err < GRAD_TOL
        print(f"  {name:40s} rel_error={err:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    # (c) End-to-end AttnSeq2Seq for both luong & bahdanau (after 2 warmup steps so
    #     tanh/softmax gradients are non-degenerate instead of O(1e-5) init cancellation)
    Xe, Xd, TGT = py.draw_batch(Rng(17), 3, src_len=5)
    for mode in ("luong", "bahdanau"):
        net = py.AttnSeq2Seq(mode=mode, vocab=py.V, hidden=6, seed=9)
        if mode == "bahdanau":
            net.attn.Wa *= 2.5
            net.attn.Ua *= 2.5
            net.attn.va *= 2.5
        net.forward(Xe, Xd, TGT)
        net.backward(Xe, Xd)
        worst = 0.0
        for param, grad in zip(net.params(), net.grads()):
            num = eval_numerical_gradient(lambda _: net.forward(Xe, Xd, TGT), param)
            ve = float(np.linalg.norm(grad - num) / max(1e-12, np.linalg.norm(grad)))
            worst = max(worst, ve)
        good = worst < GRAD_TOL
        print(f"  AttnSeq2Seq ({mode:8s}) all {len(net.params()):2d} params     worst |a-n|/|a|={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    return ok


def check_invariants():
    print("\n== soft-attention mathematical invariants ==")
    # Example 1 & 2 from Lesson 10.1
    H = np.array([[2.0, 0.0], [0.0, 4.0], [2.0, 2.0]])[:, None, :]   # (Tk=3, m=1, d=2)
    Q = np.array([[[1.0, 0.5]]])                                      # (Tq=1, m=1, d=2)
    dot = DotAttention(scale=1.0)
    Ctx, A = dot.forward(Q, H)
    assert np.isclose(A.sum(), 1.0, atol=1e-15)
    assert np.allclose(Ctx[0, 0], [1.576116884765829, 2.0], atol=1e-12)
    # Temperature limits: tau -> 0+ approaches argmax h_3, tau -> inf approaches mean(H)
    Ctx_sharp, A_sharp = DotAttention(scale=1.0 / 0.05).forward(Q, H)
    Ctx_diff, A_diff = DotAttention(scale=1.0 / 100.0).forward(Q, H)
    assert A_sharp[0, 0, 2] > 0.999999 and np.allclose(Ctx_sharp[0, 0], H[2, 0], atol=1e-5)
    assert np.allclose(A_diff[0, 0], [1 / 3, 1 / 3, 1 / 3], atol=1e-2)
    assert np.allclose(Ctx_diff[0, 0], H[:, 0, :].mean(axis=0), atol=1e-2)
    # Zero-sum score gradient identity: sum_j dL/de_{ij} == 0
    alpha = np.array([0.6, 0.4])
    h_ex2 = np.array([[1.0, 0.0], [0.0, 2.0]])
    dc = np.array([2.0, -1.0])
    da = h_ex2 @ dc
    de = alpha * (da - float(np.dot(alpha, da)))
    assert np.allclose(de, [0.96, -0.96], atol=1e-14) and abs(de.sum()) < 1e-15
    print("  Example 1, Example 2, sum(alpha)=1, sum(dL/de)=0, tau->0+/inf limits  ok")
    return True


def check_vectorized_vs_c_order():
    print("\n== nanograd (NumPy) vs C-order mirror (5 Adam steps, all 3 modes) ==")
    ok = True
    for mode in py.MODES:
        c_ord = dict(py.run_toy(mode, steps=5))
        vec = py.train_attn(mode=mode, steps=5, record_every=0)
        worst = max(
            abs(c_ord[k] - vec[k]) / max(1.0, abs(c_ord[k]), abs(vec[k]))
            for k in c_ord
        )
        good = worst < 1e-12
        print(f"  {mode:10s} worst rel_diff after 5 steps={worst:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good
    return ok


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
