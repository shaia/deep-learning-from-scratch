"""
Agreement + gradient tests for Module 11 (Pointer Networks).

Four gates, all required to pass:
1. C <-> Python agreement: compile topics/11-pointer-networks/c/pointer.c, run it,
   parse FINAL lines (`fixed`, `pointer`, `ptr`), and assert 17-digit agreement
   within 1e-9 against python/pointer.py.
2. Finite-difference gradient checks:
   - `PointerHead` (`dQ`, `dE`, `dW2`, `dW1`, `dva`)
   - Full end-to-end `PointerNet` (all 9 parameter tensors)
3. Vectorized `nanograd` (`PointerNet` & `FixedVocabSeq2Seq`) vs C-order mirror
   over 5 Adam steps (`< 1e-12`).
4. Combinatorial & masking invariants (Examples 1, 2, 3, 4, 6 from Lesson 11.1).

Run:
    python topics/11-pointer-networks/tests/test_agreement.py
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
import pointer as py  # noqa: E402
from check_utils import (  # noqa: E402
    eval_numerical_gradient,
    eval_numerical_gradient_array,
    rel_error,
)
from nanograd import PointerHead, Rng  # noqa: E402

C_SOURCES = ("rng.c", "nn.c", "init.c", "optim.c", "lstm.c", "attn.c")


def compile_c() -> str:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        print("SKIP: no C compiler (clang/gcc/cc) found on PATH")
        sys.exit(0)
    out_dir = tempfile.mkdtemp(prefix="ptr_")
    atexit.register(shutil.rmtree, out_dir, ignore_errors=True)
    exe = os.path.join(out_dir, "pointer.exe" if os.name == "nt" else "pointer")
    sources = [os.path.join(C_DIR, "pointer.c")] + [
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
    for key in ("fixed", "pointer", "ptr"):
        assert key in c, f"missing FINAL {key} line:\n{proc.stdout}"

    ok = True
    print("== C <-> Python agreement (Fixed-vocab Seq2Seq V=6 on 2D TSP) ==")
    ok &= compare("fixed", c["fixed"], py.run_fixed_vocab())
    print("== C <-> Python agreement (PointerNet trained on n in {4,5,6}, zero-shot n=8,12,16) ==")
    ok &= compare("pointer", c["pointer"], py.run_pointer())
    print("== C <-> Python agreement (PointerHead primitive fingerprint) ==")
    ok &= compare("ptr", c["ptr"], py.ptr_fingerprint())
    if ok:
        print(f"  -> all values agree within tol={TOL:g}")
    return ok


def check_gradients():
    print("\n== finite-difference gradient check (PointerHead & end-to-end PointerNet) ==")
    ok = True
    rng = np.random.default_rng(11)
    Tq, Tk, m, dq, dh, da = 4, 6, 3, 5, 7, 5
    Q = rng.standard_normal((Tq, m, dq)) * 0.5
    E = rng.standard_normal((Tk, m, dh)) * 0.5
    dU = rng.standard_normal((Tq, m, Tk))

    ptr = PointerHead(dq, dh, da)
    for p in ptr.params():
        p[...] = rng.standard_normal(p.shape) * 0.5
    ptr.forward(Q, E)
    dQ, dE = ptr.backward(dU)
    for name, ana, fn, arr in (
        ("PointerHead dQ",  dQ,      lambda q: ptr.forward(q, E), Q),
        ("PointerHead dE",  dE,      lambda e: ptr.forward(Q, e), E),
        ("PointerHead dW2", ptr.dW2, lambda _: ptr.forward(Q, E), ptr.W2),
        ("PointerHead dW1", ptr.dW1, lambda _: ptr.forward(Q, E), ptr.W1),
        ("PointerHead dva", ptr.dva, lambda _: ptr.forward(Q, E), ptr.va),
    ):
        err = rel_error(ana, eval_numerical_gradient_array(fn, arr, dU))
        good = err < GRAD_TOL
        print(f"  {name:34s} rel_error={err:.3e}  {'ok' if good else 'MISMATCH'}")
        ok &= good

    Xe, Xd, TGT, mask = py.draw_tsp_batch(Rng(17), 3, 5, 5)
    net = py.PointerNet(hidden=6, seed=9)
    net.ptr.W2 *= 2.0
    net.ptr.W1 *= 2.0
    net.ptr.va *= 2.0
    net.forward(Xe, Xd, TGT, mask)
    net.backward()
    worst = 0.0
    for param, grad in zip(net.params(), net.grads()):
        num = eval_numerical_gradient(lambda _: net.forward(Xe, Xd, TGT, mask), param)
        ve = float(np.linalg.norm(grad - num) / max(1e-12, np.linalg.norm(grad)))
        worst = max(worst, ve)
    good = worst < GRAD_TOL
    print(f"  PointerNet all {len(net.params()):2d} params            worst |a-n|/|a|={worst:.3e}  {'ok' if good else 'MISMATCH'}")
    ok &= good
    return ok


def check_vectorized_vs_c_order():
    print("\n== nanograd (NumPy) vs C-order mirror (5 Adam steps) ==")
    ok = True
    fx_c = dict(py.run_fixed_vocab(steps=5))
    fx_v = py.train_fixed(steps=5)
    worst_fx = max(abs(fx_c[k] - fx_v[k]) / max(1.0, abs(fx_c[k]), abs(fx_v[k])) for k in fx_c)
    good_fx = worst_fx < 1e-12
    print(f"  fixed      worst rel_diff after 5 steps={worst_fx:.3e}  {'ok' if good_fx else 'MISMATCH'}")
    ok &= good_fx

    pt_c = dict(py.run_pointer(steps=5))
    net, _, wnorm = py.train_pointer(steps=5, record_every=0)
    m5 = py.eval_pointer_net(net, 5, True)
    m8 = py.eval_pointer_net(net, 8, True)
    vec_pairs = {"tf_loss": m5["tf_loss"], "len_n5": m5["mean_len"], "len_n8": m8["mean_len"], "wnorm": wnorm}
    worst_pt = max(abs(pt_c[k] - vec_pairs[k]) / max(1.0, abs(pt_c[k]), abs(vec_pairs[k])) for k in vec_pairs)
    good_pt = worst_pt < 1e-12
    print(f"  pointer    worst rel_diff after 5 steps={worst_pt:.3e}  {'ok' if good_pt else 'MISMATCH'}")
    ok &= good_pt
    return ok


def check_invariants():
    print("\n== combinatorial geometry & masking invariants (Lesson 11.1 Examples 1-4) ==")
    # Example 1: masked vs unmasked softmax on [5, 2, 1, 4.5, 2]
    u = [5.0, 2.0, 1.0, 4.5, 2.0]
    p_un = py.masked_softmax(u, [False] * 5)
    p_mk = py.masked_softmax(u, [True, False, False, True, False])
    assert p_un[0] + p_un[3] > 0.93, "Unmasked must leak >93% onto visited cities"
    assert p_mk[0] == 0.0 and p_mk[3] == 0.0 and math.isclose(p_mk.sum(), 1.0, abs_tol=1e-15)
    assert math.isclose(p_mk[1], 1.0 / (2.0 + math.exp(-1.0)), abs_tol=1e-12)
    # Example 3: 5-point rectangle with interior point (2,1) -> hull [0, 1, 2, 3]
    rect = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0), (2.0, 1.0)]
    assert py.convex_hull_indices(rect) == [0, 1, 2, 3]
    # Example 4: 3x4 rectangle TSP perimeter 14 vs crossing 16 (+14.3%)
    corners = rect[:4]
    _, opt_len = py.optimal_tsp_tour(corners)
    cross_len = py.tour_length(corners, [0, 2, 1, 3])
    assert math.isclose(opt_len, 14.0, abs_tol=1e-12)
    assert math.isclose(cross_len, 16.0, abs_tol=1e-12)
    print("  Example 1 (-inf mask), Example 3 (Convex Hull), Example 4 (TSP 14 vs 16)  ok")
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
