"""Minimal self-check helpers for Module 12 (Order Matters: Seq2Seq for Sets)."""

import numpy as np


def rel_error(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.max(np.abs(x - y) / np.maximum(1e-8, np.abs(x) + np.abs(y))))


def eval_numerical_gradient(f, x, h=1e-5):
    """Centered finite difference of a scalar-valued f with respect to array x."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index
        old = x[ix]
        x[ix] = old + h
        fxph = f(x)
        x[ix] = old - h
        fxmh = f(x)
        x[ix] = old
        grad[ix] = (fxph - fxmh) / (2.0 * h)
        it.iternext()
    return grad


def eval_numerical_gradient_array(f, x, df, h=1e-5):
    """Centered finite difference for an array-valued layer f, contracted with upstream df."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index
        old = x[ix]
        x[ix] = old + h
        pos = f(x).copy()
        x[ix] = old - h
        neg = f(x).copy()
        x[ix] = old
        grad[ix] = np.sum((pos - neg) * df) / (2.0 * h)
        it.iternext()
    return grad


def compare_to_canonical(yours, canonical, labels=None, tol=1e-9):
    """Print side-by-side comparison and assert agreement within tol."""
    yours = [float(v) for v in yours]
    canonical = [float(v) for v in canonical]
    if labels is None:
        labels = [f"v[{i}]" for i in range(len(yours))]
    ok = True
    for name, a, b in zip(labels, yours, canonical):
        good = abs(a - b) <= tol * max(1.0, abs(a), abs(b))
        print(f"  {name:14s}  yours={a:.12g}  ref={b:.12g}  {'ok' if good else 'MISMATCH'}")
        ok &= good
    assert ok, f"Mismatch vs canonical (tol={tol:g})"
