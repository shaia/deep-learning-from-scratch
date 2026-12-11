"""
Check utilities for the Module 08 assignment notebook (see assignment.ipynb).

Same harness as Modules 01-07: a relative-error metric, centered
finite-difference gradient checks, and a helper that compares a student's
result to the canonical answer key (python/rnn_reg.py + nanograd).
"""

import numpy as np


def rel_error(x, y, eps=1e-12):
    """Relative error max |x - y| / max(eps, |x| + |y|)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.max(np.abs(x - y) / np.maximum(eps, np.abs(x) + np.abs(y))))


def eval_numerical_gradient(f, x, verbose=False, h=1e-5):
    """Centered finite-difference gradient of a scalar function f at x."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index
        oldval = x[ix]
        x[ix] = oldval + h
        fxph = f(x)
        x[ix] = oldval - h
        fxmh = f(x)
        x[ix] = oldval
        grad[ix] = (fxph - fxmh) / (2 * h)
        if verbose:
            print(ix, grad[ix])
        it.iternext()
    return grad


def eval_numerical_gradient_array(f, x, df, h=1e-5):
    """Centered finite-difference gradient for an array-valued function f: x -> y."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index
        oldval = x[ix]
        x[ix] = oldval + h
        pos = f(x).copy()
        x[ix] = oldval - h
        neg = f(x).copy()
        x[ix] = oldval
        grad[ix] = np.sum((pos - neg) * df) / (2 * h)
        it.iternext()
    return grad


def compare_to_canonical(student, canonical, labels=None, tol=1e-9):
    """Assert a student's result tuple matches the canonical answer key."""
    student = tuple(float(v) for v in student)
    canonical = tuple(float(v) for v in canonical)
    assert len(student) == len(canonical), (
        f"length mismatch: student has {len(student)}, canonical has {len(canonical)}"
    )
    if labels is None:
        labels = [f"[{i}]" for i in range(len(student))]

    failures = []
    for lab, sv, cv in zip(labels, student, canonical):
        ok = abs(sv - cv) <= tol * max(1.0, abs(sv), abs(cv))
        print(f"  {lab:10s}  you={sv:.17g}  answer={cv:.17g}  {'ok' if ok else 'MISMATCH'}")
        if not ok:
            failures.append((lab, sv, cv))

    assert not failures, (
        "your result does not match the canonical answer key:\n"
        + "\n".join(f"  {lab}: you={sv!r} answer={cv!r} (diff={abs(sv - cv):.3e})"
                    for lab, sv, cv in failures)
    )
    print(f"OK: all {len(student)} values match the answer key within {tol:g}.")
