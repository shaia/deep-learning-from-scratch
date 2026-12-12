"""Run directly. Add --text to include the downloaded Tiny Shakespeare benchmark."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC / "python"))
sys.path.insert(0, str(TOPIC / "tests"))
import transformer as tr
from check_utils import eval_numerical_gradient


def test_c():
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc and os.name == "nt":
        cc = r"C:\Program Files\LLVM\bin\clang.exe"
    assert cc, "Install a C11 compiler"
    lib = tr.ROOT / "lib/c/nanograd"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / ("model.exe" if os.name == "nt" else "model")
        subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-I", lib,
                        TOPIC / "c/transformer.c", lib / "rng.c", lib / "nn.c",
                        lib / "optim.c", "-o", exe, *([] if os.name == "nt" else ["-lm"])],
                       cwd=tmp, check=True)
        lines = subprocess.check_output([exe, "--dump"], text=True).splitlines()
    assert lines[-1] == "Predictions: bacabada"
    p = tr.initialize()
    _, g = tr.loss_grad(p, tr.TOY)
    gradients = [float(s.split()[2]) for s in lines if s.startswith("grad ")]
    np.testing.assert_allclose(gradients, np.concatenate([g[k].ravel() for k in p]),
                               atol=1e-12, rtol=0)
    p, curve = tr.train()
    losses = [float(s.split()[2]) for s in lines if s.startswith("step ")]
    np.testing.assert_allclose(losses, curve, atol=1e-9, rtol=0)
    assert curve[-1] < .01
    logits, cache = tr.forward(p, tr.TOY[:-1])
    np.testing.assert_array_equal(logits.argmax(1), tr.TOY[1:])
    data = json.loads((TOPIC / "anim/assets.json").read_text())
    for name, expected in [("maps", cache[4]), ("loss", curve), ("pe", tr.positions(8, 8))]:
        np.testing.assert_allclose(data[name], expected, atol=1e-9, rtol=0)


def test_gradients():
    p = tr.initialize()
    _, g = tr.loss_grad(p, tr.TOY)
    for key in p:
        numeric = eval_numerical_gradient(lambda _: tr.loss_grad(p, tr.TOY)[0], p[key])
        np.testing.assert_allclose(g[key], numeric, atol=1e-7, rtol=1e-6, err_msg=key)


def test_order():
    p = tr.initialize()
    ids = tr.TOY[:-1].copy()
    logits, (_, q, k, v, a, *_) = tr.forward(p, ids)
    assert np.all(np.triu(a, 1) == 0)
    np.testing.assert_allclose(a.sum(-1), 1)
    for i in range(1, len(ids)):
        changed = ids.copy()
        changed[i:] = (changed[i:] + 1) % 4
        np.testing.assert_array_equal(tr.forward(p, changed)[0][:i], logits[:i])
    # Reorder whole vectors (including their positions) without a causal mask.
    order = [3, 2, 5, 7, 1, 0, 4, 6]
    full, _ = tr.attention(q, k, v, False)
    shuffled, _ = tr.attention(q[:, order], k[:, order], v[:, order], False)
    np.testing.assert_allclose(shuffled, full[:, order], atol=1e-12)


if __name__ == "__main__":
    test_c()
    test_gradients()
    test_order()
    print("PASS: C agreement, animation assets, finite differences, masking and order")
    if "--text" in sys.argv:
        loss = tr.train_text()
        print("Validation nats per character:", loss)
        assert loss < 2.6
