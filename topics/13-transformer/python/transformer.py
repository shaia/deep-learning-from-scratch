"""A one-block character decoder. Run with --text for Tiny Shakespeare."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]
sys.path.insert(0, str(ROOT / "lib/python"))
from nanograd import Adam, Rng

TOY = np.array([0, 1, 0, 2, 0, 1, 0, 3, 0])  # abacabada


def initialize(vocab=4, d=8, seed=13):
    """Bias-free projections. Keep the same row-major draw order as C."""
    rng = Rng(seed)
    shapes = dict(E=(vocab, d), Q=(d, d), K=(d, d), V=(d, d), O=(d, d),
                  up=(d, 2*d), down=(2*d, d), read=(d, vocab))
    return {name: (2*rng.random(shape)-1) * np.sqrt(3/d)
            for name, shape in shapes.items()}


def positions(t, d):
    """Adjacent channels are sine and cosine at one angular frequency."""
    angles = np.arange(t)[:, None] / 10000**(np.arange(0, d, 2) / d)
    return np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(t, d)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention(q, k, v, causal=True):
    """[heads, time, width] -> weighted values and a map per head."""
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    if causal:
        i, j = np.triu_indices(scores.shape[1], 1)
        scores[:, i, j] = -np.inf
    a = softmax(scores)
    return a @ v, a


def attention_backward(dout, q, k, v, a):
    da = dout @ v.transpose(0, 2, 1)
    # Row softmax Jacobian diag(a) - a a^T. Masked entries stay zero.
    ds = a * (da - (a * da).sum(axis=-1, keepdims=True)) / np.sqrt(q.shape[-1])
    return ds @ k, ds.transpose(0, 2, 1) @ q, a.transpose(0, 2, 1) @ dout


def norm(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    return centered * inv, inv


def norm_backward(dy, y, inv):
    return inv * (dy - dy.mean(-1, keepdims=True) - y * (dy*y).mean(-1, keepdims=True))


def forward(p, ids, heads=2):
    t, d = len(ids), p["E"].shape[1]
    x = p["E"][ids] + positions(t, d)
    q, k, v = [(x @ p[name]).reshape(t, heads, d//heads).transpose(1, 0, 2)
               for name in "QKV"]
    values, a = attention(q, k, v)
    z = values.transpose(1, 0, 2).reshape(t, d)
    h, inv1 = norm(x + z @ p["O"])
    r = np.maximum(h @ p["up"], 0)
    y, inv2 = norm(h + r @ p["down"])
    return y @ p["read"], (x, q, k, v, a, z, h, inv1, r, y, inv2)


def loss_grad(p, sequence, heads=2):
    """Teacher forcing. Row i predicts character i+1 using the prefix through i."""
    logits, cache = forward(p, sequence[:-1], heads)
    x, q, k, v, a, z, h, inv1, r, y, inv2 = cache
    t = len(x)
    targets = np.arange(t), sequence[1:]
    dl = softmax(logits)
    loss = -np.log(dl[targets] + 1e-12).mean()  # match nanograd's reporting floor
    dl[targets] -= 1
    dl /= t

    g = {"read": y.T @ dl}
    du = norm_backward(dl @ p["read"].T, y, inv2)
    g["down"] = r.T @ du
    dr = (du @ p["down"].T) * (r > 0)
    g["up"] = h.T @ dr
    # Each residual sends the upstream gradient down both branches.
    dx = norm_backward(du + dr @ p["up"].T, h, inv1)
    g["O"] = z.T @ dx
    dz = (dx @ p["O"].T).reshape(t, heads, -1).transpose(1, 0, 2)
    for name, grad in zip("QKV", attention_backward(dz, q, k, v, a)):
        flat = grad.transpose(1, 0, 2).reshape(x.shape)
        g[name] = x.T @ flat
        dx += flat @ p[name].T
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], sequence[:-1], dx)  # repeated letters share one row
    return loss, g


def train(steps=80):
    p = initialize()
    opt = Adam(lr=0.03)
    history = []
    for step in range(steps + 1):
        loss, g = loss_grad(p, TOY)
        history.append(loss)
        if step < steps:
            opt.step(list(p.values()), [g[key] for key in p])
    return p, history


def train_text(steps=3000):
    """Sample training windows only from the first 90%, evaluate fixed unseen windows."""
    sys.path.insert(0, str(ROOT / "data"))
    from get_shakespeare import load_shakespeare
    train_ids, val_ids, chars = load_shakespeare()
    rng = np.random.default_rng(13)
    p = initialize(len(chars), 32)
    opt = Adam(lr=0.004)
    for _ in range(steps):
        start = rng.integers(len(train_ids) - 32)
        _, g = loss_grad(p, train_ids[start:start+33], heads=4)
        opt.step(list(p.values()), [g[key] for key in p])
    windows = np.linspace(0, len(val_ids)-33, 256, dtype=int)
    return np.mean([loss_grad(p, val_ids[i:i+33], heads=4)[0] for i in windows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    params, curve = train()
    logits, cache = forward(params, TOY[:-1])
    print("Loss", curve[0], "->", curve[-1])
    print("Predictions:", "".join("abcd"[i] for i in logits.argmax(1)))
    if args.export:
        data = dict(pe=positions(8, 8).tolist(), maps=cache[4].tolist(), loss=curve)
        (TOPIC / "anim/assets.json").write_text(json.dumps(data, indent=2) + "\n")
    if args.text:
        print("Tiny Shakespeare validation nats/char:", train_text())
