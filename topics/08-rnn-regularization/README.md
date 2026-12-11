# Module 08 — RNN Regularization (Zaremba non-recurrent dropout · Gal & Ghahramani locked-mask dropout)

AlexNet's dropout (Module 04) and the LSTM's constant error carousel (Module 07) refused to work together when combined naively: sampling a fresh dropout mask on horizontal recurrent connections at every time step punches a new random hole in memory on every tick, driving memory survival down exponentially as $(1 - p)^{\Delta t} \to 0$ and exploding inverted-dropout variance as $(1 - p)^{-\Delta t} - 1$.

- **Zaremba, Sutskever & Vinyals (2014)** apply dropout **only to vertical (non-recurrent) arrows** between layers ($h_t^{(l-1)} \to h_t^{(l)}$ and $h_t^{(L)} \to y_t$), keeping the horizontal recurrent highway 100% clean so any space-time path crosses only $L + 1$ masks regardless of sequence length $T$.
- **Gal & Ghahramani (2016)** regularise the recurrent weights $W_h$ too by drawing **one locked mask per sequence** and reusing that exact mask across every time step $t = 0 \dots T - 1$, holding survival flat at $1 - p$.

`nanograd` gains **`LockedDropout`** (`ng_locked_dropout_{forward,backward}`) and optional recurrent masks `mh`, `mc` on **`LSTM`** (`ng_lstm_drop_{forward,backward}`) in both C11 and Python. Four 2-layer stacked LSTM twins (`L = 2, H = 24`) train from identical weights on a bracket-agreement sequence grammar (`V = 12, T = 11`, 48 train sequences, 128 held-out val sequences): unregularised training memorises the corpus (Train PPL 1.38 → Val PPL 7.06); naive per-step recurrent dropout collapses long-range closing-tag recall to **0.0%**; Zaremba cuts Val PPL nearly 3× to **2.67** with **98.4%** long-range recall; and Gal & Ghahramani variational dropout matches or improves Val PPL (**2.64**) while regularising recurrent weights too. C and Python agree within `1e-9`.

> Living-book chapter (EN): [`src/content/lessons/en/ch8/8-1-rnn-reg.mdx`](../../src/content/lessons/en/ch8/8-1-rnn-reg.mdx)
> Living-book chapter (HE): [`src/content/lessons/he/ch8/8-1-rnn-reg.mdx`](../../src/content/lessons/he/ch8/8-1-rnn-reg.mdx)
> Interactive figure: [`src/sims/RnnDropoutFlow.tsx`](../../src/sims/RnnDropoutFlow.tsx)
> Shared library: [`lib/python/nanograd`](../../lib/python/nanograd) · [`lib/c/nanograd`](../../lib/c/nanograd)
> Concept & references: [`docs/CURRICULUM.md`](../../docs/CURRICULUM.md), [`docs/references/papers.md`](../../docs/references/papers.md)

## Contents

| Path | What |
|------|------|
| `../../lib/python/nanograd/layers.py` | **New:** `LockedDropout` — draws one `(m, n)` inverted-dropout mask per sequence and broadcasts it across all `T` time steps |
| `../../lib/python/nanograd/lstm.py` | **Extended:** `LSTM.forward(..., mh=None, mc=None)` and `backward(...)` with exact chain-rule handling of optional recurrent masks `mh` (on $h_{t-1}$) and `mc` (on $c_{t-1}$) |
| `../../lib/c/nanograd/nn.c` & `lstm.c` | C mirrors: `ng_locked_dropout_{forward,backward}` and `ng_lstm_drop_{forward,backward}` |
| `python/rnn_reg.py` | Canonical Python mirror: 2-layer `StackedLSTMReg` (4 twins: `none`, `naive`, `zaremba`, `variational`), `survival_experiment`, `dropout_sweep`, `reg_fingerprint`, and `export_assets()` |
| `c/rnn_reg.c` | C mirror of the 4 twins on the bracket-agreement grammar + fixed-tensor `reg` fingerprint |
| `notebook.ipynb` | Executed walkthrough: survival & variance laws, mask counting, frozen-mask gradient checks, 4-twin perplexity & recall plots, dropout-rate U-curve, canonical check, and PyTorch (`<= 1e-11`) + TensorFlow/Keras mirrors |
| `assignment.ipynb` | Hands-on exercises (`# TODO` blocks blank): survival/mask-count formulas, `LockedDropout`, recurrent-masked LSTM forward/backward, and 4-twin self-check against `python/rnn_reg.py` |
| `tests/check_utils.py` | Self-check harness (`rel_error`, `eval_numerical_gradient*`, `compare_to_canonical`) |
| `tests/test_agreement.py` | Compiles & runs `c/rnn_reg.c`, verifies C↔Python agreement across all 4 twins + `reg`, and runs frozen-mask finite-difference gradient checks on `LockedDropout`, `LSTM(mh, mc)`, and 2-layer `StackedLSTMReg` |
| `anim/scene.py` | Manim scene (`RNNRegStory`, no LaTeX required): unrolled vertical vs horizontal arrows, naive vs Zaremba vs variational regimes, survival curves, 4-twin results, and dropout-rate U-curve |
| `anim/rnn_reg_assets.json` | Measured survival curves, twin trajectories, and dropout sweep exported by `python/rnn_reg.py` |

## Run it

```bash
# C (standalone; Windows: omit -lm)
clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
  topics/08-rnn-regularization/c/rnn_reg.c \
  lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
  lib/c/nanograd/optim.c lib/c/nanograd/lstm.c -o rnn_reg && ./rnn_reg

# C (via CMake)
cmake -B build && cmake --build build --target rnn_reg && ./build/topics/08-rnn-regularization/c/rnn_reg

# Python mirror
python topics/08-rnn-regularization/python/rnn_reg.py

# C <-> Python agreement + frozen-mask finite-difference gradient checks
python topics/08-rnn-regularization/tests/test_agreement.py

# Notebook (execute headless)
jupyter nbconvert --to notebook --execute --inplace topics/08-rnn-regularization/notebook.ipynb

# Render Manim animation (no LaTeX required)
python -m manim -qm --media_dir topics/08-rnn-regularization/anim/media \
  topics/08-rnn-regularization/anim/scene.py RNNRegStory
```
