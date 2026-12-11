# Module 12 — Order Matters: Seq2Seq for Sets (permutation invariance · Read–Process–Write / Set2Set · multi-step attention · output-order entropy)

Module 11's Pointer Networks solved variable-sized output vocabularies — yet still fed unordered point clouds through a sequential RNN encoder whose hidden state changes whenever the input list is shuffled. **Vinyals, Bengio & Kudlur (2015, ICLR 2016)** solved both halves of learning on sets:

1. **Input side — Read–Process–Write (`Set2Set`):** embed each element independently ($m_i = \phi(x_i)$), then run $P$ iterative **content-addressable attention** reads over the memory bank $\{m_1, \dots, m_n\}$:
   $$q_t = \mathrm{LSTM}(q_{t-1}^*), \qquad a_{i,t} = \mathrm{softmax}_i(m_i^{\top} q_t), \qquad r_t = \sum_{i=1}^{n} a_{i,t}\, m_i, \qquad q_t^* = [q_t;\, r_t]$$
   Because addition is commutative, $q_P^*(\pi(X)) = q_P^*(X)$ identically for **every** permutation $\pi \in S_n$ and every $P \ge 1$, while attention weights $a_{\cdot, t}$ transform **equivariantly**.
2. **Output side — Order Matters:** even when the mathematical target is an unordered set of $m$ items, training an autoregressive decoder on random target serialisations injects an irreducible **$\ln(m!)$** ordering-entropy floor; fixing a clean canonical order collapses that penalty to $0$.

`nanograd` gains **`Set2Set` / `ng_set2set_{forward,backward}`**. Two end-to-end experiments run bit-identically in C11 and Python:

- **Part A (2-hop relational set retrieval, $y = v_{\arg\max k} - v_{\arg\min k}$ over $n = 6$ `(key, val)` items, $d = 24$, 500 Adam steps):**
  - `rnn` (Sequential LSTM): test MSE `0.239`, **state drift `0.594`** when shuffled!
  - `deepsets` ($P = 0$ mean pool): **exact `0.0` drift** (`~1e-16`), but bottlenecked at MSE `0.323`.
  - `s2s_p1` (Set2Set $P = 1$): **exact `0.0` drift** (`~2e-16`), but 1 attention read cannot retrieve both extremes (MSE `0.510`).
  - `s2s_p2` / `s2s_p4` (Multi-hop Set2Set $P = 2, 4$): **exact `0.0` drift** (`~5e-16`) AND slashes MSE **6–8×** down to **`0.039–0.052`**, beating both DeepSets and the sequential RNN!
- **Part B (Output Order Matters — Top-4 unordered subset of $n = 6$ via Read–Process–Write + `PointerHead`):**
  - `canonical` (descending target order): `tf_loss = 0.036` nats/step (`seq_nll = 0.145`).
  - `random` (uniformly shuffled target subset): `tf_loss = 0.880` nats/step — hitting the exact theoretical ordering-entropy wall **$\ln(4!)/4 = 0.7945$** nats/step (`3.178` nats/seq)!

C and Python agree to the 17th digit.

> Living-book chapter (EN): [`src/content/lessons/en/ch12/12-1-set-seq2seq.mdx`](../../src/content/lessons/en/ch12/12-1-set-seq2seq.mdx)
> Living-book chapter (HE): [`src/content/lessons/he/ch12/12-1-set-seq2seq.mdx`](../../src/content/lessons/he/ch12/12-1-set-seq2seq.mdx)
> Interactive figure: [`src/sims/SetProcessBlock.astro`](../../src/sims/SetProcessBlock.astro)
> Shared library: [`lib/python/nanograd`](../../lib/python/nanograd) · [`lib/c/nanograd`](../../lib/c/nanograd)
> Concept & references: [`docs/CURRICULUM.md`](../../docs/CURRICULUM.md), [`docs/references/papers.md`](../../docs/references/papers.md)

## Contents

| Path | What |
|------|------|
| `../../lib/python/nanograd/attn.py` | **Extended:** `Set2Set(d, process_steps, scale)` — $P$-step permutation-invariant Read–Process attention block + exact backward |
| `../../lib/c/nanograd/attn.c` | **Extended:** `ng_set2set_forward` & `ng_set2set_backward` C mirrors |
| `python/set2seq.py` | Canonical Python mirror: `run_part_a`, `run_part_b`, `s2s_fingerprint`, vectorized `SetEncoderRegressor`, `train_part_a`, `train_part_b`, and `export_assets()` |
| `c/set2seq.c` | C mirror: runs Part A (`rnn`, `deepsets`, `s2s_p1`, `s2s_p4`), Part B (`canonical` vs `random`), and `s2s` primitive fingerprint |
| `notebook.ipynb` | Executed walkthrough: Examples 1–5 (RNN drift, Set2Set invariance, $\ln(m!)$ penalty, compute scaling), finite-difference gradient checks, Part A multi-step expressivity & attention-evolution heatmap, Part B canonical vs random entropy wall, canonical C-order check, and PyTorch (`<= 1e-12`) + TensorFlow/Keras Set2Set mirrors |
| `assignment.ipynb` | Hands-on exercises (`# TODO` blocks blank): symmetry tester (invariance + equivariance), $\ln(m!)$ ordering entropy, `Set2Set` Process forward/backward (gradient-checked), and 5-step canonical self-check against `python/set2seq.py` |
| `tests/check_utils.py` | Self-check harness (`rel_error`, `eval_numerical_gradient*`, `compare_to_canonical`) |
| `tests/test_agreement.py` | Compiles & runs `c/set2seq.c`, verifies 17-digit C↔Python agreement across all 7 `FINAL` lines, finite-difference checks `Set2Set` & end-to-end `SetEncoderRegressor`, and verifies vectorized vs C-order + Lesson 12.1 invariants |
| `anim/scene.py` | Manim scene (`OrderMattersStory`, no LaTeX): RNN shuffle drift vs Set2Set `0.0000` invariance, Read–Process–Write equations, multi-step expressivity ($P = 0, 1, 2, 4$) + real attention evolution, canonical vs random $\ln(4!)/4$ entropy wall, and Transformer bridge (Module 13) |
| `anim/set2seq_assets.json` | Measured curves, state drifts, and multi-step attention matrices exported by `python/set2seq.py` |

## Run it

```bash
# C (standalone; Windows: omit -lm)
clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
  topics/12-order-matters/c/set2seq.c \
  lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
  lib/c/nanograd/optim.c lib/c/nanograd/lstm.c lib/c/nanograd/attn.c -o set2seq && ./set2seq

# C (via CMake)
cmake -B build && cmake --build build --target set2seq && ./build/topics/12-order-matters/c/set2seq

# Python mirror
python topics/12-order-matters/python/set2seq.py

# C <-> Python agreement + finite-difference gradient checks
python topics/12-order-matters/tests/test_agreement.py

# Notebook (execute headless)
jupyter nbconvert --to notebook --execute --inplace topics/12-order-matters/notebook.ipynb

# Render Manim animation (no LaTeX required)
python -m manim -qm --media_dir topics/12-order-matters/anim/media \
  topics/12-order-matters/anim/scene.py OrderMattersStory
```
