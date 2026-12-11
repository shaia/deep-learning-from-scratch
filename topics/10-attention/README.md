# Module 10 — Attention (dynamic context vectors · soft alignments · Bahdanau additive vs Luong multiplicative · breaking the bottleneck)

In Module 09, plain Seq2Seq compressed an entire variable-length source sentence $x_1, \dots, x_T$ into a single fixed-size thought vector $v = (h_T^{\mathrm{enc}}, c_T^{\mathrm{enc}})$, creating an $O(H)$ information bottleneck. **Bahdanau, Cho & Bengio (2014)** broke that bottleneck by retaining **all $T$ encoder states** $\{h_1, \dots, h_T\}$ and computing a fresh **dynamic context vector** $c_i$ at every decoding step $i$:

$$e_{ij} = a(s_i, h_j), \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T} \exp(e_{ik})}, \qquad c_i = \sum_{j=1}^{T} \alpha_{ij}\, h_j$$

`nanograd` gains **`DotAttention` / `ng_dot_attn_{forward,backward}`** (Luong dot-product / bilinear attention) and **`BahdanauAttention` / `ng_bahdanau_attn_{forward,backward}`** (additive MLP attention $v_a^{\top} \tanh(W_a s_i + U_a h_j)$). Three identical Encoder–Decoder LSTMs (`H = 24, V = 10`, 350 Adam updates) train on a non-monotonic phrase-reordering task (`T = 10 -> T' = 11`: first 6 tokens monotonic, last 4 reversed, mirroring Bahdanau Fig. 3's anti-diagonal block):

- **`seq2seq`** (Module 09 static thought vector): hits the fixed-vector bottleneck (`0.0%` exact-sequence accuracy).
- **`luong`** (Luong general bilinear $(s_i W_q) \cdot h_j$): **`100.0%`** exact-sequence accuracy and **`10/10`** learned alignment peaks `[0,1,2,3,4,5,9,8,7,6]`.
- **`bahdanau`** (Bahdanau additive $v_a^{\top}\tanh(s_i W_a + h_j U_a)$): **`100.0%`** exact-sequence accuracy and **`10/10`** learned alignment peaks `[0,1,2,3,4,5,9,8,7,6]`.

Sweeping $T \in \{6, 8, 10, 12, 16\}$ reproduces the fixed-vector bottleneck collapse in plain `seq2seq` while `bahdanau` stays near $100\%$. C and Python agree to the 17th digit.

> Living-book chapter (EN): [`src/content/lessons/en/ch10/10-1-attention.mdx`](../../src/content/lessons/en/ch10/10-1-attention.mdx)
> Living-book chapter (HE): [`src/content/lessons/he/ch10/10-1-attention.mdx`](../../src/content/lessons/he/ch10/10-1-attention.mdx)
> Interactive figure: [`src/sims/AttentionMatrix.astro`](../../src/sims/AttentionMatrix.astro)
> Shared library: [`lib/python/nanograd`](../../lib/python/nanograd) · [`lib/c/nanograd`](../../lib/c/nanograd)
> Concept & references: [`docs/CURRICULUM.md`](../../docs/CURRICULUM.md), [`docs/references/papers.md`](../../docs/references/papers.md)

## Contents

| Path | What |
|------|------|
| `../../lib/python/nanograd/attn.py` | **New:** `DotAttention` and `BahdanauAttention` (forward + exact backward through context, softmax, and alignment scorer) |
| `../../lib/c/nanograd/attn.c` | **New:** `ng_dot_attn_{forward,backward}` and `ng_bahdanau_attn_{forward,backward}` C mirrors |
| `python/attention.py` | Canonical Python mirror: `run_toy` (bit-exact C-order mirror), `attn_fingerprint`, vectorized `AttnSeq2Seq`, `train_attn`, `length_sweep`, and `export_assets()` |
| `c/attention.c` | C mirror: trains `seq2seq`, `luong`, and `bahdanau` twins on phrase reordering (`T = 10 -> T' = 11`), runs greedy decoding + alignment peak & entropy evaluation, and prints `attn` primitive fingerprint |
| `notebook.ipynb` | Executed walkthrough: hand-worked soft-attention equations & temperature limits, finite-difference gradient checks, 3-twin comparison, real learned $10 \times 10$ alignment heatmaps (with anti-diagonal reversal), length-bottleneck sweep, bidirectional LSTM encoder demo, canonical check, and PyTorch (`<= 1e-12`) + TensorFlow/Keras mirrors |
| `assignment.ipynb` | Hands-on exercises (`# TODO` blocks blank): soft-attention forward & backward (row sums + zero-sum score gradients), `DotAttention`, `BahdanauAttention`, and 5-step canonical self-check against `python/attention.py` |
| `tests/check_utils.py` | Self-check harness (`rel_error`, `eval_numerical_gradient*`, `compare_to_canonical`) |
| `tests/test_agreement.py` | Compiles & runs `c/attention.c`, verifies 17-digit C↔Python agreement (`seq2seq`, `luong`, `bahdanau`, `attn`), finite-difference checks `DotAttention`, `BahdanauAttention`, and end-to-end `AttnSeq2Seq`, and checks vectorized vs C-order + soft-attention invariants |
| `anim/scene.py` | Manim scene (`AttentionStory`, no LaTeX): fixed-vector bottleneck vs open-book encoder memory, three-step soft attention, real learned $10 \times 10$ alignment heatmap with anti-diagonal highlight, 3-twin accuracy & length-bottleneck sweep, and pointer-network preview |
| `anim/attention_assets.json` | Measured curves, learned $10 \times 10$ heatmaps, and length-sweep metrics exported by `python/attention.py` |

## Run it

```bash
# C (standalone; Windows: omit -lm)
clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
  topics/10-attention/c/attention.c \
  lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
  lib/c/nanograd/optim.c lib/c/nanograd/lstm.c lib/c/nanograd/attn.c -o attention && ./attention

# C (via CMake)
cmake -B build && cmake --build build --target attention && ./build/topics/10-attention/c/attention

# Python mirror
python topics/10-attention/python/attention.py

# C <-> Python agreement + finite-difference gradient checks
python topics/10-attention/tests/test_agreement.py

# Notebook (execute headless)
jupyter nbconvert --to notebook --execute --inplace topics/10-attention/notebook.ipynb

# Render Manim animation (no LaTeX required)
python -m manim -qm --media_dir topics/10-attention/anim/media \
  topics/10-attention/anim/scene.py AttentionStory
```
