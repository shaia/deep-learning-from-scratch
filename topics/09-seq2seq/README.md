# Module 09 — Seq2Seq (encoder–decoder · thought vectors · source reversal · exposure bias · beam search)

Up to Module 08 every network knew its output length in advance. Sutskever, Vinyals & Le (2014) and Cho et al. (2014) unlocked arbitrary sequence-to-sequence mapping by wiring two LSTMs end-to-end: an **encoder** compresses $x_1 \dots x_T$ into a fixed-size **thought vector** $v = (h_T^{\mathrm{enc}}, c_T^{\mathrm{enc}})$, and an autoregressive **decoder** unfolds $v$ into $y_1 \dots y_{T'}$ from `<bos>` until `<eos>`.

`nanograd` gains **`ng_lstm_backward_end`** (and `dc_end` in `LSTM.backward`) so gradients flow cleanly through **both** halves of the thought vector $(h_T^{\mathrm{enc}}, c_T^{\mathrm{enc}})$ back into the encoder. Two identical Encoder–Decoder LSTMs (`H = 40, V = 10`) train from the exact same weights and batches on a monotonic Caesar-shift (+1 mod 8) sequence translation task (`T = 8 → T' = 9`), differing in one line: **forward** vs **reversed** source order. Reversing the source keeps average aligned distance equal to $T$ while cutting minimum lag $(x_0 \to y_0)$ from $T$ down to $1$, dramatically boosting exact-sequence accuracy; comparing teacher-forced vs greedy autoregressive accuracy exposes **exposure bias**; sweeping $T = 4 \dots 12$ reproduces the fixed-vector **information bottleneck**; and exact **Beam Search** ($B = 2, 4$) escapes greedy decoding traps. C and Python agree to the 17th digit.

> Living-book chapter (EN): [`src/content/lessons/en/ch9/9-1-seq2seq.mdx`](../../src/content/lessons/en/ch9/9-1-seq2seq.mdx)
> Living-book chapter (HE): [`src/content/lessons/he/ch9/9-1-seq2seq.mdx`](../../src/content/lessons/he/ch9/9-1-seq2seq.mdx)
> Interactive figure: [`src/sims/Seq2SeqBottleneck.tsx`](../../src/sims/Seq2SeqBottleneck.tsx)
> Shared library: [`lib/python/nanograd`](../../lib/python/nanograd) · [`lib/c/nanograd`](../../lib/c/nanograd)
> Concept & references: [`docs/CURRICULUM.md`](../../docs/CURRICULUM.md), [`docs/references/papers.md`](../../docs/references/papers.md)

## Contents

| Path | What |
|------|------|
| `../../lib/python/nanograd/lstm.py` | **Extended:** `LSTM.backward(dH, ..., dc_end=None)` forwards incoming final-cell gradients from the decoder's `dc0` into the encoder's cell `c_{T-1}` |
| `../../lib/c/nanograd/lstm.c` | **Extended:** `ng_lstm_backward_end` C mirror |
| `python/seq2seq.py` | Canonical Python mirror: `ToySeq2Seq` (bit-exact C-order mirror), `Seq2Seq` (vectorized `nanograd`), `beam_search_graph`, `lag_stats`, `length_bottleneck_sweep`, `encdec_fingerprint`, and `export_assets()` |
| `c/seq2seq.c` | C mirror: trains `forward` vs `reversed` Seq2Seq twins, runs teacher-forced evaluation + greedy (`B=1`) & beam search (`B=4`) decoding, greedy-trap check, and `ng_lstm_backward_end` fingerprint |
| `notebook.ipynb` | Executed walkthrough: lag theorem, encoder–decoder BPTT gradient checks, forward vs reversed training & exposure bias, fixed-vector length bottleneck sweep, beam search & length normalisation, canonical check, and PyTorch (`<= 1e-12`) + TensorFlow/Keras mirrors |
| `assignment.ipynb` | Hands-on exercises (`# TODO` blocks blank): source-reversal lags, exact beam search with length normalisation, encoder–decoder forward/backward through `(h_T, c_T)` (gradient-checked), and self-check against `python/seq2seq.py` |
| `tests/check_utils.py` | Self-check harness (`rel_error`, `eval_numerical_gradient*`, `compare_to_canonical`) |
| `tests/test_agreement.py` | Compiles & runs `c/seq2seq.c`, verifies 17-digit C↔Python agreement (`forward`, `reversed`, `trap`, `encdec`), finite-difference checks `dc_end` & full 8-parameter `Seq2Seq`, and checks vectorized vs C-order + lag/beam theory |
| `anim/scene.py` | Manim scene (`Seq2SeqStory`, no LaTeX): encoder–decoder architecture, source reversal arc, forward vs reversed & exposure bias metrics, bottleneck curve, and greedy trap vs beam search |
| `anim/seq2seq_assets.json` | Measured curves & metrics exported by `python/seq2seq.py` |

## Run it

```bash
# C (standalone; Windows: omit -lm)
clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
  topics/09-seq2seq/c/seq2seq.c \
  lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
  lib/c/nanograd/optim.c lib/c/nanograd/lstm.c -o seq2seq && ./seq2seq

# C (via CMake)
cmake -B build && cmake --build build --target seq2seq && ./build/topics/09-seq2seq/c/seq2seq

# Python mirror
python topics/09-seq2seq/python/seq2seq.py

# C <-> Python agreement + finite-difference gradient checks
python topics/09-seq2seq/tests/test_agreement.py

# Notebook (execute headless)
jupyter nbconvert --to notebook --execute --inplace topics/09-seq2seq/notebook.ipynb

# Render Manim animation (no LaTeX required)
python -m manim -qm --media_dir topics/09-seq2seq/anim/media \
  topics/09-seq2seq/anim/scene.py Seq2SeqStory
```
