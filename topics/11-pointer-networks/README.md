# Module 11 — Pointer Networks (attention as an output pointer · variable output vocabularies · $-\infty$ masking · zero-shot size generalisation)

In Modules 09–10, every decoder ended with a fixed-size $V$-way softmax $W_o \in \mathbb{R}^{V \times H}$ over a static dictionary. When the outputs are **pointers into the input itself** — such as the vertices of a 2D convex hull or the cities of a Euclidean Travelling Salesperson (TSP) tour — the output vocabulary $\{1, \dots, n\}$ changes size with every example. **Vinyals, Fortunato & Jaitly (2015)** deleted both the context sum $c_i = \sum_j \alpha_{ij} e_j$ and the static matrix $W_o$, turning Bahdanau's attention weights directly into the output distribution over input indices:

$$u_j^i = v^{\top}\tanh(W_1 e_j + W_2 d_i), \qquad P(C_i = j \mid C_{<i}, \mathcal{P}) = \mathrm{softmax}\!\big(\mathrm{mask}_{\mathcal{V}_i}(u^i)\big)_j$$

`nanograd` gains **`PointerHead` / `ng_pointer_{forward,backward}`** whose parameter count $d_a(2H + 1)$ is strictly **independent of $n$**. Two twins (`H = 24`, 400 Adam updates) train on variable-size 2D Euclidean TSP clouds ($n \in \{4, 5, 6\}$ cities in $[0, 1]^2$):

- **`fixed`** (Fixed-vocab Seq2Seq, $V = 6$): struggles even in-distribution at $n = 5$ (`+10.3%` tour-length gap vs teacher, `7.0%` exact match), and **cannot even run on $n > 6$** because its 6-way softmax has no logits for indices $\ge 6$.
- **`pointer`** (Pointer Network, `PointerHead`):
  - **In-distribution ($n = 5$):** matches the nearest-neighbour teacher (`0.0%` length gap, `73.4%` exact match), while exposing why $-\infty$ visited masking is essential (`0.0%` valid permutations unmasked vs **`100.0%`** masked!).
  - **Zero-shot size generalisation ($n = 8, 12, 16$, ZERO retraining & ZERO new parameters):** maintains **`100.0%`** valid permutations and slashes tour length 30%–48% below random tours (`+2.7%`, `+5.1%`, and `+9.0%` gap vs nearest-neighbour teacher — illustrating both zero-shot power and the widening heuristic gap on NP-hard TSP).

C and Python agree to the 17th digit.

> Living-book chapter (EN): [`src/content/lessons/en/ch11/11-1-pointer-networks.mdx`](../../src/content/lessons/en/ch11/11-1-pointer-networks.mdx)
> Living-book chapter (HE): [`src/content/lessons/he/ch11/11-1-pointer-networks.mdx`](../../src/content/lessons/he/ch11/11-1-pointer-networks.mdx)
> Interactive figure: [`src/sims/PointerHull.astro`](../../src/sims/PointerHull.astro)
> Shared library: [`lib/python/nanograd`](../../lib/python/nanograd) · [`lib/c/nanograd`](../../lib/c/nanograd)
> Concept & references: [`docs/CURRICULUM.md`](../../docs/CURRICULUM.md), [`docs/references/papers.md`](../../docs/references/papers.md)

## Contents

| Path | What |
|------|------|
| `../../lib/python/nanograd/attn.py` | **Extended:** `PointerHead(dq, dh, da)` emitting variable-size raw pointer logits $U:(T_q, m, T_k)$ + exact backward |
| `../../lib/c/nanograd/attn.c` | **Extended:** `ng_pointer_forward` & `ng_pointer_backward` C mirrors |
| `python/pointer.py` | Canonical Python mirror: `run_fixed_vocab`, `run_pointer`, `ptr_fingerprint`, vectorized `PointerNet` / `FixedVocabSeq2Seq`, exact `convex_hull_indices`, `optimal_tsp_tour`, `nearest_neighbour_tour`, `masked_softmax`, and `export_assets()` |
| `c/pointer.c` | C mirror: trains `fixed` ($V = 6$) vs `pointer` ($H = 24$) on variable-$n$ 2D TSP, evaluates unmasked vs $-\infty$ masked decoding at $n = 5, 8, 12, 16$, and prints `ptr` primitive fingerprint |
| `notebook.ipynb` | Executed walkthrough: Examples 1–4 & 6 (masking, parameter count, 2D convex hull, TSP gap, copy gate), finite-difference gradient checks, fixed-vocab wall vs zero-shot TSP generalisation (`n = 5..16`), real 2D TSP & convex-hull plots, canonical C-order check, and PyTorch (`<= 1e-12`) + TensorFlow/Keras zero-shot mirror |
| `assignment.ipynb` | Hands-on exercises (`# TODO` blocks blank): $-\infty$ masked pointer softmax, Andrew's monotone chain 2D convex hull, `PointerHead` forward/backward (gradient-checked), and 5-step canonical self-check against `python/pointer.py` |
| `tests/check_utils.py` | Self-check harness (`rel_error`, `eval_numerical_gradient*`, `compare_to_canonical`) |
| `tests/test_agreement.py` | Compiles & runs `c/pointer.c`, verifies 17-digit C↔Python agreement (`fixed`, `pointer`, `ptr`), finite-difference checks `PointerHead` & full 9-param `PointerNet`, and checks vectorized vs C-order + Lesson 11.1 geometric invariants |
| `anim/scene.py` | Manim scene (`PointerStory`, no LaTeX): fixed-vocab wall vs attention-as-pointer, $-\infty$ masking bar chart, real zero-shot 2D TSP tour ($n = 12$) & 2D convex hull, zero-shot length scaling (`n = 5..16`), and Set-Seq2Seq preview (Module 12) |
| `anim/pointer_assets.json` | Measured curves, zero-shot tour coordinates, and convex hull demo exported by `python/pointer.py` |

## Run it

```bash
# C (standalone; Windows: omit -lm)
clang -O2 -std=c11 -Wall -Wextra -I lib/c/nanograd \
  topics/11-pointer-networks/c/pointer.c \
  lib/c/nanograd/rng.c lib/c/nanograd/nn.c lib/c/nanograd/init.c \
  lib/c/nanograd/optim.c lib/c/nanograd/lstm.c lib/c/nanograd/attn.c -o pointer && ./pointer

# C (via CMake)
cmake -B build && cmake --build build --target pointer && ./build/topics/11-pointer-networks/c/pointer

# Python mirror
python topics/11-pointer-networks/python/pointer.py

# C <-> Python agreement + finite-difference gradient checks
python topics/11-pointer-networks/tests/test_agreement.py

# Notebook (execute headless)
jupyter nbconvert --to notebook --execute --inplace topics/11-pointer-networks/notebook.ipynb

# Render Manim animation (no LaTeX required)
python -m manim -qm --media_dir topics/11-pointer-networks/anim/media \
  topics/11-pointer-networks/anim/scene.py PointerStory
```
