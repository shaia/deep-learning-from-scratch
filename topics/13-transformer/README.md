# Module 13 · The Transformer

What follows **a** in `abacabada`? A model that sees just the current character must choose between **b**, **c** and **d**. A causal Transformer gets a different view at each occurrence. Try changing the last letter of the input. Every earlier prediction should stay fixed.

Start with [Lesson 13.1 in English](../../src/content/lessons/en/ch13/13-1-transformer.mdx) or [Hebrew](../../src/content/lessons/he/ch13/13-1-transformer.mdx), then open the [worked notebook](notebook.ipynb) or [assignment](assignment.ipynb). The [35-second animation](../../public/media/13-transformer.mp4) shows the positional features and both trained attention maps.

## Follow one query

1. Add sinusoidal position features to the character embeddings. Project each eight-channel row to queries, keys and values. Split each projection into two heads of width four.
2. At row 6, each head computes seven dot products. Divide by $\sqrt{4}=2$ and apply softmax over positions 0 through 6. Position 7 is the target **d** and must stay hidden.
3. In the trained model, head 1 gives its largest weight to position 0 (**a**, 19.3%) and head 2 to position 3 (**c**, 24.4%). Each weighted sum still includes all seven visible values.
4. Concatenate, project and add the input, then normalize each row. Repeat the residual and normalization around a width-16 ReLU network. A linear readout gives four next-character logits.

This teaching model isolates one decoder block from [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762). It omits the encoder, cross-attention, dropout, biases and learned LayerNorm scale and shift. Both [C11](c/transformer.c) and [NumPy](python/transformer.py) differentiate every trainable matrix by hand.

## Reproduce the experiments

From the repository root with the project environment active, run

```sh
cmake -B build
cmake --build build --target transformer
./build/topics/13-transformer/c/transformer
python topics/13-transformer/python/transformer.py
python topics/13-transformer/tests/test_agreement.py --text
```

On Windows with Ninja the executable ends in `.exe`. The agreement test compiles independently with Clang or GCC. Omit `--text` for offline checks.

| Experiment | Measurement |
| --- | --- |
| C and NumPy, seed 13, 80 Adam updates | Mean training loss falls from 2.354 to 0.00381 nats per character. All eight predictions match `bacabada`. |
| NumPy on Tiny Shakespeare, 3,000 updates | 2.331 validation nats per character, below the 2.6 test threshold. Uniform guessing costs 4.174. |

The toy run tests memorization. The [text loader](../../data/get_shakespeare.py) downloads and checks the corpus on first use. The larger run uses four heads, width 32 and 32-character contexts. It samples training windows from the first 90% and scores 256 evenly spaced windows from the final 10%.

[Tests](tests/test_agreement.py) compare all 576 initial gradients, all 81 losses and the exported animation data. They also check finite differences, prefix isolation and the permutation symmetry of unmasked attention. The notebook verifies the block with PyTorch, TensorFlow and Keras.

## Rebuild the teaching materials

```sh
jupyter nbconvert --to notebook --execute --inplace topics/13-transformer/notebook.ipynb
python topics/13-transformer/python/transformer.py --export
python -m manim -qm --media_dir topics/13-transformer/anim/media topics/13-transformer/anim/scene.py TransformerStory
```

Copy `topics/13-transformer/anim/media/videos/scene/720p30/TransformerStory.mp4` to `public/media/13-transformer.mp4` after rendering.
