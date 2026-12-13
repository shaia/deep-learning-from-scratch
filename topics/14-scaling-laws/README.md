# Module 14 · Scaling laws

At a fixed training budget, would you buy more parameters or more training examples? At the smallest budget in this experiment the narrowest model wins. With eight times as much compute the widest model wins. The [animation](../../public/media/14-scaling-laws.mp4) shows how that change happens.

Read [Lesson 14.1 in English](../../src/content/lessons/en/ch14/14-1-scaling-laws.mdx) or [Hebrew](../../src/content/lessons/he/ch14/14-1-scaling-laws.mdx). Run the [worked notebook](notebook.ipynb) for the derivation, plots and framework comparisons. The [assignment](assignment.ipynb) asks you to differentiate the model, train the family, fit the exponent and allocate a budget.

## Experiment 1 · Measure the best loss at each budget

The [C11](c/scaling.c) and [NumPy](python/scaling.py) programs train a bigram model with 16 possible tokens. Each current token predicts its successor with probability 0.7. Each other outcome has probability 0.02. Two matrices factor the logits through width $w$, giving $N=32w$ weights. Each width starts a fresh copy of the same training stream. Adam uses a constant learning rate of 0.03 and batches of 64 tokens.

We compare checkpoints at $C=6ND$ with $D$ equal to the number of training predictions. This is a compute proxy. The embedding lookup skips some dense arithmetic, and the proxy omits optimizer work. A unit of budget here is 786,432 estimated FLOPs.

| Budget | Winning width | Weights | Training tokens | Population loss (nats/token) |
|---:|---:|---:|---:|---:|
| 1× | 2 | 64 | 2,048 | 2.3092 |
| 2× | 4 | 128 | 2,048 | 1.9495 |
| 4× | 8 | 256 | 2,048 | 1.5818 |
| 8× | 16 | 512 | 2,048 | 1.5348 |
| 16× | 16 | 512 | 4,096 | 1.4806 |
| 32× | 16 | 512 | 8,192 | 1.4612 |
| 64× | 16 | 512 | 16,384 | 1.4685 |

We evaluate every possible token pair under the teacher distribution. Its entropy is $E=-0.7\ln(0.7)-0.3\ln(0.02)=1.42328$ nats. Fitting $\ln(L-E)=\ln K-\gamma\ln C$ to the seven column minima gives $\gamma=0.783$ and log-space $R^2=0.918$.

**Try dropping the last two budgets.** The exponent rises to 1.014. Each width contributes checkpoints from a single training run. The model family is small, and the final stochastic updates actually raise the best loss. Treat this exponent as a description of this experiment.

## Experiment 2 · Hold token count fixed

The optional NumPy experiment reuses [Module 13's decoder](../13-transformer/python/transformer.py) with two heads, 32-character windows and three widths. All runs sample the same training windows from the first 90% of Tiny Shakespeare. The table reports mean validation nats per character on 128 fixed windows from the final 10%.

| Width | Parameters | 2,048 tokens | 8,192 tokens | 32,768 tokens |
|---:|---:|---:|---:|---:|
| 8 | 1,552 | 3.496 | 3.250 | 2.763 |
| 16 | 4,128 | 3.376 | 2.973 | 2.586 |
| 32 | 12,352 | 3.354 | 2.784 | 2.508 |

The wider models cost more at each token count. The true entropy of this text is unknown, so the lab reports raw losses.

## Allocating a budget

The notebook compares [Kaplan et al.](https://arxiv.org/abs/2001.08361) with [Hoffmann et al.](https://arxiv.org/abs/2203.15556). The separate `optimal` function uses the lesson's parametric fit. At $C=5.76\times10^{23}$ it gives about 32.2 billion parameters and 2.98 trillion tokens. The notebook plots the 20-tokens-per-parameter heuristic separately so you can see how the estimates differ.

## Reproduce from the repository root

Use the project Python environment. The [corpus loader](../../data/get_shakespeare.py) downloads and checks Tiny Shakespeare on first use. Omit `--text` for the offline toy experiment.

```sh
cmake -B build
cmake --build build --target scaling
./build/topics/14-scaling-laws/c/scaling
python topics/14-scaling-laws/python/scaling.py --text
python topics/14-scaling-laws/tests/test_agreement.py --text
jupyter nbconvert --to notebook --execute --inplace topics/14-scaling-laws/notebook.ipynb
```

On Windows with Ninja the executable ends in `.exe`. The [tests](tests/test_agreement.py) compile independently with Clang or GCC, compare all 960 initial gradient entries and 28 checkpoint losses, check centered differences and recover a known exponent. They also verify the allocation optimum, animation data and optional text benchmark.

To refresh the animation, run

```sh
python topics/14-scaling-laws/python/scaling.py --export
python -m manim -qm --media_dir topics/14-scaling-laws/anim/media topics/14-scaling-laws/anim/scene.py ScalingStory
```

Copy `topics/14-scaling-laws/anim/media/videos/scene/720p30/ScalingStory.mp4` to `public/media/14-scaling-laws.mp4`.
