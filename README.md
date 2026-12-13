# Deep Learning From Scratch — a living textbook

A coded, animated history of deep learning — rebuilt from first principles in **English and Hebrew**,
combining interactive browser figures with bit-for-bit **C** and **Python** reference mirrors.

We rebuild the field the way it actually grew: from the 1950s perceptron, through backpropagation,
the vision revolution (LeNet-5, AlexNet, ResNet), sequence models (RNN, LSTM, Seq2Seq, attention),
the Transformer, scaling laws, pipeline parallelism, and variational autoencoders.

Built on the bilingual Astro 7 "living book" platform (Astro 7, Preact, MDX, KaTeX, Pagefind search,
Vitest, Playwright): every module pairs spreads of live interactive figures driven by text steps with
worked examples, a graded question bank, exam-style review problems with rubrics, a 12-problem
workbook, a glossary, misconception diagnostics, and side-by-side C/Python code and notebooks.

## Migration & module status

The curriculum follows **Ilya Sutskever's reading list** with the 1943–2006 prehistory prepended
(see [docs/CURRICULUM.md](docs/CURRICULUM.md) and [docs/porting-a-module.md](docs/porting-a-module.md)).

| Module | Lesson | C / Py / NB | Living book (en + he) |
|---|---|---|---|
| 00 The Perceptron | 0.1 | done (`topics/00-perceptron`) | **done** |
| 01 MLP + Backpropagation | 1.1 | done (`topics/01-mlp-backprop`) | **done** |
| 02 Making deep nets trainable | 2.1 | done (`topics/02-training-toolkit`) | **done** |
| 03 Convolutions & LeNet-5 | 3.1 | done (`topics/03-lenet`) | **done** |
| 04 AlexNet | 4.1 | done (`topics/04-alexnet`) | **done** |
| 05 ResNet | 5.1 | done (`topics/05-resnet`) | **done** |
| 06 RNN | 6.1 | done (`topics/06-rnn`) | **done** |
| 07 LSTM | 7.1 | done (`topics/07-lstm`) | **done** |
| 08 RNN Regularization | 8.1 | done (`topics/08-rnn-regularization`) | **done** |
| 09 Seq2Seq | 9.1 | done (`topics/09-seq2seq`) | **done** |
| 10 Attention | 10.1 | done (`topics/10-attention`) | **done** |
| 11 Pointer Networks | 11.1 | done (`topics/11-pointer-networks`) | **done** |
| 12 Order Matters: Seq2Seq for Sets | 12.1 | done (`topics/12-order-matters`) | **done** |
| 13 The Transformer | 13.1 | done (`topics/13-transformer`) | **done** |
| 14 Scaling Laws | 14.1 | done (`topics/14-scaling-laws`) | **done** |
| 15 GPipe & Pipeline Parallelism | 15.1 | planned | **done** |
| 16 VAE → Variational Lossy Autoencoder | 16.1 | planned | **done** |

## Repository layout

```text
src/         Astro 7 bilingual living-book platform (lessons, sims, dl/, assessment, UI)
public/      Static assets and rendered Manim animations (public/media/)
scripts/     Content linter (schemas, KaTeX, completeness, en/he parity)
tests/       Vitest (tests/dl/, tests/unit/) and Playwright E2E (tests/e2e/)
topics/      Per-module C11, Python (NumPy), notebooks, assignments, Manim scenes, tests
lib/         Shared "nanograd" C and Python libraries
data/        Dataset download and preparation scripts
docs/        Roadmap, curriculum, conventions, paper references, porting guide
```

## Run it

```powershell
# Living-book site & test gates
npm install
npm run dev            # http://localhost:4321/en/  and  /he/
npm test               # Vitest DL + unit tests
npm run lint:content   # Schemas, KaTeX, objectives, en/he parity
npx astro check        # TypeScript & Astro checks
npm run build          # Static site -> dist/ + Pagefind search index
npx playwright test    # E2E (desktop + mobile, English + Hebrew)

# Standalone C & Python implementations (e.g. Module 00)
clang -O2 -std=c11 topics/00-perceptron/c/perceptron.c -o perceptron -lm
python topics/00-perceptron/python/perceptron.py
```
