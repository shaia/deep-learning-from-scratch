# Teaching depth review · Modules 08–12

## What to improve first

Start with **12 and 11**, then **09 and 10**, and give **08** a focused notebook revision. The main loss of depth is in the worked notebooks. All five modules have substantial C and Python implementations, six worked examples per language and five to eight guided steps. Their notebooks compress several different ideas into a single code cell and figure. A student can run the demonstration without ever having to predict an intermediate result.

## Comparable measurements

Counts come from the repository at `44d3b03`. Lesson counts include frontmatter, markup and equations, so they approximate coverage. Walkthrough prose counts whitespace-separated words in Markdown cells only. A figure is one saved PNG output, which can contain multiple panels. The final column counts individual TODO comments in code cells. Several tasks can share a single cell.

| Module | English / Hebrew lesson words | Steps | Walkthrough cells | Prose words | Figures | Assignment TODOs |
|---|---:|---:|---:|---:|---:|---:|
| 00–07 median | 4,748 / 4,461 | 7 | 40.5 | 2,098 | 9 | 4 |
| 06 RNN | 4,871 / 4,563 | 9 | 50 | 4,231 | 13 | 4 |
| 08 Regularization | 4,342 / 4,043 | 8 | 17 | 828 | 3 | 7 |
| 09 Seq2Seq | 3,823 / 3,539 | 7 | 15 | 474 | 2 | 4 |
| 10 Attention | 3,657 / 3,480 | 6 | 15 | 632 | 2 | 6 |
| 11 Pointer networks | 3,706 / 3,502 | 6 | 13 | 602 | 1 | 4 |
| 12 Order matters | 3,720 / 3,421 | 5 | 13 | 513 | 1 | 4 |

| Module | Python lines | C lines | Test lines | Scene lines | Video duration |
|---|---:|---:|---:|---:|---:|
| 08 | 684 | 374 | 319 | 367 | 33 s |
| 09 | 734 | 375 | 300 | 284 | 27 s |
| 10 | 745 | 409 | 322 | 315 | 27 s |
| 11 | 884 | 549 | 279 | 277 | 29 s |
| 12 | 853 | 558 | 285 | 259 | 26 s |

Source counts cover the topic's own Python, C, test and animation directories. They exclude shared nanograd code. Video durations are rounded. All walkthrough code cells had saved execution counts. This was a review of the checked-in teaching material, without rerunning these five training pipelines.

## Suggested revisions

### [08 · RNN regularization](../topics/08-rnn-regularization/notebook.ipynb)

The survival calculation, gradient checks, four training conditions and dropout sweep already provide a good sequence. Draw the masks themselves for one fixed input. Follow one hidden unit across time, then compare its gradient norm for independent and locked masks. Ask students to predict the result before changing the dropout rate. Repeat the sweep across seeds to separate an unstable optimum from a real advantage.

### [09 · Sequence to sequence](../topics/09-seq2seq/notebook.ipynb)

This notebook has the least explanatory prose. Source reversal, exposure bias and decoding each deserve a separate decision. Trace one example through both encoder states, compare teacher-forced and free-running predictions token by token, then plot exact-match accuracy by source length. Ask students to locate the first decoding error and determine whether beam search can recover the target.

### [10 · Attention](../topics/10-attention/notebook.ipynb)

The assignment already includes six implementation tasks. Build a worked bridge from one query to an alignment map. Give students a three-key score vector, have them predict the effect of temperature, then expose the gradient through the softmax denominator. Compare dot-product and additive attention on the same example, including a case where the highest-weight alignment is wrong.

### [11 · Pointer networks](../topics/11-pointer-networks/notebook.ipynb)

The single saved figure has three panels. Split validity, route quality and size generalization into individual experiments. Walk through a four-city tour and show the visited mask after each decision. Compare the decoded route with an exact small-instance solution. Score invalid tours separately and report the optimality gap for valid tours by input size. This makes it clear why visiting every city once is insufficient.

### [12 · Order matters](../topics/12-order-matters/notebook.ipynb)

Four assignment tasks share two implementation cells. Separate permutation symmetry, target entropy, process iterations and backpropagation into independently checked stages. Follow one set through two shuffles and compare attention weights after undoing the permutation. Then hold the set fixed while varying output order. Plot retrieval error against process steps separately from the ordering penalty. Finish with a counterexample containing duplicate items, where counting all permutations as distinct overstates the entropy.
