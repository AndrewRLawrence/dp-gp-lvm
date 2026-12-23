# Training methods and local optima

This document describes the local optima of the training, their causes, the training methods of the package that reach
a lower objective, and the tests that measured these methods.
[future-work.md](future-work.md#better-optima-for-the-dp-groups) lists the ideas that stay open.

## Contents

- [Which method to use](#which-method-to-use)
- [The local optima](#the-local-optima)
- [The causes](#the-causes)
- [The test at equal cost](#the-test-at-equal-cost)
- [Results for the `DPGPLVM`](#results-for-the-dpgplvm)
- [Results for the `SVIDPGPLVM`](#results-for-the-svidpgplvm)
- [Results for the moves of the `SVIDPGPLVM`](#results-for-the-moves-of-the-svidpgplvm)
- [References](#references)

## Which method to use

Train more than one seed and compare the objectives (`fit_restarts`). In the tests of this document, these methods
were better than plain restarts with the same CPU time:

| Model | Method | Result on new data |
|---|---|---|
| `DPGPLVM` | Restarts with 600 steps, then `refine` on the best model. | A lower objective on 12 of 14 data sets, and better groups. |
| `DPGPLVM` | The same, and each second restart from `cluster_start`. | A lower objective on 11 of 14 data sets. The test does not show clearly that `cluster_start` adds something. |
| `DPGPLVM` | The same with 1500 steps, on small data sets with two groups and a zero or a linear mean in the mapping. | A lower objective on 35 of 40 data sets with a linear mean and on 29 of 40 with a zero mean, and better groups. There, `cluster_start` gave a gain in the mean. |
| All SVI models with fixed samples | Restarts with `inducing="after-adam"`. This is the default of `fit`. | A lower objective than gradient steps on 57 of 74 data sets with different kernels, likelihoods, and model sizes. In one run with the same seed: on 72 of 74. |
| All SVI models with fixed samples | Restarts with `inducing="optimal"`. | A lower objective than gradient steps on 55 of 74 data sets. The test does not show a difference to `"after-adam"`. |
| `SVIDPGPLVM` | For each restart: `fit` with `inducing="after-adam"`, then `refine`. | A lower objective on 13 of 15 data sets with the RBF kernel, and better groups on the synthetic data sets. No gain on the 3 real data sets with the full time. |

`cluster_start` is for the `DPGPLVM` only. For an `SVIDPGPLVM`, `refine` needs the Gaussian likelihood and fixed
samples. The section "Quick start" of the [README](../README.md#quick-start) shows the code.

## The local optima

The objective is not convex, and a run frequently stops in a local optimum. A first test had 577 runs of 1500 steps,
with different training schedules, on 19 problems. A problem is a model and a synthetic data set with two or four true
groups. The lowest objective of all runs on a problem is the lowest known objective.

- A run with the default training stops at an objective that is 243 higher than the lowest known objective (median of
  139 runs).
- 24 of these 139 runs stopped with one group. For each of them, a different run with more groups has a lower objective.
  Thus, one group was the result of the optimisation, not of the evidence.
- The run with the lowest known objective has the true groups in 11 of the 19 problems. In the others, it has a
  different division, and in 2 problems it has one group. Thus, a lower objective does not always give the true groups.

## The causes

The DP assignments are not the main cause. Diagnostic runs on two of the problems gave these mean gaps to the lowest
known objective (4 seeds for each value, 1500 steps):

| Start | Collapsed, paper data | Collapsed, two groups | SVI, paper data | SVI, two groups |
|---|---:|---:|---:|---:|
| Default | 249 | 237 | 419 | 439 |
| The true groups | 174 | 262 | 302 | 510 |
| The true latent points | 15 | 224 | -19 | 487 |
| 4500 more L-BFGS steps after the default run | 249 | 237 | 97 | 256 |

- A start at the true groups does not close the gap, and some runs leave the true groups.
- On the paper data, a start at the true latent points closes the gap. Thus, the local optimum is in the latent space
  there. On the second problem, no start closes the gap.
- The default runs of the collapsed model have converged: more steps change nothing. All seeds start at the same
  principal components, so restarts explore q(X) badly.
- For the SVI model with gradient steps for q(U), 1500 steps are not sufficient: more steps make the gap much smaller.
  These diagnostic runs used gradient steps, which were the default then. The present default,
  `inducing="after-adam"`, sets q(U) to its optimum in the L-BFGS steps.
  [svi-bound.md](svi-bound.md#the-optimum-of-qu-during-training) gives the method.

## The test at equal cost

A study compared training methods with plain restarts (`fit_restarts`) at equal cost. These were its rules:

- Each method gets the same CPU time on a problem: 6 times the time of one default run of 1500 steps. In this
  document, a default run of an SVI model has gradient steps for q(U), which were the default at the time of the tests.
  All work of a method counts, also the selection of a model and moves that the method does not keep.
- The baselines are plain restarts with a fixed number of steps. The comparison uses the better baseline of each
  problem.
- The methods were selected on development problems. Then a rule was written, and the selected methods ran on new
  problems with new seeds: 12 synthetic Gaussian data sets with 2 to 4 groups, 4 synthetic data sets of counts (SVI
  only), and 2 real data sets (colposcopy images and a CMU walk).
  The test of the moves for the `SVIDPGPLVM` came later and had 15 different data sets.
- A method passes if its mean difference to the better baseline is below zero with a 95% bootstrap interval that does
  not include zero, and if it is better on at least two thirds of the problems. The difference is in nats for each
  observed value.

## Results for the `DPGPLVM`

The data sets were the 12 synthetic Gaussian data sets and the 2 real data sets, with 4 repetitions of each method.
The baselines were plain restarts with 600 steps and with 1500 steps. The two methods of the test were:

- **Restarts of two kinds, then moves (the primary method).** Restarts run for the time of two default runs. Then
  the moves of `refine` run on the best model for the time of one default run. This repeats until the time ends. The
  restarts are of two kinds in turn: the default start with 600 steps of `fit`, and `cluster_start` (500 steps) with
  1000 steps of `fit`.
- **Default restarts, then moves.** The same method with the default start only.

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| Restarts of two kinds and moves, against the better baseline (the primary test) | -0.0150 | -0.0274 to -0.0039 | 11 of 14 | -44 |
| Default restarts and moves, against the better baseline | -0.0120 | -0.0208 to -0.0037 | 12 of 14 | -35 |
| Default restarts and moves, against plain restarts with 600 steps (what the moves add) | -0.0234 | -0.0369 to -0.0121 | 13 of 14 | -75 |
| Restarts of two kinds against default restarts, each with moves (what `cluster_start` adds) | -0.0031 | -0.0100 to 0.0041 | 10 of 14 | -9 |
| Plain restarts with 600 steps against 1500 steps | 0.0095 | 0.0008 to 0.0192 | 8 of 14 | 35 |

- The primary method passes the rule. Thus, restarts with moves reach a lower objective than plain restarts at equal
  cost on these data sets. The moves keep a change only if the objective is lower, as the birth and merge moves of
  Hughes and Sudderth (2013) for DP mixture models.
- The moves give the gain. The test does not show clearly that `cluster_start` adds something: the interval of its
  difference includes zero. Its largest gains were on data sets with four groups, and one of these became worse.
- The groups are also better. The adjusted Rand index of the selected model on the synthetic data sets is 0.99 and
  0.98 for the two methods with moves, 0.86 for plain restarts with 600 steps, and 0.79 for plain restarts with 1500
  steps. No result of a method with moves had one group (0 of 112). 4 of 112 results of plain restarts had one group.
- With half of the time, the result is the same: -76 (11 of 14 data sets) and -65 (12 of 14) for the two methods with
  moves.
- The two real data sets do not agree. On the colposcopy images, the two methods with moves are 49 and 104 lower than
  the better baseline. On the CMU walk, they are 34 and 92 higher. Two data sets are not sufficient for a statement
  about real data.
- No number of steps is the best for plain restarts. With the time of 6 default runs, 1500 steps are better in the
  mean. With the time of 3 default runs, 600 steps are better on 11 of 14 data sets.
- The accepted trials of the moves in the primary method: rotate 38%, reset 27%, reassign 12%, merge 5%, split 1%.

The limits of the test: each model had 5 latent dimensions, 25 inducing points, and 8 DP components. The synthetic data
sets came from one generator, with 80 to 113 rows and 22 to 38 observed dimensions.

A second test had 40 new synthetic data sets with two groups (60 rows and 16 observed dimensions), each with a zero
mean and with a linear mean in the mapping, and a model with 4 DP components
([results](mean-functions.md#restarts-and-moves-for-the-dp-groups)). The restarts had 1500 steps, and the baselines
were plain restarts with 1500 steps and with 3000 steps. Restarts of two kinds, then moves, passed the same rule with
each mean: 52 lower than the better baseline with a linear mean (35 of 40 data sets), and 70 lower with a zero mean
(29 of 40). There, `cluster_start` gave a gain in the mean: 25 lower than the same method without it with a linear mean
(32 of 40 data sets), and 49 lower with a zero mean (23 of 40). With a linear mean, the adjusted Rand index increased
from 0.21 for plain restarts with 1500 steps to 0.67.

## Results for the `SVIDPGPLVM`

Two tests compared the ways to train q(U). The second test had more data sets, kernels, likelihoods, and model sizes,
and it decided the default of `fit`.

### The first test

The method of the test was `fit_restarts(..., iterations=1500, inducing="after-adam")`. The baselines were plain
restarts with gradient steps for q(U) and 1500, 3000, or 4500 steps. The data sets were all 18, with 3 repetitions.
The score is `evaluate()`.

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| `"after-adam"` against the better baseline (the primary test) | -0.0254 | -0.0334 to -0.0180 | 18 of 18 | -69 |
| `"after-adam"` against gradient steps with 1500 steps | -0.0646 | -0.0842 to -0.0478 | 18 of 18 | -190 |
| `"optimal"` against the better baseline | -0.0156 | -0.0274 to -0.0041 | 15 of 18 | -43 |

- The method passes the rule: it is lower than the better baseline on each of the 18 data sets.
- A second, small family of 4 data sets had the rational quadratic kernel and a larger model. There, `"after-adam"`
  was 111 lower than gradient steps with 1500 steps, but 50 higher than the better baseline, which was gradient steps
  with 4500 steps on 3 of the 4 data sets. The intervals include zero.
- The rule for the default of `fit` was written before the test: `"after-adam"` becomes the default only if it is also
  not worse in the second family. Thus, `"gradient"` stayed the default until the second test.

[svi-bound.md](svi-bound.md#results-of-a-test-at-equal-cost) gives all results of this test.

### The second test: the default of `fit`

The test had 80 new data sets: 64 for the `SVIDPGPLVM`, 8 for the `SVIBayesianGPLVM`, and 8 for the `SVIMRD`. They had
the RBF, rational quadratic, Matérn, and RBF + linear kernels, a small and a large model, real values, counts, binary
values, missing values, and 8 real data sets. The data sets and the rule were written before the test. On 6 data sets,
all methods found the same optimum. The table has the other 74. The method and the score are those of the first test,
but each value is the expected result of a sequence of restarts from a pool of single restarts (2525 restarts).

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| `"after-adam"` against the better baseline, equal CPU time | -0.0216 | -0.0290 to -0.0145 | 57 of 74 | -76 |
| `"optimal"` against the better baseline, equal CPU time | -0.0209 | -0.0294 to -0.0128 | 55 of 74 | -71 |
| `"after-adam"` against gradient steps, one run with the same seed and 1500 steps | -0.0435 | -0.0532 to -0.0349 | 72 of 74 | -157 |
| `"optimal"` against gradient steps, one run with the same seed and 1500 steps | -0.0403 | -0.0522 to -0.0297 | 59 of 74 | -141 |
| `"after-adam"` against `"optimal"`, equal CPU time | -0.0007 | -0.0098 to 0.0088 | 40 of 74 | -4 |

- The two options pass the rule, and the test does not show which one is better. For this case, the rule selected
  `"after-adam"` as the default. No kernel, likelihood, model size, or model class was worse by the rule, so the
  default has no exception for them. For mini-batches, new samples in each step, an Adam optimiser, or a frozen q(U),
  the default stays `"gradient"`.
- One run with `"after-adam"` needs 1.12 times the CPU time of a run with gradient steps (median). For counts and
  binary values, it needs 1.4 to 1.5 times the time, and for the `SVIBayesianGPLVM`, 0.4 times.
- For binary values, there was no gain. There, `inducing="gradient"` gives the same objective in less time.
- The two options gave better groups on the 50 synthetic data sets of the `SVIDPGPLVM`: the adjusted Rand index is
  0.40 with gradient steps, 0.48 with `"after-adam"`, and 0.55 with `"optimal"`. The rule did not use the groups.

[svi-bound.md](svi-bound.md#results-of-a-larger-test-and-the-default) gives the results of each family.

## Results for the moves of the `SVIDPGPLVM`

A later test used the same rules for `refine` on the `SVIDPGPLVM`. The method of the test was, for each restart:
`fit(model, 1500, inducing="after-adam")`, then `refine(model, 1500)` with the default moves. The result is the model
with the lowest `evaluate()` value. The method, its settings, and the rule were written before the test. The baselines
were plain restarts with `"after-adam"` and 1500 steps, and with gradient steps for q(U) and 1500 or 4500 steps. The
data sets were new: 12 synthetic Gaussian data sets with 2, 3, or 4 groups, and 3 real data sets (the Hinselmann
images of the colposcopy data, a walk of CMU subject 35, and 101 skin images of 8 x 8 pixels). Each method ran 3
times on each data set, with new seeds.

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| Restarts with moves against the better baseline (the primary test) | -0.0207 | -0.0310 to -0.0114 | 13 of 15 | -54 |
| The same with half of the time | -0.0235 | -0.0339 to -0.0138 | 14 of 15 | -68 |
| Restarts with moves against plain restarts with `"after-adam"` (what the moves add) | -0.0209 | -0.0314 to -0.0114 | 13 of 15 | -55 |
| Restarts with moves against gradient steps with 4500 steps | -0.0533 | -0.0682 to -0.0397 | 15 of 15 | -169 |
| Restarts with moves against gradient steps with 1500 steps | -0.0930 | -0.1116 to -0.0744 | 15 of 15 | -299 |
| The primary test on the 12 synthetic data sets only | -0.0256 | -0.0365 to -0.0154 | 12 of 12 | -67 |
| The primary test on the 3 real data sets only | -0.0009 | -0.0049 to 0.0020 | 1 of 3 | -4 |

- The method passes the rule. The better baseline was plain restarts with `"after-adam"` on 14 of the 15 data sets.
- The gain is on the synthetic data sets. On the real data sets, the method was 29 lower on the colposcopy images,
  16 higher on the CMU walk, and 2 higher on the skin images. Each of these differences is smaller than two times its
  standard error (21, 108, and 8). With half of the time, the method was lower on each of the 3 real data sets (30,
  142, and 5). Thus, on these real data sets, the moves gave a good result earlier, but not a better result with the
  full time.
- The groups are also better. The adjusted Rand index of the selected model on the synthetic data sets is 0.88 for
  the method, 0.82 for plain restarts with `"after-adam"`, and 0.69 and 0.65 for gradient steps with 1500 and 4500
  steps. The method found the true groups exactly in 23 of 36 results, and plain restarts with `"after-adam"` in 13
  of 36. No result had one group (0 of 45 for each method).
- The moves do not fit the samples of `evaluate()`. A second estimate with different samples, which no method uses
  for a selection, gives the same result: -0.0209 for each observed value, and lower on 13 of 15 data sets.
- The method did 4.1 restarts in the mean, and plain restarts with `"after-adam"` did 8.1. The moves used 48% of the
  time of the method.
- The accepted trials of the moves: reassign 97% (of only 34 trials), train 80%, rotate 57%, reset 46%, merge 22%,
  split 16%. The mean gain of an accepted trial was 123 for split, 109 for reassign, 51 for merge, 43 for reset, 22
  for rotate, and 17 for train.
- For this model, the moves are for each restart, not only for the best one. On the 5 development data sets, a pool
  of 6 restarts with moves gave the expected result of different plans at equal time. Moves on the best restart only
  were 64 higher than plain restarts in the mean, and moves after each restart were 45 lower. The gain of the moves
  was very different from one restart to the next.

The limits of the test:

- The model had the RBF kernel, the Gaussian likelihood, 5 latent dimensions, 25 inducing points, 8 DP components,
  and 8 fixed samples. The synthetic data sets came from one generator, with 85 to 120 rows and 14 to 35 observed
  dimensions.
- The time unit was the CPU time of one default run, measured while 12 processes ran on the machine. In most of the
  test, 6 processes ran, and a default run then used about two thirds of the unit. Thus, the time of each method was
  that of about 9 default runs for 34 of the 45 pairs of a data set and a repetition, and less for the others (about
  6 default runs with 12 processes). Each method had the same CPU time. The 4 methods ran with the same number of
  processes for 39 of the 45 pairs.
- One run had 13 processes on 12 fast cores. Without its data set, the result is the same: -0.0208, and lower on
  12 of 14 data sets.

## References

- M. C. Hughes and E. B. Sudderth. Memoized online variational inference for Dirichlet process mixture models. NIPS,
  2013.
