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
- [References](#references)

## Which method to use

Train more than one seed and compare the objectives (`fit_restarts`). In the tests of this document, these methods
were better than plain restarts with the same CPU time:

| Model | Method | Result on new data |
|---|---|---|
| `DPGPLVM` | Restarts with 600 steps, then `refine` on the best model. | A lower objective on 12 of 14 data sets, and better groups. |
| `DPGPLVM` | The same, and each second restart from `cluster_start`. | A lower objective on 11 of 14 data sets. The test does not show clearly that `cluster_start` adds something. |
| `DPGPLVM` | The same with 1500 steps, on small data sets with two groups and a zero or a linear mean in the mapping. | A lower objective on 35 of 40 data sets with a linear mean and on 29 of 40 with a zero mean, and better groups. There, `cluster_start` gave a gain in the mean. |
| `SVIDPGPLVM` | Restarts with `inducing="after-adam"`. | A lower objective on 18 of 18 data sets with the RBF kernel. A small test with the rational quadratic kernel and a larger model did not confirm this. Thus, `"gradient"` stays the default. |

`refine` and `cluster_start` are for the `DPGPLVM` only. The section "Quick start" of the
[README](../README.md#quick-start) shows the code.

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
  `fit(..., inducing="after-adam")` sets q(U) to its optimum in the L-BFGS steps.
  [svi-bound.md](svi-bound.md#the-optimum-of-qu-during-training) gives the method.

## The test at equal cost

A study compared training methods with plain restarts (`fit_restarts`) at equal cost. These were its rules:

- Each method gets the same CPU time on a problem: 6 times the time of one default run of 1500 steps. All work of a
  method counts, also the selection of a model and moves that the method does not keep.
- The baselines are plain restarts with a fixed number of steps. The comparison uses the better baseline of each
  problem.
- The methods were selected on development problems. Then a rule was written, and the selected methods ran on new
  problems with new seeds: 12 synthetic Gaussian data sets with 2 to 4 groups, 4 synthetic data sets of counts (SVI
  only), and 2 real data sets (colposcopy images and a CMU walk).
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
  not worse in the second family. Thus, `"gradient"` stays the default, and `"after-adam"` is an option.

[svi-bound.md](svi-bound.md#results-of-a-test-at-equal-cost) gives all results of this test.

## References

- M. C. Hughes and E. B. Sudderth. Memoized online variational inference for Dirichlet process mixture models. NIPS,
  2013.
