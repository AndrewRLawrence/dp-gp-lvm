# Training methods and local optima

This document describes the local optima of the training, their causes, the training methods of the package that reach
a lower objective, and the tests that measured these methods. In all tests, the group of an observed dimension is its
most probable DP component. [future-work.md](future-work.md#better-optima-for-the-dp-groups) lists the ideas that stay
open.

## Contents

- [Which method to use](#which-method-to-use)
- [The local optima](#the-local-optima)
- [The causes](#the-causes)
- [The warm-up](#the-warm-up)
- [Data with less information](#data-with-less-information)
- [The test at equal cost](#the-test-at-equal-cost)
- [Restarts and moves for the `DPGPLVM`](#restarts-and-moves-for-the-dpgplvm)
- [The optimum of q(U)](#the-optimum-of-qu)
- [Restarts and moves for the `SVIDPGPLVM`](#restarts-and-moves-for-the-svidpgplvm)
- [More steps and the errors on new rows](#more-steps-and-the-errors-on-new-rows)
- [References](#references)

## Which method to use

Train more than one seed and compare the objectives. `fit_restarts` does this, and `Estimator` also does `refine` for a
`DPGPLVM`. In the tests of this document, these methods were better than plain restarts with the same CPU time:

| Model | Method | Result on new data |
|---|---|---|
| `DPGPLVM` | Restarts with 600 steps, then `refine` on the best model. | A lower objective on 12 of 14 data sets, and better groups. |
| `DPGPLVM` | The same, and each second restart from `cluster_start`. | A lower objective on 11 of 14 data sets. The test does not show clearly that `cluster_start` adds something. |
| `DPGPLVM` | The same with 1500 steps, on small data sets with two groups and a zero or a linear mean in the mapping. | A lower objective on 35 of 40 data sets with a linear mean and on 29 of 40 with a zero mean, and better groups. There, `cluster_start` gave a gain in the mean. |
| All SVI models with fixed samples | Restarts with `inducing="after-adam"`. This is the default of `fit`. | A lower objective than gradient steps on 57 of 74 data sets with different kernels, likelihoods, and model sizes. In one run with the same seed: on 72 of 74. |
| All SVI models with fixed samples | Restarts with `inducing="optimal"`. | A lower objective than gradient steps on 55 of 74 data sets. The test does not show a difference to `"after-adam"`. |
| `SVIDPGPLVM` | For each restart: `fit` with `inducing="after-adam"`, then `refine`. | A lower objective on 13 of 15 data sets with the RBF kernel, and better groups on the synthetic data sets. No gain on the 3 real data sets with the full time. |

`cluster_start` is for the `DPGPLVM` only. For an `SVIDPGPLVM`, `refine` needs the Gaussian likelihood and fixed
samples. This is the code of the method for the `SVIDPGPLVM`:

```python
from dp_gp_lvm import SVIDPGPLVM, fit, refine

results = []
for seed in range(4):
    model = SVIDPGPLVM(y, num_latent_dims=10, num_inducing_points=25, truncation_level=8, seed=seed)
    fit(model, iterations=1500)
    results.append((refine(model, iterations=1500, seed=seed).objective, model))
objective, model = min(results, key=lambda result: result[0])  # The model with the lowest objective.
```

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
- On these two problems, the default runs of the collapsed model have converged: more steps change nothing. All seeds
  start at the same principal components, so restarts explore q(X) badly.
- For the SVI model with gradient steps for q(U), 1500 steps are not sufficient: more steps make the gap much smaller.
  These diagnostic runs used gradient steps, which were the default then. The present default,
  `inducing="after-adam"`, uses the optimum of q(U) for each evaluation in the L-BFGS steps.
  [svi-bound.md](svi-bound.md#the-optimum-of-qu-during-training) gives the method.

## The warm-up

Some seeds put all observed dimensions into one group early in the training. With the argument `warm_up` of `fit`, the
first steps do not change the group assignments. This table gives the results of 72 runs of 1500 steps for each length,
with the collapsed and the SVI models (with `inducing="gradient"`), two or four true groups, and Gaussian data or
counts. A run finds the true groups if its adjusted Rand index is more than 0.85:

| `warm_up` | Runs that find the true groups | Runs with one group |
|---|---:|---:|
| 0 (default) | 32 | 5 |
| 100 | 19 | 15 |
| 200 | 21 | 7 |
| 400 | 34 | 0 |

A long warm-up prevents the one group, but the result continues to depend on the seed. A short warm-up makes the result
worse. Thus, restarts are the first remedy, and the default has no warm-up.

## Data with less information

A count or a binary value has less information than a real value with small noise. Thus, the models need more rows or
more observed dimensions to find the groups. These are the results of the `SVIDPGPLVM` on synthetic data with two
groups:

- **Counts with a mean of approximately 30** (20 observed dimensions in each group, 120 rows): the best of 3 restarts
  has the true groups.
- **Counts with a mean of approximately 5, or binary values** (the same size): the lower bounds of one group and of
  the two true groups differ by less than the difference between two restarts. The best restart does not always have
  the true groups.
- **Binary values with 300 rows:** some restarts have the true groups, but the best of 6 restarts has one group. The
  objectives are 6706 and 6678.
- **6 observed dimensions in each group** (120 rows): a model without latent structure has a lower bound that is as
  good. The model then does not learn the latent space.

## The test at equal cost

A study compared training methods with plain restarts (`fit_restarts`) at equal cost. These were its rules:

- Each method gets the same CPU time on a problem: 6 times the time of one default run of 1500 steps. In this
  document, a default run of an SVI model has gradient steps for q(U), which were the default at the time of the tests.
  All work of a method counts, also the selection of a model and moves that the method does not keep.
- The baselines are plain restarts with a fixed number of steps. The comparison uses the better baseline of each
  problem.
- We selected the methods on development problems, and then we wrote the rule. The selected methods ran on new problems
  with new seeds: 12 synthetic Gaussian data sets with 2 to 4 groups, 4 synthetic data sets of counts (SVI only), and 2
  real data sets (colposcopy images and a CMU walk). The test of the moves for the `SVIDPGPLVM` came later and had 15
  different data sets.
- A method passes if two conditions are true. The 95% bootstrap interval of its mean difference to the better baseline
  is below zero, and the method is better on at least two thirds of the problems. The difference is in nats for each
  observed value.

## Restarts and moves for the `DPGPLVM`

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
- The groups are also better. The adjusted Rand index of the selected model on the synthetic data sets is 0.99 and 0.98
  for the two methods with moves. It is 0.86 for plain restarts with 600 steps and 0.79 for 1500 steps. No result of a
  method with moves had one group (0 of 112). 4 of 112 results of plain restarts had one group.
- With half of the time, the result is the same: -76 (11 of 14 data sets) and -65 (12 of 14) for the two methods with
  moves.
- The two real data sets do not agree. On the colposcopy images, the two methods with moves are 49 and 104 lower than
  the better baseline. On the CMU walk, they are 34 and 92 higher. Two data sets are not sufficient for a statement
  about real data.
- No number of steps is the best for plain restarts. With the time of 6 default runs, 1500 steps are better in the
  mean. With the time of 3 default runs, 600 steps are better on 11 of 14 data sets.

The limits of the test: each model had 5 latent dimensions, 25 inducing points, and 8 DP components. The synthetic data
sets came from one generator, with 80 to 113 rows and 22 to 38 observed dimensions.

A second test had 40 new, smaller data sets with two groups, each with a zero mean and with a linear mean in the
mapping. The primary method passed the same rule with each mean, and there `cluster_start` gave a gain in the mean
([results](mean-functions.md#restarts-and-moves-for-the-dp-groups)).

## The optimum of q(U)

Two tests compared the ways to train q(U) of an SVI model: the argument `inducing` of `fit`
([method](svi-bound.md#the-optimum-of-qu-during-training)). The baselines were plain restarts with `"gradient"` and
1500, 3000, or 4500 steps. The score is `evaluate()`.

**The first test** had the rules of the section above and 18 data sets (12 Gaussian, 4 with counts, 2 real), the RBF
kernel, and one model size. With `"after-adam"`, the objective was 69 lower than the better baseline, and lower on each
data set. With `"optimal"`, it was 43 lower, and lower on 15 data sets. But on 4 data sets with the rational quadratic
kernel and a larger model, `"after-adam"` was not better. Thus, the test did not change the default.

**The second test** decided the default. It had 80 new data sets: 72 synthetic data sets (80 to 120 rows, 2 to 4
groups) and 8 real data sets. They cover 5 kernel families, 3 types of data, missing values, two model sizes, and the
three SVI models. We made the data sets and wrote the rule before the test. The value of a method is the expected lowest
`evaluate()` value of a sequence of restarts, from 2525 single restarts. On 6 data sets, all methods found the same
optimum. The results are for the other 74:

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| `"after-adam"` against the better baseline, equal CPU time | -0.0216 | -0.0290 to -0.0145 | 57 of 74 | -76 |
| `"optimal"` against the better baseline, equal CPU time | -0.0209 | -0.0294 to -0.0128 | 55 of 74 | -71 |
| `"after-adam"` against `"gradient"`, one run with the same seed and 1500 steps | -0.0435 | -0.0532 to -0.0349 | 72 of 74 | -157 |
| `"optimal"` against `"gradient"`, one run with the same seed and 1500 steps | -0.0403 | -0.0522 to -0.0297 | 59 of 74 | -141 |
| `"after-adam"` against `"optimal"`, equal CPU time | -0.0007 | -0.0098 to 0.0088 | 40 of 74 | -4 |

The next table gives the families. The differences are for each observed value, and the intervals are 95% t intervals.
The ratio is the CPU time of one run with `"after-adam"` divided by that of `"gradient"` (median).

| Family (`SVIDPGPLVM` if not stated) | Data sets | `"after-adam"` against the better baseline, equal CPU time | Ratio |
|---|---:|---|---:|
| RBF, large model | 8 | -0.049 (-0.081 to -0.017) | 1.04 |
| Rational quadratic, small model | 6 | -0.042 (-0.088 to 0.003) | 1.19 |
| Rational quadratic, large model | 10 | -0.016 (-0.042 to 0.010) | 1.14 |
| Matérn 5/2, Matérn 3/2, RBF + linear | 8 | -0.024 (-0.060 to 0.012) | 1.12 |
| Counts (Poisson likelihood) | 8 | -0.020 (-0.042 to 0.001) | 1.48 |
| Binary values (Bernoulli likelihood) | 4 | 0.002 (-0.003 to 0.006) | 1.41 |
| 20% missing values | 6 | -0.026 (-0.049 to -0.003) | 1.14 |
| `SVIBayesianGPLVM` | 8 | -0.008 (-0.021 to 0.005) | 0.40 |
| `SVIMRD` | 8 | -0.016 (-0.043 to 0.012) | 0.92 |
| Real data | 8 | -0.014 (-0.026 to -0.001) | 1.14 |

- The two options pass the rule, and the test does not show which one is better. For this case, the rule selected
  `"after-adam"`, the better one in the first test. No family was worse by the rule, so the default has no exception.
- For binary values, there was no gain. There, `"gradient"` gives the same objective in less time.
- The two options gave better groups on the 50 synthetic data sets of the `SVIDPGPLVM`. The adjusted Rand index is
  0.40 with `"gradient"`, 0.48 with `"after-adam"`, and 0.55 with `"optimal"`. Thus, try the two options if the groups
  are the result that you need.

The limits of the test: a family has 4 to 10 data sets with a result, so "not worse" is not a proof of "equal". The
synthetic data sets came from one generator. The Student-t, Laplace, beta, and mixed likelihoods had no part in the
test. In a small check of these, one run with `"after-adam"` was lower than with `"gradient"` in 23 of 24 runs.

## Restarts and moves for the `SVIDPGPLVM`

A later test used the same rules for `refine` on the `SVIDPGPLVM`. The method of the test was, for each restart:
`fit(model, 1500, inducing="after-adam")`, then `refine(model, 1500)` with the default moves. The result is the model
with the lowest `evaluate()` value. We fixed the method, its settings, and the rule before the test. The baselines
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
  the method and 0.82 for plain restarts with `"after-adam"`. It is 0.69 and 0.65 for gradient steps with 1500 and 4500
  steps. The method found the true groups exactly in 23 of 36 results, and plain restarts with `"after-adam"` in 13
  of 36. No result had one group (0 of 45 for each method).
- The moves do not fit the samples of `evaluate()`. A second estimate with different samples, which no method uses
  for a selection, gives the same result: -0.0209 for each observed value, and lower on 13 of 15 data sets.
- The method did 4.1 restarts in the mean, and plain restarts with `"after-adam"` did 8.1. The moves used 48% of the
  time of the method.
- The largest mean gains of an accepted trial came from `split` (123) and `reassign` (109).
- For this model, the moves are for each restart, not only for the best one. On the 5 development data sets, a pool
  of 6 restarts with moves gave the expected result of different plans at equal time. Moves on the best restart only
  were 64 higher than plain restarts in the mean, and moves after each restart were 45 lower. The gain of the moves
  was very different from one restart to the next.

The limits of the test:

- The model had the RBF kernel, the Gaussian likelihood, 5 latent dimensions, 25 inducing points, 8 DP components,
  and 8 fixed samples. The synthetic data sets came from one generator, with 85 to 120 rows and 14 to 35 observed
  dimensions.
- Each method had the same CPU time, that of 6 to 9 default runs. The number of processes on the computer was not
  constant.

## More steps and the errors on new rows

A lower objective does not always give lower errors on new rows. In this test, trained models got 1500 more steps. The
data were 16 data sets with [walks of different people](../experiments/README.md#walks-of-different-people), in other
combinations than in the experiment. The models had the time prior. In each new sequence, one half of the observed
dimensions was missing in the first 5 rows. The other half was missing in the last 5 rows. In the experiment, the same
half is missing in all 10 rows, so the errors are higher there. The code of the test is not in the repository.

The new rows came from the last 30% of each walk, as in the experiment, or from the first 70%, as the training rows. In
the first 70%, most poses of a person are almost equal to a pose in the training rows. Only the combinations of the
people are new. The table gives the mean error of the `DPGPLVM` before the additional steps, and the mean change ±
standard error. The error is the root mean squared error of the standardised data:

| New rows | Error before | Change with `fit` | Change with L-BFGS steps only |
|---|---:|---:|---:|
| Test rows of the data sets, last 30% | 0.46 | +0.024 ± 0.015 | +0.006 ± 0.008 |
| 4 other sequences, last 30% | 0.51 | +0.037 ± 0.010 | +0.013 ± 0.009 |
| 4 other sequences, first 70% | 0.23 | −0.025 ± 0.017 | Not measured |

For the other sequences, the fit of q(X\*) did not change q(X) of the training rows, so it was faster.

The 16 data sets have each of the 24 people two times. We first saw the effect on the test rows of the first 8 data
sets, and it was not the same on the 8 others. With `fit`, the changes were +0.056 ± 0.025 and −0.008 ± 0.009. On the
other sequences of the last part, they were +0.053 ± 0.015 and +0.021 ± 0.011.

- The L-BFGS steps do not increase the objective: this did not occur in 35,640 steps. Thus, the objective does not
  oscillate in these steps.
- The Adam steps can increase it. `fit` starts with Adam steps, also for a trained model. The first Adam step changes
  each parameter by approximately the learning rate. In 8 models, this increased the objective by 1800 to 11,000. After
  30 to 53 steps, the objective was again lower than at the start. At the end, it was lower for all 16 models: by 693 in
  the mean with `fit`, and by 433 with L-BFGS steps only.
- In the mean, the error increases only on the rows from the last part, which are different from the training rows. The
  objective measures the fit to the training rows, so it does not show this.
- The `BayesianGPLVM` shows the same increase earlier in the training: from 240 to 1200 steps, it was 0.045 ± 0.011
  (9 data sets). For `MRD` with the true groups, the result was not clear (0.037 ± 0.017, 4 data sets). With 1500 more
  steps for trained models, their errors on the test rows changed by 0.003 ± 0.003 and 0.051 ± 0.041 (8 data sets).
- The predictions also become more confident. With `fit`, the predicted standard deviations of the `DPGPLVM` on the
  other sequences of the last part decreased by 10%. The mean log density decreased by 1.39 ± 0.47.
- All models are better on the first part. Without additional steps, the errors on the last part and on the first part
  were 0.73 and 0.56 for the `BayesianGPLVM`. They were 0.54 and 0.21 for `MRD` with the true groups.

Thus, if you want predictions for a later part of a sequence, keep the last part of the sequences for a test.

## References

- M. C. Hughes and E. B. Sudderth. Memoized online variational inference for Dirichlet process mixture models. NIPS,
  2013.
