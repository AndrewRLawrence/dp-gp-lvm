# Mean functions

This document describes the mean functions of the package: the model, the lower bounds, the choices of the design, and
the measured results.

## Contents

- [When to use a mean function](#when-to-use-a-mean-function)
- [The model](#the-model)
- [The time prior](#the-time-prior)
- [The collapsed bound](#the-collapsed-bound)
- [The SVI bound](#the-svi-bound)
- [The DP groups](#the-dp-groups)
- [Why the package integrates the weights out](#why-the-package-integrates-the-weights-out)
- [A new mean function](#a-new-mean-function)
- [Results](#results)
- [References](#references)

## When to use a mean function

A Gaussian process (GP) with a zero mean and a stationary kernel returns to zero far from the data. Thus, a forecast
cannot continue a trend. A mean function can continue it. It can be in two places:

| Place | Argument | Effect |
|---|---|---|
| The time prior `x_q(t)` | `GPPrior(times, mean_function=LinearMean)` | Each latent dimension has a trend in time. |
| The mapping `f_d(x)` | `DPGPLVM(y, mean_function=LinearMean)` | Each observed dimension has a linear part in the latent space. |

The default is a zero mean in the two places. `ConstantMean` gives an offset, and `LinearMean` gives an offset and one
slope for each input dimension.

Use a zero mean first. A mean function helps only in some cases, and it has a cost in others. The [results](#results)
give the numbers for this advice:

- **To forecast data with a trend, use a linear mean in the time prior.** With an RBF time kernel, the forecast of the
  columns with a trend was better for all 12 walks. The mean error of all columns did not decrease.
- **Do not use a linear mean in the time prior for data without a trend.** The forecast of the control walk became
  worse.
- **Try a periodic time kernel first for cyclic data.** With this kernel, a linear mean had no clear effect.
- **Do not use a linear mean in the mapping to find the groups of the observed dimensions.** With plain restarts, the
  training of the DP-GP-LVM then stops in a local optimum with wrong groups more frequently. If the mapping is almost
  linear and the prediction is more important than the groups, a linear mean in the mapping can help.
- **With a linear mean in the mapping, train with restarts and then `refine`.** Start each second restart with
  `cluster_start`. In a test, this found the true groups much more frequently than plain restarts, but less frequently
  than the same method with a zero mean.
- **Compare the models on data that they did not see.** The lower bound does not show if a mean function helps the
  forecast. With a trend in the time prior, the bound was worse also when the forecast was better.

## The model

Each function is a GP with a zero mean, plus a weighted sum of `K` basis functions `h(x)`:

```text
f_d(x) = g_d(x) + h(x)ᵀ w_d,      g_d ~ GP(0, k_d),      w_d ~ N(0, diag(v_d)).
```

`h(x) = 1` for `ConstantMean`, and `h(x) = (1, x)` for `LinearMean`. The models integrate the weights out, so the result
is a GP with a zero mean and one more term in its covariance (Rasmussen and Williams, 2006, eq. 2.40):

```text
cov(f_d(x), f_d(x')) = k_d(x, x') + h(x)ᵀ diag(v_d) h(x').
```

A model learns only the variances `v_d`. A variance of zero removes the basis function. `model.mean_weights()` gives the
posterior mean and variance of the weights, with their signs.

The linear part has the same effect as an ARD weight of the kernel: the latent dimension is in use. Thus,
`model.ard_weights` is the sum of the ARD weights of the kernel and the variances of the slopes. `model.kernel` and
`model.mean_function` give the two parts.

## The time prior

The covariance matrix `K_t` of a `GPPrior` gets the term `H diag(v) Hᵀ`. The equations of
[the GP prior on the latent space](svi-bound.md#the-gp-prior-on-the-latent-space) do not change, and the result is
exact.

- The mean function uses the inputs on a scale where the training inputs are in the range from −1 to 1. Thus, the unit
  of the times has no effect on the prior of the weights. The first value of each variance is 1.
- All latent dimensions share the variances, but each latent dimension has its own weights. With `sequence_ids`, each
  sequence also has its own weights.
- `initial=` and `fixed=` take the names `"mean_offset_variance"` and `"mean_slope_variance"`.

A prior for data with a trend, a season, and a smooth remainder is:

```python
from dp_gp_lvm import ARDPeriodicKernel, ARDRBFKernel, GPPrior, LinearMean, SumKernel

kernel = SumKernel.of(ARDRBFKernel, ARDPeriodicKernel)
prior = GPPrior(times, kernel, mean_function=LinearMean, initial={"k1_period": 12.0})
```

A periodic mean function is not necessary. Gaussian weights on sines and cosines give a periodic kernel with a small
number of harmonics, and `ARDPeriodicKernel` has all harmonics.

## The collapsed bound

The scaled basis functions are `φ(x) = √v ⊙ h(x)`. Their weights have the prior `N(0, I)`. The bound uses these `K`
weights as more inducing variables, after the `M` values `g(X_u)`. The kernel matrix and the statistics become:

```text
K̃_uu = blockdiag(K_uu, I)        Ψ̃1 = [Ψ1, E[Φ]]        Ψ̃2 = [Ψ2, C; Cᵀ, Σ_n E[φ(x_n) φ(x_n)ᵀ]]
ψ̃0 = ψ0 + Σ_n E[φ(x_n)ᵀ φ(x_n)]        C = Σ_n E[k(X_u, x_n) φ(x_n)ᵀ]
```

The formula of the bound (paper eq. 18, and supplemental section B) does not change. For the linear mean, the
expectations need one new result. With the ARD weights `γ` and the inducing input `z`:

```text
E[k(z, x_n) x_nq] = Ψ1_n(z) · (μ_nq + γ_q s_nq z_q) / (1 + γ_q s_nq).
```

Two properties follow:

- The linear part is exact. It uses none of the `M` inducing points. A linear kernel in a sum uses them.
- The inducing variables `{g(X_u), w}` determine `f(X_u)`. Thus, for the same hyperparameters and the same `X_u`, the
  bound is never below the bound that uses `f(X_u)` only.

## The SVI bound

The weights are the last `K` entries of each `u_d`, so the size of `q(u_d)` is `M + K`. In the moments of
[the function value](svi-bound.md#the-terms), only the feature vector changes:

```text
q(f_d | x) = N(ãᵀ m_d,  k_d(x, x) − aᵀ a + ãᵀ S_d ã),      a = L_d⁻¹ k_d(X_u, x),      ã = [a; φ_d(x)].
```

This works with each kernel and each likelihood. For an RBF kernel and Gaussian noise, the bound with the best `q(U)` is
the collapsed bound with the mean function. The tests check this for the three pairs of models.

The SVI models add a bias `b_d` for data without a zero mean, for example counts. The bias and the offset of a mean
function have the same effect. Thus, with a mean function, the bias keeps its first value from the data, and the model
learns only the offset. `mean_weights()` does not include the bias.

## The DP groups

The DP atoms of `DPGPLVM` and `SVIDPGPLVM` hold the **variances** of the weights, in addition to the other
hyperparameters. An observed dimension uses the expected variances of its group, as for the kernel (paper eqs. 22 and
23). Each observed dimension has its own weights. Thus, the dimensions of one group use the same latent dimensions, but
their slopes can have different signs and sizes.

## Why the package integrates the weights out

A mean function with free weights, or a neural network as a mean function, has three problems in these models:

- The mapping has `D × (Q + 1)` weights for a linear mean. Without a prior, each latent dimension can explain some
  data, so the automatic selection of the latent dimensions does not work.
- A flexible mean function can explain the data without the GP. The ARD weights then do not show which latent
  dimensions an observed dimension uses.
- The forecast has no uncertainty of the slope.

A polynomial mean function is not in the package. Outside the range of the training data, it goes away from the data
faster than a line. For the 12 walks of the [results](#results), the least-squares line of each column with a trend
gives an error of 0.821. A least-squares polynomial gives 0.965 for degree 2 and 1.216 for degree 3. Inside the range of
the data, the RBF kernel already gives a smooth curve.

## A new mean function

A subclass of `dp_gp_lvm.means.MeanFunction` gives the shapes of the variances, the basis functions, and the ARD
weights. This is sufficient for `GPPrior` and for the SVI models:

```python
from dataclasses import dataclass

import torch

from dp_gp_lvm.means import MeanFunction


@dataclass(frozen=True, eq=False)
class QuadraticMean(MeanFunction):
    offset_variance: torch.Tensor
    quadratic_variance: torch.Tensor

    @classmethod
    def hyperparameter_shapes(cls, num_input_dims):
        return {"offset_variance": (1,), "quadratic_variance": (num_input_dims,)}

    def basis(self, inputs):
        return torch.cat([torch.ones_like(inputs[:, :1]), inputs**2], dim=-1)

    @property
    def ard_weights(self):
        return self.quadratic_variance
```

The order of the basis functions is the order of the variances. Include a constant, because an SVI model with a mean
function does not learn its bias. The models with the collapsed bound also need the expectations of the basis functions
under `q(X)`. For these models, make a subclass of `dp_gp_lvm.means.PsiMeanFunction`.

## Results

The design of this study was fixed before the first result. A small pilot study chose the design, and the study uses
different frames, a longer forecast, new synthetic data, and new seeds. Some large effects of the pilot study were not
in the results of this study. Thus, do not trust the result of a small number of runs.

### Forecast of a walk

The data are the 12 walks of CMU subject 7, with each third frame. The models do not see 8 frames in the middle and the
16 last frames, and they predict these frames from their times only. A column has a trend if a straight line in time
explains more than half of its training variance. This is the case for 3 to 10 of the 56 columns, for example the
forward position of the root. This command gives one run:

```bash
uv run python -m experiments.cmu_dynamics --sequence 1 --frame-step 3 --horizon 16 --time-kernel rbf --time-mean linear --mean-function linear --model-seed 11
```

The values are the root mean squared errors of the 16 last frames of the standardised data. Each value is the mean of
the 12 walks. The collapsed models have three seeds for each walk, and the SVI model has one. The SVI model trained with
`inducing="gradient"`, which was the default then. The number in parentheses is the number of walks with a lower error
than the zero mean.

**Columns with a trend:**

| Model | Time kernel | Zero mean | Linear time mean | Linear mapping mean | Both |
|---|---|---|---|---|---|
| Bayesian GP-LVM | `rbf` | 1.372 | 1.036 (12) | 1.137 (9) | 1.010 (11) |
| DP-GP-LVM | `rbf` | 1.092 | 0.887 (12) | 1.013 (8) | 0.785 (11) |
| Bayesian GP-LVM | `rbf+periodic` | 1.111 | 1.074 (7) | 1.045 (6) | 1.040 (8) |
| DP-GP-LVM | `rbf+periodic` | 0.938 | 0.943 (6) | 0.864 (6) | 0.817 (7) |
| SVI Bayesian GP-LVM | `rbf+periodic` | 1.025 | 0.985 (5) | 1.129 (2) | 0.906 (8) |

**All columns:**

| Model | Time kernel | Zero mean | Linear time mean | Linear mapping mean | Both |
|---|---|---|---|---|---|
| Bayesian GP-LVM | `rbf` | 1.179 | 1.214 (5) | 1.253 (4) | 1.224 (5) |
| DP-GP-LVM | `rbf` | 1.146 | 1.155 (4) | 1.135 (7) | 1.196 (4) |
| Bayesian GP-LVM | `rbf+periodic` | 1.108 | 1.117 (7) | 1.143 (7) | 1.090 (8) |
| DP-GP-LVM | `rbf+periodic` | 1.024 | 1.038 (4) | 1.124 (5) | 1.120 (4) |
| SVI Bayesian GP-LVM | `rbf+periodic` | 1.031 | 1.079 (4) | 1.127 (4) | 1.108 (6) |

| Prediction without a model | Columns with a trend | All columns |
|---|---|---|
| The mean of the training data | 1.709 | 1.387 |
| One straight line in time for each column | 0.821 | 1.463 |

- With the RBF time kernel, a linear time mean decreased the error of the columns with a trend for all 12 walks. The
  mean change is −0.336 ± 0.041 for the Bayesian GP-LVM and −0.205 ± 0.032 for the DP-GP-LVM (± is the standard
  error).
- With the periodic part in the time kernel, no mean function had a clear effect.
- No mean function had a clear positive effect on the error of all columns. The changes are between −0.018 and +0.101,
  and at most 8 of the 12 walks were better.
- One straight line for each column is better on the columns with a trend than each Bayesian GP-LVM. It is much worse on
  all columns.
- The errors are large. An error of 1 is one standard deviation of the training data.
- The error in the gap changed by 0.02 or less.
- The lower bound does not agree with the forecast error. For the Bayesian GP-LVM with the RBF time kernel, a linear
  time mean made the bound worse for all 12 walks. A linear mapping mean made it better for all 12 walks, but the error
  of all columns was better for only 4.

### A walk without a strong trend

The control is the normal walk of CMU subject 35, with each fourth frame. Only 3 of its 90 columns have a trend. The
four data sets start at the first four frames of the same walk, so they are not independent. The values are the errors
of all columns for the 16 last frames, with three seeds. The number in parentheses is the number of the four data sets
with a lower error than the zero mean.

| Model | Time kernel | Zero mean | Linear time mean | Linear mapping mean | Both |
|---|---|---|---|---|---|
| Bayesian GP-LVM | `rbf` | 0.935 | 1.195 (0) | 1.298 (0) | 1.019 (2) |
| Bayesian GP-LVM | `rbf+periodic` | 0.883 | 0.991 (0) | 0.637 (4) | 0.628 (4) |

A linear time mean alone made the forecast worse for each of the four data sets and for each time kernel. A linear
mapping mean made it worse with the RBF time kernel and better with the periodic part. This is one walk, so it is not
sufficient for a general rule.

### DP groups

The data are 20 synthetic data sets of each type. Each data set has 60 training points and 16 observed dimensions in two
true groups of 8. The groups use the latent dimensions (0, 1) and (0, 2). The functions of the first type are samples of
a GP with an RBF kernel. The second type adds linear functions to them. The third type has only linear functions. Each
value is for the run with the lowest objective of 8 restarts. The objective does not include the hyperpriors, because a
mean function adds terms to them. The adjusted Rand index is 1 for the true groups and near 0 for random groups. The
error is for 8 missing dimensions of 20 test points.

| Data | Adjusted Rand index, zero mean | Adjusted Rand index, linear mean | Error, zero mean | Error, linear mean |
|---|---|---|---|---|
| Nonlinear | 0.57 | 0.18 | 0.819 | 0.790 |
| Nonlinear and linear | 0.44 | 0.13 | 0.404 | 0.409 |
| Linear | 0.00 | 0.00 | 0.274 | 0.188 |

- A linear mean in the mapping decreased the adjusted Rand index by 0.39 ± 0.10 on the nonlinear data, and by
  0.32 ± 0.06 on the data with the two parts.
- On the linear data, no model found the true groups. The error was lower with the linear mean for 17 of the 20 data
  sets. On the other two types, the linear mean had no clear effect on the error.
- With these restarts, the lower bound was better with the zero mean for 14 of the 20 nonlinear data sets, and for 12 of
  the 20 data sets with the two parts. It was better with the linear mean for all 20 linear data sets.

A follow-up test looks for the reason. Its design comes after the results above, because the planned check was not
sufficient: the models of that check left the true groups during the training. The new test trains 8 more models for
each data set. Their groups are fixed at the true groups for 1500 steps, and then free for 1500 steps. The 8 models with
random first groups also have 3000 steps.

| Data | Mean of the mapping | Adjusted Rand index, random start | Adjusted Rand index, start at the true groups | Data sets in which the start at the true groups has the lower objective |
|---|---|---|---|---|
| Nonlinear | Zero | 0.58 | 0.95 | 14 of 20 |
| Nonlinear | Linear | 0.24 | 1.00 | 18 of 20 |
| Nonlinear and linear | Zero | 0.44 | 1.00 | 17 of 20 |
| Nonlinear and linear | Linear | 0.10 | 1.00 | 19 of 20 |

With a linear mean, the true groups give the better lower bound for 37 of the 40 data sets. But the random starts find
the true groups for only one of them. Thus, for plain restarts, the primary problem is the optimisation, not the model.
The zero mean has the same problem, but it occurs less frequently. The next section gives the result of a better
training method.

### Restarts and moves for the DP groups

`refine` and `cluster_start` ([training-methods.md](training-methods.md)) work with a mean function. A test compared
them with plain restarts on 40 new data sets of the first two types above (20 of each type), each with a zero mean and
with a linear mean in the mapping. The model had 5 latent dimensions, 20 inducing points, and 4 DP components. Each
method had the CPU time of 6 default runs of 1500 steps on each data set, with new seeds and 2 repetitions. The methods
were:

- **Plain restarts** with 1500 steps and with 3000 steps. These are the baselines. The comparison uses the better of
  the two on each data set.
- **Restarts of two kinds, then moves (the primary method).** Restarts run for the time of two default runs. Then the
  moves of `refine` run on the best model for the time of one default run. This repeats until the time ends. The
  restarts are of two kinds in turn: the default start with 1500 steps of `fit`, and `cluster_start` (500 steps) with
  1000 steps of `fit`.
- **Default restarts, then moves.** The same method with the default start only.

The methods and their settings came from the data sets of the earlier tests (data seeds 2001 to 2020). The rule for a
pass is the rule of [the earlier test of `refine`](training-methods.md#the-test-at-equal-cost), and it was written
before the test. The objective includes the hyperpriors, because each method selects its models with it. Without the
hyperpriors, the differences of the primary method are larger: 97 lower with a linear mean (37 of 40 data sets) and 105
lower with a zero mean (31 of 40). The reference is the start at the true groups of the table above, with 2 seeds. It
does not have the same cost.

| Mean of the mapping | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| Linear (the primary test) | -0.054 | -0.067 to -0.040 | 35 of 40 | -52 |
| Zero | -0.073 | -0.101 to -0.047 | 29 of 40 | -70 |

| Mean of the mapping | Method | Adjusted Rand index | Results with the true groups | Results with one group | Error | Data sets at or below the reference |
|---|---|---:|---:|---:|---:|---:|
| Linear | Plain restarts, 1500 steps | 0.21 | 0 of 80 | 15 of 80 | 0.518 | 4 of 40 |
| Linear | Plain restarts, 3000 steps | 0.19 | 0 of 80 | 19 of 80 | 0.528 | 4 of 40 |
| Linear | Default restarts, then moves | 0.53 | 22 of 80 | 10 of 80 | 0.499 | 13 of 40 |
| Linear | Restarts of two kinds, then moves | 0.67 | 35 of 80 | 4 of 80 | 0.502 | 21 of 40 |
| Linear | Reference | 0.98 | 39 of 40 | 0 of 40 | 0.492 | - |
| Zero | Plain restarts, 1500 steps | 0.42 | 18 of 80 | 20 of 80 | 0.552 | 15 of 40 |
| Zero | Plain restarts, 3000 steps | 0.42 | 17 of 80 | 21 of 80 | 0.560 | 14 of 40 |
| Zero | Default restarts, then moves | 0.57 | 42 of 80 | 25 of 80 | 0.538 | 19 of 40 |
| Zero | Restarts of two kinds, then moves | 0.83 | 56 of 80 | 9 of 80 | 0.502 | 27 of 40 |
| Zero | Reference | 0.96 | 37 of 40 | 0 of 40 | 0.530 | - |

A result is the model that a method selects in one repetition. The error is for the 8 missing dimensions of the 20
test points. The last column counts the data sets on which the objective of a method is not more than 1 above the
objective of the reference.

- The two tests pass. With a linear mean, the primary method has a lower objective than the better plain restarts on
  35 of 40 data sets. With half of the time, the result is almost the same: 51 lower, on 38 of 40 data sets.
- The primary method finds the true groups much more frequently. With a linear mean, the adjusted Rand index increases
  from 0.21 to 0.67. Plain restarts did not find the true groups in any of their 160 results with a linear mean.
- The moves also help without `cluster_start`. Default restarts and then moves are 27 lower than the better plain
  restarts with a linear mean (28 of 40 data sets), and 21 lower with a zero mean (31 of 40).
- A linear mean continues to give worse groups than a zero mean: 0.67 against 0.83 with the primary method. Of the 45
  results without the true groups, 21 have an objective that is more than 1 lower than the reference. But the reference
  has only 2 seeds. On 17 of the 40 data sets, a different run with the true groups has a lower objective.
- Thus, a second comparison uses the best run with the true groups of all methods and the reference. Of the 45 results,
  24 are more than 1 higher than this run, so they are local optima. 2 are not more than 1 different, and 19 (on 10 data
  sets) are more than 1 lower. On these 10 data sets, the model possibly prefers other groups. This is not certain,
  because a better optimum with the true groups can exist.
- The zero mean has the same two types of results. Of its 24 results without the true groups, 11 are local optima, and
  11 (on 8 data sets) are more than 1 lower than the best run with the true groups. For the other 2, no run found the
  true groups. Thus, a lower objective with other groups is not specific to the linear mean. The linear mean has more
  local optima (24 against 11).
- `cluster_start` helps in the mean on these data sets. The primary method is 25 lower than the same method without
  `cluster_start` with a linear mean (lower on 32 of 40 data sets), and 49 lower with a zero mean (23 of 40). The 95%
  intervals of the two differences do not include zero. But with a zero mean, 10 data sets give 91% of the gain, and the
  median difference is only 5. In the earlier test, with 2 to 4 groups and larger data sets, its gain was not clear.
- With a zero mean, the error on the test points was 0.502 with the primary method and 0.552 with plain restarts of
  1500 steps (95% interval of the difference: -0.087 to -0.014). With a linear mean, the difference was not clear:
  0.502 against 0.518 (-0.047 to 0.016).
- Plain restarts with 3000 steps and with 1500 steps had no clear difference. The 95% interval includes zero with each
  mean.
- The limits of the test: the data sets came from one generator, with two groups and one size of the model.

Before the test, the moves were examined on development data sets. From the best of 8 plain restarts, 3000 steps of
`refine` made the objective lower on 19 of 20 data sets with a linear mean (60 lower in the mean). Three changes of
the moves were tried, and none was better on these 20 data sets or on the same data sets with a zero mean. Thus, the
moves did not change:

- `"split"` divides a group from the ARD weights of its observed dimensions. Then it moves each dimension to the part
  whose mean hyperparameters give it the better bound. Without this second step, single trials were sometimes better,
  but complete runs of `refine` were 5 higher with a linear mean and 8 higher with a zero mean.
- `"rotate"` turns the ARD weights of the kernel, and `"reset"` sets them again. Neither changes the variances of the
  slopes of a linear mean. When they also changed these variances, `refine` was 1 higher.

### The first objective of the SVI models

With a linear mean in the mapping, the first objective of an SVI model is much higher than with a zero mean. The reason
is that `q(U)` starts at the prior, so the weights add their full prior variance to each data value. This is only a
start effect. In a test on walk 5, the linear mean had a higher objective by 7896 at the first step. It had the lower
objective after 100 steps.

## References

- A. C. Damianou, M. K. Titsias, and N. D. Lawrence. Variational inference for latent variables and uncertain
  inputs in Gaussian processes. JMLR 17, 2016.
- D. Duvenaud. [The kernel cookbook](https://www.cs.toronto.edu/~duvenaud/cookbook/): advice on covariance functions.
  2014.
- C. E. Rasmussen and C. K. I. Williams. [Gaussian processes for machine learning](https://gaussianprocess.org/gpml/),
  section 2.7. MIT Press, 2006.
