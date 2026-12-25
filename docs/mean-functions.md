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
  columns with a trend was better on 12 of 12 walks for the Bayesian GP-LVM, and on 10 of 12 for the DP-GP-LVM. The mean
  error of all columns did not decrease.
- **Do not use a linear mean in the time prior for data without a trend.** The forecast of the control walk became
  worse.
- **Try a periodic time kernel first for cyclic data.** On the columns with a trend, this kernel gave a similar gain for
  the Bayesian GP-LVM and a larger gain for the DP-GP-LVM. A linear mean then had no clear effect on them.
- **Do not use a linear mean in the mapping to find the groups of the observed dimensions.** With plain restarts, the
  training of the DP-GP-LVM then stops in a local optimum with wrong groups more frequently. If the mapping is almost
  linear and the prediction is more important than the groups, a linear mean in the mapping can help.
- **With a linear mean in the mapping, train with restarts and then `refine`.** Start each second restart with
  `cluster_start`. In a test, this found the true groups much more frequently than plain restarts, but less frequently
  than the same method with a zero mean.
- **Compare the models on data that they did not see.** The lower bound does not show if a mean function helps the
  forecast. For the Bayesian GP-LVM with an RBF time kernel, a linear time mean gave a better bound on 11 of 12 walks,
  but a lower error of all columns on only 5.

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
- With a zero mean, the signal variance of one time kernel has the fixed value 1. With a mean function, the model also
  learns this variance. The ratio of the variances of the kernel and of the slope is then free, so the trend can be the
  largest part of a latent dimension. For a sum or a product of kernels, the model always learns the signal variances.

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

The formula of the bound (paper eq. 18, and supplemental section B) does not change. The package calculates `Ψ̃2` as
`Ψ̃1ᵀ Ψ̃1` plus the covariances under `q(X)`, because this is accurate for data with little noise. For the linear mean,
the covariances need one new result. With the ARD weights `γ` and the inducing input `z`:

```text
Cov[k(z, x_n), x_nq] = Ψ1_n(z) · γ_q s_nq (z_q − μ_nq) / (1 + γ_q s_nq).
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

A polynomial mean function is not in the package. Outside the range of the training data, it diverges from the data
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

We fixed the design of this study before the first result. A small pilot study chose the design, and the study uses
different frames, a longer forecast, new synthetic data, and new seeds. Some large effects of the pilot study were not
in the results of this study. Thus, do not trust the result of a small number of runs.

The two sections about the walks are new runs, because the form of q(X) under a time prior changed after the study. They
have one change of the design. With the signal variance of the time kernel fixed at 1, the linear mean had no clear
effect on the Bayesian GP-LVM. Thus, a prior with a mean function now learns this variance by default. We made this
change after the first runs on the same walks, so the gain on other data can be smaller. The new runs do not repeat the
linear mean in the mapping.

### Forecast of a walk

The data are the 12 walks of CMU subject 7, with each third frame. The models do not see 8 frames in the middle and the
16 last frames, and they predict these frames from their times only. A column has a trend if a straight line in time
explains more than half of its training variance. This is the case for 3 to 10 of the 56 columns, for example the
forward position of the root. This command gives one run of each model:

```bash
uv run python -m experiments.cmu_dynamics --sequence 1 --frame-step 3 --horizon 16 --time-kernel rbf --time-mean linear --model-seed 11
```

The values are for the 16 last frames of the standardised data. Each value is the mean of the 12 walks, with one run for
each walk. The number in parentheses is the number of walks with a better value than the zero mean. The change has its
standard error.

**Root mean squared error of the columns with a trend:**

| Model | Time kernel | Zero mean | Linear time mean | Change |
|---|---|---:|---:|---:|
| Bayesian GP-LVM | `rbf` | 1.357 | 1.110 (12) | −0.248 ± 0.072 |
| DP-GP-LVM | `rbf` | 1.144 | 1.058 (10) | −0.085 ± 0.038 |
| Bayesian GP-LVM | `rbf+periodic` | 1.121 | 1.049 (8) | −0.072 ± 0.071 |
| DP-GP-LVM | `rbf+periodic` | 0.880 | 0.884 (5) | +0.004 ± 0.037 |

**Root mean squared error of all columns:**

| Model | Time kernel | Zero mean | Linear time mean | Change |
|---|---|---:|---:|---:|
| Bayesian GP-LVM | `rbf` | 1.166 | 1.237 (5) | +0.071 ± 0.051 |
| DP-GP-LVM | `rbf` | 1.063 | 1.070 (6) | +0.007 ± 0.014 |
| Bayesian GP-LVM | `rbf+periodic` | 1.158 | 1.112 (8) | −0.046 ± 0.020 |
| DP-GP-LVM | `rbf+periodic` | 1.041 | 1.048 (4) | +0.007 ± 0.009 |

**Mean log density of all columns:**

| Model | Time kernel | Zero mean | Linear time mean | Change |
|---|---|---:|---:|---:|
| Bayesian GP-LVM | `rbf` | −1.78 | −2.02 (5) | −0.24 ± 0.14 |
| DP-GP-LVM | `rbf` | −1.56 | −1.64 (7) | −0.09 ± 0.08 |
| Bayesian GP-LVM | `rbf+periodic` | −2.25 | −1.91 (11) | +0.34 ± 0.18 |
| DP-GP-LVM | `rbf+periodic` | −2.31 | −2.27 (7) | +0.04 ± 0.16 |

| Error of a prediction without a model | Columns with a trend | All columns |
|---|---:|---:|
| The mean of the training data | 1.709 | 1.387 |
| One straight line in time for each column | 0.821 | 1.463 |

- With the RBF time kernel, a linear time mean decreased the error of the columns with a trend on almost all walks. The
  learned signal variance is not the cause. With a zero mean and a learned variance, the Bayesian GP-LVM has an error of
  1.415 on these columns, and of 1.229 on all columns.
- The time kernel `rbf+periodic` had a similar effect without a mean function, and a larger effect for the DP-GP-LVM.
  The error of the columns with a trend was lower on all 12 walks, for the two models. A linear mean then had no clear
  effect on them.
- The gain has a cost: with the periodic part, or with the linear mean and the RBF time kernel, the models are too
  confident. Their mean log density is lower than with the RBF time kernel and a zero mean.
- The linear mean gave a clear gain on all columns only for the Bayesian GP-LVM with the periodic part.
- One straight line for each column is better on the columns with a trend than each model. It is worse on all columns.
- The errors are large. An error of 1 is one standard deviation of the training data.
- The mean error in the gap changed by 0.022 or less.

### A walk without a strong trend

The control is the normal walk of CMU subject 35, with each fourth frame. Only 3 of its 90 columns have a trend. The
four data sets start at the first four frames of the same walk, so they are not independent. The values are the errors
of all columns for the 16 last frames with the Bayesian GP-LVM, as the mean of three seeds. The number in parentheses is
the number of the four data sets with a lower error than the zero mean.

| Time kernel | Zero mean | Linear time mean |
|---|---:|---:|
| `rbf` | 1.061 | 1.110 (1) |
| `rbf+periodic` | 0.976 | 1.042 (0) |

A linear time mean made the forecast worse on seven of the eight pairs of a data set and a time kernel. On all eight
pairs, it increased the error of the 3 columns with a trend: from 0.657 to 1.513 with the RBF time kernel, and from
0.939 to 1.255 with the periodic part. In the gap, it decreased the error on three of the four data sets with each time
kernel. The mean error in the gap changed from 0.552 to 0.393 with the RBF time kernel, and from 0.253 to 0.286 with the
periodic part, because of one bad run. This is one walk, so it is not sufficient for a general rule.

### DP groups

The data are 20 synthetic data sets of each type. Each data set has 60 training points and 16 observed dimensions in two
true groups of 8. The groups use the latent dimensions (0, 1) and (0, 2). The functions of the first type are samples of
a GP with an RBF kernel. The second type adds linear functions to them. The third type has only linear functions. Each
value is for the run with the lowest objective of 8 restarts. The objective does not include the hyperpriors, because a
mean function adds terms to them. The adjusted Rand index is 1 for the true groups and near 0 for random groups. The
error is for 8 missing dimensions of 20 test points. The errors in this section and in the next section come from an
earlier start of the fit of q(X\*).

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
pass is the rule of [the earlier test of `refine`](training-methods.md#the-test-at-equal-cost). We wrote it before the
test. The objective includes the hyperpriors, because each method selects its models with it. Without the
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

- The two tests pass. With half of the time, the result is almost the same: 51 lower with a linear mean, on 38 of 40
  data sets.
- The primary method finds the true groups much more frequently. With a linear mean, the adjusted Rand index increases
  from 0.21 to 0.67. Plain restarts did not find the true groups in any of their 160 results with a linear mean.
- The moves also help without `cluster_start`: 27 lower than the better plain restarts with a linear mean (28 of 40 data
  sets), and 21 lower with a zero mean (31 of 40). `cluster_start` adds 25 and 49 in the mean (32 of 40 and 23 of 40
  data sets). But with a zero mean, 10 data sets give 91% of this gain.
- A linear mean continues to give worse groups than a zero mean: 0.67 against 0.83. About one half of the results
  without the true groups are local optima (24 of 45 with a linear mean, 11 of 24 with a zero mean). Most of the others
  have a lower objective than the best known run with the true groups. Thus, the model possibly prefers other groups on
  some data sets, with each mean.
- With a zero mean, the primary method also had a lower error on the test points: 0.502 against 0.552 (95% interval of
  the difference: -0.087 to -0.014). With a linear mean, the difference was not clear.
- The limits of the test: the data sets came from one generator, with two groups and one size of the model.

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
