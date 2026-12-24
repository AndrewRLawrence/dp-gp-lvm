# The SVI lower bound

This document gives the lower bound of the SVI models (`SVIBayesianGPLVM`, `SVIMRD`, and `SVIDPGPLVM`) and its
relation to the collapsed lower bound of the paper. It also gives the Gaussian process (GP) prior on the latent
space, which the two bounds share.

The notation is the notation of the paper: `N` observations, `D` observed dimensions, `Q` latent dimensions, `M`
inducing points, and `T` DP components.

## Contents

- [Why a second bound](#why-a-second-bound)
- [The bound](#the-bound)
- [The terms](#the-terms)
- [Relation to the collapsed bound](#relation-to-the-collapsed-bound)
- [The Dirichlet process](#the-dirichlet-process)
- [The GP prior on the latent space](#the-gp-prior-on-the-latent-space)
- [Samples and optimisers](#samples-and-optimisers)
- [The optimum of q(U) during training](#the-optimum-of-qu-during-training)
- [Prediction](#prediction)
- [References](#references)

## Why a second bound

The collapsed bound of the paper (eq. 18) has a closed form only with these two conditions:

- The kernel has psi statistics (eq. 19) in closed form. Damianou et al. (2016), appendix B, give them for the RBF
  kernel and the linear kernel. The package has them for the ARD RBF kernel.
- The likelihood is Gaussian. Only then does the optimal `q(U)` have a closed form.

The SVI bound removes the two conditions. It keeps `q(U)` as parameters, and it estimates the expectation over
`q(X)` with samples. The cost is a looser bound and a stochastic objective.

| | Collapsed bound | SVI bound |
|---|---|---|
| Kernel | ARD RBF | Each kernel that has gradients |
| Likelihood | Gaussian | Each pointwise likelihood |
| Prior on `X` | Standard normal or GP | Standard normal or GP |
| `q(U)` | Optimal, integrated out | Parameters of the model |
| Expectation over `q(X)` | Exact (psi statistics) | Samples |
| Objective | Deterministic | Deterministic with fixed samples, or stochastic |
| Missing values | Blocks of test data only | Each pattern (`NaN`) |
| Mini-batches | No | Yes |

## The bound

Each observed dimension `d` has a latent function `f_d` with the kernel `k_d`. The inducing variables are
`u_d = f_d(X_u)`. The variational distribution is

```text
q(F, U, X) = q(X) Π_d p(f_d | u_d, X) q(u_d),      q(u_d) = N(L_d m_d, L_d S_d L_dᵀ),
```

where `L_d` is the Cholesky factor of `K_uu` for kernel `d`. The parameters are the mean `m_d` and the covariance
`S_d` of the whitened variables `v_d = L_d⁻¹ u_d`. The prior of `v_d` is `N(0, I)`.

The likelihood factorises over the observed values, so the lower bound is a sum:

```text
L = Σ_n Σ_d E_{q(x_n)} E_{q(f_nd | x_n)} [log p(y_nd | f_nd + b_d, η_d)]
    − Σ_d KL(q(u_d) ‖ p(u_d)) − KL(q(X) ‖ p(X)) + log p(θ, η) + L_DP.
```

`η_d` holds the hyperparameters of the likelihood, for example the noise precision. `b_d` is a bias that the models
add for likelihoods of data without a zero mean, for example counts. `L_DP` is the lower bound of the DP terms
(paper eq. 24). Only `SVIDPGPLVM` has it.

This is the doubly stochastic bound of Hensman et al. (2013) and Lalchand et al. (2022): one source of randomness is
the samples of `x_n`, and the other is the mini-batch of observations.

## The terms

**The function value.** For a latent point `x`, the conditional `p(f | u, x)` and the Gaussian `q(u)` give a
Gaussian marginal:

```text
q(f_d | x) = N(aᵀ m_d,  k_d(x, x) − aᵀ a + aᵀ S_d a),      a = L_d⁻¹ k_d(X_u, x).
```

`dp_gp_lvm.svi._bound.function_moments` computes these moments for all dimensions and all points. With a mean
function, its weights are more inducing variables, and the bias `b_d` has a fixed value.
[Mean functions](mean-functions.md#the-svi-bound) gives the moments for this case.

**The expectation over `f`.** `Likelihood.expected_log_prob` gives `E_{q(f)}[log p(y | f)]`. The Gaussian, Laplace,
and Poisson likelihoods have closed forms. The other likelihoods use a Gauss-Hermite quadrature with 20 points. For
the Bernoulli likelihood, `log p(y | f) = y f − softplus(f)`. The expectation of `y f` is `y E[f]`, so only the
softplus term uses the quadrature.

**The expectation over `x`.** The models draw `S` samples `x_n = μ_n + σ_n ε` with `ε ~ N(0, I)`. The gradient
goes through the samples to `μ_n` and `σ_n` (the reparameterisation trick). The bound needs only the marginals of
`q(X)`, so the same code works for the standard normal prior and for the GP prior.

**The KL term of `U`.** The whitening does not change the KL divergence:

```text
KL(q(u_d) ‖ p(u_d)) = ½ [tr(S_d) + m_dᵀ m_d − M − log |S_d|].
```

**Mini-batches.** With a mini-batch `B` of observations, the first term is the sum over `n ∈ B` times `N / |B|`.
The estimate is unbiased. The other terms are exact.

**Missing values.** A `NaN` in the data removes its term from the first sum.

## Relation to the collapsed bound

For an RBF kernel and Gaussian noise with the precision `β`, the expectation over `q(X)` of the first term has a
closed form with the psi statistics. With `W = L⁻¹ Ψ2 L⁻ᵀ`, the term of one observed dimension is

```text
N/2 log(β / 2π) − β/2 [yᵀy − 2 (L⁻¹ Ψ1ᵀ y)ᵀ m + mᵀ W m + tr(S W) + ψ0 − tr(W)].
```

The `q(u_d)` that maximises the bound is

```text
S* = A⁻¹,      m* = β A⁻¹ L⁻¹ Ψ1ᵀ y_d,      A = β W + I.
```

With this `q(U)`, the SVI bound is the collapsed free energy `F_d` of the paper (eq. 18), in the stable form of
supplemental section B. Thus:

- For the exact expectation over `q(X)`, the SVI bound is never above the collapsed bound. A sample estimate can be
  above it. After training with fixed samples, it usually is. See [Samples and optimisers](#samples-and-optimisers).
- With the optimal `q(U)` and many samples, the two bounds agree.

The tests use this result as an oracle. `tests/helpers.py` has the closed form and the optimal `q(U)`.
`tests/test_svi.py` and `tests/test_svi_models.py` compare each SVI model with its collapsed model.

One more property is useful to know. The initial `q(U)` is the prior (`m = 0`, `S = I`). For a stationary kernel,
the function value then has the moments `0` and `σ²` at each point. So the initial bound does not depend on the
latent points, and the first optimiser steps change only `q(U)` and the hyperparameters. With a linear kernel or a
linear mean function, the initial bound depends on the latent points.

## The Dirichlet process

`SVIDPGPLVM` uses the same DP terms as `DPGPLVM`. The DP atoms hold the hyperparameters of the kernel family and of
the likelihood. Each observed dimension uses the expected hyperparameters of its assignments (paper eqs. 22 and 23):

```text
θ̄_d = Σ_t φ_dt θ_t,      η̄_d = Σ_t φ_dt η_t.
```

These expected hyperparameters are an approximation. The variational bound contains the expected value of the
likelihood and KL terms over the components, `Σ_t φ_dt L_d(θ_t, η_t)`. The model uses `L_d(θ̄_d, η̄_d)`. The two values
are equal if each observed dimension has all its probability in one group. In other cases, the value of `elbo()` can
be above the log evidence, so it is not always a lower bound. The paper has this approximation too: eq. 17 uses the
expected hyperparameters in place of the expected value. `DPGPLVM` with its default `expectation="plug_in"` computes
eq. 17. `DPGPLVM` with `expectation="mixture"` uses the expected value, which is always a lower bound.

The base distribution is the standard log-normal distribution of the paper (eq. 9) for each hyperparameter.

The grouping works for each kernel in the package, because each kernel scales the latent space with ARD weights. An
ARD weight of zero removes that latent dimension from the kernel.

The special cases of the paper (section 3.1) hold for the SVI models too. `SVIDPGPLVM` with `T = 1` has the bound of
`SVIBayesianGPLVM`, plus the DP terms. `SVIMRD` has one kernel for each known view.

## The GP prior on the latent space

`GPPrior` is the dynamical prior of Damianou et al. (2016), section 3.3.2, and of supplemental section E of the
paper. Each latent dimension is a GP on an observed input `t`, for example the time:

```text
p(X | t) = Π_q N(x_q | 0, K_t).
```

The GP has a zero mean by default. [Mean functions](mean-functions.md#the-time-prior) describes the prior with a trend.

All latent dimensions share one kernel on `t`. Its signal variance has the fixed value 1. A different value gives the
same functions, because the ARD weights of the kernel on the latent space can scale each latent dimension.

The variational distribution has a full covariance for each latent dimension, but only `2 N Q` free parameters
(Opper and Archambeau, 2009):

```text
q(x_q) = N(K_t μ̄_q, (K_t⁻¹ + Λ_q)⁻¹),      Λ_q = diag(λ_q),  λ_q ≥ 0.
```

The package never inverts `K_t`. With `B_q = I + Λ_q^½ K_t Λ_q^½`:

```text
marginal variance   diag(K_t − K_t Λ_q^½ B_q⁻¹ Λ_q^½ K_t)
KL divergence       ½ Σ_q [tr(B_q⁻¹) + μ̄_qᵀ K_t μ̄_q − N + log |B_q|]
```

`B_q` has no eigenvalue less than one, so its Cholesky factorisation is stable. The cost is `O(Q N³)`.

The prior changes only the marginals of `q(X)` and the KL term. Thus, the collapsed bound stays exact with a GP
prior, and `BayesianGPLVM`, `MRD`, and `DPGPLVM` take the prior too.

**Why this form is correct.** Let `F` be the term of the data, which uses only the marginal means `μ` and variances
`s` of `q(X)`. At the optimum of the bound, the free parameters are the gradients of `F` (Damianou et al. 2016,
eq. 34):

```text
λ = −2 ∂F/∂s,      μ̄ = ∂F/∂μ.
```

Thus, the diagonal `Λ` is not an approximation in addition to the Gaussian `q(X)`. It is the form of the best
Gaussian. `λ_nq` is the precision of the evidence that row `n` gives about latent dimension `q`. If `F` is the
log-likelihood of direct observations of `x(t)` with Gaussian noise, `q(X)` is the exact posterior of GP regression,
and the bound is the exact log evidence. `tests/test_latent_priors.py` checks this, the gradients of appendix C.1 of
Damianou et al. (2016), and each formula against explicit matrix inverses.

**The first values.** `q(X)` starts as the GP regression on the PCA values, with the noise variance `1 / λ = 1`. The
PCA values themselves are not a good start, because they are not smooth functions of `t`. On a CMU walk with the RBF
kernel, they make the first objective 140 times larger. The optimiser then removes the latent dimensions, and it does
not recover them.

**The kernel on the inputs.** Each kernel family works:

- `ARDRBFKernel` gives very smooth paths. `ARDMatern32Kernel` gives paths with one derivative.
- `SumKernel.of(ARDRBFKernel, ARDPeriodicKernel)` is for cyclic motion, for example a walk. The `period` of
  `ARDPeriodicKernel` is the time of one full cycle. The periodic kernel of Damianou et al. (2016), section 5.1, has
  the factor `2π` in place of `π`, so it repeats two times in its period `T`. The bound has many local optima in the
  period. If you know the period, give it: `GPPrior(times, kernel, initial={"k1_period": 33.0})`.
- `ARDMatern12Kernel` on a time input makes each latent dimension an Ornstein-Uhlenbeck process. This is the
  continuous-time version of a first-order autoregressive process, and it is a Gauss-Markov process. The Matérn 3/2
  and Matérn 5/2 kernels are Gauss-Markov processes too, if the state includes the derivatives of the path
  (Rasmussen and Williams, 2006, appendix B). The RBF kernel and the periodic kernel are not.

The prior is thus more general than a Gauss-Markov process, and the package does not use the Markov property. For a
Markov kernel, a Kalman filter can replace the `O(N³)` factorisation with an `O(N)` recursion. The package does not
have this method.

**Prediction at new inputs.** Without test data, `q(X*)` is the GP prediction:

```text
μ* = K_*n μ̄,      var* = K_** − K_*n Λ^½ B⁻¹ Λ^½ K_n*.
```

**Test data.** With test data, the training points and the test points are not independent. The models use one
`q(X, X*)` with the prior of all inputs. They optimise the `2 (N + N*) Q` free parameters of all points (Damianou et
al. 2016, section 4.2 and appendix D.1). The hyperparameters and the inducing inputs do not change. The fit uses a
copy of the free parameters of the training points, so the model does not change. The training points start at their
optimum. Thus, the Adam steps change only the test points, and then the L-BFGS steps change all points. The fit can
need more than the default 1000 steps to converge.

`test_log_likelihood` is the new lower bound minus the lower bound of the training data. If the training did not
converge, a part of this difference can come from a better `q(X)` of the training points.

## Samples and optimisers

| `sampling` | Objective | Optimiser | Use |
|---|---|---|---|
| `"fixed"` (default) | The same samples for each evaluation. Deterministic. | `"adam-lbfgs"` | Data that fits in one batch. |
| `"fresh"` | New samples for each evaluation. Unbiased. | `"adam"` | The usual SVI. Mini-batches need it. |

With fixed samples, the objective is a sample average approximation, and the optimiser fits the samples. The KL
term prefers a large variance of `q(X)`. The means then move, so that each of the fixed sample points stays at a good
position. Other samples are far from these positions. Thus:

- The training history of a model with fixed samples is too good. Its lower bound can be above the collapsed bound of
  the same parameters.
- `evaluate()` gives the objective with 64 other samples for each latent point, and always with the same samples.
  Use it to report a model or to compare models. `fit_restarts` uses it to select a restart.

This table gives the size of the effect after 600 steps of `"adam-lbfgs"`: the lower bound with the fixed samples
minus the lower bound with 256 other samples, in nats for each observed value. Each range is from 6 tests:
`SVIBayesianGPLVM` and `SVIDPGPLVM` with 60 rows and 8 observed dimensions, and `SVIBayesianGPLVM` with 100 rows and
30 observed dimensions, each with two data sets.

| `num_samples` | Difference for each observed value |
|---|---|
| 1 | 18 to 211 |
| 2 | 1.6 to 10 |
| 3 | 0.4 to 2.4 |
| 4 | 0.16 to 1.3 |
| 6 | 0.08 to 0.23 |
| 8 (default) | 0.04 to 0.13 |
| 16 | 0.02 to 0.05 |
| 32 | 0.01 to 0.03 |

With 1 to 3 fixed samples, the trained model is not useful with other samples. The model gives a warning for these
values. For 2 or more samples, the lowest value of each range is from the data with 30 observed dimensions.

Fixed samples are the default because L-BFGS then works. On the two-function synthetic data, the DP-GP-LVM with
fixed samples gets an objective of 1617 in 1500 steps. With new samples and Adam, the objective is 3632 after 1500
steps. The two values are from `evaluate()`, as in the changelog. Thus, the fit to the fixed samples has no effect on
this comparison. The collapsed model gets 3585, because its three restarts stop in local optima. With the parameters
of the SVI model, its objective is 1607.

## The optimum of q(U) during training

`q(U)` has `D M (M + 3) / 2` parameters, and an optimiser that uses only gradients needs many steps to fit them.
With fixed samples, the best `q(U)` for given values of all other parameters is available without gradient steps.
`fit` uses it in the L-BFGS steps by default (`inducing="after-adam"`).

The model has the whitened variables `v_d = L⁻¹ u_d` with `q(v_d) = N(m_d, S_d)`. Let `p` be one of the `P = N S`
sample points `x_p`, and let

```text
a_p = L⁻¹ k(X_u, x_p),      c_p = k(x_p, x_p) − a_pᵀ a_p.
```

Then the function value at the point has the moments `μ_p = a_pᵀ m_d` and `σ²_p = c_p + a_pᵀ S_d a_p`. The bound of
observed dimension `d` is

```text
L_d = Σ_p E_p(μ_p, σ²_p) − KL(N(m_d, S_d) ‖ N(0, I)),
```

where `E_p` is the expected log-likelihood of the observed value at the point, divided by `S`. The derivatives of
`L_d` are zero where

```text
S_d⁻¹ = I + A W Aᵀ,      S_d⁻¹ m_d = A (g + W μ),      g_p = ∂E_p / ∂μ_p,      W_pp = −2 ∂E_p / ∂σ²_p,
```

with the columns `a_p` in the matrix `A`, which has the shape `(M, P)`. With a
[mean function](mean-functions.md#the-svi-bound), `v_d` also has the `K` weights of the mean function, and `a_p` also
has the `K` scaled basis functions at the point. The equations do not change, and `c_p` uses only the kernel.

- **Gaussian likelihood.** `W_pp = β / S`, and `g + W μ = W (y − b)` with the offset `b`. The two do not depend on
  `q(U)`, so the equations give the optimum in one step. This is the `q(U)` of the section
  [Relation to the collapsed bound](#relation-to-the-collapsed-bound), with sums over the samples in place of the psi
  statistics. A missing value has `W_pp = 0` and `g_p = 0`.
- **Other likelihoods.** `g` and `W` depend on `q(U)`. The equations are then one step of Newton's method on the
  natural parameters, which is a natural-gradient step with the step size 1 (Khan and Lin, 2017; Salimbeni et al.,
  2018). The model repeats the step until the bound does not increase more, for not more than 20 steps. During
  training, each start is the result of the last evaluation, so a small number of steps is sufficient. If a step makes
  the bound of an observed dimension smaller, the step becomes shorter for that dimension. For a likelihood that is
  not log-concave, such as the Student-t likelihood, a negative `W_pp` becomes zero. The result is then not the exact
  optimum, but the bound is never smaller than before the steps.

`SVIModel.optimise_inducing_distribution()` does this calculation and writes the result into the model.

For the Gaussian likelihood, the value of `L_d` at the optimum also has a closed form. Let `w = 1 / S` be the weight
of each sample point, `t = y − b` the target values, and `n` the number of observed values of the dimension. Then

```text
max L_d = (n / 2) log(β / 2π) − (w β / 2) Σ_p (t_p² + c_p) + ((w β)² / 2) tᵀ Aᵀ Λ⁻¹ A t − ½ log|Λ|,

Λ = I + w β A Aᵀ.
```

The sums use only the sample points with an observed value. This value needs no change of the model, so it can
compare different hyperparameters for one observed dimension. The moves of `refine` use it for an `SVIDPGPLVM`:
[training-methods.md](training-methods.md#results-for-the-moves-of-the-svidpgplvm) gives the results of a test.

`fit` has three ways to train `q(U)`, with the option `inducing`:

- `"after-adam"`: the Adam steps change `q(U)` as they change each other parameter. Then `fit` sets `q(U)` to its
  optimum before each evaluation of the objective in the L-BFGS steps, and one more time at the end. L-BFGS changes
  only the other parameters. This is the default if the conditions below are true.
- `"gradient"`: the optimiser changes `q(U)` as it changes each other parameter. This is the default in all other
  cases.
- `"optimal"`: `fit` sets `q(U)` to its optimum before each evaluation, from the first step.

The gradient of the other parameters is correct without a derivative through the optimum: at the optimum, the
derivative of the bound with respect to `q(U)` is zero, so the chain rule adds nothing (the envelope theorem). For the
likelihoods without the exact optimum, this is an approximation.

The objective has many local optima, and the first steps of a run select one of them. Thus, `"after-adam"` and
`"optimal"` give different results:

- With `"after-adam"`, the first steps are the steps of `"gradient"`. The run then stops near the result of a much
  longer run with gradient steps.
- With `"optimal"`, the model fits the data from the first step, as a model with the collapsed bound does. The run
  can stop in a different local optimum, which can be better or worse.

These are the conditions of the two options with the optimum:

- The model has fixed samples and no mini-batches. The optimum for one set of new samples or one batch is not the
  optimum for the data.
- `"after-adam"` needs the optimiser `"adam-lbfgs"`.
- For a likelihood that is not Gaussian, the Newton steps make one evaluation of the objective 2 to 4 times as
  expensive (measured: 2 times for counts, 3.4 times for binary values).
- If you select one of the two options, `fit` also sets a `q(U)` that is frozen (`requires_grad` is `False`). The
  default does not: with a frozen `q(U)`, it is `"gradient"`. It is also `"gradient"` if no parameter other than
  `q(U)` tracks gradients, because L-BFGS then has nothing to change.

### Results of a test at equal cost

Two tests compared the options. The first test had one kernel and one model size, and it did not change the default.
The second, larger test is in the [next section](#results-of-a-larger-test-and-the-default). It made `"after-adam"`
the default.

The first test compared the options for the `SVIDPGPLVM` on data and seeds that had no part in the development.
[training-methods.md](training-methods.md#the-test-at-equal-cost) gives its rules. Each method was a sequence of
restarts that got the same CPU time: 6 times the time of one run of 1500 steps with `"gradient"`. The restarts of
`"after-adam"` and `"optimal"` had 1500 steps. The baselines were restarts with `"gradient"` and 1500, 3000, or 4500
steps, and each comparison uses the baseline that is better on the data set. The score is `evaluate()` with 64
samples. The test had 18 data sets with 3 repetitions: 12 synthetic Gaussian data sets, 4 synthetic data sets of
counts with the Poisson likelihood, and 2 real data sets. The model had the RBF kernel, 5 latent dimensions, 25
inducing points, 8 DP components, and 8 fixed samples.

| Comparison | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| `"after-adam"` against the better baseline (the primary test) | -0.0254 | -0.0334 to -0.0180 | 18 of 18 | -69 |
| `"optimal"` against the better baseline | -0.0156 | -0.0274 to -0.0041 | 15 of 18 | -43 |
| `"after-adam"` against `"optimal"` | -0.0098 | -0.0181 to -0.0023 | 12 of 18 | -27 |
| `"after-adam"` against `"gradient"` with 1500 steps | -0.0646 | -0.0842 to -0.0478 | 18 of 18 | -190 |
| `"gradient"` with 4500 steps against 1500 steps | -0.0344 | -0.0561 to -0.0163 | 15 of 18 | -108 |

- `"after-adam"` passes the rule of the test. It is also lower in each family of data sets: -65 on the Gaussian
  data sets (12 of 12), -64 on the counts (4 of 4), and -104 on the real data sets (2 of 2).
- With half of the time, the result is the same: -101, and lower on 17 of 18 data sets.
- The groups are not worse. The adjusted Rand index of the selected model on the 16 synthetic data sets is 0.72 for
  `"after-adam"`, 0.68 for `"optimal"`, and 0.59 to 0.65 for the baselines.
- `"optimal"` is better than the baselines in the mean, but it is worse on 3 of the 12 Gaussian data sets, by 42 to
  100.

A second, small family had 4 of the data sets with the rational quadratic kernel and a larger model (10 latent
dimensions, 35 inducing points, 15 DP components). These are the mean `evaluate()` values of 3 repetitions:

| Data set | `"gradient"`, 1500 steps | `"gradient"`, 4500 steps | `"after-adam"` | `"optimal"` |
|---|---:|---:|---:|---:|
| Synthetic, 2 groups | 2572.4 | 2423.0 | 2588.7 | 2289.1 |
| Synthetic, 3 groups | 3043.9 | 3146.5 | 3012.1 | 3066.6 |
| Synthetic, 4 groups | 3861.3 | 3722.7 | 3752.5 | 3643.9 |
| CMU walk | 1836.5 | 1477.3 | 1515.1 | 1283.9 |

- Against the better baseline, `"after-adam"` is 50 higher in the mean (0.0213 for each observed value, interval
  -0.0081 to 0.0635), and lower on 1 of the 4 data sets.
- Against `"gradient"` with the same 1500 steps, `"after-adam"` is 111 lower in the mean, and lower on 3 of 4.
  Against `"gradient"` with 4500 steps, it is 25 higher, and lower on 1 of 4.
- `"optimal"` is 96 lower than the better baseline in the mean, and lower on 3 of 4.
- The results of the repetitions are far apart: the standard error of a difference is up to 239. Thus, 4 data sets
  do not show which option is better for this model. The family changes the kernel and the size of the model
  together, so it also does not show which of the two has the effect.

The rule for the default was written before the test: `"after-adam"` becomes the default only if it passes the
primary test and is not worse than the better baseline in the mean of the second family. It passed the primary test,
and it was worse in the second family. Thus, `"gradient"` stayed the default until the larger test.

### Results of a larger test, and the default

A second test decided the default. The data sets, the tests, and the rule were written before the first run. The test
had 80 new data sets in 10 families, with new seeds: 72 synthetic data sets (80 to 120 rows, 2 to 4 true groups) and 8
real data sets. The small model had 5 latent dimensions, 25 inducing points, and 8 DP components. The large model had
10 latent dimensions, 35 inducing points, and 15 DP components. Each model had 8 fixed samples.

For each data set and each method, the test ran single restarts with the same seeds: 2525 restarts in total, without a
failure. The methods were `"gradient"` with 1500, 3000, and 4500 steps, and `"after-adam"` and `"optimal"` with 1500
steps. The value of a method is the expected lowest `evaluate()` value of a sequence of restarts with a CPU time of 6
runs of 1500 steps with `"gradient"`. Each difference is in nats for each observed value, and a negative value is
better. On 6 data sets, all methods found the same optimum (values within 1 nat). These data sets are not in the
results. With them, the conclusions are the same.

| Test | Mean difference for each observed value | 95% interval | Data sets with a lower objective | Mean difference of the objective |
|---|---:|---|---:|---:|
| Equal CPU time: `"after-adam"` against the best of the three `"gradient"` methods | -0.0216 | -0.0290 to -0.0145 | 57 of 74 | -76 |
| Equal CPU time: `"optimal"` against the best of the three `"gradient"` methods | -0.0209 | -0.0294 to -0.0128 | 55 of 74 | -71 |
| One run: `"after-adam"` against `"gradient"`, the same seed and 1500 steps | -0.0435 | -0.0532 to -0.0349 | 72 of 74 | -157 |
| One run: `"optimal"` against `"gradient"`, the same seed and 1500 steps | -0.0403 | -0.0522 to -0.0297 | 59 of 74 | -141 |
| Equal CPU time: `"after-adam"` against `"optimal"` | -0.0007 | -0.0098 to 0.0088 | 40 of 74 | -4 |

An option passes a test if the mean is below zero, the interval does not include zero, and the option is lower on at
least two thirds of the data sets. The two options pass the test at equal CPU time and the test of one run. The test
does not show a difference between the two options. For this case, the rule selected `"after-adam"`, because it was
better than `"optimal"` in the first test and because its Adam steps are those of the default before. With half of the
CPU time, the results are the same: -0.0243 (65 of 76 data sets) for `"after-adam"` and -0.0206 (58 of 76) for
`"optimal"`.

This table gives the families. The first two columns of differences are for `"after-adam"`: at equal CPU time against
the best of the three `"gradient"` methods, and for one run against `"gradient"` with 1500 steps. The ratio is the CPU
time of one run of `"after-adam"` divided by that of `"gradient"` (median). The last column is `"after-adam"` minus
`"optimal"` at equal CPU time. The intervals are 95% t intervals.

| Family (`SVIDPGPLVM` if not stated) | Data sets | Equal CPU time | One run | Ratio | `"after-adam"` minus `"optimal"` |
|---|---:|---|---:|---:|---|
| RBF, large model | 8 | -0.049 (-0.081 to -0.017) | -0.047 | 1.04 | -0.003 (-0.016 to 0.011) |
| Rational quadratic, small model | 6 | -0.042 (-0.088 to 0.003) | -0.081 | 1.19 | -0.016 (-0.064 to 0.032) |
| Rational quadratic, large model | 10 | -0.016 (-0.042 to 0.010) | -0.035 | 1.14 | 0.019 (-0.029 to 0.068) |
| Matérn 5/2, Matérn 3/2, RBF + linear | 8 | -0.024 (-0.060 to 0.012) | -0.036 | 1.12 | -0.017 (-0.051 to 0.017) |
| Counts (Poisson likelihood) | 8 | -0.020 (-0.042 to 0.001) | -0.073 | 1.48 | 0.002 (-0.011 to 0.015) |
| Binary values (Bernoulli likelihood) | 4 | 0.002 (-0.003 to 0.006) | 0.000 | 1.41 | -0.003 (-0.012 to 0.006) |
| 20% missing values | 6 | -0.026 (-0.049 to -0.003) | -0.076 | 1.14 | 0.005 (-0.028 to 0.038) |
| `SVIBayesianGPLVM` | 8 | -0.008 (-0.021 to 0.005) | -0.006 | 0.40 | -0.007 (-0.021 to 0.007) |
| `SVIMRD` | 8 | -0.016 (-0.043 to 0.012) | -0.043 | 0.92 | -0.002 (-0.067 to 0.064) |
| Real data | 8 | -0.014 (-0.026 to -0.001) | -0.036 | 1.14 | 0.006 (-0.011 to 0.023) |

- `"after-adam"` is better in the mean in 9 of the 10 families. In no family is it worse by the rule of the test (a t
  interval completely above zero and a mean of more than 0.005). Thus, the default has no exception for a kernel, a
  likelihood, a model size, or a model class.
- For binary values, the options give the same objective as gradient steps, and one run needs 1.4 times the CPU time.
  There, `inducing="gradient"` is a good selection. Only 4 data sets of this family gave a result, and most
  runs did not find the true groups. Thus, the test finds only a large difference. A larger binary data set (300 rows
  and 40 observed dimensions, 3 seeds) gave the same result: 600 steps with `"after-adam"` and 1800 steps with `"gradient"`
  need about the same CPU time, and the mean objective is 6711 for each of them.
- For the `SVIBayesianGPLVM`, the gain is the time: L-BFGS converges in 0.4 times the CPU time.
- No family shows which of the two options is better. The largest means are 0.019 in favour of `"optimal"` for the
  rational quadratic kernel with the large model, and 0.017 in favour of `"after-adam"` for the other kernels. The two
  intervals include zero.
- `"after-adam"` is the more reliable one of the two for one run. It was lower than `"gradient"` with the same seed in
  404 of 480 runs, and `"optimal"` in 342 of 480.
- The groups are better with the two options. This was not a part of the rule. The adjusted Rand index of the selected
  model on the 50 synthetic data sets of the `SVIDPGPLVM` is 0.40 for each of the `"gradient"` methods, 0.48 for
  `"after-adam"`, and 0.55 for `"optimal"`. The difference between the last two is 0.067 (95% interval 0.016 to
  0.122). In the first test, `"after-adam"` had the higher index. Thus, try the two options if the groups are the
  result that you need.
- `"gradient"` needs more steps than 1500: the best number of steps was 4500 on 34 of the 80 data sets, 3000 on 26,
  and 1500 on 20.

The limits of the test:

- A family has 4 to 10 data sets with a result, so "not worse" is not a proof of "equal".
- The synthetic data sets came from one generator, and the real data sets are small.
- The score is the objective. The test did not measure predictions.
- The Student-t, Laplace, beta, and mixed likelihoods had no part in the test. By the rule, they get the default
  because no likelihood of the test was worse. A small check after the test had 2 synthetic data sets and 3 seeds for
  each of them. In one run of 1500 steps with the same seed, `"after-adam"` was lower than `"gradient"` in 23 of 24
  runs, and 1 higher in the other run. It needed 0.9 to 2.8 times the CPU time. Thus, the check does not show a gain
  at equal CPU time for these likelihoods.

## Prediction

`q(U)` is explicit, so a test row adds only its own term to the bound:

```text
L*(q(X*)) = Σ_observed E_{q(x*)} E_{q(f | x*)} [log p(y* | f)] − KL(q(X*) ‖ p(X*)).
```

The models fit `q(X*)` with fixed samples and the frozen model. The fit uses 32 samples for each latent point, or
the number of the model if this is larger. In 6 tests, the test log-likelihood of a fit with 8 samples was 9 to 282
nats lower than that of a fit with 256 samples. With 32 samples, it was 1.1 to 1.8 nats lower. The test points are
few, so the cost of more samples is small.

The optimiser fits the fixed samples of the fit, as in training. Thus, the result does not have the objective of
the fit. It has the lower bound and the test log-likelihood for 64 other samples. The test log-likelihood is the
difference of two lower bounds. The two bounds use the same samples for the training points, so the noise of these
samples is not in the difference. All samples have fixed seeds: a second call gives the same result, and a call
does not change the random generators of the model.

The models then predict the missing values from samples of `q(X*)`: each sample gives a Gaussian `q(f*)`, the
likelihood gives the moments of `y*`, and the result is the mean and the variance of the mixture over the samples.

## References

- A. C. Damianou, M. K. Titsias, and N. D. Lawrence. Variational inference for latent variables and uncertain
  inputs in Gaussian processes. JMLR 17, 2016.
- J. Hensman, N. Fusi, and N. D. Lawrence. Gaussian processes for big data. UAI, 2013.
- J. Hensman, A. Matthews, and Z. Ghahramani. Scalable variational Gaussian process classification. AISTATS, 2015.
- M. E. Khan and W. Lin. Conjugate-computation variational inference: converting variational inference in
  non-conjugate models to inferences in conjugate models. AISTATS, 2017.
- V. Lalchand, A. Ravuri, and N. D. Lawrence. Generalised GPLVM with stochastic variational inference. AISTATS,
  2022.
- A. R. Lawrence, C. H. Ek, and N. D. F. Campbell. DP-GP-LVM: a Bayesian non-parametric model for learning
  multivariate dependency structures. ICML, 2019.
- M. Opper and C. Archambeau. The variational Gaussian approximation revisited. Neural Computation 21, 2009.
- C. E. Rasmussen and C. K. I. Williams. Gaussian processes for machine learning. MIT Press, 2006.
- H. Salimbeni, S. Eleftheriadis, and J. Hensman. Natural gradients in practice: non-conjugate variational inference
  in Gaussian process models. AISTATS, 2018.
